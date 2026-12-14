# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""Vision attention without a GPU-to-CPU read per layer.

Hugging Face's Qwen-VL vision encoders attend within each image. Under SDPA
they split each layer's q, k and v per image on the host (`lengths.tolist()`:
three GPU syncs in every layer) and run one attention call per image. Under a
flash implementation they hand the image boundaries (cu_seqlens) to one
kernel instead, and read the longest image's length once per forward.
PyTorch's own varlen_attn (FlashAttention, with a backward) is such a kernel,
so rdsp registers it under a name containing "flash" and points only the
vision encoder's config at it (NAME); the language model's attention is
unchanged. PACKED keeps SDPA's own kernels: where the pixels are one image,
the usual case of a microbatch row per rank, it is one SDPA call over them,
else one per image, the image lengths read once per forward.

The registry is per process: stage workers unpickle modules built on the
driver, so they register the function again (register_if_used).
"""

import torch

from ray_deepspeed_pipeline.errors import ValidationError

NAME = "rdsp_flash_varlen"
PACKED = "rdsp_flash_packed_sdpa"  # "flash": how Hugging Face knows to pass the boundaries


def varlen_attention_forward(
    module,
    query,
    key,
    value,
    attention_mask=None,
    *,
    scaling=None,
    dropout=0.0,
    cu_seq_lens_q=None,
    cu_seq_lens_k=None,
    max_length_q=None,
    max_length_k=None,
    is_causal=False,
    **kwargs,
):
    """Hugging Face's attention-function signature: query, key and value are
    (1, heads, tokens, head_dim), the packed sequences cu_seq_lens bounds;
    returns ((1, tokens, heads, head_dim), None)."""
    from torch.nn.attention.varlen import varlen_attn

    if cu_seq_lens_q is None or attention_mask is not None or dropout:
        raise ValidationError(
            f"{NAME} runs packed sequences only: cu_seq_lens, no mask, no dropout"
        )
    q, k, v = (t[0].transpose(0, 1) for t in (query, key, value))
    out = varlen_attn(
        q,
        k,
        v,
        cu_seq_lens_q,
        cu_seq_lens_k,
        max_length_q,
        max_length_k,
        scale=scaling,
        window_size=(-1, 0) if is_causal else (-1, -1),
    )
    return out.unsqueeze(0), None


def _image_lengths(cu_seq_lens: torch.Tensor) -> list[int]:
    """Read once per forward: every layer gets the same boundaries tensor."""
    lengths = getattr(cu_seq_lens, "_rdsp_lengths", None)
    if lengths is None:
        lengths = (cu_seq_lens[1:] - cu_seq_lens[:-1]).tolist()
        cu_seq_lens._rdsp_lengths = lengths
    return lengths


def packed_sdpa_forward(
    module,
    query,
    key,
    value,
    attention_mask=None,
    *,
    scaling=None,
    dropout=0.0,
    cu_seq_lens_q=None,
    max_length_q=None,
    is_causal=False,
    **kwargs,
):
    """As varlen_attention_forward, through SDPA. The longest image being all
    the tokens means there is one image."""
    if cu_seq_lens_q is None or attention_mask is not None or dropout or is_causal:
        raise ValidationError(
            f"{PACKED} runs packed sequences only: cu_seq_lens, no mask, no dropout, not causal"
        )
    sdpa = torch.nn.functional.scaled_dot_product_attention
    if max_length_q == query.shape[2]:
        out = sdpa(query, key, value, scale=scaling)
    else:
        lengths = _image_lengths(cu_seq_lens_q)
        out = torch.cat(
            [
                sdpa(q, k, v, scale=scaling)
                for q, k, v in zip(*(t.split(lengths, dim=2) for t in (query, key, value)))
            ],
            dim=2,
        )
    return out.transpose(1, 2).contiguous(), None


def register() -> None:
    from transformers import AttentionInterface

    AttentionInterface.register(NAME, varlen_attention_forward)
    AttentionInterface.register(PACKED, packed_sdpa_forward)


def _configs(module: torch.nn.Module) -> list:
    from transformers import PretrainedConfig

    found = {}
    for m in module.modules():
        config = getattr(m, "config", None)
        if isinstance(config, PretrainedConfig):
            found[id(config)] = config
    return list(found.values())


def _use(model: torch.nn.Module, name: str) -> None:
    """Every config object the vision encoder's modules hold."""
    from ray_deepspeed_pipeline.vision import find_vision_encoder

    register()
    for config in _configs(model.get_submodule(find_vision_encoder(model))):
        config._attn_implementation = name


def use_varlen_vision_attention(model: torch.nn.Module) -> None:
    """Run the model's vision encoder attention through NAME."""
    _use(model, NAME)


def use_packed_vision_attention(model: torch.nn.Module) -> None:
    """Run the model's vision encoder attention through PACKED."""
    _use(model, PACKED)


def register_if_used(module: torch.nn.Module) -> None:
    """Register both in this process if a config in `module` names one."""
    try:
        configs = _configs(module)
    except ImportError:  # no transformers: no Hugging Face configs either
        return
    if any(c._attn_implementation in (NAME, PACKED) for c in configs):
        register()
