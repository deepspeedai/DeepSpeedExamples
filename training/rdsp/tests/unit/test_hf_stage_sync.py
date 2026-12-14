# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""A stage after the first runs the model's setup code without waiting for the GPU.

Hugging Face looks, in every forward, for several sequences packed in one row: a value read back
from the GPU before the stage's blocks are launched. A later stage's positions are always the
row's own 0, 1, 2, ...; there is nothing to find, and the read held the host until the hidden
state had arrived."""

import pytest
import torch

transformers = pytest.importorskip("transformers")

from ray_deepspeed_pipeline.config import ExplicitCuts  # noqa: E402
from ray_deepspeed_pipeline.hf_stage import build_hf_stage  # noqa: E402
from ray_deepspeed_pipeline.partition import partition_parameters  # noqa: E402


def stages():
    cfg = transformers.Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        tie_word_embeddings=False,
    )
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(0)
    model = transformers.Qwen3ForCausalLM(cfg).float().eval()
    parts = partition_parameters(model, ExplicitCuts((2,)), 2)
    built = [
        build_hf_stage(model, p.block_start, p.block_stop, p.parameter_names, stage_index=i)
        for i, p in enumerate(parts)
    ]
    return model, built


@pytest.fixture
def host_reads(monkeypatch):
    reads = []
    for name in ("__bool__", "item", "tolist"):
        real = getattr(torch.Tensor, name)
        monkeypatch.setattr(
            torch.Tensor, name, lambda self, _real=real, _n=name: reads.append(_n) or _real(self)
        )
    return reads


def test_a_later_stage_reads_nothing_back(host_reads):
    model, (first, last) = stages()
    ids = torch.randint(0, 64, (2, 8))
    with torch.no_grad():
        expected = model(input_ids=ids, use_cache=False).logits
        hidden, extras = first(ids)
        host_reads.clear()
        logits = last(hidden, **extras)
    assert host_reads == []
    assert torch.allclose(logits, expected, atol=1e-5)


def test_the_first_stage_still_finds_packed_rows(host_reads):
    _, (first, _) = stages()
    with torch.no_grad():
        first(torch.randint(0, 64, (2, 8)))
    assert "__bool__" in host_reads


def test_the_check_is_put_back(monkeypatch):
    from transformers import masking_utils

    before = masking_utils.find_packed_sequence_indices
    _, (first, last) = stages()
    with torch.no_grad():
        hidden, extras = first(torch.randint(0, 64, (2, 8)))
        last(hidden, **extras)
    assert masking_utils.find_packed_sequence_indices is before
