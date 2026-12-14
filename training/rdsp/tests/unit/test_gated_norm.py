# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""Qwen3.5's gated RMSNorm on the fused kernel against Hugging Face's own forward."""

import pickle

import pytest
import torch

from ray_deepspeed_pipeline.gated_norm import fuse_gated_norms

modeling = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")


def _pair(dtype):
    torch.manual_seed(0)
    want = torch.nn.ModuleDict({"norm": modeling.Qwen3_5RMSNormGated(16)}).to(dtype)
    with torch.no_grad():
        want["norm"].weight.normal_(1, 0.2)
    got = torch.nn.ModuleDict({"norm": modeling.Qwen3_5RMSNormGated(16)}).to(dtype)
    got.load_state_dict(want.state_dict())
    assert fuse_gated_norms(got) == 1
    return want["norm"], got["norm"]


def _run(norm, dtype):
    g = torch.Generator().manual_seed(1)
    h = (torch.randn(2, 5, 3, 16, generator=g) * 3).to(dtype).requires_grad_()
    gate = torch.randn(2, 5, 3, 16, generator=g).to(dtype).requires_grad_()
    out = norm(h, gate)
    (out * 0.1).float().sum().backward()
    return out.detach().float(), h.grad.float(), gate.grad.float(), norm.weight.grad.float()


def test_in_fp32_it_is_hugging_faces():
    want, got = _pair(torch.float32)
    for a, b in zip(_run(want, torch.float32), _run(got, torch.float32), strict=True):
        assert torch.allclose(a, b, atol=1e-5)


def test_in_bf16_it_keeps_the_dtype_and_is_close():
    want, got = _pair(torch.bfloat16)
    assert (
        got(torch.ones(1, 16, dtype=torch.bfloat16), torch.ones(1, 16, dtype=torch.bfloat16)).dtype
        is torch.bfloat16
    )
    for a, b in zip(_run(want, torch.bfloat16), _run(got, torch.bfloat16), strict=True):
        assert torch.allclose(a, b, rtol=5e-2, atol=5e-2)


def test_only_that_class_and_only_once():
    net = torch.nn.ModuleDict({"a": torch.nn.LayerNorm(4), "b": modeling.Qwen3_5RMSNorm(4)})
    assert fuse_gated_norms(net) == 0
    net["c"] = modeling.Qwen3_5RMSNormGated(4)
    assert fuse_gated_norms(net) == 1
    assert fuse_gated_norms(net) == 0


def test_the_patch_travels_with_the_instance():
    _, got = _pair(torch.float32)
    copy = pickle.loads(pickle.dumps(got))
    x, gate = torch.randn(2, 16), torch.randn(2, 16)
    assert torch.allclose(copy(x, gate), got(x, gate))
