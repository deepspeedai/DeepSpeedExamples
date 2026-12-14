# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""Qwen3.5's gated RMSNorm (inside the gated delta-net) on PyTorch's fused kernel.

Hugging Face's runs about a dozen elementwise kernels forward, and twice as many in backward, on
the widest tensor of the layer. Here the norm is one kernel. The math is the same; the norm's
weight and the gate are applied in fp32 as HF does, and HF's bf16 rounding between them is not
repeated."""

import functools

import torch
import torch.nn as nn


def _gated_rms_norm(norm, hidden_states, gate):
    x = torch.nn.functional.rms_norm(
        hidden_states.float(),
        (hidden_states.shape[-1],),
        norm.weight.float(),
        norm.variance_epsilon,
    )
    return (x * torch.nn.functional.silu(gate.float())).type_as(hidden_states)


def fuse_gated_norms(root: nn.Module) -> int:
    """Run root's gated RMSNorms on the fused kernel, instance by instance (the patch travels
    with the stage modules to their workers). Returns how many."""
    fused = 0
    for module in root.modules():
        if type(module).__name__ != "Qwen3_5RMSNormGated" or "forward" in vars(module):
            continue
        if getattr(module, "activation", None) != "silu":
            continue
        module.forward = functools.partial(_gated_rms_norm, module)
        fused += 1
    return fused
