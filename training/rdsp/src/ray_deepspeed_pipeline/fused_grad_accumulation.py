# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""Weight gradients of linear layers and embeddings added straight into .grad.

Autograd computes a linear layer's weight gradient into a new tensor as large as the weight and
then adds it to .grad: two kernels that each move every weight byte, once per microbatch. A
step with many small microbatches (one row each) spends more on that than on the matmul's own
gradient. Here the matmul that computes the gradient adds it: grad = grad + g^T x in one call
(Megatron-LM's gradient accumulation fusion).

An embedding's gradient is zero but for the rows its tokens read. Autograd fills a tensor the
size of the vocabulary with it and adds that; here only those rows are added to.

The last microbatch of a step takes autograd's own path, so the optimizer's hooks, which reduce
a parameter's gradient when its last one is in, see it as usual.
"""

import functools
import sys

import torch
import torch.nn as nn

from ray_deepspeed_pipeline.tp_input_grads import GradAccumulation, add_weight_grad, flag
from ray_deepspeed_pipeline.vision import ENCODER_NAMES

__all__ = ["GradAccumulation", "fuse_linear_grads"]


class _FusedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, state):
        ctx.state, ctx.weight = state, weight  # a leaf: its .grad is what backward adds to
        ctx.save_for_backward(x)
        return torch.matmul(x, weight.transpose(-1, -2))

    @staticmethod
    def backward(ctx, grad):
        (x,), weight = ctx.saved_tensors, ctx.weight
        grad_x = grad.matmul(weight) if ctx.needs_input_grad[0] else None
        grad_w = None
        if ctx.needs_input_grad[1]:
            grad_w = add_weight_grad(weight, grad, x, ctx.state)
        return grad_x, grad_w, None


class _FusedEmbedding(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ids, weight, state):
        ctx.state, ctx.weight = state, weight
        ctx.save_for_backward(ids)
        return torch.nn.functional.embedding(ids, weight)

    @staticmethod
    def backward(ctx, grad):
        (ids,), weight = ctx.saved_tensors, ctx.weight
        rows, flat = grad.reshape(-1, grad.shape[-1]), ids.reshape(-1)
        if ctx.state.fuse and weight.grad is not None:
            weight.grad.index_add_(0, flat, rows.to(weight.grad.dtype))
            return None, None, None
        grad_w = torch.zeros_like(weight)
        return None, grad_w.index_add_(0, flat, rows.to(grad_w.dtype)), None


def _embedding_forward(layer, state, ids):
    return _FusedEmbedding.apply(ids, layer.weight, state)


def _plain_embedding(layer) -> bool:
    return type(layer) is nn.Embedding and not any(
        (
            layer.padding_idx is not None,
            layer.max_norm is not None,
            layer.scale_grad_by_freq,
            layer.sparse,
        )
    )


def _matmul(state, x, weight):
    return _FusedLinear.apply(x, weight, state)


def _forward(layer, state, x):
    out = _matmul(state, x, layer.weight)
    return out if layer.bias is None else out + layer.bias


def _row_split_forward(layer, state, x):
    """DeepSpeed's LinearAllreduce: the ranks' partial outputs summed."""
    from deepspeed.module_inject.layers import RowParallel, add_bias

    out = _matmul(state, x, layer.weight)
    if not flag(layer, "defer_collectives_to_compiler"):
        out = RowParallel.apply(layer.mp_group, out, not layer.is_training_mode())
    return out if layer.bias is None else add_bias(out, layer.bias)


def _column_split_forward(layer, state, x):
    """DeepSpeed's LinearLayer with its own input-gradient all-reduce."""
    from deepspeed.module_inject.layers import ColumnParallel, add_bias

    if layer.mp_group is not None and not flag(layer, "defer_collectives_to_compiler"):
        x = ColumnParallel.apply(layer.mp_group, x)
    out = _matmul(state, x, layer.weight)
    return out if layer.bias is None else add_bias(out, layer.bias)


def _tensor_parallel_forward(layer, state):
    """The fused forward of a layer AutoTP split, or None if it is not one. DeepSpeed is not
    imported for it: only an imported DeepSpeed has split anything."""
    layers = sys.modules.get("deepspeed.module_inject.layers")
    if layers is None:
        return None
    if type(layer) is layers.LinearAllreduce:
        return functools.partial(_row_split_forward, layer, state)
    if type(layer) is layers.LinearLayer and not any(
        flag(layer, name) for name in ("gather_output", "tp_overlap_comm")
    ):
        return functools.partial(_column_split_forward, layer, state)
    return None


def fuse_linear_grads(root: nn.Module, state: GradAccumulation) -> list[str]:
    """Run root's linear layers, plain and AutoTP's, and its embeddings with fused gradient
    accumulation. Returns their names. Call it before
    tp_input_grads.share_input_grad_reductions, which keeps these forwards for the calls it
    cannot join. Left alone: vision encoders (some are compiled), frozen weights, any other
    kind of layer."""
    done = []
    for name, layer in root.named_modules():
        weight = getattr(layer, "weight", None)
        if set(name.split(".")) & set(ENCODER_NAMES) or not getattr(weight, "requires_grad", False):
            continue
        if type(layer) is nn.Linear:
            layer.forward = functools.partial(_forward, layer, state)
        elif _plain_embedding(layer):
            layer.forward = functools.partial(_embedding_forward, layer, state)
        elif (forward := _tensor_parallel_forward(layer, state)) is not None:
            layer.forward = forward
        else:
            continue
        done.append(name)
    return done
