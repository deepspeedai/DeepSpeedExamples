# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""Tensor-parallel layers that read one input: one all-reduce of its gradient, hidden behind the
weight gradients.

AutoTP's column-split layer all-reduces its input's gradient over the tensor-parallel ranks in
backward and waits for it. An attention layer has three of them on one input (q, k, v), an MLP two
(gate, up) and a gated delta-net layer four, so a block does three to five where Megatron, whose
projections are fused, does one or two, and Megatron computes its weight gradients meanwhile. The
all-reduce is a sum over ranks, so the layers' input gradients can be summed first. Here the
siblings run as one autograd function: its backward starts the one all-reduce, computes the weight
gradients, then waits.

Siblings run together when the first of them is called; the others take their result. One that is
handed another tensor than the first got, or is never called, computes nothing wrong: it falls back
to its own layer.
"""

import functools
import sys

import torch
import torch.distributed as dist
import torch.nn as nn

# children of one module whose inputs are the same tensor in Hugging Face's layers
_SIBLINGS = (("q_proj", "k_proj", "v_proj"), ("gate_proj", "up_proj"))
# the gated delta-net's, split by linear_attention_parallel: their module holds the group
_GATED_DELTA = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")


class GradAccumulation:
    """Shared by a stage's linear layers. fuse: this backward may add into a .grad that exists."""

    def __init__(self):
        self.fuse = False


def add_weight_grad(weight, grad, x, state):
    """The weight gradient of y = x W^T given dL/dy (`grad`): added into weight.grad by the
    matmul that computes it when state allows, else returned for autograd to accumulate."""
    rows = grad.reshape(-1, grad.shape[-1]).t()
    columns = x.reshape(-1, x.shape[-1])
    if state is not None and state.fuse and weight.grad is not None:
        weight.grad.addmm_(rows, columns)
        return None
    return rows.matmul(columns)


class _JointColumns(torch.autograd.Function):
    """y_i = x W_i^T for several weights; backward all-reduces the sum of the input gradients
    while the weight gradients are computed."""

    @staticmethod
    def forward(ctx, x, group, state, *weights):
        ctx.set_materialize_grads(False)  # an output nothing used has no gradient
        ctx.group, ctx.state, ctx.weights = group, state, weights
        ctx.save_for_backward(x)
        return tuple(torch.matmul(x, w.transpose(-1, -2)) for w in weights)

    @staticmethod
    def backward(ctx, *grads):
        (x,) = ctx.saved_tensors
        grad_x = handle = None
        if ctx.needs_input_grad[0]:
            for g, w in zip(grads, ctx.weights, strict=True):
                if g is None:
                    continue
                if grad_x is None:
                    grad_x = g.matmul(w).contiguous()
                else:
                    grad_x.view(-1, grad_x.shape[-1]).addmm_(g.reshape(-1, g.shape[-1]), w)
            if grad_x is not None:
                handle = dist.all_reduce(grad_x, group=ctx.group, async_op=True)
        grad_w = [
            add_weight_grad(w, g, x, ctx.state) if g is not None and w.requires_grad else None
            for g, w in zip(grads, ctx.weights, strict=True)
        ]
        if handle is not None:
            handle.wait()
        return grad_x, None, None, *grad_w


class _Siblings:
    """One module's column-split layers, whose outputs are computed at the first call."""

    def __init__(self, layers, group, state):
        self.layers, self.group, self.state = layers, group, state
        self.clear()

    def clear(self, *_):
        self._raw, self._outputs = None, {}

    def output(self, layer, x):
        if self._raw is not x:
            if self._raw is not None:  # another tensor than the siblings': its own layer
                return None
            outputs = _JointColumns.apply(
                x, self.group(), self.state, *(other.weight for other in self.layers)
            )
            self._raw = x
            self._outputs = dict(zip(map(id, self.layers), outputs, strict=True))
        # taken once: a second call on one input must be a second computation
        return self._outputs.pop(id(layer), None)


def _reduced_input(layer, group, x):
    """A split gated delta-net's input projection on its own, with the all-reduce its module's
    pre-hook leaves to tp_input_grads."""
    from ray_deepspeed_pipeline.vocab_parallel import SumGradOverRanks

    return layer(SumGradOverRanks.apply(x, group()))


def flag(layer, name: str) -> bool:
    """A DeepSpeed layer's switch; False on versions without it (0.19.3 has neither
    gather_output nor defer_collectives_to_compiler)."""
    return bool(getattr(layer, name, False))


def _shareable(layer, linear_layer) -> bool:
    return (
        type(layer) is linear_layer
        and layer.mp_group is not None
        and not any(
            flag(layer, name)
            for name in ("gather_output", "tp_overlap_comm", "defer_collectives_to_compiler")
        )
    )


def _forward(layer, siblings, own, x):
    out = siblings.output(layer, x)
    if out is None:
        return own(x)
    if layer.bias is None:
        return out
    from deepspeed.module_inject.layers import add_bias

    return add_bias(out, layer.bias)


def share_input_grad_reductions(
    root: nn.Module, state: GradAccumulation | None = None
) -> list[str]:
    """Let root's column-split layers on one input share an all-reduce, and overlap it. state: the
    fused gradient accumulation they take part in. Returns the names of the modules."""
    loaded = sys.modules.get("deepspeed.module_inject.layers")
    done = []
    for name, module in root.named_modules():
        joined = []
        if loaded is not None:
            for names in _SIBLINGS:
                layers = [getattr(module, n, None) for n in names]
                if all(_shareable(layer, loaded.LinearLayer) for layer in layers):
                    joined.append((layers, functools.partial(getattr, layers[0], "mp_group")))
        split = getattr(module, "_rdsp_input_group", None)  # a split gated delta-net
        if split is not None and all(
            type(getattr(module, n, None)) is nn.Linear for n in _GATED_DELTA
        ):
            joined.append(([getattr(module, n) for n in _GATED_DELTA], split))
            module._rdsp_joint_inputs = True  # its own pre-hook all-reduce is not needed
        for layers, group in joined:
            siblings = _Siblings(layers, group, state)
            for layer in layers:
                own = layer.forward
                if group is split:
                    own = functools.partial(_reduced_input, layer.forward, group)
                layer.forward = functools.partial(_forward, layer, siblings, own)
            # also after an exception: recomputation stops a forward early with one
            module.register_forward_hook(siblings.clear, always_call=True)
        if joined:
            done.append(name)
    return done
