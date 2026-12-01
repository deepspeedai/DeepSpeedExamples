# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""Weight gradients added straight into .grad by the matmul that computes them: the same
gradients as autograd's own accumulation, one kernel instead of two."""

import os

import pytest
import torch
import torch.nn as nn

from ray_deepspeed_pipeline.fused_grad_accumulation import GradAccumulation, fuse_linear_grads

os.environ.setdefault("DS_ACCELERATOR", "cpu")  # not the Mac's MPS


class Net(nn.Module):
    def __init__(self, bias):
        super().__init__()
        self.a = nn.Linear(8, 16, bias=bias)
        self.b = nn.Linear(16, 4, bias=False)
        self.scale = nn.Parameter(torch.ones(4))  # not a linear layer: autograd's own path

    def forward(self, x):
        return self.b(torch.nn.functional.silu(self.a(x))) * self.scale


def _nets(bias, dtype=torch.float64):
    torch.manual_seed(0)
    plain = Net(bias).to(dtype)
    fused = Net(bias).to(dtype)
    fused.load_state_dict(plain.state_dict())
    state = GradAccumulation()
    names = fuse_linear_grads(fused, state)
    return plain, fused, state, names


def _microbatches(n, dtype=torch.float64):
    g = torch.Generator().manual_seed(1)
    return [torch.randn(2, 5, 8, generator=g, dtype=dtype) for _ in range(n)]


def _accumulate(net, batches, state=None):
    xs = []
    for i, x in enumerate(batches):
        if state is not None:
            state.fuse = i < len(batches) - 1  # the last one takes autograd's path (the hooks)
        x = x.clone().requires_grad_()
        net(x).square().sum().backward()
        xs.append(x.grad)
    return xs


@pytest.mark.parametrize("bias", [False, True])
def test_accumulated_gradients_equal_autograds(bias):
    plain, fused, state, names = _nets(bias)
    assert names == ["a", "b"]
    batches = _microbatches(4)
    want, got = _accumulate(plain, batches), _accumulate(fused, batches, state)
    for a, b in zip(want, got, strict=True):
        assert torch.allclose(a, b)  # input gradients
    for (name, p), q in zip(plain.named_parameters(), fused.parameters(), strict=True):
        assert torch.allclose(p.grad, q.grad), name


def test_the_weight_gradient_is_not_allocated_apart_from_the_total():
    # autograd would hand AccumulateGrad a second tensor as large as the weight; here .grad's
    # own storage is updated in place
    _, fused, state, _ = _nets(False)
    batches = _microbatches(3)
    state.fuse = False
    fused(batches[0]).square().sum().backward()
    total = fused.a.weight.grad
    before = total.clone()
    state.fuse = True
    fused(batches[1]).square().sum().backward()
    assert fused.a.weight.grad is total
    assert not torch.equal(total, before)


def test_the_last_microbatch_runs_autograds_hooks_on_the_whole_gradient():
    # DeepSpeed reduces a parameter's gradient in a post-accumulate hook, at the last microbatch
    plain, fused, state, _ = _nets(False)
    seen = []
    fused.a.weight.register_post_accumulate_grad_hook(lambda p: seen.append(p.grad.clone()))
    batches = _microbatches(3)
    _accumulate(plain, batches)
    _accumulate(fused, batches, state)
    assert torch.allclose(seen[-1], plain.a.weight.grad)


def test_the_first_backward_creates_the_gradient():
    _, fused, state, _ = _nets(False)
    state.fuse = True
    fused(_microbatches(1)[0]).square().sum().backward()
    assert fused.a.weight.grad is not None


def test_a_gradient_freed_between_microbatches_starts_over():
    # the fp32-accumulation optimizers take .grad away after each microbatch
    plain, fused, state, _ = _nets(False)
    state.fuse = True
    x = _microbatches(1)[0]
    for net in (plain, fused):
        net(x).square().sum().backward()
        for p in net.parameters():
            p.grad = None
        net(x).square().sum().backward()
    for p, q in zip(plain.parameters(), fused.parameters(), strict=True):
        assert torch.allclose(p.grad, q.grad)


def test_under_recomputation():
    plain, fused, state, _ = _nets(False)
    batches = _microbatches(3)
    for net, st in ((plain, None), (fused, state)):
        for i, x in enumerate(batches):
            if st is not None:
                st.fuse = i < 2
            x = x.clone().requires_grad_()
            out = torch.utils.checkpoint.checkpoint(net, x, use_reentrant=False)
            out.square().sum().backward()
    for p, q in zip(plain.parameters(), fused.parameters(), strict=True):
        assert torch.allclose(p.grad, q.grad)


def test_frozen_and_vision_layers_are_left_alone():
    net = nn.ModuleDict({"visual": nn.Linear(4, 4), "layers": nn.Linear(4, 4)})
    net["frozen"] = nn.Linear(4, 4)
    net["frozen"].weight.requires_grad_(False)
    assert fuse_linear_grads(net, GradAccumulation()) == ["layers"]


def test_bf16_gradients_stay_bf16_and_close():
    plain, fused, state, _ = _nets(False, torch.bfloat16)
    batches = _microbatches(8, torch.bfloat16)
    _accumulate(plain, batches)
    _accumulate(fused, batches, state)
    for p, q in zip(plain.parameters(), fused.parameters(), strict=True):
        assert q.grad.dtype is torch.bfloat16
        assert torch.allclose(p.grad.float(), q.grad.float(), rtol=5e-2, atol=5e-2)


def _embedding_pair():
    torch.manual_seed(0)
    plain, fused = (nn.Sequential(nn.Embedding(50, 6), nn.Linear(6, 3)) for _ in range(2))
    fused.load_state_dict(plain.state_dict())
    state = GradAccumulation()
    return plain, fused, state, fuse_linear_grads(fused, state)


def test_an_embeddings_gradient_adds_only_the_rows_it_read():
    plain, fused, state, names = _embedding_pair()
    assert names == ["0", "1"]
    ids = [
        torch.randint(0, 50, (2, 7), generator=torch.Generator().manual_seed(i)) for i in range(4)
    ]
    for net, st in ((plain, None), (fused, state)):
        for i, x in enumerate(ids):
            if st is not None:
                st.fuse = i < len(ids) - 1
            net(x).square().sum().backward()
    for p, q in zip(plain.parameters(), fused.parameters(), strict=True):
        assert torch.allclose(p.grad, q.grad)


def test_an_embedding_adds_in_place():
    _, fused, state, _ = _embedding_pair()
    ids = torch.tensor([[1, 2, 2]])
    fused(ids).square().sum().backward()
    total = fused[0].weight.grad
    state.fuse = True
    fused(ids).square().sum().backward()
    assert fused[0].weight.grad is total
    assert total[5].abs().sum() == 0  # a row no token used


def test_embeddings_with_padding_or_scaling_are_left_alone():
    net = nn.ModuleDict(
        {
            "padded": nn.Embedding(8, 4, padding_idx=0),
            "normed": nn.Embedding(8, 4, max_norm=1.0),
            "scaled": nn.Embedding(8, 4, scale_grad_by_freq=True),
            "sparse": nn.Embedding(8, 4, sparse=True),
        }
    )
    assert fuse_linear_grads(net, GradAccumulation()) == []


def test_only_stages_that_keep_gradients_in_grad_are_fused():
    from ray_deepspeed_pipeline.deepspeed_adapter import _plain_stage_gradients

    assert _plain_stage_gradients({})
    assert _plain_stage_gradients({"zero_optimization": {"stage": 1}})
    assert not _plain_stage_gradients({"zero_optimization": {"stage": 2}})
    assert not _plain_stage_gradients({"zero_optimization": {"stage": 3}})
    offload = {"stage": 1, "offload_optimizer": {"device": "cpu"}}
    assert not _plain_stage_gradients({"zero_optimization": offload})
    assert not _plain_stage_gradients({"expert_parallel": {"autoep_size": 2}})
    assert _plain_stage_gradients({"expert_parallel": {"autoep_size": 1}})
