# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""Tensor-parallel layers that read the same input share one all-reduce of its gradient: two
processes stand in for two tensor-parallel ranks, and DeepSpeed's own split layers (one
all-reduce per input projection) are the reference."""

import copy
import os
import tempfile

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("DS_ACCELERATOR", "cpu")  # a Mac's GPU would otherwise get the weights
pytest.importorskip("deepspeed")

TP, HIDDEN, WIDE = 2, 16, 32


class Attention(nn.Module):
    """The projections of a Hugging Face attention layer, called the way it calls them."""

    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.k_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.v_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.o_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)

    def forward(self, hidden_states):
        q, k, v = self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)
        return self.o_proj(torch.sigmoid(q) * k + v)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(HIDDEN, WIDE, bias=False)
        self.up_proj = nn.Linear(HIDDEN, WIDE, bias=False)
        self.down_proj = nn.Linear(WIDE, HIDDEN, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class SecondInputMLP(MLP):
    """up_proj reads something else than gate_proj: nothing may be shared between them."""

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(2 * x))


class Block(nn.Module):
    def __init__(self, mlp):
        super().__init__()
        self.self_attn, self.mlp = Attention(), mlp()

    def forward(self, x):
        x = x + self.self_attn(hidden_states=x)
        return x + self.mlp(x)


def _split(block, group):
    from deepspeed.module_inject import layers

    for module, rows, columns in (
        (block.self_attn, ("q_proj", "k_proj", "v_proj"), ("o_proj",)),
        (block.mlp, ("gate_proj", "up_proj"), ("down_proj",)),
    ):
        for name in rows:
            setattr(module, name, layers.LinearLayer(getattr(module, name), group))
        for name in columns:
            setattr(module, name, layers.LinearAllreduce(getattr(module, name), group))
    return block


def _run(block, checkpoint, counter, steps=1):
    x = torch.randn(2, 6, HIDDEN, generator=torch.Generator().manual_seed(1)).requires_grad_()
    target = torch.randn(2, 6, HIDDEN, generator=torch.Generator().manual_seed(2))
    for _ in range(steps):
        if checkpoint:
            out = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
        else:
            out = block(x)
        counter[0] = 0
        (out * target).sum().backward()
    return {
        "out": out.detach(),
        "x": x.grad,
        **{n: p.grad for n, p in block.named_parameters()},
    }, counter[0]


def _rank(rank, init_file, out_dir):
    os.environ["DS_ACCELERATOR"] = "cpu"
    import deepspeed.comm as ds_comm
    import torch.distributed as dist
    from deepspeed.module_inject import layers

    from ray_deepspeed_pipeline.fused_grad_accumulation import (
        GradAccumulation,
        fuse_linear_grads,
    )
    from ray_deepspeed_pipeline.tp_input_grads import share_input_grad_reductions

    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(TP))
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=TP)
    ds_comm.init_distributed("gloo", auto_mpi_discovery=False)
    layers.set_autotp_mode(training=True)
    group, counter = dist.new_group(list(range(TP))), [0]
    real = torch.distributed.all_reduce  # DeepSpeed's own calls end there too

    def counted(*args, **kwargs):
        counter[0] += 1
        return real(*args, **kwargs)

    torch.distributed.all_reduce = counted
    result = {}
    for case, mlp in (("plain", MLP), ("other_input", SecondInputMLP)):
        for checkpoint in (False, True):
            torch.manual_seed(0)
            base = Block(mlp)
            theirs = _split(copy.deepcopy(base), group)
            ours = _split(copy.deepcopy(base), group)
            shared = share_input_grad_reductions(ours)
            expected, n_expected = _run(theirs, checkpoint, counter, steps=2)
            got, n_got = _run(ours, checkpoint, counter, steps=2)
            result[case, checkpoint] = (shared, expected, n_expected, got, n_got)
            for share in (True, False):
                fused, state = _split(copy.deepcopy(base), group), GradAccumulation()
                fused_names = fuse_linear_grads(fused, state)
                if share:
                    share_input_grad_reductions(fused, state)
                state.fuse = True  # the second backward adds in place
                got, _ = _run(fused, checkpoint, counter, steps=2)
                result["fused", case, checkpoint, share] = (fused_names, expected, got)
            older, state = _split(copy.deepcopy(base), group), GradAccumulation()
            for m in older.modules():  # as DeepSpeed 0.19.3's layers: no such attributes
                for name in ("gather_output", "defer_collectives_to_compiler"):
                    vars(m).pop(name, None)
            fuse_linear_grads(older, state)
            share_input_grad_reductions(older, state)
            got, _ = _run(older, checkpoint, counter, steps=2)
            result["older", case, checkpoint] = (expected, got)
    torch.save(result, f"{out_dir}/{rank}.pt")
    dist.destroy_process_group()


@pytest.fixture(scope="module")
def results():
    with tempfile.TemporaryDirectory() as d:
        torch.multiprocessing.spawn(_rank, args=(f"{d}/init", d), nprocs=TP)
        return [torch.load(f"{d}/{r}.pt") for r in range(TP)]


@pytest.mark.parametrize("checkpoint", [False, True])
@pytest.mark.parametrize("case", ["plain", "other_input"])
def test_every_gradient_matches_deepspeeds_own_layers(results, case, checkpoint):
    for rank in results:
        _, expected, _, got, _ = rank[case, checkpoint]
        assert set(expected) == set(got)
        for name in expected:
            assert torch.allclose(expected[name], got[name], atol=1e-6), name


@pytest.mark.parametrize("share", [True, False])
@pytest.mark.parametrize("checkpoint", [False, True])
@pytest.mark.parametrize("case", ["plain", "other_input"])
def test_fused_gradient_accumulation_in_split_layers(results, case, checkpoint, share):
    for rank in results:
        names, expected, got = rank["fused", case, checkpoint, share]
        assert len(names) == 7  # q, k, v, o, gate, up, down
        for name in expected:
            assert torch.allclose(expected[name], got[name], atol=1e-6), name


@pytest.mark.parametrize("checkpoint", [False, True])
@pytest.mark.parametrize("case", ["plain", "other_input"])
def test_layers_of_an_older_deepspeed(results, case, checkpoint):
    for rank in results:
        expected, got = rank["older", case, checkpoint]
        for name in expected:
            assert torch.allclose(expected[name], got[name], atol=1e-6), name


def test_the_projections_of_one_input_take_one_all_reduce(results):
    for rank in results:
        shared, _, before, _, after = rank["plain", False]
        assert shared == ["self_attn", "mlp"]
        assert (before, after) == (5, 2)  # q, k, v, gate, up -> attention, mlp


def test_a_layer_reading_another_tensor_keeps_its_own_all_reduce(results):
    for rank in results:
        _, _, before, _, after = rank["other_input", False]
        # attention shares; up_proj reads 2 * x, so it keeps its own and gate_proj the mlp's
        assert (before, after) == (5, 3)


def test_nothing_to_share_without_tensor_parallel_layers():
    from ray_deepspeed_pipeline.tp_input_grads import share_input_grad_reductions

    assert share_input_grad_reductions(Block(MLP)) == []


def _engine_rank(rank, init_file, out_dir):
    """The stage adapter on a block with a tensor-parallel plan."""
    os.environ["DS_ACCELERATOR"] = "cpu"
    import deepspeed
    import torch.distributed as dist

    from ray_deepspeed_pipeline.deepspeed_adapter import DeepSpeedStageAdapter
    from ray_deepspeed_pipeline.partition import attach_tp_plan

    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(TP))
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=TP)
    deepspeed.init_distributed("gloo", auto_mpi_discovery=False)
    plan = {f"self_attn.{n}": "colwise" for n in ("q_proj", "k_proj", "v_proj")}
    plan |= {"self_attn.o_proj": "rowwise", "mlp.down_proj": "rowwise"}
    plan |= {f"mlp.{n}": "colwise" for n in ("gate_proj", "up_proj")}
    calls = {}
    for switch in ("1", "0"):
        os.environ["RDSP_SHARE_TP_ALLREDUCE"] = switch
        torch.manual_seed(0)
        block = Block(MLP)
        attach_tp_plan(block, plan)
        adapter = DeepSpeedStageAdapter(
            block,
            {
                "train_micro_batch_size_per_gpu": 2,
                "gradient_accumulation_steps": 1,
                "bf16": {"enabled": False},
                "tensor_parallel": {"autotp_size": TP},
                "optimizer": {
                    "type": "AdamW",
                    "params": {"lr": 1e-3, "torch_adam": True},
                },
            },
            n_microbatches=1,
            is_first=False,
            is_last=False,
        )
        counter, real = [0], torch.distributed.all_reduce

        def counted(*args, _c=counter, _r=real, **kwargs):
            # the input gradients only: DeepSpeed reduces its parameters' gradients too
            tensor = args[0] if args else kwargs["tensor"]
            _c[0] += tensor.shape == (2, 6, HIDDEN)
            return _r(*args, **kwargs)

        out = adapter.forward(0, torch.randn(2, 6, HIDDEN))
        torch.distributed.all_reduce = counted
        adapter.backward(0, grad=torch.ones_like(out))
        torch.distributed.all_reduce = real
        calls[switch] = counter[0]
    torch.save(calls, f"{out_dir}/{rank}.pt")
    dist.destroy_process_group()


def test_the_stage_engine_shares_unless_switched_off():
    with tempfile.TemporaryDirectory() as d:
        torch.multiprocessing.spawn(_engine_rank, args=(f"{d}/init", d), nprocs=TP)
        for r in range(TP):
            assert torch.load(f"{d}/{r}.pt") == {"1": 2, "0": 5}
