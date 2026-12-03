# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""The ZeRO step without its unused gradient norm: the same weights, no norm computed. CPU, one
rank, gloo; needs DeepSpeed."""

import os

import pytest
import torch

os.environ.setdefault("DS_ACCELERATOR", "cpu")  # not the Mac's MPS
deepspeed = pytest.importorskip("deepspeed")

from ray_deepspeed_pipeline.deepspeed_adapter import (  # noqa: E402
    _deepspeed_engine_factory,
    _without_unused_grad_norm,
)


@pytest.fixture(scope="module", autouse=True)
def gloo():
    if deepspeed.accelerator.get_accelerator().device_name() != "cpu":
        pytest.skip("DeepSpeed was already loaded on another accelerator (a Mac's GPU)")
    os.environ.update(
        MASTER_ADDR="127.0.0.1", MASTER_PORT="29553", RANK="0", WORLD_SIZE="1", LOCAL_RANK="0"
    )
    deepspeed.init_distributed(dist_backend="gloo")


def _engine(clip=0.0, dtype="bf16"):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 4)).to(torch.bfloat16)
    return _deepspeed_engine_factory(
        model,
        {
            "train_micro_batch_size_per_gpu": 1,
            "bf16": {"enabled": True},
            "zero_optimization": {"stage": 1},
            "gradient_clipping": clip,
            "optimizer": {"type": "AdamW", "params": {"lr": 1e-2, "torch_adam": True}},
        },
    )


def _train(engine, skip):
    if skip:
        _without_unused_grad_norm(engine.optimizer)
    g = torch.Generator().manual_seed(1)
    for _ in range(3):
        out = engine(torch.randn(2, 8, generator=g, dtype=torch.bfloat16))
        engine.backward(out.float().square().sum())
        engine.step()
    return [p.detach().float().clone() for p in engine.module.parameters()]


def test_the_weights_are_the_same():
    want, got = _train(_engine(), skip=False), _train(_engine(), skip=True)
    assert all(torch.equal(a, b) for a, b in zip(want, got, strict=True))


def test_clipping_keeps_the_norm():
    engine = _engine(clip=1.0)
    _without_unused_grad_norm(engine.optimizer)
    assert "scaled_global_norm" not in vars(engine.optimizer)


def test_without_clipping_it_is_skipped():
    engine = _engine()
    _without_unused_grad_norm(engine.optimizer)
    assert float(engine.optimizer.scaled_global_norm()) == 0.0


def test_another_optimizer_is_left_alone():
    _without_unused_grad_norm(torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=0.1))
    _without_unused_grad_norm(None)
