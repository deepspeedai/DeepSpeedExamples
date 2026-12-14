# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""A stage engine's forward never synchronizes the device. DeepSpeed's throughput timer
does, before every forward, when the engine has no DeepSpeed data loader (rdsp's stage
engines never have one). A device-wide sync also waits for the stage's async sends to its
neighbours, so it ties every microbatch to the other stages. CPU, one rank, gloo; needs
DeepSpeed."""

import os
import sys

import pytest
import torch

os.environ.setdefault("DS_ACCELERATOR", "cpu")  # not the Mac's MPS
deepspeed = pytest.importorskip("deepspeed")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

import train_vl  # noqa: E402
from ray_deepspeed_pipeline.deepspeed_adapter import _deepspeed_engine_factory  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def gloo():
    os.environ.update(
        MASTER_ADDR="127.0.0.1", MASTER_PORT="29547", RANK="0", WORLD_SIZE="1", LOCAL_RANK="0"
    )
    # left initialized, as test_remainder_master_engine.py leaves it: DeepSpeed keeps its
    # groups for the session (this module sorts after test_linear_attention_parallel.py,
    # which starts and destroys its own default group)
    deepspeed.init_distributed(dist_backend="gloo")


def stage_engine():
    flags = ["--stages", "1", "--stage", "0:gpus=1", "--rows", "1", "--microbatches", "1"]
    flags += ["--zero", "1", "--grad-dtype", "bf16"]  # as the benchmark runs
    conf = train_vl.ds_config(train_vl.build_parser().parse_args(flags))
    conf.update(train_micro_batch_size_per_gpu=1, train_batch_size=1)
    torch.manual_seed(0)
    model = torch.nn.Sequential(*[torch.nn.Linear(16, 16) for _ in range(2)]).to(torch.bfloat16)
    return _deepspeed_engine_factory(model, conf)


def test_forward_never_synchronizes_the_device(monkeypatch):
    engine = stage_engine()
    accelerator = deepspeed.accelerator.get_accelerator()
    syncs = []
    monkeypatch.setattr(accelerator, "synchronize", lambda *a, **k: syncs.append(1))
    in_forward = []
    for _ in range(5):  # DeepSpeed's timer starts syncing at its third step
        before = len(syncs)
        out = engine(torch.randn(1, 16, dtype=torch.bfloat16))
        in_forward.append(len(syncs) - before)
        engine.backward(out.float().sum())
        engine.step()
    assert in_forward == [0] * 5


def test_an_explicit_timer_setting_is_kept():
    from ray_deepspeed_pipeline.deepspeed_adapter import _without_throughput_timer

    assert _without_throughput_timer({})["timers"] == {"throughput": {"enabled": False}}
    mine = {"timers": {"throughput": {"enabled": True, "synchronized": False}}}
    assert _without_throughput_timer(mine)["timers"] == mine["timers"]
