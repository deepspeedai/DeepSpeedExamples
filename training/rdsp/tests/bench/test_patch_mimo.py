# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""bench/compare/lib/patch_mimo.py, on a launcher that has the lines it edits: with MIMO_REPLAY=1
the loader builds every batch of the run before training starts, as rdsp's and TorchTitan's replayed
rows are ready before theirs; without it, the loader is read while training."""

import os
import subprocess
import sys
import types

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
PATCH = os.path.join(ROOT, "bench", "compare", "lib", "patch_mimo.py")
LAUNCHER = """import os
from collections.abc import Iterator
from typing import Any


def unused(optimizer_cfg, torch, cfg, args, standard_provider):
    optimizer_cfg.use_precision_aware_optimizer = False
    optimizer_cfg.main_grads_dtype = torch.float32
    optimizer_cfg.main_params_dtype = torch.float32
    dict(
            grad_reduce_in_fp32=True,
    )
    cfg.mixed_precision = "bf16_mixed" if not args.fp32 else None
    if hasattr(standard_provider, "mtp_num_layers"):
        pass


def outer(cfg, train_loader):
    def build():
        loader_iter: Iterator[dict[str, Any]] = iter(train_loader)
        return loader_iter

    return build()
"""


class Loader:
    """Counts the batches it has built; more of them than the run needs."""

    def __init__(self):
        self.built = 0

    def __iter__(self):
        for i in range(100):
            self.built += 1
            yield {"batch": i}


def patched(tmp_path, monkeypatch, replay):
    path = tmp_path / "launcher.py"
    path.write_text(LAUNCHER)
    subprocess.run([sys.executable, PATCH, str(path)], check=True, capture_output=True)
    if replay is None:
        monkeypatch.delenv("MIMO_REPLAY", raising=False)
    else:
        monkeypatch.setenv("MIMO_REPLAY", replay)
    module = types.ModuleType("launcher")
    exec(path.read_text(), module.__dict__)
    train = types.SimpleNamespace(train_iters=3, global_batch_size=16, micro_batch_size=4)
    return module, types.SimpleNamespace(train=train)


def test_replay_builds_every_batch_before_training(tmp_path, monkeypatch):
    module, cfg = patched(tmp_path, monkeypatch, "1")
    loader = Loader()
    batches = module.outer(cfg, loader)
    assert loader.built == 12  # 3 steps x 16 rows / 4 a microbatch, and none beyond the run
    assert [b["batch"] for b in batches] == list(range(12))


@pytest.mark.parametrize("replay", [None, "0"])
def test_without_replay_the_loader_is_read_while_training(tmp_path, monkeypatch, replay):
    module, cfg = patched(tmp_path, monkeypatch, replay)
    loader = Loader()
    batches = module.outer(cfg, loader)
    assert loader.built == 0
    assert next(batches) == {"batch": 0}


def test_a_loader_that_ends_early_stops_the_run(tmp_path, monkeypatch):
    module, cfg = patched(tmp_path, monkeypatch, "1")
    with pytest.raises(RuntimeError, match="MIMO_REPLAY"):
        module.outer(cfg, [{"batch": 0}])
