# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""bench/compare/lib/bridge_replay.py: runs Megatron-Bridge's own launcher with a train loader that
builds every batch of the run before step 1. Checked on a stand-in for Bridge's package: its
loaders module gets its batches from build_pretraining_data_loader, as in v0.6.0."""

import os
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
REPLAY = os.path.join(ROOT, "bench", "compare", "lib", "bridge_replay.py")
LOADERS = """
def build_pretraining_data_loader(dataset, consumed, kind, micro_batch_size, num_workers,
                                  data_sharding, *, data_parallel_size, global_batch_size, **kw):
    return Loader()


class Loader:
    built = 0
    batch_sampler = "kept"

    def __iter__(self):
        for i in range(LENGTH):
            Loader.built += 1
            yield i


def setup_data_iterators():
    loader = build_pretraining_data_loader("rows", 0, "single", 2, 8, True, data_parallel_size=4,
                                           global_batch_size=32, seed=1)
    assert loader.batch_sampler == "kept"
    return iter(loader)
"""
LAUNCHER = """
import sys
import os
assert "megatron" not in sys.modules  # Bridge sets its environment before it imports anything
from megatron.bridge.data.loaders import Loader, setup_data_iterators
batches = setup_data_iterators()
print("built", Loader.built, "args", sys.argv[1:], "name", __name__, os.path.basename(__file__))
print("batches", list(batches))
"""


def launch(tmp_path, steps, length=100):
    package = tmp_path / "megatron" / "bridge" / "data"
    package.mkdir(parents=True)
    for folder in (package.parent.parent, package.parent, package):
        (folder / "__init__.py").write_text("")
    (package / "loaders.py").write_text(LOADERS.replace("LENGTH", str(length)))
    script = tmp_path / "scripts" / "training" / "run_recipe.py"
    script.parent.mkdir(parents=True)
    script.write_text(LAUNCHER)
    return subprocess.run(
        [sys.executable, REPLAY, "--recipe", "x"],
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(tmp_path), "BRIDGE_REPLAY_STEPS": str(steps)},
    )


def test_every_batch_is_built_before_the_first_is_used(tmp_path):
    out = launch(tmp_path, 3)
    assert out.returncode == 0, out.stderr
    # 3 steps x 32 rows / 4 data-parallel copies / 2 rows a microbatch, and none beyond the run
    assert "built 12 args ['--recipe', 'x'] name __main__ run_recipe.py" in out.stdout
    assert f"batches {list(range(12))}" in out.stdout
    assert "BRIDGE_REPLAY: 12 batches ready before step 1" in out.stdout


def test_a_loader_that_ends_early_stops_the_run(tmp_path):
    out = launch(tmp_path, 3, length=5)
    assert out.returncode != 0
    assert "BRIDGE_REPLAY: 5 of 12 batches" in out.stderr
