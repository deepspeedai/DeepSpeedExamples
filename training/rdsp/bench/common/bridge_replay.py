# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""bridge_replay.py <run_recipe.py arguments...>, from Megatron-Bridge's folder in its container:
runs Bridge's own launcher, scripts/training/run_recipe.py, with one change. Its own train loader
builds every batch of the run (BRIDGE_REPLAY_STEPS steps) before step 1 and training reads them
from memory, as rdsp and TorchTitan replay prepared rows. Without it Bridge prepares images while
it trains. Bridge's files are unchanged: its loaders module gets the wrapped loader when it is
imported, after the launcher has set its environment."""

import importlib.machinery
import itertools
import os
import runpy
import sys

LOADERS = "megatron.bridge.data.loaders"
LAUNCHER = os.path.join("scripts", "training", "run_recipe.py")


class Replay:
    """A loader whose iterator has every batch ready; anything else asks the loader itself."""

    def __init__(self, loader, count):
        self._loader, self._count = loader, count

    def __getattr__(self, name):
        return getattr(self._loader, name)

    def __iter__(self):
        batches = list(itertools.islice(iter(self._loader), self._count))
        if len(batches) != self._count:
            raise RuntimeError(f"BRIDGE_REPLAY: {len(batches)} of {self._count} batches")
        print(f"BRIDGE_REPLAY: {self._count} batches ready before step 1", flush=True)
        return iter(batches)


def replay(build, steps):
    def wrapped(dataset, consumed, kind, micro_batch_size, *args, **kwargs):
        loader = build(dataset, consumed, kind, micro_batch_size, *args, **kwargs)
        rows = steps * kwargs["global_batch_size"] // kwargs["data_parallel_size"]
        return Replay(loader, rows // micro_batch_size)

    return wrapped


class Finder:
    """Wraps build_pretraining_data_loader in Bridge's loaders module as it is imported."""

    def __init__(self, steps):
        self.steps = steps

    def find_spec(self, name, path, target=None):
        if name != LOADERS:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path, target)
        if spec is None:
            return None
        run, steps = spec.loader.exec_module, self.steps

        def exec_module(module):
            run(module)
            module.build_pretraining_data_loader = replay(
                module.build_pretraining_data_loader, steps
            )

        spec.loader.exec_module = exec_module
        return spec


if __name__ == "__main__":
    sys.meta_path.insert(0, Finder(int(os.environ["BRIDGE_REPLAY_STEPS"])))
    sys.argv[0] = LAUNCHER
    runpy.run_path(LAUNCHER, run_name="__main__")
