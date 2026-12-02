# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""The command a stage worker runs, and resolving a worker's result."""

import dataclasses
import json
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Command:
    """One unit of stage work, generated deterministically by schedule.py.

    Commands that run collectives must reach every rank of a stage in the same order.
    """

    command_id: str
    generation: int
    global_step: int
    stage: int
    # forward, backward, eval, ready (inside a stage's "step"/"eval_step" op list), apply,
    # save, load
    kind: str
    microbatch: int | None
    predecessors: tuple[str, ...]

    def to_canonical_dict(self) -> dict:
        return dataclasses.asdict(self)

    def canonical_json(self) -> str:
        return json.dumps(self.to_canonical_dict(), sort_keys=True, separators=(",", ":"))


def resolve(result: Any) -> Any:
    """Return a plain value, calling .result() on a future-like result."""
    if hasattr(result, "result") and callable(result.result):
        return result.result()
    return result
