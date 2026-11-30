# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""A step's data on its way to the stage workers.

Ray hands numpy arrays over without copying them (they stay in shared memory), but pickles
tensors: the first stage of a vision-language pipeline spent 0.2-0.4 s unpickling its images
(some 300 MB per rank) at the start of every step, its GPUs idle. So tensors travel as arrays.
"""

import warnings
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class _Array:
    """A tensor's values; dtype: its name, where numpy has none (bfloat16: its bits)."""

    values: np.ndarray
    dtype: str | None = None


def to_wire(data):
    """`data` with every tensor in its dicts, lists and tuples replaced by an _Array."""
    if torch.is_tensor(data):
        t = data.detach().cpu().contiguous()
        if t.dtype == torch.bfloat16:
            return _Array(t.view(torch.int16).numpy(), "bfloat16")
        return _Array(t.numpy())
    if isinstance(data, dict):
        return {k: to_wire(v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return type(data)(to_wire(v) for v in data)
    return data


def from_wire(data, copy: bool = False):
    """The tensors back. They share the arrays' memory, which is read-only where Ray holds it:
    copy=True where they may be written to or outlive the step (no move to a GPU follows)."""
    if isinstance(data, _Array):
        values = data.values.copy() if copy else data.values
        with warnings.catch_warnings():  # read-only: see above
            warnings.filterwarnings("ignore", message=".*not writable.*")
            t = torch.from_numpy(values)
        return t.view(getattr(torch, data.dtype)) if data.dtype else t
    if isinstance(data, dict):
        return {k: from_wire(v, copy) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return type(data)(from_wire(v, copy) for v in data)
    return data
