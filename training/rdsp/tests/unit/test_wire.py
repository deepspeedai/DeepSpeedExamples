# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""What a step's data is when it travels to the stage workers: raw arrays Ray hands over
without copying, not pickled tensors (whose unpickling kept the first stage's GPUs idle at
the start of every step)."""

import pickle

import numpy as np
import pytest
import torch

from ray_deepspeed_pipeline.wire import from_wire, to_wire


def step_data():
    return {
        "inputs": [
            {"input_ids": torch.arange(12).view(3, 4), "pixel_values": torch.randn(5, 7)},
            {"input_ids": torch.zeros(3, 4, dtype=torch.long), "pixel_values": torch.ones(2, 7)},
        ],
        "labels": [torch.tensor([[1, -100]]), None],
        "vision": {"own": [(3, torch.randn(4, 2), torch.tensor([[1, 2, 2]]), [0, 1], 0)]},
        "token_total": 17,
    }


def same(a, b):
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return list(a) == list(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(map(same, a, b))
    return a == b


def test_round_trip_keeps_structure_dtypes_and_values():
    data = step_data()
    assert same(data, from_wire(to_wire(data)))


@pytest.mark.parametrize(
    "dtype",
    [torch.bfloat16, torch.float16, torch.float32, torch.float64, torch.int64, torch.bool],
)
@pytest.mark.parametrize("shape", [(), (0, 4), (3, 4)])
def test_round_trip_of_every_dtype_and_shape(dtype, shape):
    t = torch.ones(shape, dtype=dtype)
    assert same(t, from_wire(to_wire(t)))


def test_no_tensor_is_pickled_and_the_bytes_travel_out_of_band():
    buffers = []
    data = pickle.dumps(to_wire(step_data()), protocol=5, buffer_callback=buffers.append)
    assert b"torch" not in data
    assert sum(b.raw().nbytes for b in buffers) >= 5 * 7 * 4 + 2 * 7 * 4


def test_a_slice_sends_its_own_bytes_only():
    whole = torch.zeros(1000, 10)
    buffers = []
    pickle.dumps(to_wire(whole[:1]), protocol=5, buffer_callback=buffers.append)
    assert sum(b.raw().nbytes for b in buffers) == 40


def test_non_contiguous_tensors_travel_too():
    t = torch.arange(6).view(2, 3).t()
    assert same(t, from_wire(to_wire(t)))


def test_tensors_that_need_grad_travel_as_plain_values():
    t = torch.ones(2, requires_grad=True)
    out = from_wire(to_wire({"x": t}))["x"]
    assert torch.equal(out, torch.ones(2)) and not out.requires_grad


def test_read_only_buffers_give_tensors_without_a_warning(recwarn):
    buffers = []
    data = pickle.dumps(to_wire(torch.ones(3)), protocol=5, buffer_callback=buffers.append)
    frozen = [pickle.PickleBuffer(bytes(b.raw())) for b in buffers]  # as Ray's shared memory is
    out = from_wire(pickle.loads(data, buffers=frozen))
    assert torch.equal(out, torch.ones(3))
    assert not [w for w in recwarn if "not writable" in str(w.message)]


def test_copy_gives_tensors_of_their_own():
    array = np.ones(3, dtype=np.float32)
    array.setflags(write=False)
    wire = to_wire(torch.from_numpy(array.copy()))
    out = from_wire(wire, copy=True)
    out += 1
    assert torch.equal(from_wire(wire), torch.ones(3))


def test_what_is_already_plain_is_untouched():
    for value in (None, 3, "x", [1, (2, None)], {"a": 1.5}):
        assert from_wire(to_wire(value)) == value


def test_a_stage_group_sends_no_tensors():
    from ray_deepspeed_pipeline.stage_group import StageGroupClient

    client = StageGroupClient([object(), object()], stage=0)
    inputs = [{"input_ids": torch.arange(8).view(2, 4), "pixel_values": [torch.ones(3, 2)] * 2}]
    labels = [torch.arange(8).view(2, 4)]

    def tensors(x):
        if torch.is_tensor(x):
            return 1
        if isinstance(x, dict):
            x = x.values()
        return sum(map(tensors, x)) if hasattr(x, "__iter__") and not isinstance(x, str) else 0

    payloads = client._rank_payloads(inputs, labels)
    assert [tensors(p) for p in payloads] == [0, 0]
    second = from_wire(payloads[1])
    assert torch.equal(second["inputs"][0]["input_ids"], torch.tensor([[4, 5, 6, 7]]))
    assert torch.equal(second["inputs"][0]["pixel_values"], torch.ones(3, 2))
    assert torch.equal(second["labels"][0], torch.tensor([[4, 5, 6, 7]]))
