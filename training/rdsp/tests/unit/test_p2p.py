# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""Stage-to-stage exchange over gloo: two ranks in one process, one thread each."""

import gc
import socket
import threading
import weakref

import pytest
import torch

from ray_deepspeed_pipeline.p2p import PipelineP2P, make_store


def _port():
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _run_pair(sender, receiver, varying=False):
    """Run sender(p2p) on rank 0 and receiver(p2p) on rank 1; returns the
    receiver's result."""
    port, result, errors = _port(), {}, []

    def rank(r, fn):
        try:
            store = make_store("127.0.0.1", port, 2, r == 0, 30)
            p2p = PipelineP2P(store, r, 2, 0, 30, torch.device("cpu"))
            p2p.begin_step(varying=varying)
            out = fn(p2p)
            p2p.end_step()
            if r == 1:
                result["value"] = out
        except Exception as e:  # surfaced in the main thread
            errors.append(e)

    threads = [
        threading.Thread(target=rank, args=(0, sender)),
        threading.Thread(target=rank, args=(1, receiver)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not errors, errors
    return result["value"]


def test_hidden_state_and_named_extras_cross_every_microbatch():
    hidden = [torch.randn(2, 5, 8) for _ in range(3)]
    extras = [
        {
            "position_embeddings.0": torch.randn(2, 5, 4),
            "position_embeddings.1": torch.randn(2, 5, 4),
        }
        for _ in range(3)
    ]

    def send(p2p):
        for mb in range(3):
            p2p.send_boundary("fwd", hidden[mb], extras[mb], 1, mb)

    got = _run_pair(send, lambda p2p: [p2p.recv_boundary("fwd", 0, mb) for mb in range(3)])

    for mb, (h, e) in enumerate(got):
        assert torch.equal(h, hidden[mb])
        assert list(e) == list(extras[mb])
        assert all(torch.equal(e[k], extras[mb][k]) for k in e)


def test_boundary_without_extras():
    hidden = torch.randn(2, 3, 4)
    got = _run_pair(
        lambda p2p: p2p.send_boundary("fwd", hidden, {}, 1, 0),
        lambda p2p: p2p.recv_boundary("fwd", 0, 0),
    )
    assert torch.equal(got[0], hidden) and got[1] == {}


def test_bf16_crosses_the_cpu_group_as_its_bits():
    """send_cpu sends bf16 as int16 bits (gloo may lack bf16); the header
    marks it so recv_cpu views the bits back, exactly."""
    from ray_deepspeed_pipeline.p2p import _decode, _encode

    t = torch.randn(3, 5).to(torch.bfloat16)
    bits = t.view(torch.int16)
    dtype, shape, flag = _decode(_encode(bits, n_extras=1))
    assert (dtype, shape, flag) == (torch.int16, (3, 5), 1)
    assert torch.equal(bits.clone().view(torch.bfloat16), t)


def test_microbatches_of_different_lengths_cross_in_one_step():
    """Each microbatch padded to its own length: in such a step every
    message carries its shape, for the hidden state and for the extras."""
    lengths = [5, 9, 3]
    hidden = [torch.randn(2, n, 8) for n in lengths]
    extras = [{"position_embeddings.0": torch.randn(2, n, 4)} for n in lengths]

    def send(p2p):
        for mb in range(3):
            p2p.send_boundary("fwd", hidden[mb], extras[mb], 1, mb)

    got = _run_pair(
        send, lambda p2p: [p2p.recv_boundary("fwd", 0, mb) for mb in range(3)], varying=True
    )
    for mb, (h, e) in enumerate(got):
        assert torch.equal(h, hidden[mb])
        assert torch.equal(e["position_embeddings.0"], extras[mb]["position_embeddings.0"])


def test_boundary_limits_are_validation_errors():
    """Limits a user's model can hit raise the user-facing error type."""
    import pytest

    from ray_deepspeed_pipeline.errors import ValidationError
    from ray_deepspeed_pipeline.p2p import _encode

    with pytest.raises(ValidationError, match="7 dims"):
        _encode(torch.zeros([1] * 8))
    p2p = PipelineP2P.__new__(PipelineP2P)
    with pytest.raises(ValidationError, match="extra tensors"):
        p2p.send_boundary("fwd", torch.zeros(1), {str(i): torch.zeros(1) for i in range(63)}, 1, 0)


class _Send:
    """A send's handle, finished when the test says so. `tensor`: a weak
    reference to the tensor handed to the process group."""

    def __init__(self, tensor, error=None):
        self.tensor, self.done, self.error, self.waited = weakref.ref(tensor), False, error, False

    def is_completed(self):
        return self.done

    def wait(self):
        self.waited = True
        if self.error:
            raise self.error


class _Group:
    """Process group stand-in that only records its sends."""

    def __init__(self):
        self.sends = []

    def send(self, tensors, peer, tag):
        self.sends.append(_Send(tensors[0]))
        return self.sends[-1]


def _sender():
    store = make_store("127.0.0.1", _port(), 1, True, 30)
    p2p = PipelineP2P(store, 0, 1, 0, 30, torch.device("cpu"))
    p2p.fwd = p2p.bwd = _Group()
    p2p.begin_step()
    return p2p


def _held(p2p):
    gc.collect()
    return [w.tensor() is not None for w in p2p.fwd.sends]


def test_a_sent_tensor_is_freed_when_its_send_finishes_not_at_the_steps_end():
    # every boundary tensor of the step stayed allocated until end_step: with 64 microbatches
    # of 40 MiB, 5 GiB on the rank that sends activations and gradients
    p2p = _sender()
    for mb in range(8):
        p2p.send("fwd", torch.randn(4, 4), 1, mb)
        for work in p2p.fwd.sends:
            work.done = True
    p2p.send("fwd", torch.randn(4, 4), 1, 8)
    # microbatch 0 is a header and a tensor; only microbatch 8's send is still in flight
    assert _held(p2p) == [False] * 9 + [True]
    assert all(w.waited for w in p2p.fwd.sends[:-1])  # an error would still have been raised


def test_a_send_still_in_flight_keeps_its_tensor_until_the_step_ends():
    p2p = _sender()
    for mb in range(4):
        p2p.send("fwd", torch.randn(4, 4), 1, mb)
    assert _held(p2p) == [True] * 5
    p2p.end_step()
    assert _held(p2p) == [False] * 5
    assert all(w.waited for w in p2p.fwd.sends)


def test_a_failed_send_still_raises():
    p2p = _sender()
    p2p.send("fwd", torch.randn(4, 4), 1, 0)
    p2p.fwd.sends[-1].done = True
    p2p.fwd.sends[-1].error = RuntimeError("peer gone")
    with pytest.raises(RuntimeError, match="peer gone"):
        p2p.send("fwd", torch.randn(4, 4), 1, 1)
        p2p.end_step()
