# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""RDSP_NSIGHT_STEPS="first:last": Nsight Systems captures only those steps of a worker."""

import torch

from ray_deepspeed_pipeline.stage_worker import _TraceWindow


def record(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda.profiler, "start", lambda: calls.append("start"))
    monkeypatch.setattr(torch.cuda.profiler, "stop", lambda: calls.append("stop"))
    return calls


def run(window, steps, calls):
    for step in range(steps):
        window.before()
        calls.append(step)
        window.after()


def test_the_capture_starts_and_stops_around_the_listed_steps(monkeypatch):
    calls = record(monkeypatch)
    run(_TraceWindow("2:3"), 5, calls)
    assert calls == [0, 1, "start", 2, 3, "stop", 4]


def test_without_the_variable_nothing_is_captured(monkeypatch):
    calls = record(monkeypatch)
    monkeypatch.delenv("RDSP_NSIGHT_STEPS", raising=False)
    run(_TraceWindow(), 3, calls)
    assert calls == [0, 1, 2]


def test_before_says_whether_this_step_starts_the_capture(monkeypatch):
    record(monkeypatch)
    window = _TraceWindow("1:2")
    assert [window.before() for _ in range(3)] == [False, True, False]


def test_one_step_is_captured_alone(monkeypatch):
    calls = record(monkeypatch)
    run(_TraceWindow("1"), 3, calls)
    assert calls == [0, "start", 1, "stop", 2]
