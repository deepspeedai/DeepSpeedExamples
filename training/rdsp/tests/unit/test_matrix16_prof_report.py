# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""bench/matrix16/prof_report.py: an rdsp --profile log and py-spy samples of its stage
workers as one table per stage."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "bench", "matrix16"))

import prof_report  # noqa: E402


def profile_line(pid, stage, rank, ip=None, **ms):
    where = f"pid={pid}" + (f", ip={ip}" if ip else "")
    body = ", ".join(f'"{k}": {v}' for k, v in ms.items())
    return (
        f'\x1b[36m(StageWorkerActor {where})\x1b[0m {{"rdsp_profile": '
        f'{{"stage": {stage}, "rank": {rank}, "kind": "step"}}, {body}}}\n'
    )


def test_phases_keep_the_last_steps_of_each_rank(tmp_path):
    log = tmp_path / "r.log"
    lines = [profile_line(11, 0, 0, forward=99.0)]  # calibration engine, dropped
    lines += [profile_line(11, 0, 0, forward=float(s), backward=2.0) for s in range(4)]
    lines += [profile_line(22, 1, 0, ip="10.0.0.2", forward=5.0, wait_fwd=7.0) for _ in range(4)]
    lines.append('{"rdsp_profile": {"driver": "step"}, "step": 1.0}\n')
    log.write_text("step 0 loss 1.0\n" + "".join(lines))
    stages, pids = prof_report.phases(str(log), steps=4, window=2)
    assert stages[0]["forward"] == 2.5  # median of steps 2 and 3
    assert stages[0]["backward"] == 2.0
    assert stages[1]["wait_fwd"] == 7.0
    assert pids == {("11", None): (0, 0), ("22", "10.0.0.2"): (1, 0)}


def test_samples_sort_into_what_the_worker_was_doing(tmp_path):
    run = "_run_step (ray_deepspeed_pipeline/stage_worker.py:400)"
    raw = tmp_path / "n1-11.txt"
    raw.write_text(
        f"main (x.py:1);{run};_forward (ray_deepspeed_pipeline/stage_worker.py:240);"
        "forward (deepspeed/runtime/engine.py:2635);start (deepspeed/utils/timer.py:238) 30\n"
        f"main (x.py:1);{run};_forward (ray_deepspeed_pipeline/stage_worker.py:240);"
        "forward (deepspeed/runtime/engine.py:2650) 50\n"
        f"main (x.py:1);{run};_receive_forward (ray_deepspeed_pipeline/stage_worker.py:247) 15\n"
        "poll (ray/_private/worker.py:10) 400\n"
    )
    kinds = prof_report.classify(str(raw))
    assert kinds == {"deepspeed timer sync": 30, "forward": 50, "wait for activations": 15}


def test_two_records_printed_on_one_line_both_count(tmp_path):
    log = tmp_path / "r.log"
    first = profile_line(11, 0, 0, forward=1.0).rstrip("\n")
    second = profile_line(22, 1, 0, ip="10.0.0.2", forward=2.0)
    log.write_text(first + second)
    stages, pids = prof_report.phases(str(log), steps=1, window=1)
    assert stages[0]["forward"] == 1.0 and stages[1]["forward"] == 2.0
    assert pids == {("11", None): (0, 0), ("22", "10.0.0.2"): (1, 0)}
