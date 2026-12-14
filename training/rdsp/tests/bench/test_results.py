# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""bench/results.py: the median of training steps 6-15 from each framework's log format."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "bench"))

import results  # noqa: E402


def rdsp_log(ms, steps=15, slow_first=0):  # rdsp counts steps from 0
    return "".join(
        f"step {i} loss 0.5 {99999 if i < slow_first else ms} ms 1 real tok/s\n"
        for i in range(steps)
    )


def megatron_log(ms, steps=15, slow_first=0):  # Megatron counts iterations from 1
    return "".join(
        f" iteration {i}/ {steps} | consumed samples: 1 | elapsed time per iteration (ms): "
        f"{99999 if i <= slow_first else ms} |\n"
        for i in range(1, steps + 1)
    )


def titan_log(ms, steps=15, slow_first=0):  # the gap between "step: N" stamps, from 1
    lines, t = [], 0.0
    for i in range(1, steps + 1):
        t += (99999 if i <= slow_first else ms) / 1000
        h, rem = divmod(t, 3600)
        m, s = divmod(rem, 60)
        stamp = f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int(round((s % 1) * 1000)):03d}"
        lines.append(
            f"[rank0]:[titan] 2026-01-01 {stamp} - torchtitan.observability.metrics - INFO - "
            f"step: {i:2d}  loss:  0.5\n"
        )
    return "".join(lines)


@pytest.mark.parametrize(
    "log,framework", [(rdsp_log, "rdsp"), (megatron_log, "megatron"), (titan_log, "torchtitan")]
)
def test_the_first_five_steps_do_not_count(log, framework):
    assert results.measure(log(5410, slow_first=5)) == (framework, pytest.approx(5.41))


def test_a_run_short_of_fifteen_steps_has_no_median():
    assert results.measure(rdsp_log(5000, steps=12)) == ("rdsp", None)


def test_the_other_node_of_a_megatron_run_reads_its_step_time_lines():
    text = "".join("Step Time : 7.93s\n" for _ in range(15))
    assert results.measure(text) == ("megatron", pytest.approx(7.93))


def test_tokens_per_gpu_follow_the_gpus_used(tmp_path, capsys):
    log = tmp_path / "rdsp.log"
    log.write_text(rdsp_log(5410))
    results.main([str(log)])
    assert "3,028" in capsys.readouterr().out  # 128 x 2,048 tokens / 5.41 s / 16 GPUs
    results.main([str(log), "--gpus", "9"])
    assert "5,384" in capsys.readouterr().out
