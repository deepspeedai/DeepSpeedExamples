# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""bench/matrix16/run.sh: runs the matching rows of a config list one at a time, skips
runs whose logs already finished, keeps going after a failure, and records each run."""

import os
import subprocess

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
RUN = os.path.join(ROOT, "bench", "matrix16", "run.sh")
HEADER = "id\tmodel\tframework\tstage\tcommand\n"


def rdsp_log(steps):
    return "".join(f"step {i} loss 0.5 1000 ms\n" for i in range(steps))


def tsv(tmp_path, *rows):
    path = tmp_path / "configs.tsv"
    path.write_text(HEADER + "".join(f"{r}  # degrees: gpus=16 dp=2\n" for r in rows))
    return str(path)


def run(tmp_path, configs, stage, pattern, steps="15", **env):
    return subprocess.run(
        ["bash", RUN, stage, pattern, steps],
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
        env={**os.environ, "M16_CONFIGS": configs, "M16_LOGS": str(tmp_path / "logs"), **env},
    )


def test_runner_skips_finished(tmp_path):
    configs = tsv(
        tmp_path,
        "a\t27B\trdsp\tscreen\ttrue",
        "b\t27B\trdsp\tscreen\ttrue",
        "c\t27B\trdsp\tscreen\ttrue",
    )
    done = tmp_path / "logs" / "screen" / "27B" / "rdsp" / "b.log"
    done.parent.mkdir(parents=True)
    done.write_text(rdsp_log(15))
    out = run(tmp_path, configs, "screen", ".*", DRY="1")
    assert out.returncode == 0, out.stderr
    planned = [line.split()[1] for line in out.stdout.splitlines() if line.startswith("run ")]
    assert planned == ["a", "c"]
    assert "skip b (ok)" in out.stdout


def test_runner_reruns_a_short_log(tmp_path):
    # a run cut off by a lost node is run again
    configs = tsv(tmp_path, "a\t27B\trdsp\tscreen\ttrue")
    short = tmp_path / "logs" / "screen" / "27B" / "rdsp" / "a.log"
    short.parent.mkdir(parents=True)
    short.write_text(rdsp_log(8))
    out = run(tmp_path, configs, "screen", ".*", DRY="1")
    assert [ln.split()[1] for ln in out.stdout.splitlines() if ln.startswith("run ")] == ["a"]


def test_runner_filters_by_stage_and_id(tmp_path):
    configs = tsv(
        tmp_path,
        "r27-a\t27B\trdsp\tscreen\ttrue",
        "b27-a\t27B\tbridge\tscreen\ttrue",
        "r27-f\t27B\trdsp\tfinal\ttrue",
    )
    out = run(tmp_path, configs, "screen", "^r27", DRY="1")
    assert [ln.split()[1] for ln in out.stdout.splitlines() if ln.startswith("run ")] == ["r27-a"]


def test_runner_continues_after_failure(tmp_path):
    configs = tsv(
        tmp_path,
        "a\t27B\trdsp\tscreen\tfalse",
        'b\t27B\trdsp\tscreen\techo "step 0 loss 0.5 1000 ms" > "$LOG"',
    )
    out = run(tmp_path, configs, "screen", ".*")
    assert out.returncode == 0, out.stderr
    done = (tmp_path / "logs" / "screen" / "done.txt").read_text().split("\n")
    assert done[0].startswith("a ") and done[1].startswith("b ")
    assert (tmp_path / "logs" / "screen" / "27B" / "rdsp" / "b.log").exists()


def test_runner_gives_each_command_its_run(tmp_path):
    # MODEL, LOG and STEPS for the command; the lib.sh helpers are loaded; output kept
    configs = tsv(
        tmp_path,
        'a\t35B-A3B\ttitan\tscreen\techo "$MODEL $STEPS $(basename $LOG)"; '
        "type m16_titan >/dev/null && echo helpers",
    )
    out = run(tmp_path, configs, "screen", ".*")
    assert out.returncode == 0, out.stderr
    captured = (tmp_path / "logs" / "screen" / "35B-A3B" / "titan" / "a.log.out").read_text()
    assert "Qwen3.5-35B-A3B 15 a.log" in captured and "helpers" in captured


def test_runner_records_status_and_seconds(tmp_path):
    configs = tsv(
        tmp_path,
        'a\t27B\trdsp\tscreen\tfor i in $(seq 0 14); do echo "step $i loss 0.5 2000 ms"; '
        'done > "$LOG"',
    )
    run(tmp_path, configs, "screen", ".*")
    line = (tmp_path / "logs" / "screen" / "done.txt").read_text().strip()
    assert line.split()[:2] == ["a", "ok"]


def test_runner_stops_a_hung_run_and_goes_on(tmp_path):
    # a run past M16_TIMEOUT seconds is killed (its whole process group), recorded with exit
    # 124, and the queue moves to the next row
    configs = tsv(
        tmp_path,
        "a\t27B\trdsp\tscreen\tsleep 60",
        'b\t27B\trdsp\tscreen\techo "step 0 loss 0.5 1000 ms" > "$LOG"',
    )
    out = run(tmp_path, configs, "screen", ".*", M16_TIMEOUT="2", HOME=str(tmp_path))
    assert out.returncode == 0, out.stderr
    done = (tmp_path / "logs" / "screen" / "done.txt").read_text().splitlines()
    assert done[0].startswith("a ") and "rc=124" in done[0]
    assert done[1].startswith("b ")
