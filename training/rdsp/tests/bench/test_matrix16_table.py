# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""bench/matrix16/table.py: the 16-GPU matrix's config list, each run's status and
median step, the best run per (model, framework) cell, and the markdown table."""

import importlib.util
import os
import subprocess
import sys

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
TABLE = os.path.join(ROOT, "bench", "matrix16", "table.py")


@pytest.fixture(scope="module")
def table():
    spec = importlib.util.spec_from_file_location("matrix16_table", TABLE)
    module = importlib.util.module_from_spec(spec)
    sys.modules["matrix16_table"] = module
    spec.loader.exec_module(module)
    return module


# ---- fake logs, one per framework's own format ----------------------------------------


def rdsp_log(ms, steps=50, slow_first=0):
    # rdsp counts steps from 0
    return "".join(
        f"step {i} loss 0.5 {99999 if i < slow_first else ms} ms 1 real tok/s\n"
        for i in range(steps)
    )


def bridge_log(ms, steps=50, slow_first=0):
    # Megatron counts iterations from 1
    return "".join(
        f" iteration {i}/ {steps} | consumed samples: 1 | elapsed time per iteration (ms): "
        f"{99999 if i <= slow_first else ms} |\n"
        for i in range(1, steps + 1)
    )


def titan_log(ms, steps=50, slow_first=0):
    # TorchTitan: a step's time is the gap between consecutive "step: N" stamps, from 1
    lines, t = [], 0.0
    for i in range(1, steps + 1):
        t += (99999 if i <= slow_first else ms) / 1000
        h, rem = divmod(t, 3600)
        m, s = divmod(rem, 60)
        stamp = f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int(round((s % 1) * 1000)):03d}"
        lines.append(
            f"[rank0]:[titan] 2026-11-28 {stamp} - torchtitan.observability.metrics - INFO - "
            f"step: {i:2d}  loss:  0.5\n"
        )
    return "".join(lines)


TSV_HEADER = "id\tmodel\tframework\tstage\tcommand\n"


def row(id, model="27B", framework="rdsp", stage="final", degrees="gpus=16 dp=2", cmd="true"):
    return f"{id}\t{model}\t{framework}\t{stage}\t{cmd}  # degrees: {degrees}\n"


def write(tmp_path, name, text):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return str(path)


def configs(table, tmp_path, *rows):
    return table.load_configs(write(tmp_path, "configs.tsv", TSV_HEADER + "".join(rows)))


def log(tmp_path, stage, cfg, text, suffix=".log"):
    return write(tmp_path, f"logs/{stage}/{cfg.model}/{cfg.framework}/{cfg.id}{suffix}", text)


# ---- the config list ----------------------------------------------------------------


def test_configs_load(table, tmp_path):
    (cfg,) = configs(table, tmp_path, row("a", model="9B", framework="titan", stage="screen"))
    assert (cfg.id, cfg.model, cfg.framework, cfg.stage) == ("a", "9B", "titan", "screen")
    assert cfg.gpus == 16 and cfg.dp == 2 and cfg.pair is None
    assert cfg.command.startswith("true")


def test_duplicate_id_rejected(table, tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        configs(table, tmp_path, row("a"), row("a"))


@pytest.mark.parametrize("field", [{"framework": "megatron"}, {"model": "4B"}, {"stage": "warmup"}])
def test_unknown_values_rejected(table, tmp_path, field):
    with pytest.raises(ValueError):
        configs(table, tmp_path, row("a", **field))


@pytest.mark.parametrize(
    "degrees,ok",
    [
        ("gpus=16 dp=4", True),
        ("gpus=12 dp=4", True),  # a layout may leave GPUs idle; throughput still over 16
        ("gpus=17 dp=1", False),  # more than the two nodes have
        ("gpus=16 dp=3", False),  # 128 rows a step do not split over 3 copies
        (None, False),  # every row states its degrees
    ],
)
def test_config_degrees_checked(table, tmp_path, degrees, ok):
    text = row("a", degrees=degrees or "")
    if degrees is None:
        text = text.replace("  # degrees: ", "")
    if ok:
        configs(table, tmp_path, text)
    else:
        with pytest.raises(ValueError):
            configs(table, tmp_path, text)


# ---- one run's result ------------------------------------------------------------------


def test_tokens_per_gpu(table, tmp_path):
    (cfg,) = configs(table, tmp_path, row("a"))
    log(tmp_path, "final", cfg, rdsp_log(6380))
    r = table.result(cfg, str(tmp_path / "logs" / "final"))
    assert r.status == "ok"
    assert r.seconds == pytest.approx(6.38)
    # 128 rows of 2048 tokens a step, over all 16 GPUs
    assert r.tokens_per_gpu == pytest.approx(128 * 2048 / 6.38 / 16)
    assert r.tokens_per_gpu == pytest.approx(2568.0, abs=1)


@pytest.mark.parametrize(
    "framework,make",
    [("rdsp", rdsp_log), ("bridge", bridge_log), ("mimo", bridge_log), ("titan", titan_log)],
)
def test_same_training_steps_for_every_framework(table, tmp_path, framework, make):
    # training steps 1-5 are slow and left out on every framework, whatever it counts from
    (cfg,) = configs(table, tmp_path, row("a", framework=framework))
    log(tmp_path, "final", cfg, make(1000, slow_first=5))
    r = table.result(cfg, str(tmp_path / "logs" / "final"))
    assert r.status == "ok"
    assert r.seconds == pytest.approx(1.0)


def test_screen_runs_need_15_steps(table, tmp_path):
    (cfg,) = configs(table, tmp_path, row("a", stage="screen"))
    log(tmp_path, "screen", cfg, rdsp_log(2000, steps=15, slow_first=5))
    r = table.result(cfg, str(tmp_path / "logs" / "screen"))
    assert r.status == "ok" and r.seconds == pytest.approx(2.0)


def test_failed_run_reported(table, tmp_path):
    (cfg,) = configs(table, tmp_path, row("a"))
    log(tmp_path, "final", cfg, "loading\ntorch.OutOfMemoryError: CUDA out of memory. Tried\n")
    r = table.result(cfg, str(tmp_path / "logs" / "final"))
    assert r.status == "failed"
    assert r.tokens_per_gpu is None
    assert "out of memory" in r.note


def test_error_found_in_captured_output(table, tmp_path):
    # the runner keeps everything the command printed next to the log, as <id>.log.out
    (cfg,) = configs(table, tmp_path, row("a", framework="titan"))
    log(tmp_path, "final", cfg, "", suffix=".log.out")
    log(tmp_path, "final", cfg, "RuntimeError: NCCL error: unhandled cuda error\n", ".log.out")
    r = table.result(cfg, str(tmp_path / "logs" / "final"))
    assert r.status == "failed" and "NCCL" in r.note


def test_short_run_not_counted(table, tmp_path):
    (cfg,) = configs(table, tmp_path, row("a"))
    log(tmp_path, "final", cfg, rdsp_log(6380, steps=30))
    r = table.result(cfg, str(tmp_path / "logs" / "final"))
    assert r.status == "short"
    assert r.tokens_per_gpu is None and r.seconds is None


def test_missing_run(table, tmp_path):
    (cfg,) = configs(table, tmp_path, row("a"))
    assert table.result(cfg, str(tmp_path / "logs" / "final")).status == "missing"


# ---- cells and the table ------------------------------------------------------------


def results(table, tmp_path, runs):
    """runs: (id, framework, model, step ms or None for an out-of-memory failure)"""
    rows = [row(i, model=m, framework=f) for i, f, m, _ in runs]
    cfgs = configs(table, tmp_path, *rows)
    makers = {"rdsp": rdsp_log, "bridge": bridge_log, "mimo": bridge_log, "titan": titan_log}
    for cfg, (_, f, _, ms) in zip(cfgs, runs):
        log(
            tmp_path,
            "final",
            cfg,
            makers[f](ms) if ms else "torch.OutOfMemoryError: CUDA out of memory\n",
        )
    return [table.result(c, str(tmp_path / "logs" / "final")) for c in cfgs]


def test_best_per_cell_picks_fastest_finished_run(table, tmp_path):
    rs = results(
        table,
        tmp_path,
        [("a", "rdsp", "27B", 6500), ("b", "rdsp", "27B", 6380), ("c", "rdsp", "27B", None)],
    )
    best = table.best_per_cell(rs)
    assert best[("27B", "rdsp")].config.id == "b"


def test_cell_with_only_failures_shows_the_failure(table, tmp_path):
    rs = results(table, tmp_path, [("a", "mimo", "27B", None)])
    best = table.best_per_cell(rs)
    assert best[("27B", "mimo")].status == "failed"
    assert "out of memory" in table.render(best)


def test_tie_marked(table, tmp_path):
    rs = results(
        table,
        tmp_path,
        [
            ("lead", "rdsp", "27B", 9280),
            ("near", "bridge", "27B", 9500),  # 2.3% behind: a tie
            ("close", "titan", "27B", 9700),  # 4.3% behind the next: three finals
            ("far", "mimo", "27B", 10500),  # 7.6% behind the next: neither
        ],
    )
    text = table.render(table.best_per_cell(rs))
    cells = {line.split("|")[1].strip(): line for line in text.splitlines() if "|" in line}
    line = cells["27B"]
    bridge_cell, titan_cell, mimo_cell = (line.split("|")[i] for i in (3, 4, 5))
    assert "tie" in bridge_cell
    assert "tie" not in titan_cell and "tie" not in mimo_cell
    repeats = text.split("Three finals:")[1]
    assert "close" in repeats and "far" not in repeats


def test_gaps_compare_throughput(table):
    # gap = how much less throughput the slower run has: 1 - t_fast / t_slow
    assert table.gap(9.28, 9.50) == pytest.approx(1 - 9.28 / 9.50)


def test_idle_gpus_noted(table, tmp_path):
    cfgs = configs(table, tmp_path, row("m", framework="mimo", degrees="gpus=12 dp=1"))
    log(tmp_path, "final", cfgs[0], bridge_log(10000))
    best = table.best_per_cell([table.result(cfgs[0], str(tmp_path / "logs" / "final"))])
    assert "12 of 16 GPUs" in table.render(best)


def test_same_layout_pairs(table, tmp_path):
    cfgs = configs(
        table,
        tmp_path,
        row("mimo-best", framework="mimo", degrees="gpus=16 dp=1"),
        row("rdsp-as-mimo", framework="rdsp", degrees="gpus=16 dp=1 pair=mimo-best"),
    )
    log(tmp_path, "final", cfgs[0], bridge_log(10000))
    log(tmp_path, "final", cfgs[1], rdsp_log(8000))
    rs = [table.result(c, str(tmp_path / "logs" / "final")) for c in cfgs]
    text = table.render(table.best_per_cell(rs), rs)
    pairs = text.split("Same layout as MIMO")[1]
    assert "1.25×" in pairs


# ---- the command line ---------------------------------------------------------------


def run(*args):
    return subprocess.run([sys.executable, TABLE, *args], capture_output=True, text=True)


def test_check_cli(tmp_path):
    good = write(tmp_path, "good.tsv", TSV_HEADER + row("a", stage="screen") + row("b"))
    out = run("--check", good)
    assert out.returncode == 0, out.stderr
    assert "27B rdsp: 1 screen, 1 final" in out.stdout
    bad = write(tmp_path, "bad.tsv", TSV_HEADER + row("a", degrees="gpus=16 dp=3"))
    assert run("--check", bad).returncode != 0


def test_check_cli_caps_screening_at_six(tmp_path):
    rows = "".join(row(f"s{i}", stage="screen") for i in range(7))
    out = run("--check", write(tmp_path, "many.tsv", TSV_HEADER + rows))
    assert out.returncode != 0 and "more than 6" in out.stderr


def test_status_cli(tmp_path):
    path = write(tmp_path, "a.log", rdsp_log(1000, steps=15))
    # status and median seconds a step (- when there is none), for the runner's record
    assert run("--status", path, "rdsp", "screen").stdout.split() == ["ok", "1.00"]
    assert run("--status", path, "rdsp", "final").stdout.split() == ["short", "-"]
    missing = run("--status", str(tmp_path / "none.log"), "rdsp", "final")
    assert missing.stdout.split() == ["missing", "-"]


def test_second_node_log_read(table, tmp_path):
    # across two nodes Megatron prints iteration times on the last rank, on node 2: the
    # helpers copy that node's log next to node 1's as <id>.log.node2
    (cfg,) = configs(table, tmp_path, row("a", framework="mimo"))
    log(tmp_path, "final", cfg, "node 1: setting up\n")
    log(tmp_path, "final", cfg, bridge_log(7000), suffix=".log.node2")
    r = table.result(cfg, str(tmp_path / "logs" / "final"))
    assert r.status == "ok" and r.seconds == pytest.approx(7.0)


def test_harmless_error_lines_do_not_make_a_failure(table, tmp_path):
    # NeMo's container logs "ERROR ... Failed to import Triton kernels ... Error: No module
    # named ..." on every healthy start; a run cut short with only that is short, not failed
    (cfg,) = configs(table, tmp_path, row("a", framework="bridge"))
    noise = (
        "ERROR 11-28 05:57:16 [config.py:29] Failed to import Triton kernels. Please make "
        "sure your triton version is compatible. Error: No module named "
        "'triton_kernels.matmul_ogs'\n"
    )
    log(tmp_path, "final", cfg, noise + bridge_log(7000, steps=3))
    assert table.result(cfg, str(tmp_path / "logs" / "final")).status == "short"


@pytest.mark.parametrize(
    "line",
    [
        "[rank3]: RuntimeError: NCCL error in: ProcessGroupNCCL.cpp, unhandled cuda error",
        "[rank0]: torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB",
        "NotSupportedError: MIMO cannot train Qwen3.5-35B-A3B",
        "Traceback (most recent call last):",
    ],
)
def test_fatal_lines_make_a_failure(table, tmp_path, line):
    (cfg,) = configs(table, tmp_path, row("a", framework="bridge"))
    log(tmp_path, "final", cfg, bridge_log(7000, steps=3) + line + "\n")
    r = table.result(cfg, str(tmp_path / "logs" / "final"))
    assert r.status == "failed" and r.note == line.strip()


def test_out_of_memory_is_the_reason_given(table, tmp_path):
    # after one rank runs out of memory the others time out and die: the note gives the cause
    (cfg,) = configs(table, tmp_path, row("a"))
    log(
        tmp_path,
        "final",
        cfg,
        (
            "(StageWorkerActor) torch.OutOfMemoryError: CUDA out of memory. "
            "Tried to allocate 128 MiB\n"
            "(StageWorkerActor) RuntimeError: Watchdog caught collective operation timeout\n"
            "ray_deepspeed_pipeline.errors.StepFailed: worker failure: ActorDiedError: died\n"
        ),
    )
    note = table.result(cfg, str(tmp_path / "logs" / "final")).note
    assert "out of memory" in note
