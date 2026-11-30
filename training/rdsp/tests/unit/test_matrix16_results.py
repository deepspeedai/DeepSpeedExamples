# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""GETTING_STARTED.md's 16-GPU numbers (the blog's tables) are what bench/matrix16/table.py reads
from the runs' logs: a run is the median of training steps 6-15, and a row with several runs their
average. The logs are not in the repository; those tests run where they are."""

import importlib.util
import os
import subprocess

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
M16 = os.path.join(ROOT, "bench", "matrix16")
LOGS = os.path.join(M16, "logs-remote")

spec = importlib.util.spec_from_file_location("matrix16_table", os.path.join(M16, "table.py"))
table = importlib.util.module_from_spec(spec)
spec.loader.exec_module(table)


def runs(pattern: str, values) -> list[str]:
    return [pattern.format(v) for v in values]


SCREEN = "logs/screen/{}"
MIMO16 = "logs-jm/rep{}/screen/9B/mimo/m9b-v8-l1d8-mbs8.log"
# section heading -> {the row's first cells: (framework, its logs, GPUs its layout uses)}
SECTIONS = {
    "### Qwen3.5-35B-A3B, 16 GPUs on two nodes": {
        "| rdsp | vision encoder": (
            "rdsp",
            runs("logs-final{}/screen/35B-A3B/rdsp/r35b-v4.log", (1, 2, 3)),
            16,
        ),
        "| rdsp, Hugging Face experts |": (
            "rdsp",
            runs("logs-hf35b{}/screen/35B-A3B/rdsp/r35b-v4.log", (1, 2, 3)),
            16,
        ),
        "| Megatron-Bridge |": (
            "bridge",
            [SCREEN.format("35B-A3B/bridge/b35b-pp2ep8-hybridep.log")],
            16,
        ),
        "| TorchTitan |": ("titan", [SCREEN.format("35B-A3B/titan/t35b-fsdp16-ep8.log")], 16),
    },
    "### Qwen3.5-27B, 16 GPUs on two nodes": {
        "| rdsp | vision encoder": (
            "rdsp",
            runs("logs-final{}/screen/27B/rdsp/r27b-v2.log", (1, 2, 3)),
            16,
        ),
        "| rdsp, FP32 gradients and master |": (
            "rdsp",
            ["logs-jm/rep1/screen/27B/rdsp/r27b-v2-fp32.log"],
            16,
        ),
        "| TorchTitan |": ("titan", [SCREEN.format("27B/titan/t27b-hsdp2x8-rc.log")], 16),
        "| Megatron-Bridge |": (
            "bridge",
            [SCREEN.format("27B/bridge/b27b-pp8-rdspcut-mbs2.log")],
            16,
        ),
        "| rdsp | PP8 × DP2": (
            "rdsp",
            runs("logs-same27{}/screen/27B/rdsp/r27b-pp8-rc.log", (1, 2, 3)),
            16,
        ),
    },
    "### Qwen3.5-9B, 16 GPUs on two nodes": {
        "| rdsp | vision encoder": (
            "rdsp",
            runs("logs-opt-o1{}/screen/9B/rdsp/r9b-v4.log", ("", "-rep2", "-rep3")),
            16,
        ),
        "| Megatron-Bridge |": (
            "bridge",
            runs(
                "{}/screen/9B/bridge/b9b-tp1-mbs1.log", ("logs", "logs-owed-rep1", "logs-owed-rep2")
            ),
            16,
        ),
        "| TorchTitan |": ("titan", [SCREEN.format("9B/titan/t9b-hsdp2x8.log")], 16),
    },
    "### MegatronMIMO, two nodes": {
        "| 9B | 2 vision GPUs + DP8 | 10 | rdsp |": (
            "rdsp",
            runs("logs-final{}/screen/9B/rdsp/r9b-mimo-v2-l1d8.log", (1, 2, 3)),
            10,
        ),
        "| 9B | 2 vision GPUs + DP8 | 10 | MegatronMIMO |": (
            "mimo",
            runs(
                "{}/screen/9B/mimo/m9b-v2-l1d8-mbs8.log",
                ("logs", "logs-owed-rep1", "logs-owed-rep2"),
            ),
            10,
        ),
        "| 9B | 8 vision GPUs + DP8 | 16 | rdsp |": (
            "rdsp",
            runs("logs-jm/rep{}/screen/9B/rdsp/r9b-mimo-v8-l1d8.log", (1, 2, 3)),
            16,
        ),
        "| 9B | 8 vision GPUs + DP8 | 16 | MegatronMIMO |": ("mimo", runs(MIMO16, (1, 2, 3)), 16),
        "| 27B | 1 vision GPU + TP4 × PP2, 1 row a microbatch | 9 | rdsp |": (
            "rdsp",
            ["logs-mimo27-1/screen/27B/rdsp/r27b-mimo-rows1.log"],
            9,
        ),
        "| 27B | 1 vision GPU + TP4 × PP2, 1 row a microbatch | 9 | MegatronMIMO |": (
            "mimo",
            [SCREEN.format("27B/mimo/m27b-v1-l42-mbs1.log")],
            9,
        ),
        "| 27B | 1 vision GPU + TP4 × PP2, 2 rows a microbatch | 9 | MegatronMIMO |": (
            "mimo",
            [SCREEN.format("27B/mimo/m27b-v1-l42-mbs2.log")],
            9,
        ),
    },
}


def section(heading: str) -> list[str]:
    with open(os.path.join(ROOT, "docs", "GETTING_STARTED.md")) as f:
        text = f.read()
    assert text.count(heading + "\n") == 1, heading
    return text.split(heading + "\n", 1)[1].split("\n### ", 1)[0].split("\n## ", 1)[0].splitlines()


def have(logs) -> bool:
    return all(os.path.exists(os.path.join(LOGS, log)) for log in logs)


@pytest.mark.parametrize(
    ("heading", "start"),
    [
        pytest.param(h, k, marks=pytest.mark.skipif(not have(v[1]), reason="logs not here"))
        for h, rows in SECTIONS.items()
        for k, v in rows.items()
    ],
)
def test_a_row_is_its_logs_step_time_and_throughput(heading, start):
    framework, logs, gpus = SECTIONS[heading][start]
    seconds = []
    for log in logs:
        status, s, _ = table.measure(os.path.join(LOGS, log), framework, "screen")
        assert status == "ok", (log, status)
        seconds.append(s)
    mean = sum(seconds) / len(seconds)
    per_gpu = table.ROWS * table.SEQ / mean / gpus
    rows = [line for line in section(heading) if line.startswith(start)]
    assert len(rows) == 1, rows
    cells = [c.strip() for c in rows[0].strip("|").split("|")]
    assert cells[-3:] == [str(len(logs)), f"{mean:.2f} s", f"{per_gpu:,.0f}"]


@pytest.mark.parametrize("heading", list(SECTIONS))
def test_every_documented_row_is_checked(heading):
    rows = [line for line in section(heading) if line.startswith("| ") and " s |" in line]
    assert len(rows) == len(SECTIONS[heading])
    assert all(any(r.startswith(k) for k in SECTIONS[heading]) for r in rows)


def extra_rows() -> list[list[str]]:
    with open(os.path.join(M16, "extra.tsv")) as f:
        return [line.rstrip("\n").split("\t") for line in f if not line.startswith(("#", "id\t"))]


@pytest.mark.parametrize(
    "row", extra_rows() if os.path.exists(os.path.join(M16, "extra.tsv")) else []
)
def test_extra_runs_are_commands_the_helpers_accept(row, tmp_path):
    id, model, framework, stage, command = row
    assert (framework in table.FRAMEWORKS, stage) == (True, "screen")
    log = tmp_path / f"{id}.log"
    out = subprocess.run(
        ["bash", "-c", f'. "{M16}/lib.sh" && {command}'],
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
        env={
            **os.environ,
            "HOME": str(tmp_path),
            "DRY": "1",
            "MODEL": f"Qwen3.5-{model}",
            "LOG": str(log),
            "STEPS": "15",
        },
    )
    assert out.returncode == 0, out.stderr
    assert (id in out.stdout) and out.stdout.strip()


def test_the_guide_runs_every_extra_row():
    """Each extra run is one the guide tells the reader to start."""
    ids = [r[0] for r in extra_rows()]
    assert ids and len(ids) == len(set(ids))
    with open(os.path.join(ROOT, "docs", "GETTING_STARTED.md")) as f:
        text = f.read()
    assert [i for i in ids if i not in text] == []
