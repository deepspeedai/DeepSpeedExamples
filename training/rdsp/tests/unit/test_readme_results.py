# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""The README's headline step times and ratios are what bench/matrix16/table.py reads from the
runs' logs (the same runs as the blog's Tables 1-4), and the earlier single-run numbers that
GETTING_STARTED.md keeps are what bench/common/medians.py reads from theirs.
The logs are not in the repository; these tests run where they are."""

import importlib.util
import os
import re
import sys

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
BENCH = os.path.join(ROOT, "bench")
MATRIX_LOGS = os.path.join(BENCH, "matrix16", "logs-remote")
sys.path.insert(0, os.path.join(BENCH, "common"))

import medians  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "matrix16_table_readme", os.path.join(BENCH, "matrix16", "table.py")
)
table = importlib.util.module_from_spec(spec)
spec.loader.exec_module(table)

# the README's 16-GPU table: model -> (rdsp, Megatron-Bridge, TorchTitan), each (framework, logs)
README = {
    "35B": (
        ("rdsp", [f"logs-final{i}/screen/35B-A3B/rdsp/r35b-v4.log" for i in (1, 2, 3)]),
        ("bridge", ["logs/screen/35B-A3B/bridge/b35b-pp2ep8-hybridep.log"]),
        ("titan", ["logs/screen/35B-A3B/titan/t35b-fsdp16-ep8.log"]),
    ),
    "27B": (
        ("rdsp", [f"logs-final{i}/screen/27B/rdsp/r27b-v2.log" for i in (1, 2, 3)]),
        ("bridge", ["logs/screen/27B/bridge/b27b-pp8-rdspcut-mbs2.log"]),
        ("titan", ["logs/screen/27B/titan/t27b-hsdp2x8-rc.log"]),
    ),
    "9B": (
        ("rdsp", [f"logs-opt-o1{r}/screen/9B/rdsp/r9b-v4.log" for r in ("", "-rep2", "-rep3")]),
        (
            "bridge",
            [
                f"{d}/screen/9B/bridge/b9b-tp1-mbs1.log"
                for d in ("logs", "logs-owed-rep1", "logs-owed-rep2")
            ],
        ),
        ("titan", ["logs/screen/9B/titan/t9b-hsdp2x8.log"]),
    ),
}
# rdsp's throughput over MegatronMIMO's: (rdsp's logs, MIMO's logs)
MIMO = {
    "9B on 10 GPUs": (
        [f"logs-final{i}/screen/9B/rdsp/r9b-mimo-v2-l1d8.log" for i in (1, 2, 3)],
        [
            f"{d}/screen/9B/mimo/m9b-v2-l1d8-mbs8.log"
            for d in ("logs", "logs-owed-rep1", "logs-owed-rep2")
        ],
    ),
    "9B on 16 GPUs": (
        [f"logs-jm/rep{i}/screen/9B/rdsp/r9b-mimo-v8-l1d8.log" for i in (1, 2, 3)],
        [f"logs-jm/rep{i}/screen/9B/mimo/m9b-v8-l1d8-mbs8.log" for i in (1, 2, 3)],
    ),
    "27B on 9 GPUs": (
        ["logs-mimo27-1/screen/27B/rdsp/r27b-mimo-rows1.log"],
        ["logs/screen/27B/mimo/m27b-v1-l42-mbs1.log"],
    ),
}


def seconds(framework: str, logs) -> float:
    values = []
    for log in logs:
        status, s, _ = table.measure(os.path.join(MATRIX_LOGS, log), framework, "screen")
        assert status == "ok", (log, status)
        values.append(s)
    return sum(values) / len(values)


def matrix_logs_present(*log_lists) -> bool:
    return all(os.path.exists(os.path.join(MATRIX_LOGS, log)) for ls in log_lists for log in ls)


def readme() -> str:
    with open(os.path.join(ROOT, "README.md")) as f:
        return f.read()


def flat(text: str) -> str:
    return re.sub(r"\s+", " ", text)


readme_models = pytest.mark.parametrize(
    "model",
    [
        pytest.param(
            m,
            marks=pytest.mark.skipif(
                not matrix_logs_present(*(v[1] for v in README[m])), reason="logs not here"
            ),
        )
        for m in README
    ],
)
readme_mimo = pytest.mark.parametrize(
    "name",
    [
        pytest.param(
            n,
            marks=pytest.mark.skipif(not matrix_logs_present(*MIMO[n]), reason="logs not here"),
        )
        for n in MIMO
    ],
)


@readme_models
def test_the_results_row_is_the_cited_logs(model):
    ours, bridge, titan = (seconds(fw, logs) for fw, logs in README[model])
    rows = [line for line in readme().splitlines() if line.startswith(f"| Qwen3.5-{model}")]
    assert len(rows) == 1, rows
    assert rows[0].endswith(f"| **{ours:.2f} s** | {bridge:.2f} s | {titan:.2f} s |")


RATIOS = {  # the README's sentence, as a template
    "35B": "{bridge:.2f}× Megatron-Bridge's throughput and {titan:.2f}× TorchTitan's on the 35B",
    "27B": "{bridge:.2f}× and {titan:.2f}× on the 27B",
    "9B": "{bridge:.2f}× and {titan:.2f}× on the 9B",
}


@readme_models
def test_the_ratios_follow_from_the_step_times(model):
    ours, bridge, titan = (seconds(fw, logs) for fw, logs in README[model])
    assert RATIOS[model].format(bridge=bridge / ours, titan=titan / ours) in flat(readme())


@readme_mimo
def test_the_mimo_ratios_are_the_logs(name):
    ours, mimo = MIMO[name]
    ratio = seconds("mimo", mimo) / seconds("rdsp", ours)
    model, _, gpus = name.partition(" on ")
    assert f"{ratio:.2f}× on the {model} ({gpus}" in flat(readme())


# the earlier single-run numbers the guide keeps: model -> (rdsp, Megatron-Bridge, TorchTitan),
# each a (log format, log under bench/)
EARLIER = {
    "35B": (
        ("rdsp", "qwen35_35b/logs/vision_stage/rdsp-k4-rc.log"),
        ("bridge", "qwen35_35b/logs/pp2ep8/bridge-pp2ep8-nv.log"),
        (
            "titan",
            "qwen35_35b/logs/fsdp16/run-qwen35_35b_a3b_cord_fsdp16_ep8_bf16-node0.log",
        ),
    ),
    "27B": (
        ("rdsp", "qwen35_27b/logs/pp8/rdsp-nov21fix-rows1-best.log"),
        ("bridge", "qwen35_27b/logs/pp8/bridge-nov21fix-mbs1-best.log"),
        ("titan", "torchtitan/logs/run-qwen35_27b_cord_fsdp8_rc_bf16.log"),
    ),
}
# the guide's cells, in the same order
GUIDE_CELLS = {
    "35B": ("| {:.2f} s | 2,567 |", "| {:.2f} s | 1,890 |", "| {:.2f} s | 1,798 |"),
    "27B": ("| 1 | {:.2f} s (1,537", "| {:.2f} s (1,083)", "| {:.2f} s (1,245) |"),
}


@pytest.mark.parametrize(
    "model",
    [
        pytest.param(
            m,
            marks=pytest.mark.skipif(
                not all(os.path.exists(os.path.join(BENCH, log)) for _, log in EARLIER[m]),
                reason="logs not here",
            ),
        )
        for m in EARLIER
    ],
)
def test_the_guides_earlier_numbers_are_their_logs_medians(model):
    with open(os.path.join(ROOT, "docs", "GETTING_STARTED.md")) as f:
        guide = f.read()
    for (kind, log), cell in zip(EARLIER[model], GUIDE_CELLS[model]):
        assert cell.format(medians.median(kind, os.path.join(BENCH, log))) in guide


def test_rdsp_steps_are_counted_as_logged():
    """rdsp's log counts from step 0, and medians.py keeps its numbers."""
    log = "".join(f"step {i} loss 0.5 {1000 * (i + 1)} ms\n" for i in range(50))
    assert min(medians.rdsp(log)) == 0
    assert medians.rdsp(log)[6] == 7.0
