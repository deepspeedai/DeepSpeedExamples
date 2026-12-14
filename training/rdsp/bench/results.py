# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""Step time and throughput from benchmark logs.

    python bench/results.py bench/logs/qwen35_35b/*.log [--gpus 16]

For each log: the median time of training steps 6-15 (the first five compile and warm up) and
tokens/s per GPU at 128 rows of 2,048 tokens a step. rdsp, Megatron (Bridge and MIMO) and
TorchTitan logs are told apart by their step lines.
"""

import argparse
import re
import statistics

ROWS, SEQ = 128, 2048
FIRST, LAST = 6, 15  # training steps counted, numbered from 1


def rdsp_times(text: str) -> dict[int, float]:
    """ "step N loss L  T ms" lines; rdsp numbers its steps from 0."""
    found = re.finditer(r"^step (\d+) loss \S+ +(\d+) ms", text, re.M)
    return {int(m.group(1)) + 1: float(m.group(2)) / 1000 for m in found}


def megatron_times(text: str) -> dict[int, float]:
    """ "iteration N/ M | ... elapsed time per iteration (ms): X" lines."""
    pattern = r"iteration +(\d+)/ *\d+ \|.*?elapsed time per iteration \(ms\): ([\d.]+)"
    times = {int(m.group(1)): float(m.group(2)) / 1000 for m in re.finditer(pattern, text)}
    if not times:  # the other node of a two-node run: "Step Time : X s", one line per step
        found = re.findall(r"^Step Time : ([\d.]+)s", text, re.M)
        times = {i: float(t) for i, t in enumerate(found, 1)}
    return times


def titan_times(text: str) -> dict[int, float]:
    """The time between rank 0's consecutive "step: N" metric lines."""
    pattern = (
        r"\[rank0\].*?(\d\d):(\d\d):(\d\d),(\d+) - torchtitan\.observability\.metrics - INFO - "
        r".*?step: +(\d+) "
    )
    stamps = {}
    for m in re.finditer(pattern, re.sub(r"\x1b\[[0-9;]*m", "", text)):
        h, mi, s, ms, step = m.groups()
        stamps[int(step)] = int(h) * 3600 + int(mi) * 60 + int(s) + int(ms) / 1000
    return {k: stamps[k] - stamps[k - 1] for k in stamps if k - 1 in stamps}


PARSERS = {"rdsp": rdsp_times, "megatron": megatron_times, "torchtitan": titan_times}


def measure(text: str) -> tuple[str | None, float | None]:
    """(framework, median seconds a step over steps 6-15), or None where the log has none."""
    for name, parse in PARSERS.items():
        times = parse(text)
        if times:
            window = [times[i] for i in range(FIRST, LAST + 1) if i in times]
            return name, statistics.median(window) if len(window) == LAST - FIRST + 1 else None
    return None, None


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("logs", nargs="+")
    parser.add_argument("--gpus", type=int, default=16, help="GPUs the run used (default 16)")
    args = parser.parse_args(argv)
    print(f"{'log':<48} {'system':<11} {'step time':>10} {'tokens/s per GPU':>17}")
    for path in args.logs:
        framework, seconds = measure(open(path, errors="ignore").read())
        if seconds is None:
            note = "no step times" if framework is None else f"fewer than {LAST} steps"
            print(f"{path:<48} {framework or '-':<11} {note:>28}")
            continue
        tokens = ROWS * SEQ / seconds / args.gpus
        print(f"{path:<48} {framework:<11} {seconds:>9.2f}s {tokens:>17,.0f}")


if __name__ == "__main__":
    main()
