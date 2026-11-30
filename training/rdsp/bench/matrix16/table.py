# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""table.py: the 16-GPU matrix, every Qwen3.5 model on every framework.

  table.py <log dir> [--stage screen|final] [--configs <tsv>]
      the markdown table from logs/<stage>/<model>/<framework>/<id>.log: per cell the
      fastest finished run, ties, the cells that need three finals, and the pairs that ran
      MIMO's layout on both systems
  table.py --check <tsv>
      every row of a config list parses, and no cell has more than 6 screening configs
  table.py --status <log> <framework> <screen|final>
      ok, failed, short or missing, and the median seconds a step or - (the runner skips
      runs that are ok)

configs.tsv: tab-separated id, model, framework, stage, command. The command ends with
"# degrees: gpus=<GPUs its layout uses> dp=<data-parallel copies> [pair=<MIMO run id>]".

Every framework counts the same training steps: 15 for screening, 50 for finals, the first
5 left out (start-up, compilation). rdsp numbers its steps from 0, Megatron (Bridge, MIMO)
and TorchTitan from 1. Throughput is 128 rows of 2,048 tokens a step over all 16 GPUs, also
when a layout leaves some idle."""

import collections
import dataclasses
import importlib.util
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = ("9B", "27B", "35B-A3B")
FRAMEWORKS = ("rdsp", "bridge", "titan", "mimo")
NAMES = {
    "rdsp": "DeepSpeed Ray-based PP",
    "bridge": "Megatron-Bridge",
    "titan": "TorchTitan",
    "mimo": "Megatron-MIMO",
}
STEPS = {"screen": 15, "final": 50}
SKIP = 5
GPUS, ROWS, SEQ = 16, 128, 2048
TIE, REPEAT = 0.03, 0.05
MAX_SCREEN = 6
# medians.py's parser for each framework's log, and the number of its first training step
KIND = {"rdsp": "rdsp", "bridge": "bridge", "mimo": "bridge", "titan": "titan"}
FIRST = {"rdsp": 0, "bridge": 1, "mimo": 1, "titan": 1}
# a line that ends a run: an exception ("RuntimeError: ...", also after a "[rank3]: " prefix),
# a traceback, out of memory, a kill or a timeout. Not NeMo's "ERROR ... Failed to import Triton
# kernels ... Error: No module named ..." that every healthy container start prints.
ERROR = re.compile(
    r"(?:^|[\s:\]])[\w.]*\wError:|Traceback|out of memory|Killed|timed out|Segmentation fault"
)
HARMLESS = re.compile(r"Failed to import Triton kernels")

_spec = importlib.util.spec_from_file_location(
    "matrix16_medians", os.path.join(HERE, "..", "common", "medians.py")
)
MEDIANS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(MEDIANS)


@dataclasses.dataclass(frozen=True)
class Config:
    id: str
    model: str
    framework: str
    stage: str
    command: str
    gpus: int
    dp: int
    pair: str | None = None


@dataclasses.dataclass(frozen=True)
class Result:
    config: Config
    status: str  # ok, failed, short or missing
    seconds: float | None = None
    note: str = ""

    @property
    def tokens_per_gpu(self) -> float | None:
        return None if self.seconds is None else ROWS * SEQ / self.seconds / GPUS


def check_degrees(cfg: Config) -> None:
    if not 1 <= cfg.gpus <= GPUS:
        raise ValueError(f"{cfg.id}: gpus={cfg.gpus}, the two nodes have {GPUS}")
    if cfg.dp < 1 or ROWS % cfg.dp:
        raise ValueError(f"{cfg.id}: {ROWS} rows a step do not split over dp={cfg.dp}")


def load_configs(path: str) -> list[Config]:
    configs, seen = [], set()
    for number, line in enumerate(open(path), 1):
        line = line.rstrip("\n")
        if not line.strip() or line.startswith("#") or line.startswith("id\t"):
            continue
        fields = line.split("\t", 4)
        if len(fields) != 5:
            raise ValueError(f"{path}:{number}: expected 5 tab-separated fields")
        id, model, framework, stage, command = fields
        for value, allowed in ((model, MODELS), (framework, FRAMEWORKS), (stage, STEPS)):
            if value not in allowed:
                raise ValueError(f"{path}:{number}: {value!r} is not one of {sorted(allowed)}")
        if id in seen:
            raise ValueError(f"{path}:{number}: duplicate id {id}")
        seen.add(id)
        found = re.search(r"#\s*degrees:\s*(.*)$", command)
        if not found:
            raise ValueError(f"{path}:{number}: {id} has no '# degrees: gpus=.. dp=..'")
        degrees = dict(t.split("=", 1) for t in found.group(1).split() if "=" in t)
        try:
            gpus, dp = int(degrees["gpus"]), int(degrees["dp"])
        except (KeyError, ValueError) as err:
            raise ValueError(f"{path}:{number}: {id} needs integer gpus= and dp=") from err
        cfg = Config(id, model, framework, stage, command, gpus, dp, degrees.get("pair"))
        check_degrees(cfg)
        configs.append(cfg)
    return configs


def _read(path: str) -> str | None:
    try:
        return open(path, errors="ignore").read()
    except OSError:
        return None


def measure(path: str, framework: str, stage: str) -> tuple[str, float | None, str]:
    """(status, median seconds a step, note) of one run's log and its captured output."""
    text, node2, out = _read(path), _read(path + ".node2"), _read(path + ".out")
    if text is None and node2 is None and out is None:
        return "missing", None, ""
    # node 2's log first: there Megatron prints its iteration times across two nodes
    times = getattr(MEDIANS, KIND[framework])((node2 or "") + "\n" + (text or ""))
    steps = range(FIRST[framework] + SKIP, FIRST[framework] + STEPS[stage])
    window = [times[i] for i in steps if i in times]
    if len(window) == len(steps):
        return "ok", statistics.median(window), ""
    errors = [
        ln.strip()
        for ln in "\n".join(t or "" for t in (text, node2, out)).splitlines()
        if ERROR.search(ln) and not HARMLESS.search(ln)
    ]
    if errors:
        # out of memory first: after one rank runs out, the others time out and die after it
        oom = [ln for ln in errors if "out of memory" in ln]
        return "failed", None, (oom or errors[-1:])[0][:160]
    return "short", None, f"{len(times)} of {STEPS[stage]} steps"


def result(cfg: Config, log_dir: str, stage: str | None = None) -> Result:
    path = os.path.join(log_dir, cfg.model, cfg.framework, cfg.id + ".log")
    status, seconds, note = measure(path, cfg.framework, stage or cfg.stage)
    return Result(cfg, status, seconds, note)


def gap(fast: float, slow: float) -> float:
    """How much less throughput the slower of two step times gives."""
    return 1 - fast / slow


def best_per_cell(results: list[Result]) -> dict[tuple[str, str], Result]:
    """The fastest finished run of each (model, framework), else its most telling
    failure. Runs made only to pair with MIMO's layout stay out: every cell gets the same
    search."""
    rank = {"ok": 0, "failed": 1, "short": 2, "missing": 3}
    cells: dict[tuple[str, str], Result] = {}
    for r in results:
        if r.config.pair:
            continue
        key = (r.config.model, r.config.framework)
        old = cells.get(key)
        if old is None or (rank[r.status], r.seconds or 0) < (rank[old.status], old.seconds or 0):
            cells[key] = r
    return cells


def _cell(r: Result | None, leader: float | None) -> str:
    if r is None or r.status == "missing":
        return "not run"
    if r.status != "ok":
        return f"{r.status}: {r.note}"
    text = f"{r.tokens_per_gpu:,.0f} ({r.seconds:.2f} s)"
    if r.seconds == leader:
        text += " **fastest**"
    elif gap(leader, r.seconds) < TIE:
        text += " tie"
    if r.config.gpus < GPUS:
        text += f", {r.config.gpus} of {GPUS} GPUs used"
    return text


def render(cells: dict[tuple[str, str], Result], results: list[Result] | None = None) -> str:
    lines = [
        "Tokens/s per GPU (median step), 16 H100, 128 rows of 2,048 tokens a step.",
        "",
        "| Model | " + " | ".join(NAMES[f] for f in FRAMEWORKS) + " |",
        "|---" * (len(FRAMEWORKS) + 1) + "|",
    ]
    repeats = []
    for model in MODELS:
        row = {f: cells.get((model, f)) for f in FRAMEWORKS}
        if not any(row.values()):
            continue
        done = sorted((r for r in row.values() if r and r.status == "ok"), key=lambda r: r.seconds)
        leader = done[0].seconds if done else None
        lines.append(f"| {model} | " + " | ".join(_cell(row[f], leader) for f in FRAMEWORKS) + " |")
        for fast, slow in zip(done, done[1:]):
            if gap(fast.seconds, slow.seconds) < REPEAT:
                repeats += [r.config.id for r in (fast, slow) if r.config.id not in repeats]
    lines += ["", "Three finals: " + (", ".join(repeats) if repeats else "none")]
    by_id = {r.config.id: r for r in results or []}
    pairs = [
        (r, by_id[r.config.pair])
        for r in results or []
        if r.config.pair in by_id and r.status == "ok" and by_id[r.config.pair].status == "ok"
    ]
    if pairs:
        lines += [
            "",
            "Same layout as MIMO (rdsp runs MIMO's best layout):",
            "",
            "| Model | MIMO run | rdsp tokens/s per GPU | MIMO tokens/s per GPU | rdsp / MIMO |",
            "|---|---|---|---|---|",
        ]
        for r, m in pairs:
            lines.append(
                f"| {r.config.model} | {m.config.id} | {r.tokens_per_gpu:,.0f} | "
                f"{m.tokens_per_gpu:,.0f} | {m.seconds / r.seconds:.2f}× |"
            )
    return "\n".join(lines) + "\n"


def _check(path: str) -> int:
    try:
        configs = load_configs(path)
    except ValueError as err:
        print(err, file=sys.stderr)
        return 1
    counts = collections.Counter((c.model, c.framework, c.stage) for c in configs)
    status = 0
    for model in MODELS:
        for framework in FRAMEWORKS:
            screen, final = (
                counts[(model, framework, "screen")],
                counts[(model, framework, "final")],
            )
            if screen or final:
                print(f"{model} {framework}: {screen} screen, {final} final")
            if screen > MAX_SCREEN:
                print(
                    f"{model} {framework}: more than {MAX_SCREEN} screening configs",
                    file=sys.stderr,
                )
                status = 1
    return status


def main(argv: list[str]) -> int:
    if argv[:1] == ["--check"] and len(argv) == 2:
        return _check(argv[1])
    if argv[:1] == ["--status"] and len(argv) == 4:
        status, seconds, _ = measure(argv[1], argv[2], argv[3])
        print(status, "-" if seconds is None else f"{seconds:.2f}")
        return 0
    if not argv or argv[0].startswith("--"):
        print(__doc__, file=sys.stderr)
        return 2
    log_dir, stage, path = argv[0], "final", os.path.join(HERE, "configs.tsv")
    rest = argv[1:]
    while rest:
        flag, value, rest = rest[0], rest[1], rest[2:]
        if flag == "--stage":
            stage = value
        elif flag == "--configs":
            path = value
        else:
            print(__doc__, file=sys.stderr)
            return 2
    results = [result(c, log_dir) for c in load_configs(path) if c.stage == stage]
    print(render(best_per_cell(results), results), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
