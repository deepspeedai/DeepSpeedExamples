# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""Where an rdsp step's time goes, per pipeline stage.

    prof_report.py <log> [<py-spy dir>] [--steps 12] [--window 7] [--rate 50] [--seconds 25]
                   [--n1 <node 1 ip>] [--n2 <node 2 ip>]

<log>: a train_vl.py run with --profile. Each stage worker prints one JSON line per step
with the wall time of each phase (forward, backward, wait_fwd, ...); --cuts measured
first prints its calibration engine's steps, so only the last --steps lines of each rank
count, and of those the last --window (the timed window). Each phase is the median over
the window, then the mean over the stage's ranks, in ms per step.

<py-spy dir>: py-spy raw samples of the stage workers (n1-<pid>.txt / n2-<pid>.txt, from
`py-spy record --format raw` on each node, --rate samples a second for --seconds). Each sample
of the thread that runs the stage's step is sorted by what it was doing; the share is of
all --rate x --seconds samples, so what is left is time between steps.
"""

import argparse
import collections
import glob
import json
import os
import re
import statistics

PREFIX = re.compile(r"StageWorkerActor pid=(\d+)(?:, ip=([\d.]+))?")
PHASES = (
    "vision_forward",
    "vision_backward",
    "wait_features",
    "wait_fwd",
    "forward",
    "wait_bwd",
    "backward",
    "wait_sends",
    "apply",
)
# first match wins: a sample inside DeepSpeed's timer is a sync, wherever it was called
KINDS = (
    ("deepspeed timer sync", ("deepspeed/utils/timer.py",)),
    ("wait for activations", ("_receive_forward (",)),
    ("wait for sends", ("end_step (",)),
    ("wait for gradients", ("recv (ray_deepspeed_pipeline/p2p.py",)),
    ("send", ("send (ray_deepspeed_pipeline/p2p.py", "send_boundary (")),
    ("vision", ("_encode_images (", "_vision_backward (", "_features_for (")),
    ("forward", ("_forward (",)),
    ("backward", ("backward (",)),
    ("optimizer step", ("apply (", "engine.py:", "step (")),
    ("other rdsp", ("ray_deepspeed_pipeline/",)),
)


def phases(log: str, steps: int, window: int):
    """{stage: {phase: ms}} and {(pid, ip or None): (stage, rank)}."""
    records = collections.defaultdict(list)
    pids = {}
    decoder = json.JSONDecoder()
    with open(log, errors="replace") as f:
        for line in f:
            start = 0  # Ray can print two workers' lines as one
            while (i := line.find('{"rdsp_profile"', start)) >= 0:
                m = PREFIX.search(line, start, i)  # this record's own prefix, if any
                record, start = decoder.raw_decode(line, i)
                where = record.pop("rdsp_profile")
                if where.get("kind") != "step" or "stage" not in where:
                    continue
                key = (where["stage"], where["rank"])
                records[key].append(record)
                if m:
                    pids[(m.group(1), m.group(2))] = key
    per_stage = collections.defaultdict(list)
    for (stage, _), recs in sorted(records.items()):
        timed = recs[-steps:][-window:]
        names = {k for r in timed for k in r if k not in ("mem_gb", "peak_gb")}
        per_stage[stage].append({k: statistics.median(r.get(k, 0.0) for r in timed) for k in names})
    stages = {}
    for stage, ranks in sorted(per_stage.items()):
        names = {k for r in ranks for k in r}
        stages[stage] = {k: statistics.mean(r.get(k, 0.0) for r in ranks) for k in names}
    return stages, pids


def classify(raw: str) -> dict:
    """{kind: samples} of one py-spy raw file, the step thread's samples only."""
    kinds = collections.Counter()
    with open(raw, errors="replace") as f:
        for line in f:
            stack, _, count = line.rstrip("\n").rpartition(" ")
            if "ray_deepspeed_pipeline/stage_worker.py" not in stack:
                continue  # another thread, or the worker between commands
            for kind, marks in KINDS:
                if any(m in stack for m in marks):
                    kinds[kind] += int(count)
                    break
    return dict(kinds)


def _pid_key(pids: dict, pid: str, ip: str | None):
    if (pid, ip) in pids:
        return pids[(pid, ip)]
    matches = [v for (p, _), v in pids.items() if p == pid]
    return matches[0] if len(matches) == 1 else None


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("log")
    p.add_argument("spy", nargs="?")
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--window", type=int, default=7)
    p.add_argument("--rate", type=int, default=50)
    p.add_argument("--seconds", type=int, default=25)
    p.add_argument("--n1")
    p.add_argument("--n2")
    args = p.parse_args(argv)
    stages, pids = phases(args.log, args.steps, args.window)
    names = [k for k in PHASES if any(k in s for s in stages.values())]
    names += sorted({k for s in stages.values() for k in s} - set(names))
    print("ms per step, median of the window, mean over the stage's ranks")
    print("stage " + " ".join(f"{n:>15}" for n in names) + f" {'sum':>9}")
    for stage, s in stages.items():
        row = " ".join(f"{s.get(n, 0.0):15.0f}" for n in names)
        print(f"{stage:5} {row} {sum(s.values()):9.0f}")
    if not args.spy:
        return
    total = args.rate * args.seconds
    by_stage = collections.defaultdict(list)
    for raw in sorted(glob.glob(os.path.join(args.spy, "n[12]-*.txt"))):
        node, pid = os.path.basename(raw)[:-4].split("-")
        key = _pid_key(pids, pid, args.n1 if node == "n1" else args.n2)
        if key is not None:
            by_stage[key[0]].append(classify(raw))
    kinds = [k for k, _ in KINDS]
    print(f"\npy-spy: % of the step thread's samples ({total} per worker), mean over ranks")
    print("stage ranks " + " ".join(f"{k[:14]:>14}" for k in kinds) + f" {'between':>8}")
    for stage, ranks in sorted(by_stage.items()):
        share = {k: statistics.mean(r.get(k, 0) for r in ranks) / total * 100 for k in kinds}
        rest = 100 - sum(share.values())
        row = " ".join(f"{share[k]:14.1f}" for k in kinds)
        print(f"{stage:5} {len(ranks):5} {row} {rest:8.1f}")


if __name__ == "__main__":
    main()
