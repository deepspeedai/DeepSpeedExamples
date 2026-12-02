# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""The rdsp command.

    rdsp setup                     start a Ray cluster on this node, or join one (asks which)
    rdsp setup --head | --join ADDRESS
    rdsp nodes                     the cluster's nodes and GPUs
    rdsp train                     asks for the model and data, picks a layout, runs it
    rdsp train --model Qwen/Qwen3.5-9B [--dataset cord-v2] [--steps 50] [-- train_vl.py flags]

Every question has a flag, so scripts can run each command without a terminal.
"""

import argparse
import os
import shlex
import shutil
import socket
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]  # train.py and train_vl.py sit at the repo root

# what every train_vl.py run uses unless the extra flags say otherwise: the benchmarks' settings
VISION_FLAGS = (
    "--seq 2048 --pad-multiple 0 --lr 1e-5 --betas 0.9,0.95 --eps 1e-8 --weight-decay 0.0 "
    "--grad-dtype bf16 --master-dtype remainder --fused-adam --optimizer-group-numel 250000000 "
    "--loss token-mean --liger --prefetch --sharded-loss --drop-padding-mask"
).split()
TEXT_FLAGS = ["--seq", "2048", "--zero", "1"]
# a CPU run, for trying rdsp out without GPUs: a small text model on two one-process stages
CPU_MODEL = "HuggingFaceTB/SmolLM2-135M"
CPU_FLAGS = "--stages 2 --stage 0:gpus=1 --stage 1:gpus=1 --rows 1 --microbatches 4 --seq 128 \
--dtype fp32".split()
# its own Ray, started by the training script, so DeepSpeed's CPU setting reaches every worker
CPU_ENV = {"RAY_ADDRESS": "local", "DS_ACCELERATOR": "cpu"}

# GPU memory when the driver cannot see a GPU, by Ray's accelerator_type
GPU_GIB = {"H100": 80, "H200": 141, "A100": 80, "L40S": 48, "L4": 24, "A10G": 24}


@dataclass
class Layout:
    """A pipeline layout as train_vl.py / train.py flags, and why it was chosen."""

    flags: list[str]
    why: str
    env: dict = field(default_factory=dict)


def _stages(first: int, count: int, gpus: int, extra: str = "") -> list[str]:
    return [
        f
        for s in range(first, first + count)
        for f in ("--stage", f"{s}:gpus={gpus},tp=1,zero=1{',' + extra if extra else ''}")
    ]


# the layouts behind the published results (docs/BENCHMARK_RESULTS.md), by model and GPU count
PRESETS = {
    ("Qwen3.5-35B-A3B", 16): Layout(
        ["--stages", "7", "--cuts", "0,measured", "--stage", "0:gpus=4,tp=1,zero=1"]
        + _stages(1, 6, 2, "recompute=1")
        + ["--rows", "4", "--microbatches", "32", "--moe-experts", "liger"],
        "the published 35B-A3B layout: vision encoder on 4 GPUs, 6 language stages of 2",
        {"RDSP_P2P_TIMEOUT_S": "900"},  # Liger compiles its expert kernel on the first step
    ),
    ("Qwen3.5-27B", 16): Layout(
        ["--stages", "8", "--cuts", "0,measured", "--stage", "0:gpus=2,tp=1,zero=1"]
        + _stages(1, 7, 2, "recompute=1")
        + ["--rows", "2", "--microbatches", "64"],
        "the published 27B layout: vision encoder on 2 GPUs, 7 language stages of 2",
    ),
    ("Qwen3.5-9B", 16): Layout(
        ["--stages", "7", "--cuts", "0,measured", "--stage", "0:gpus=4,tp=1,zero=1"]
        + _stages(1, 6, 2)
        + ["--rows", "4", "--microbatches", "32"],
        "the published 9B layout: vision encoder on 4 GPUs, 6 language stages of 2",
    ),
}


def auto_layout(
    gpus_per_node: list[int], params: float | None, gpu_gib: float, batch: int | None = None
) -> Layout:
    """Equal stages, each inside one node, as few as fit in memory (the fewer the stages, the
    less time the pipeline spends filling and draining). A stage of w GPUs holds per GPU about
    4 + 10 / w bytes per parameter of its share of the model: bf16 weights and gradients,
    the master remainder and Adam's moments split over its w copies (ZeRO-1). Each GPU gets one
    row per microbatch; batch: rows per step (default 8 per GPU)."""
    total, node = sum(gpus_per_node), min(gpus_per_node)
    widths = [w for w in range(node, 0, -1) if node % w == 0 and total // w >= 2]
    if not widths:  # one GPU: a single stage
        widths = [1]
    budget = 0.5 * gpu_gib * 2**30  # the other half for activations, NCCL and the CUDA context
    width = widths[-1]
    for w in widths:
        if params is None or params * (4 * w + 10) / total <= budget:
            width = w
            break
    stages = max(total // width, 1)
    per_gpu = params * (4 * width + 10) / total / 2**30 if params else None
    recompute = per_gpu is not None and per_gpu > 0.3 * gpu_gib
    rows = width
    microbatches = max((batch or 8 * total) // rows, 2 * stages)
    flags = ["--stages", str(stages), "--cuts", "balanced"]
    flags += _stages(0, stages, width, "recompute=1" if recompute else "")
    flags += ["--rows", str(rows), "--microbatches", str(microbatches)]
    notes = [f"{params / 1e9:.1f}B parameters, about {per_gpu:.0f} GiB a GPU"] if params else []
    notes += ["recompute"] * recompute
    notes += ["may not fit: add GPUs"] * (per_gpu is not None and per_gpu * 2**30 > budget)
    plural = "s" * (stages > 1), "s" * (width > 1)
    why = f"{stages} stage{plural[0]} of {width} GPU{plural[1]}"
    return Layout(flags, why + (f" ({', '.join(notes)})" if notes else " (model size unknown)"))


# -- environment ---------------------------------------------------------------------------


def local_gpus() -> tuple[int, float | None]:
    """(GPUs on this machine, GiB of the first one); (0, None) without CUDA."""
    try:
        import torch
    except ImportError:
        return 0, None
    if not torch.cuda.is_available():
        return 0, None
    return torch.cuda.device_count(), torch.cuda.get_device_properties(0).total_memory / 2**30


def check_environment() -> list[tuple[str, bool, str]]:
    """(name, ok, detail) for what a node needs."""
    out = [("python", sys.version_info >= (3, 12), sys.version.split()[0])]
    for module in ("torch", "deepspeed", "ray", "transformers"):
        try:
            mod = __import__(module)
            out.append((module, True, getattr(mod, "__version__", "")))
        except Exception as e:  # deepspeed raises more than ImportError without CUDA
            out.append((module, False, f"{type(e).__name__}: {e}"[:70]))
    gpus, gib = local_gpus()
    out.append(("GPUs", gpus > 0, f"{gpus} x {gib:.0f} GiB" if gpus else "none visible"))
    return out


def node_ip() -> str:
    """This machine's address on the network it would reach others through."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1))  # no packet is sent
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def cluster_nodes(address: str | None) -> list[dict] | None:
    """Alive nodes of the running Ray cluster, or None if there is none."""
    import ray

    try:
        ray.init(address=address or "auto", logging_level="ERROR", log_to_driver=False)
    except (ConnectionError, RuntimeError):
        return None
    try:
        return [n for n in ray.nodes() if n["Alive"]]
    finally:
        ray.shutdown()


def node_gpu_gib(nodes: list[dict]) -> float | None:
    for node in nodes:
        for key in node["Resources"]:
            if key.startswith("accelerator_type:"):
                return GPU_GIB.get(key.split(":", 1)[1])
    return None


def model_info(model: str) -> tuple[bool, bool, float | None]:
    """(has a vision encoder, ties its embeddings, parameters or None) from the Hub."""
    import transformers

    config = transformers.AutoConfig.from_pretrained(model)
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    params = None
    try:
        import huggingface_hub

        params = huggingface_hub.HfApi().model_info(model).safetensors.total
    except Exception:
        pass
    vision = getattr(config, "vision_config", None) is not None
    return vision, bool(getattr(text, "tie_word_embeddings", False)), params


# -- prompts -------------------------------------------------------------------------------


def interactive() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def ask(question: str, default: str) -> str:
    if not interactive():
        return default
    answer = input(f"{question} [{default}]: ").strip()
    return answer or default


def confirm(question: str) -> bool:
    return not interactive() or ask(question, "Y").lower().startswith("y")


def show(command: list[str], env: dict) -> str:
    prefix = " ".join(f"{k}={v}" for k, v in env.items())
    return (prefix + " " if prefix else "") + " ".join(shlex.quote(c) for c in command)


# -- commands ------------------------------------------------------------------------------


def setup(args) -> int:
    for name, ok, detail in check_environment():
        print(f"  {'ok ' if ok else 'MISSING'} {name:<13} {detail}")
    beside = Path(sys.executable).parent / "ray"  # this environment's, if it is not on PATH
    ray_cli = shutil.which("ray") or (str(beside) if beside.exists() else None)
    if ray_cli is None:
        print("ray is not installed: run install.sh first", file=sys.stderr)
        return 1
    gpus, _ = local_gpus()
    head, join = args.head, args.join
    if not head and not join:
        choice = ask("Start a new cluster on this node, or join one? (start/join)", "start")
        head = choice.startswith("s")
        join = None if head else ask("Address of the cluster's first node (host:port)", "")
        if not head and not join:
            print("an address is needed to join", file=sys.stderr)
            return 1
    command = [ray_cli, "start", "--disable-usage-stats", f"--num-gpus={gpus}"]
    if head:
        command += ["--head", f"--port={args.port}"]
    else:
        command += [f"--address={join if ':' in join else f'{join}:{args.port}'}"]
    print(f"$ {show(command, {})}")
    if args.dry_run:
        return 0
    subprocess.run(command, check=True)
    if head:
        print(f"\nOn every other node:\n  rdsp setup --join {node_ip()}:{args.port}")
    print("Then: rdsp nodes   to check, and   rdsp train   to train.")
    return 0


def nodes(args) -> int:
    found = cluster_nodes(args.address)
    if found is None:
        print("no Ray cluster running: run rdsp setup", file=sys.stderr)
        return 1
    for node in found:
        resources = node["Resources"]
        kinds = [k.split(":", 1)[1] for k in resources if k.startswith("accelerator_type:")]
        kind = kinds[0] if kinds else ""
        print(f"  {node['NodeManagerAddress']:<16} {int(resources.get('GPU', 0))} GPUs  {kind}")
    total = sum(int(n["Resources"].get("GPU", 0)) for n in found)
    print(f"  {len(found)} node{'s' * (len(found) > 1)}, {total} GPUs")
    return 0


def plan(args, gpus_per_node: list[int], gpu_gib: float) -> tuple[list[str], dict, str]:
    """(command, environment, why) for rdsp train."""
    vision, tied, params = model_info(args.model)
    script = REPO / ("train_vl.py" if vision else "train.py")
    if not script.exists():
        raise SystemExit(f"{script.name} not found: rdsp train runs from a checkout of the repo")
    extra = list(args.extra)
    total = sum(gpus_per_node)
    name = args.model.rsplit("/", 1)[-1]
    if "--stages" in extra or "--stage" in extra:  # the user's own layout
        layout = Layout([], "your layout")
    elif args.batch is None and (name, total) in PRESETS and vision:
        layout = PRESETS[(name, total)]
    else:
        layout = auto_layout(gpus_per_node, params, gpu_gib, args.batch)
    command = [sys.executable, str(script), "--model", args.model, "--steps", str(args.steps)]
    if vision:
        command += ["--dataset", args.dataset] + VISION_FLAGS
        if tied and "--stages" not in extra and layout.flags[1:2] != ["1"]:
            command.append("--untie-embeddings")  # a tied pair would land on two stages
    else:
        command += ["--data", args.dataset] + TEXT_FLAGS
    return command + layout.flags + extra, dict(layout.env), layout.why


def plan_cpu(args) -> tuple[list[str], dict, str]:
    """(command, environment, why) for rdsp train --cpu."""
    vision, _, _ = model_info(args.model)
    if vision:
        raise SystemExit("CPU runs train text models; vision-language models need NVIDIA GPUs")
    data = "wikitext" if args.dataset == "cord-v2" else args.dataset
    command = [sys.executable, str(REPO / "train.py"), "--model", args.model, "--data", data]
    command += ["--steps", str(args.steps)] + CPU_FLAGS + list(args.extra)
    return command, dict(CPU_ENV), "2 stages of one CPU process each"


def train(args) -> int:
    found = None if args.cpu else cluster_nodes(args.address)
    if found:
        gpus_per_node = [int(n["Resources"].get("GPU", 0)) for n in found]
        gpus_per_node = [g for g in gpus_per_node if g > 0]
        where = f"{sum(gpus_per_node)} GPUs on {len(gpus_per_node)} node(s) of the Ray cluster"
    else:
        gpus_per_node = [0 if args.cpu else local_gpus()[0]]
        where = f"{gpus_per_node[0]} GPUs on this machine (no Ray cluster: rdsp starts one here)"
    cpu = args.cpu or not sum(gpus_per_node)
    if cpu and not args.cpu:
        print("No NVIDIA GPUs here or in a Ray cluster.")
        if not interactive() or not ask(
            "Train a small text model on this CPU? (slow) (y/n)", "y"
        ).startswith("y"):
            print(
                "rdsp trains on Linux nodes with NVIDIA GPUs (rdsp setup joins them); "
                "rdsp train --cpu tries it on this machine's CPU",
                file=sys.stderr,
            )
            return 1
    if cpu:
        where = "this machine's CPU"
    if args.model is None:
        args.model = ask("Model (a Hugging Face id)", CPU_MODEL if cpu else "Qwen/Qwen3.5-2B")
    if args.dataset is None:
        data = "synthetic" if cpu else "cord-v2"
        args.dataset = ask("Data (cord-v2, synthetic, exported:DIR; text: wikitext)", data)
    if interactive() and args.steps_asked:
        args.steps = int(ask("Training steps", str(5 if cpu else args.steps)))
    elif cpu and args.steps_asked:
        args.steps = 5
    if cpu:
        command, env, why = plan_cpu(args)
    else:
        gpu_gib = local_gpus()[1] or (node_gpu_gib(found) if found else None) or 80.0
        command, env, why = plan(args, gpus_per_node, gpu_gib)
    if args.dataset == "cord-v2" and "train.py" in command[1]:
        command[command.index("--data") + 1] = "wikitext"
    print(f"{where}\nLayout: {why}\n\n{show(command, env)}\n", flush=True)
    if args.dry_run or not confirm("Run it?"):
        return 0
    run_env = {**os.environ, **env}
    if found and not cpu:
        run_env.setdefault("RAY_ADDRESS", args.address or "auto")
    return subprocess.run(command, env=run_env, cwd=REPO).returncode


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rdsp", description="Pipeline-parallel training on Ray.")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("setup", help="start or join a Ray cluster on this node")
    s.add_argument("--head", action="store_true", help="start a new cluster here")
    s.add_argument("--join", metavar="ADDRESS", help="join the cluster at host[:port]")
    s.add_argument("--port", type=int, default=6379)
    s.add_argument("--dry-run", action="store_true", help="print the command only")
    s.set_defaults(func=setup)

    n = sub.add_parser("nodes", help="list the cluster's nodes and GPUs")
    n.add_argument("--address", help="Ray cluster address (default: the running one)")
    n.set_defaults(func=nodes)

    t = sub.add_parser("train", help="train on every GPU of the cluster")
    t.add_argument("--model", help="Hugging Face model id")
    t.add_argument("--dataset", help="cord-v2, synthetic or exported:DIR (text: wikitext)")
    t.add_argument("--steps", type=int, default=None, help="training steps (default 50)")
    t.add_argument("--batch", type=int, help="rows a step (default 8 per GPU)")
    t.add_argument("--address", help="Ray cluster address (default: the running one)")
    t.add_argument("--cpu", action="store_true", help="a small text model on this machine's CPU")
    t.add_argument("--dry-run", action="store_true", help="print the command only")
    t.add_argument("extra", nargs=argparse.REMAINDER, help="after --: training script flags")
    t.set_defaults(func=train)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "train":
        args.steps_asked = args.steps is None
        args.steps = 50 if args.steps is None else args.steps
        args.extra = [a for a in args.extra if a != "--"]
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
