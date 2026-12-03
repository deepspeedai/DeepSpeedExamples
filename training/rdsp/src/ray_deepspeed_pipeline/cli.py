# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""The rdsp command.

    rdsp setup [--head | --join ADDRESS]    start a Ray cluster on this node, or join one
    rdsp nodes                              the cluster's nodes and GPUs
    rdsp train MODEL [options]              train a Hugging Face model on every GPU
    rdsp train MODEL --cpu                  the same on this machine's CPU
    rdsp train MODEL [options] -- FLAGS     FLAGS go to the training script as they are

rdsp train decides the parallelism it is not given. Tensor parallelism (-tp) is 1 unless set.
Pipeline stages (-pp) are the fewest whose share of the model fits in half a device's memory,
with each stage inside one node; the remaining devices become data-parallel copies (-dp) of
every stage. Run without a model on a terminal, it asks for one.
"""

import argparse
import os
import shlex
import shutil
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]  # train.py and train_vl.py sit at the repo root

# training state per parameter, in bytes: what every copy of a stage holds, and what ZeRO-1
# splits over its copies. GPU: bf16 weights and fp32 gradients, then fp32 master weights and
# Adam's two moments. CPU: fp32 weights, gradients and moments, no ZeRO.
GPU_BYTES = (6.0, 12.0)
CPU_BYTES = (16.0, 0.0)
MEMORY_SHARE = 0.5  # the rest of a device's memory for activations, buffers and the runtime
CPU_WORKERS = 2  # processes on a CPU run: more of them share the same cores
# GPU memory when the driver cannot see a GPU, by Ray's accelerator_type
GPU_GIB = {"H100": 80, "H200": 141, "A100": 80, "L40S": 48, "L4": 24, "A10G": 24}


@dataclass
class Parallelism:
    pp: int
    tp: int
    dp: int
    recompute: bool
    gib: float | None  # training state per device
    why: str


def choose_parallelism(
    devices_per_node: list[int],
    params: float | None,
    device_gib: float,
    *,
    pp: int | None = None,
    tp: int = 1,
    dp: int | None = None,
    state_bytes: tuple[float, float] = GPU_BYTES,
    shared_memory: bool = False,
) -> Parallelism:
    """pp x tp x dp over every device. shared_memory: the devices share device_gib (CPU
    processes on one machine) instead of having that much each."""
    total, node = sum(devices_per_node), min(devices_per_node)
    if tp < 1 or node % tp:
        raise SystemExit(f"-tp {tp} must divide the {node} devices of a node")
    fixed, split = state_bytes
    # half a device's memory; CPU processes split half the machine's
    budget = MEMORY_SHARE * device_gib / (total if shared_memory else 1)

    def gib(p, d):
        return params * (fixed + split / d) / (p * tp) / 2**30 if params else None

    unit = "process" if shared_memory else "device"
    if pp is not None or dp is not None:
        pp = pp or total // (tp * dp)
        dp = dp or total // (tp * pp)
        if pp * tp * dp != total:
            raise SystemExit(
                f"-pp {pp} x -tp {tp} x -dp {dp} = {pp * tp * dp}, not {total} devices"
            )
        why = "as given"
    else:
        # a stage of tp x dp devices inside one node; widest first, so the fewest stages
        copies = [d for d in range(node // tp, 0, -1) if node % (tp * d) == 0]
        fitting = [d for d in copies if params is None or gib(total // (tp * d), d) <= budget]
        dp = (fitting or copies[-1:])[0]
        pp = total // (tp * dp)
        if params is None:
            why = "model size unknown: one stage per node"
            pp, dp = len(devices_per_node), node // tp
        elif fitting:
            why = f"the fewest stages that fit {budget:.0f} GiB a {unit}"
        else:
            why = f"does not fit {budget:.0f} GiB a {unit} even at {pp} stages: add devices"
    state = gib(pp, dp)
    recompute = state is not None and state > 0.6 * budget  # little room left for activations
    return Parallelism(pp, tp, dp, recompute, state, why)


def layout_flags(par: Parallelism, batch: int, cpu: bool, cuts: str = "balanced") -> list[str]:
    """train_vl.py / train.py flags: equal stages, one row per data-parallel copy per
    microbatch, at least two microbatches per stage so the pipeline fills. A stage's GPUs (on
    the CPU, its processes) are its copies times tp; GPU stages split the optimizer (ZeRO-1)."""
    flags = ["--stages", str(par.pp), "--cuts", cuts]
    keys = f"{'procs' if cpu else 'gpus'}={par.tp * par.dp}"
    keys += f",tp={par.tp}" * (par.tp > 1) + ",zero=1" * (not cpu) + ",recompute=1" * par.recompute
    for s in range(par.pp):
        flags += ["--stage", f"{s}:{keys}"]
    microbatches = max(batch // par.dp, 2 * par.pp)
    return flags + ["--rows", str(par.dp), "--microbatches", str(microbatches)]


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


def system_gib() -> float:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30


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


def show(command: list[str], env: dict) -> str:
    prefix = " ".join(f"{k}={v}" for k, v in env.items())
    return (prefix + " " if prefix else "") + " ".join(shlex.quote(c) for c in command)


# -- commands ------------------------------------------------------------------------------


def token_path() -> Path:
    """Where Ray keeps a node's cluster token (its token authentication)."""
    return Path(os.environ.get("RAY_AUTH_TOKEN_PATH") or Path.home() / ".ray" / "auth_token")


def cluster_token() -> str | None:
    """The token a cluster started on this node requires of other nodes, or None if Ray's
    token authentication is off."""
    if os.environ.get("RAY_AUTH_MODE", "").lower() == "disabled":
        return None
    if os.environ.get("RAY_AUTH_TOKEN"):
        return os.environ["RAY_AUTH_TOKEN"]
    path = token_path()
    return path.read_text().strip() if path.exists() else None


def save_token(token: str) -> bool:
    """Keep the cluster's token on this node, so its later Ray drivers (rdsp train) present it
    too. False if the node already holds a different one, which stays."""
    path = token_path()
    if path.exists():
        return path.read_text().strip() == token
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(token)
    path.chmod(0o600)
    return True


def join_command(port: int) -> str:
    """What every other node runs to join the cluster just started here."""
    token = cluster_token()
    return f"rdsp setup --join {node_ip()}:{port}" + (f" --token {token}" if token else "")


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
        if join and args.token is None:
            args.token = ask("The cluster's token (printed by its first node; empty if none)", "")
    token = None if head else (args.token or None)
    command = [ray_cli, "start", "--disable-usage-stats", f"--num-gpus={gpus}"]
    if head:
        command += ["--head", f"--port={args.port}"]
    else:
        command += [f"--address={join if ':' in join else f'{join}:{args.port}'}"]
    print(f"$ {show(command, {'RAY_AUTH_TOKEN': '<token>'} if token else {})}")
    if args.dry_run:
        return 0
    env = {**os.environ, "RAY_AUTH_TOKEN": token} if token else None
    if subprocess.run(command, env=env).returncode != 0:
        if not head:
            print(
                "could not join: check the address, and if the cluster uses token "
                "authentication, pass the --token its first node printed",
                file=sys.stderr,
            )
        return 1
    if token and not save_token(token):
        print(f"note: {token_path()} holds another cluster's token and was left as it is")
    if head:
        print(f"\nOn every other node:\n  {join_command(args.port)}")
        if cluster_token():
            print("The token lets a machine join this cluster: share it only with your nodes.")
    print("Then: rdsp nodes   to check, and   rdsp train MODEL   to train.")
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


def plan(args, devices_per_node: list[int], device_gib: float) -> tuple[list[str], dict, str]:
    """(command, environment, summary) for rdsp train."""
    vision, tied, params = model_info(args.model)
    if args.cpu and vision:
        raise SystemExit("CPU runs train text models; vision-language models need NVIDIA GPUs")
    par = choose_parallelism(
        devices_per_node,
        params,
        device_gib,
        pp=args.pipeline_parallel_size,
        tp=args.tensor_parallel_size,
        dp=args.data_parallel_size,
        state_bytes=CPU_BYTES if args.cpu else GPU_BYTES,
        shared_memory=args.cpu,
    )
    devices = sum(devices_per_node)
    batch = args.batch_size or (2 if args.cpu else 8) * devices
    seq = args.seq_len or (128 if args.cpu else 2048)
    script = REPO / ("train_vl.py" if vision else "train.py")
    if not script.exists():
        raise SystemExit(f"{script.name} not found: rdsp train runs from a checkout of the repo")
    command = [sys.executable, str(script), "--model", args.model]
    command += ["--dataset" if vision else "--data", args.data or default_data(vision, args.cpu)]
    command += ["--steps", str(args.steps), "--seq", str(seq), "--lr", str(args.lr)]
    if not vision:
        command += ["--dtype", "fp32" if args.cpu else "bf16"]
    # --tune: time the stages first and re-cut by the times; a vision-language model's
    # vision encoder also gets a stage of its own, sized by them (train_vl.py --cuts auto)
    cuts = ("auto" if vision else "measured") if args.tune and par.pp > 1 else "balanced"
    command += layout_flags(par, batch, cpu=args.cpu, cuts=cuts)
    if vision and tied and par.pp > 1:
        command.append("--untie-embeddings")  # the tied pair would land on two stages
    env = {}
    if args.cpu:  # a private Ray on DeepSpeed's CPU backend; each process gets its share of the
        # cores (Ray otherwise gives an actor one thread)
        threads = os.environ.get("OMP_NUM_THREADS") or max(1, (os.cpu_count() or 1) // devices)
        env = {"RAY_ADDRESS": "local", "DS_ACCELERATOR": "cpu", "OMP_NUM_THREADS": str(threads)}
    size = f"{params / 1e9:.2f}B parameters" if params else "size unknown"
    unit = "process" if args.cpu else "GPU"
    state = f", about {par.gib:.1f} GiB of training state a {unit}" if par.gib else ""
    tuning = {
        "auto": "\nTuning: time equal stages, give the vision encoder a stage sized by the times, "
        "re-cut the decoder",
        "measured": "\nTuning: time the stages, then re-cut by the times",
    }.get(cuts, "\nTuning: one stage, nothing to tune" if args.tune else "")
    summary = (
        f"Model: {args.model} ({size}, {'vision-language' if vision else 'text'})\n"
        f"Parallelism: pp={par.pp} tp={par.tp} dp={par.dp} ({par.why}{state}"
        f"{', recompute' * par.recompute}){tuning}"
    )
    return command + list(args.extra), env, summary


def default_data(vision: bool, cpu: bool) -> str:
    return "synthetic" if cpu else ("cord-v2" if vision else "wikitext")


def train(args) -> int:
    found = None if args.cpu else cluster_nodes(args.address)
    if found:
        gpus = [g for g in (int(n["Resources"].get("GPU", 0)) for n in found) if g > 0]
        where, device_gib = f"{sum(gpus)} GPUs on {len(gpus)} node(s)", node_gpu_gib(found)
    else:
        count, device_gib = (0, None) if args.cpu else local_gpus()
        gpus = [count] if count else []
        where = f"{count} GPUs on this machine"
    if not gpus and not args.cpu:
        print("No NVIDIA GPUs here or in a Ray cluster.")
        if not interactive() or not ask("Train on this machine's CPU? (y/n)", "y").startswith("y"):
            print("rdsp train MODEL --cpu trains on this machine's CPU", file=sys.stderr)
            return 1
        args.cpu = True
    if args.cpu:
        gpus = [args.devices or CPU_WORKERS]
        device_gib = system_gib()
        where = (
            f"{gpus[0]} worker processes on this machine's CPU "
            f"({os.cpu_count()} cores and {device_gib:.0f} GiB of memory, shared)"
        )
    elif args.devices:
        if args.devices > sum(gpus):
            raise SystemExit(f"--devices {args.devices}: only {sum(gpus)} GPUs found")
        gpus = trim(gpus, args.devices)
        where = f"{args.devices} of {where}"
    if args.model is None:
        args.model = ask("Model (a Hugging Face id)", "HuggingFaceTB/SmolLM2-135M")
    device_gib = local_gpus()[1] or device_gib or 80.0 if not args.cpu else device_gib
    command, env, summary = plan(args, gpus, device_gib)
    print(f"Devices: {where}" + ("" if args.cpu else f", {device_gib:.0f} GiB each"))
    print(f"{summary}\n\n{show(command, env)}\n", flush=True)
    if args.dry_run:
        return 0
    if interactive() and not args.yes and not ask("Run it?", "Y").lower().startswith("y"):
        return 0
    run_env = {**os.environ, **env}
    if found:
        run_env.setdefault("RAY_ADDRESS", args.address or "auto")
    return subprocess.run(command, env=run_env, cwd=REPO).returncode


def trim(devices_per_node: list[int], wanted: int) -> list[int]:
    """The first nodes' devices, up to wanted in all."""
    out = []
    for n in devices_per_node:
        take = min(n, wanted - sum(out))
        if take:
            out.append(take)
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rdsp", description="Pipeline-parallel training on Ray.")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("setup", help="start or join a Ray cluster on this node")
    s.add_argument("--head", action="store_true", help="start a new cluster here")
    s.add_argument("--join", metavar="ADDRESS", help="join the cluster at host[:port]")
    s.add_argument("--token", help="the cluster's token, when it uses Ray's token authentication")
    s.add_argument("--port", type=int, default=6379)
    s.add_argument("--dry-run", action="store_true", help="print the command only")
    s.set_defaults(func=setup)

    n = sub.add_parser("nodes", help="list the cluster's nodes and GPUs")
    n.add_argument("--address", help="Ray cluster address (default: the running one)")
    n.set_defaults(func=nodes)

    t = sub.add_parser("train", help="train a Hugging Face model")
    t.add_argument("model", nargs="?", help="Hugging Face model id")
    t.add_argument("--data", help="cord-v2, wikitext, synthetic or exported:DIR")
    t.add_argument("-pp", "--pipeline-parallel-size", type=int, metavar="N", help="stages")
    t.add_argument("-tp", "--tensor-parallel-size", type=int, default=1, metavar="N")
    t.add_argument("-dp", "--data-parallel-size", type=int, metavar="N", help="copies of a stage")
    t.add_argument("--devices", type=int, help="GPUs to use (default all), or CPU processes")
    t.add_argument("--cpu", action="store_true", help="train on this machine's CPU")
    t.add_argument(
        "--tune",
        action="store_true",
        help="time the stages for a few steps first and re-cut by the times; a vision-language "
        "model's vision encoder also gets its own stage, sized by them",
    )
    t.add_argument("--steps", type=int, default=50)
    t.add_argument("--batch-size", type=int, help="rows a step (default 8 a GPU, 2 a CPU process)")
    t.add_argument("--seq-len", type=int, help="tokens a row (default 2048, 128 on CPU)")
    t.add_argument("--lr", type=float, default=1e-5)
    t.add_argument("--address", help="Ray cluster address (default: the running one)")
    t.add_argument("-y", "--yes", action="store_true", help="run without asking")
    t.add_argument("--dry-run", action="store_true", help="print the command only")
    t.set_defaults(func=train)
    return p


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = argv[argv.index("--") + 1 :] if "--" in argv else []  # for the training script
    args = build_parser().parse_args(argv[: len(argv) - len(extra) - bool(extra or "--" in argv)])
    args.extra = extra
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
