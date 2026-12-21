# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
"""Profile where one AP forward_backward spends GPU time, by kernel category, for the ac and tiling arms.

Port of the ap_memsnap_pr484head.py flow (PR-head harness: pack_exact_length, ev._build_worker). Runs one warmup step and
one unprofiled timed step, then one forward_backward under torch.profiler inside the worker. Reports per kernel category:
CUDA time and kernel count; plus GPU busy time (union of kernel intervals) against the wall time of the profiled call, so
CPU-side launch overhead shows up as idle GPU time.

  python ap_tiling_profile.py --model Qwen/Qwen3.5-4B --arm tiling --length 229376 [--tile-forward] --out x.json
"""
import argparse
import json
import os
import time

import ray
from transformers import AutoTokenizer

from arctic_platform.sft.eval import __main__ as ev
from arctic_platform.sft.eval import arms as eval_arms
from arctic_platform.sft.eval.packing import load_ultrachat_texts
from arctic_platform.sft.eval.packing import pack_exact_length

# First match wins; names are lower-cased CUDA kernel names.
CATEGORIES = [
    ("flash_attention", ("flash",)),
    ("gdn_core", ("gated_delta", "chunk_", "fused_recurrent", "recompute_w_u", "solve_tril", "wy_fast", "chunk_local_cumsum",
                  "merge_16x16", "fla")),
    ("causal_conv1d", ("causal_conv1d", "conv1d")),
    ("l2norm", ("l2norm", "l2_norm")),
    ("rmsnorm", ("rms_norm", "rmsnorm", "layer_norm", "layernorm")),
    ("swiglu", ("swiglu", "silu", "geglu")),
    ("cross_entropy", ("cross_entropy", "softmax", "logsumexp")),
    ("gemm", ("gemm", "cutlass", "xmma", "nvjet", "cublas", "sm90", "sm100")),
    ("copy_cat", ("memcpy", "memset", "copy", "cat", "catarray", "index", "gather", "scatter", "narrow")),
    ("reduce", ("reduce", "sum", "norm")),
    ("elementwise", ("elementwise", "vectorized", "unrolled")),
]


def _category(name):
    n = name.lower()
    for cat, keys in CATEGORIES:
        if any(k in n for k in keys):
            return cat
    return "other"


def _profile(self, batch, top, stacks):
    import torch
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], with_stack=stacks) as prof:
        t0 = time.perf_counter()
        out = self.forward_backward(batch)
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
    cats, intervals, names = {}, [], {}
    for e in prof.events():
        if e.device_type != DeviceType.CUDA:
            continue
        dur = e.time_range.end - e.time_range.start  # us
        c = cats.setdefault(_category(e.name), {"cuda_s": 0.0, "kernels": 0})
        c["cuda_s"] += dur / 1e6
        c["kernels"] += 1
        n = names.setdefault(e.name[:120], {"cuda_s": 0.0, "kernels": 0, "cat": _category(e.name)})
        n["cuda_s"] += dur / 1e6
        n["kernels"] += 1
        intervals.append((e.time_range.start, e.time_range.end))
    intervals.sort()
    busy, cur_s, cur_e = 0.0, None, None
    for s, e in intervals:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                busy += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        busy += cur_e - cur_s
    top_names = sorted(names.items(), key=lambda kv: -kv[1]["cuda_s"])[:top]
    sync_stacks = []
    if stacks:
        # Host syncs: scalar reads and device-to-host copies, grouped by the Python stack that issued them.
        keys = ("aten::_local_scalar_dense", "aten::item", "cudaStreamSynchronize", "cudaMemcpyAsync", "aten::tolist")
        for ev in prof.key_averages(group_by_stack_n=12):
            if ev.key in keys:
                sync_stacks.append({"op": ev.key, "count": ev.count, "cpu_s": ev.cpu_time_total / 1e6,
                                    "stack": list(ev.stack)})
        sync_stacks.sort(key=lambda r: -r["count"])
        sync_stacks = sync_stacks[:top]
    return {"sync_stacks": sync_stacks, "wall_s": wall, "gpu_busy_s": busy / 1e6, "categories": cats,
            "top_kernels": [{"name": k, **v} for k, v in top_names], "loss": out.get("avg_loss") if isinstance(out, dict) else None}


def _reset_peak(self):
    import torch

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()


def _read_peak(self):
    import torch

    torch.cuda.synchronize()
    return {"peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}


def _sync_sites(self, batch, top):
    """Count synchronizing CUDA calls in one forward_backward by the non-torch Python frames that issued them.

    torch.cuda.set_sync_debug_mode("warn") raises a UserWarning at each synchronizing call (.item(), .tolist(),
    device-to-host copies, ...). Every warning is recorded, including repeats from the same line, from any thread.
    """
    import collections
    import traceback
    import warnings

    import torch

    counts = collections.Counter()

    def hook(message, category, filename, lineno, file=None, line=None):
        frames = [f for f in traceback.extract_stack()[:-1]
                  if "/torch/" not in f.filename and "/warnings.py" not in f.filename and "threading.py" not in f.filename]
        key = tuple(f"{f.filename.split('site-packages/')[-1].split('/deepspeed/')[-1]}:{f.lineno} {f.name}" for f in frames[-5:])
        counts[key] += 1

    torch.cuda.synchronize()
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = hook
        torch.cuda.set_sync_debug_mode("warn")
        try:
            t0 = time.perf_counter()
            self.forward_backward(batch)
            torch.cuda.synchronize()
            wall = time.perf_counter() - t0
        finally:
            torch.cuda.set_sync_debug_mode("default")
    return {"wall_s": wall, "total_syncs": sum(counts.values()),
            "sites": [{"count": c, "stack": list(k)} for k, c in counts.most_common(top)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", required=True, choices=["gc", "offload", "tiling", "tiling_offload"])
    ap.add_argument("--length", type=int, required=True)
    ap.add_argument("--tile-forward", action="store_true")
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--token-budget", type=int, default=None, help="tiled_remat token budget (harness default 4096)")
    ap.add_argument("--stacks", action="store_true", help="record Python stacks and report host-sync call sites")
    ap.add_argument("--sync-sites", action="store_true", help="count synchronizing calls by call site (no profiler)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.tile_forward:
        eval_arms.TILED_REMAT_TILE_FORWARD = True
    if args.token_budget:
        eval_arms.TILED_REMAT_TOKEN_BUDGET = args.token_budget
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    batch = pack_exact_length(tok, load_ultrachat_texts(seed=42), args.length, pad_token_id=int(tok.pad_token_id))
    if os.environ.get("EVAL_LOSS") == "tiled":  # liger cannot fuse the loss (Olmo Hybrid, Granite); see eval_budget_wrapper.py
        batch["processing"] = {"loss_fn": "sft_ce", "config": {"logits_optimization": "memory"}}
    w = ev._build_worker(args.model, args.arm)
    timings = []
    for i in range(2):  # warmup, then one unprofiled timed step (its fwd_bwd also gives the peak GPU memory)
        ray.get(w.__ray_call__.remote(_reset_peak))
        t0 = time.perf_counter()
        ray.get(w.forward_backward.remote(batch))
        t1 = time.perf_counter()
        peak = ray.get(w.__ray_call__.remote(_read_peak))
        ray.get(w.step.remote())
        timings.append({"fwd_bwd_s": t1 - t0, "step_s": time.perf_counter() - t1, **peak})
    if args.sync_sites:
        sites = ray.get(w.__ray_call__.remote(_sync_sites, batch, args.top))
        ray.get(w.step.remote())
        json.dump({"model": args.model, "arm": args.arm, "length": args.length, "tile_forward": args.tile_forward,
                   "token_budget": eval_arms.TILED_REMAT_TOKEN_BUDGET, "unprofiled": timings[1], "sync": sites},
                  open(args.out, "w"), indent=1)
        print("SYNC_RESULT " + json.dumps({"arm": args.arm, "tile_forward": args.tile_forward,
                                           "token_budget": eval_arms.TILED_REMAT_TOKEN_BUDGET,
                                           "total_syncs": sites["total_syncs"], "wall_s": round(sites["wall_s"], 2)}),
              flush=True)
        for site in sites["sites"][:15]:
            print(f"SYNC_SITE {site['count']} " + " <- ".join(reversed(site["stack"])), flush=True)
        ray.kill(w)
        return
    prof = ray.get(w.__ray_call__.remote(_profile, batch, args.top, args.stacks))
    ray.get(w.step.remote())
    res = {"model": args.model, "arm": args.arm, "length": args.length, "tile_forward": args.tile_forward,
           "token_budget": eval_arms.TILED_REMAT_TOKEN_BUDGET, "stacks": args.stacks,
           "unprofiled": timings[1], "profiled": prof}
    json.dump(res, open(args.out, "w"), indent=1)
    cats = sorted(prof["categories"].items(), key=lambda kv: -kv[1]["cuda_s"])
    print("PROFILE_RESULT " + json.dumps({"arm": args.arm, "tile_forward": args.tile_forward, "length": args.length,
                                          "token_budget": eval_arms.TILED_REMAT_TOKEN_BUDGET, "stacks": args.stacks,
                                          "kernels": sum(v["kernels"] for v in prof["categories"].values()),
                                          "unprofiled_fwd_bwd_s": round(timings[1]["fwd_bwd_s"], 2),
                                          "unprofiled_step_s": round(timings[1]["step_s"], 2),
                                          "peak_allocated_gib": round(timings[1]["peak_allocated_gib"], 2),
                                          "peak_reserved_gib": round(timings[1]["peak_reserved_gib"], 2),
                                          "profiled_wall_s": round(prof["wall_s"], 2),
                                          "gpu_busy_s": round(prof["gpu_busy_s"], 2),
                                          "categories": {k: [round(v["cuda_s"], 2), v["kernels"]] for k, v in cats}}),
          flush=True)
    ray.kill(w)


if __name__ == "__main__":
    main()
