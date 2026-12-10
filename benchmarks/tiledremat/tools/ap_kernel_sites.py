# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
"""Count kernel-launching aten ops per Python call site in one AP forward_backward.

torch.profiler recorded no Python stacks in the worker, so this uses a TorchDispatchMode: every aten op in a watch list is
attributed to the innermost frames outside torch (found by walking the Python frames), including ops dispatched from the
autograd engine's threads (the mode propagates there). Run it for gc and for tiling and diff the sites.
  python ap_kernel_sites.py --model Qwen/Qwen3.5-4B --arm tiling --length 229376 --tile-forward --token-budget 8192 --out x.json
"""
import argparse
import collections
import json
import os

import ray
from transformers import AutoTokenizer

from arctic_platform.sft.eval import __main__ as ev
from arctic_platform.sft.eval import arms as eval_arms
from arctic_platform.sft.eval.packing import load_ultrachat_texts
from arctic_platform.sft.eval.packing import pack_exact_length

WATCH = {"copy_", "_to_copy", "clone", "cat", "add_", "add", "mul", "mul_", "sub", "sub_", "div", "div_", "neg", "sum",
         "mean", "zero_", "zeros_like", "fill_", "index_put_", "index_add_", "where", "pow", "rsqrt", "exp", "sigmoid",
         "silu", "softplus", "to", "contiguous", "new_zeros", "masked_fill_", "narrow"}


def _dispatch_sites(self, batch, keep):
    import sys

    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    class Counter(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.ops = collections.Counter()
            self.sites = collections.Counter()

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            name = func.overloadpacket.__name__
            self.ops[name] += 1
            if name in WATCH:
                frame = sys._getframe(1)
                frames = []
                while frame is not None and len(frames) < keep:
                    filename = frame.f_code.co_filename
                    if "/torch/" not in filename and "site-packages/torch" not in filename:
                        short = filename.split("site-packages/")[-1]
                        frames.append(f"{short}:{frame.f_lineno} {frame.f_code.co_name}")
                    frame = frame.f_back
                self.sites[(name, " <- ".join(frames) if frames else "(no python frame outside torch)")] += 1
            return func(*args, **(kwargs or {}))

    torch.cuda.synchronize()
    counter = Counter()
    with counter:
        self.forward_backward(batch)
        torch.cuda.synchronize()
    return {"ops": dict(counter.ops), "sites": [[n, s, c] for (n, s), c in counter.sites.most_common(400)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", required=True, choices=["gc", "offload", "tiling", "tiling_offload"])
    ap.add_argument("--length", type=int, required=True)
    ap.add_argument("--tile-forward", action="store_true")
    ap.add_argument("--token-budget", type=int, default=None)
    ap.add_argument("--keep", type=int, default=3, help="innermost non-torch frames used as the site key")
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
    w = ev._build_worker(args.model, args.arm)
    ray.get(w.forward_backward.remote(batch))  # warmup
    ray.get(w.step.remote())
    res = ray.get(w.__ray_call__.remote(_dispatch_sites, batch, args.keep))
    ray.get(w.step.remote())
    json.dump({"model": args.model, "arm": args.arm, "length": args.length, "tile_forward": args.tile_forward,
               "token_budget": eval_arms.TILED_REMAT_TOKEN_BUDGET, **res}, open(args.out, "w"), indent=1)
    watched = sum(c for _, _, c in res["sites"])
    print("KERNEL_SITES_DONE", args.arm, "ops", sum(res["ops"].values()), "watched_sites_ops", watched, flush=True)
    for name, site, count in res["sites"][:12]:
        print(f"  {count:8d}  {name:12s} {site}", flush=True)
    ray.kill(w)


if __name__ == "__main__":
    main()
