# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
"""CUDA memory snapshot of one AP training step at a fixed packed length, through the harness in the PR #484 head tree.

Port of ap_memsnap.py for ap_pr484_head_fix: uses that tree eval worker builder and packer. The rank 0 row of
pack_rank_rows is pack_exact_length, so the batch is the same packing. The PR-head worker config has no fp32_parity
option, so only parity-on runs are supported.

  python ap_memsnap_pr484head.py --model Qwen/Qwen3.5-4B --arm tiling --length 131072 [--tile-forward] --out /tmp/x.pickle
"""
import argparse
import json
import math
import os

import ray
from transformers import AutoTokenizer

from arctic_platform.sft.eval import __main__ as ev
from arctic_platform.sft.eval import arms as eval_arms
from arctic_platform.sft.eval.packing import load_ultrachat_texts
from arctic_platform.sft.eval.packing import pack_exact_length


def _start(_self):
    import torch
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.memory._record_memory_history(max_entries=int(os.environ.get("MEMSNAP_MAX_ENTRIES", 3_000_000)))


def _dump(_self, path):
    import torch
    torch.cuda.memory._dump_snapshot(path)
    torch.cuda.memory._record_memory_history(enabled=None)
    return torch.cuda.max_memory_allocated() // (1024 * 1024)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", required=True, choices=["gc", "tiling", "offload", "tiling_offload"])
    ap.add_argument("--length", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tile-forward", action="store_true", help="tiled_remat.tile_forward")
    args = ap.parse_args()
    if args.tile_forward:
        eval_arms.TILED_REMAT_TILE_FORWARD = True

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    texts = load_ultrachat_texts(seed=42, limit=4096)
    batch = pack_exact_length(tok, texts, args.length, pad_token_id=int(tok.pad_token_id))
    if os.environ.get("EVAL_LOSS") == "tiled":  # liger cannot fuse the loss (Olmo Hybrid, Granite); see eval_budget_wrapper.py
        batch["processing"] = {"loss_fn": "sft_ce", "config": {"logits_optimization": "memory"}}
    w = ev._build_worker(args.model, args.arm)
    losses = []
    for i in range(2):
        if i == 1:
            ray.get(w.__ray_call__.remote(_start))
        out = ray.get(w.forward_backward.remote(batch))
        ray.get(w.step.remote())
        losses.append(out.get("avg_loss"))
    peak = ray.get(w.__ray_call__.remote(_dump, args.out))
    finite = all(x is not None and math.isfinite(x) for x in losses)
    print("MEMSNAP_RESULT " + json.dumps({"model": args.model, "arm": args.arm, "length": args.length,
                                          "tile_forward": args.tile_forward, "peak_gpu_mib": peak,
                                          "loss": losses, "finite": finite, "snapshot": args.out}), flush=True)
    ray.kill(w)


if __name__ == "__main__":
    main()
