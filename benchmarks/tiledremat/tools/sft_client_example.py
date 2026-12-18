# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
"""Train on one packed long sequence through Arctic Platform's SFT client, with the settings the benchmarks use.

The same setup as the benchmark scripts, written as an ordinary Arctic Platform SFT job instead of the eval harness:
``ArcticSFTClient`` with its default on-prem backend (an in-process Ray server on this machine) and one training GPU,
ZeRO-2 with the optimizer offloaded to CPU, and the arm's activation-memory settings in ``ds_worker_config``. Packs
UltraChat to exactly ``--length`` tokens and runs ``--steps`` train steps, printing loss, grad norm and step time.

  python sft_client_example.py --model Qwen/Qwen3.5-4B --arm tiling_offload --length 229376 --steps 3
"""
import argparse
import tempfile
import time

from transformers import AutoTokenizer

from arctic_platform.client import ArcticSFTClientConfig
from arctic_platform.client import TrainingConfig
from arctic_platform.sft import ArcticSFTClient
from arctic_platform.sft.eval.packing import load_ultrachat_texts
from arctic_platform.sft.eval.packing import pack_exact_length

ARMS = ("ac", "tiling", "offload", "tiling_offload")


def _metric(value) -> float:
    """Metrics come back as a number or a one-element list."""
    return float(value[0] if isinstance(value, (list, tuple)) else value)


def ds_worker_config(arm: str, token_budget: int) -> dict:
    """Activation-memory settings per arm. Tiled MLP and liger are on in every arm, ac included."""
    config = {
        "attn_implementation": "flash_attention_3",
        "use_liger": True,
        "enable_gradient_checkpointing": True,  # per-layer activation checkpointing (ac)
        "tiled_mlp_token_chunk_size": 4096,  # ALST tiled MLP
    }
    if arm in ("tiling", "tiling_offload"):
        config["tiled_remat_token_budget"] = token_budget  # tiled rematerialization of the sequence mixer
        config["tiled_remat_tile_forward"] = True  # also tile the first, no-grad mixer forward
    if arm in ("offload", "tiling_offload"):
        config["ac_config"] = {"offload_config": {"enabled": True}}  # checkpoint offload to pinned host memory
    return config


def ds_config(lr: float) -> dict:
    """ZeRO-2 with the optimizer state on CPU (DeepSpeed CPU Adam), bf16, one packed row per step."""
    return {
        "train_micro_batch_size_per_gpu": 1,
        "train_batch_size": 1,
        "gradient_accumulation_steps": 1,
        "bf16": {"enabled": True},
        "data_types": {"grad_accum_dtype": "bf16"},
        "zero_optimization": {
            "stage": 2,
            "offload_optimizer": {"device": "cpu"},
            "offload_param": {"device": "none"},
        },
        "optimizer": {
            "type": "AdamW",
            "params": {"lr": lr, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--arm", choices=ARMS, default="tiling_offload")
    parser.add_argument("--length", type=int, default=229376, help="packed sequence length in tokens")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--token-budget", type=int, default=8192, help="tiled-remat tile budget (tiling arms)")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--checkpoint-dir", default=None, help="where the job keeps checkpoints (default: a temp dir)")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    # One packed row: UltraChat conversations concatenated, position_ids restarting at every document.
    batch = pack_exact_length(
        tokenizer, load_ultrachat_texts(seed=42), args.length, pad_token_id=int(tokenizer.pad_token_id)
    )

    with tempfile.TemporaryDirectory(prefix="tiledremat_ckpt_") as tmp:
        config = ArcticSFTClientConfig(
            model_name=args.model,
            training_gpus=1,
            training=TrainingConfig(
                checkpoint_path=args.checkpoint_dir or tmp,
                ds_config=ds_config(args.lr),
                ds_worker_config=ds_worker_config(args.arm, args.token_budget),
            ),
        )
        client = ArcticSFTClient(config)
        try:
            for step in range(args.steps):
                start = time.perf_counter()
                metrics = client.train_step(batch).get("metrics") or {}
                print(
                    f"step {step + 1}/{args.steps} {args.arm} length={args.length} loss={_metric(metrics['loss']):.4f}"
                    f" grad_norm={_metric(metrics.get('grad_norm', float('nan'))):.3f}"
                    f" step_s={time.perf_counter() - start:.1f}",
                    flush=True,
                )
        finally:
            client.shutdown()


if __name__ == "__main__":
    main()
