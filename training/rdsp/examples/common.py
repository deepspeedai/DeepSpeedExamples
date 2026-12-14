# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""What the examples share that is not rdsp: the model, the training rows and the DeepSpeed
config. The rows and Liger's GPU kernels come from train_vl.py, the repository's full script."""

import sys
from pathlib import Path

import accelerate
import huggingface_hub
import torch
import transformers

import ray_deepspeed_pipeline as rdsp
from ray_deepspeed_pipeline.config import MASTER_WEIGHTS_KEY, OPTIMIZER_GROUP_NUMEL_KEY

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_vl import (  # noqa: E402
    apply_liger,
    cord_rows,
    drop_padding_mask,
    microbatches,
    sharded_loss_sum_liger,
    token_count,
)

SEQ = 2048  # tokens a row

# next-token loss averaged over the step's tokens, in Liger's kernel
LOSS = rdsp.TokenMeanLoss(sharded_loss_sum_liger, token_count)


def load(name):
    """The model as an empty skeleton, its checkpoint folder and its processor. Each stage reads
    only its own weights from the folder, so every node needs the checkpoint at the same path."""
    weights = huggingface_hub.snapshot_download(
        name, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"]
    )
    config = transformers.AutoConfig.from_pretrained(weights)
    with accelerate.init_empty_weights():
        model = transformers.AutoModelForImageTextToText.from_config(config, dtype=torch.bfloat16)
    apply_liger(model)  # Liger's fused RMSNorm, SwiGLU and expert kernels
    return model, weights, transformers.AutoProcessor.from_pretrained(weights)


def cord_v2(processor, rows):
    """Endless microbatches of `rows` CORD-v2 receipts padded to SEQ tokens: the receipt's image
    and its parse as JSON text, which the loss covers."""
    receipts = cord_rows(max_pixels=512 * 512, seed=0)
    for inputs, labels in microbatches(processor, rows, SEQ, receipts):
        # the padding sits at the end only, so causal attention needs no mask: a faster kernel
        yield drop_padding_mask(inputs), labels


def deepspeed_config(rows, microbatches, lr):
    """An ordinary DeepSpeed config: every stage builds its own engine and optimizer from it."""
    return {
        "train_batch_size": rows * microbatches,
        "gradient_accumulation_steps": microbatches,
        "bf16": {"enabled": True},
        "zero_optimization": {
            "stage": 1,
            "reduce_bucket_size": 50_000_000,
            "allgather_bucket_size": 50_000_000,
        },
        "optimizer": {
            "type": "AdamW",
            "params": {
                "lr": lr,
                "betas": [0.9, 0.95],
                "eps": 1e-8,
                "weight_decay": 0.0,
                "torch_adam": True,
                "fused": True,
            },
        },
        "gradient_clipping": 0.0,
        "steps_per_print": 10**9,
        # rdsp's keys: FP32 master weights kept as the BF16 weights plus a 16-bit remainder
        # (2 bytes a parameter, not 4), and the optimizer step 250M parameters at a time
        MASTER_WEIGHTS_KEY: "remainder",
        OPTIMIZER_GROUP_NUMEL_KEY: 250_000_000,
    }
