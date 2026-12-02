#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
# Qwen3.5-35B-A3B (mixture of experts): the vision encoder on a 4-GPU stage, then 6 language
# stages of 2 GPUs that recompute every layer; the experts run in Liger's fused kernel
# (--moe-experts hf for Hugging Face's). The cuts come from timing every stage for a few
# steps first. 16 GPUs of 80 GB on two nodes: start the cluster with rdsp setup, then run
# this on the first node.
# About 5.4 s a step on 16 H100 (two nodes, EFA between them) with exported data.
# DATA: cord-v2 (default) or exported:<dir> (bench/compare/prepare.sh).
# Extra arguments override the flags below.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
# Liger compiles its expert kernel on the first step: let the stages wait for each other longer
export RDSP_P2P_TIMEOUT_S=${RDSP_P2P_TIMEOUT_S:-900}
exec python "$ROOT/train_vl.py" \
    --model Qwen/Qwen3.5-35B-A3B --dataset "${DATA:-cord-v2}" \
    --stages 7 --cuts 0,measured \
    --stage 0:gpus=4,zero=1 \
    --stage 1:gpus=2,zero=1,recompute=1 --stage 2:gpus=2,zero=1,recompute=1 \
    --stage 3:gpus=2,zero=1,recompute=1 --stage 4:gpus=2,zero=1,recompute=1 \
    --stage 5:gpus=2,zero=1,recompute=1 --stage 6:gpus=2,zero=1,recompute=1 \
    --rows 4 --microbatches 32 --seq 2048 --pad-multiple 0 \
    --steps 50 --lr 1e-5 --betas 0.9,0.95 --eps 1e-8 --weight-decay 0.0 \
    --grad-dtype bf16 --master-dtype remainder --fused-adam --optimizer-group-numel 250000000 \
    --loss token-mean --liger --moe-experts liger --prefetch --sharded-loss --drop-padding-mask \
    "$@"
