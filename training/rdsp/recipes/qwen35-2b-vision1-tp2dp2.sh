#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
# Qwen3.5-2B: the vision encoder alone on 1 GPU, the language model TP2 x DP2 on 4.
# 5 GPUs of 32 GB. About 8.3 s a step on RTX PRO 4500 (PCIe) with exported data.
# DATA: cord-v2 (default) or exported:<dir> (bench/common/runs.sh export).
# Extra arguments override the flags below.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
exec python "$ROOT/train_vl.py" \
    --model Qwen/Qwen3.5-2B --dataset "${DATA:-cord-v2}" \
    --stages 2 --cuts 0 \
    --stage 0:gpus=1,zero=1,compile=1 \
    --stage 1:gpus=4,tp=2,zero=1 \
    --rows 2 --microbatches 32 --seq 2048 --pad-multiple 128 \
    --steps 50 --lr 1e-5 --betas 0.9,0.95 --eps 1e-8 --weight-decay 0.0 \
    --grad-dtype fp32 --loss microbatch-mean --liger \
    --prefetch --sharded-loss --drop-padding-mask --pad-per-microbatch \
    "$@"
