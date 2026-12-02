#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
# Qwen3.5-4B: 2 pipeline stages, each TP4; one row per microbatch, 64 microbatches a step.
# 8 GPUs of 32 GB. About 13.3 s a step on 8x RTX PRO 4500 (PCIe) with exported data.
# DATA: cord-v2 (default) or exported:<dir> (bench/common/runs.sh export).
# Extra arguments override the flags below.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
exec python "$ROOT/train_vl.py" \
    --model Qwen/Qwen3.5-4B --dataset "${DATA:-cord-v2}" --untie-embeddings \
    --stages 2 --cuts balanced \
    --stage 0:gpus=4,tp=4,zero=1,compile_vision=1 \
    --stage 1:gpus=4,tp=4,zero=1 \
    --rows 1 --microbatches 64 --seq 2048 --pad-multiple 128 \
    --steps 50 --lr 1e-5 --betas 0.9,0.95 --eps 1e-8 --weight-decay 0.0 \
    --grad-dtype fp32 --loss token-mean --liger \
    --prefetch --sharded-loss --drop-padding-mask --pad-per-microbatch \
    "$@"
