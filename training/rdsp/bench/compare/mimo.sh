#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
# Table 4: rdsp against MegatronMIMO on MIMO's own layouts. Usage: bash bench/mimo.sh <layout> <system>
#   layout   9b         Qwen3.5-9B: 8 vision GPUs + language DP8, 16 GPUs
#            27b        Qwen3.5-27B: 1 vision GPU + language TP4 x PP2, 9 GPUs
#            9b-10gpu   Qwen3.5-9B: 2 vision GPUs + language DP8, 10 GPUs
#   system   rdsp       from one node of the Ray cluster
#            mimo       on every node; MIMO_PIN=0 runs it unpinned
set -euo pipefail
case "${1:-}" in
  9b | 9b-10gpu) MODEL=Qwen3.5-9B ;;
  27b) MODEL=Qwen3.5-27B ;;
  *) sed -n 4,9p "$0"; exit 1 ;;
esac
. "$(dirname "$0")/lib/common.sh"
LOGS=$LOGS/mimo
DP8=tp=1,pp=1,dp=8,rank_offset=0

case "$1-${2:-}" in
  9b-rdsp)
    rdsp 9b-rdsp --stages 2 --cuts 0 --stage 0:gpus=8,tp=1,zero=1 --stage 1:gpus=8,tp=1,zero=1 \
      --rows 8 --microbatches 16 ;;
  9b-mimo) mimo 9b-mimo tp=1,pp=1,dp=8,rank_offset=8 $DP8 8 8 8 ;;
  27b-rdsp)
    rdsp 27b-rdsp --stages 3 --cuts 0,33 --stage 0:gpus=1,tp=1,zero=1 \
      --stage 1:gpus=4,tp=4,zero=1,recompute_blocks=1 --stage 2:gpus=4,tp=4,zero=1 \
      --rows 2 --microbatches 64 ;;
  27b-mimo) mimo 27b-mimo tp=1,pp=1,dp=1,rank_offset=8 tp=4,pp=2,dp=1,rank_offset=0 2 8 1 ;;
  9b-10gpu-rdsp)
    rdsp 9b-10gpu-rdsp --stages 2 --cuts 0 --stage 0:gpus=2,tp=1,zero=1 --stage 1:gpus=8,tp=1,zero=1 \
      --rows 8 --microbatches 16 ;;
  9b-10gpu-mimo) MIMO_PIN=${MIMO_PIN:-0} mimo 9b-10gpu-mimo tp=1,pp=1,dp=2,rank_offset=8 $DP8 8 8 2 ;;
  *) sed -n 4,9p "$0"; exit 1 ;;
esac
