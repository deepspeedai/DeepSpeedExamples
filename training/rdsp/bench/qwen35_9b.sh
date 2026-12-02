#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
# Table 3: Qwen3.5-9B on 16 GPUs. Usage: bash bench/qwen35_9b.sh <system>
#   rdsp        vision encoder on a 4-GPU stage, 6 language stages of 2 GPUs
#   bridge      Megatron-Bridge, DP16, images prepared before step 1                (on every node)
#   torchtitan  FSDP inside each node, DP2 across the nodes                          (on every node)
set -euo pipefail
MODEL=Qwen3.5-9B
. "$(dirname "$0")/lib/common.sh"
LOGS=$LOGS/qwen35_9b

case "${1:-}" in
  rdsp)
    rdsp rdsp --stages 7 --cuts 0,measured --stage 0:gpus=4,tp=1,zero=1 $(stages 1 6 2) \
      --rows 4 --microbatches 32 ;;
  bridge)
    BRIDGE_REPLAY=1 bridge bridge 1 1 train.micro_batch_size=1 ddp.overlap_grad_reduce=true \
      ddp.overlap_param_gather=true ;;
  torchtitan) titan torchtitan qwen35_9b_cord_hsdp2x8_bf16 ;;
  *) sed -n 4,7p "$0"; exit 1 ;;
esac
