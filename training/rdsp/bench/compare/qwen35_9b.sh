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
  rdsp) recipe rdsp qwen35-9b-vision4-pp6dp2.sh ;;
  bridge)
    BRIDGE_REPLAY=1 bridge bridge 1 1 train.micro_batch_size=1 ddp.overlap_grad_reduce=true \
      ddp.overlap_param_gather=true ;;
  torchtitan) titan torchtitan qwen35_9b_cord_hsdp2x8_bf16 ;;
  *) sed -n 4,7p "$0"; exit 1 ;;
esac
