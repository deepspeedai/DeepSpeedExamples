#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
# Table 2: Qwen3.5-27B on 16 GPUs. Usage: bash bench/qwen35_27b.sh <system>
#   rdsp            vision encoder on a 2-GPU stage, 7 language stages of 2 GPUs
#   rdsp-fp32       the same with FP32 gradients and master weights
#   rdsp-pp8        8 stages of 2 GPUs, every layer recomputed
#   rdsp-pp8-cut    8 stages of 2 GPUs at 4 rows a microbatch: the cut bridge uses
#   bridge          Megatron-Bridge, PP8 x DP2 at rdsp-pp8-cut's cut               (on every node)
#   torchtitan      FSDP inside each node, DP2 across the nodes                      (on every node)
set -euo pipefail
MODEL=Qwen3.5-27B
. "$(dirname "$0")/lib/common.sh"
LOGS=$LOGS/qwen35_27b
VISION2="--stages 8 --cuts 0,measured --stage 0:gpus=2,tp=1,zero=1 $(stages 1 7 2 recompute=1) \
--rows 2 --microbatches 64"

case "${1:-}" in
  rdsp) rdsp rdsp $VISION2 ;;
  rdsp-fp32) rdsp rdsp-fp32 $VISION2 --grad-dtype fp32 --master-dtype fp32 ;;
  rdsp-pp8)
    rdsp rdsp-pp8 --stages 8 --cuts measured --stage 0:gpus=2,tp=1,zero=1,recompute=1 \
      $(stages 1 7 2 recompute=1) --rows 2 --microbatches 64 ;;
  rdsp-pp8-cut)
    rdsp rdsp-pp8-cut --stages 8 --cuts measured --stage 0:gpus=2,tp=1,zero=1,recompute_blocks=0 \
      $(stages 1 7 2) --rows 4 --microbatches 32 ;;
  bridge)  # LAYOUT: the cut rdsp-pp8-cut printed, on nodes that do not have its log
    if [ -z "${LAYOUT:-}" ] && [ ! -f "$LOGS/rdsp-pp8-cut.log" ]; then
      echo "run 'bash bench/qwen35_27b.sh rdsp-pp8-cut' first, or set LAYOUT" >&2; exit 1
    fi
    layout=${LAYOUT:-$(python3 "$BENCH/lib/layout_from_log.py" megatron-layout "$LOGS/rdsp-pp8-cut.log")}
    echo "LAYOUT=$layout"
    RECOMPUTE=1 bridge bridge 1 8 "\"model.pipeline_model_parallel_layout='$layout'\"" \
      dist.use_tp_pp_dp_mapping=true model.batch_p2p_sync=false ddp.overlap_grad_reduce=true \
      ddp.overlap_param_gather=true train.micro_batch_size=2 ;;
  torchtitan) titan torchtitan qwen35_27b_cord_hsdp2x8_rc_bf16 ;;
  *) sed -n 4,10p "$0"; exit 1 ;;
esac
