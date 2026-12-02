#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
# pp8.sh <step>: 27B TP1 x PP8 x DP1 (8 pipeline stages of one GPU) on the H100 box, after
# bench/setup_node.sh and the 27B checkpoint + export (bench/qwen35_27b/prep.sh makes both).
# Logs in logs/pp8/.
#
#   bridge   Megatron-Bridge, 50 steps
#   rdsp     rdsp, 50 steps
#
# Both recompute every layer and accumulate gradients in bf16 (fp32 master weights and Adam), as
# in the TP4xPP2 runs. Under a pipeline Megatron-Bridge pads every row to 2048 on its own.
# STEPS (default 50).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
RDSP=$(cd "$HERE/../.." && pwd)
export MODEL=Qwen3.5-27B RECIPE=qwen35_vl_27b_sft_16gpu_h100_bf16_config
export LOGS=$HERE/logs/pp8; mkdir -p "$LOGS"
RUNS=$RDSP/bench/common/runs.sh
DATA=${DATA:-exported:$HOME/mimo/cord_steps-$MODEL}   # DATA: other rows (e.g. MedPix)
# MEG_RC: Bridge's recompute overrides (default: every layer); RECOMPUTE=0: none
MEG_RC=${MEG_RC:-"model.recompute_granularity=full model.recompute_method=uniform model.recompute_num_layers=1"}
[ "${RECOMPUTE:-1}" = 0 ] && MEG_RC=""
MEG_BF16=$(cat "$RDSP/bench/common/meg_extra_bf16.txt")

case "${1:-}" in
  bridge)
    GRAD_REDUCE_FP32=false MEGATRON_EXTRA="$MEG_RC $MEG_BF16" bash "$RUNS" tp1pp8-megatron || rc=$?
    mv "$LOGS/tp1pp8-megatron.log" "$LOGS/bridge${NAME:-}.log"  # kept when the run fails
    exit "${rc:-0}" ;;
  rdsp)
    (unset LD_LIBRARY_PATH && . "$HOME/venv/bin/activate" && . "$HOME/cuda_env.sh" && \
     env DS_BUILD_OPS=0 HF_HOME=$HOME/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
         DATA=$DATA bash "$HERE/rdsp_pp8.sh" ${RDSP_ARGS:-}) 2>&1 | tee "$LOGS/rdsp${NAME:-}.log" ;;
  *) sed -n 4,13p "$0"; exit 1 ;;
esac
