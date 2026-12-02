#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
# bridge_9b.sh prep: on the H100 node, after bench/setup_node.sh, convert Qwen3.5-9B to a
# Megatron checkpoint and export Megatron-Bridge's training samples (every row padded to 2048),
# which mimo_9b.sh trains both systems on. Logs go to logs/9b_tp4pp2dp1/.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
RDSP=$(cd "$HERE/../.." && pwd)
export MODEL=Qwen3.5-9B RECIPE=qwen35_vl_9b_sft_4gpu_h100_bf16_config
export LOGS=$HERE/logs/9b_tp4pp2dp1; mkdir -p "$LOGS"
RUNS=$RDSP/bench/common/runs.sh

container() {  # the same NeMo container runs.sh uses
  sudo docker run --gpus all --rm --ipc=host --shm-size=64g --ulimit memlock=-1 \
    -v "$HOME/hf:/root/.cache/huggingface" -v "$HOME/mimo:/workspace" -v "$RDSP:/rdsp" \
    -e HF_HOME=/root/.cache/huggingface -e PYTHONUNBUFFERED=1 -w /opt/Megatron-Bridge \
    nvcr.io/nvidia/nemo:26.08 bash -c "$*"
  sudo chown -R "$(id -u):$(id -g)" "$HOME/hf" "$HOME/mimo"
}

case "${1:-}" in
  prep)
    container "python scripts/conversion/setup_conversion.py import --hf-model Qwen/$MODEL \
      --megatron-path /workspace/std/$MODEL" 2>&1 | tee "$LOGS/convert.log"
    bash "$RUNS" export ;;
  *) sed -n 4,6p "$0"; exit 1 ;;
esac
