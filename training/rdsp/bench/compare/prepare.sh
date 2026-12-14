#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
# Weights, Megatron checkpoints and training rows for the models named, in $DATA_DIR (default
# ~/rdsp-bench). Run it on every node, or once if DATA_DIR is on storage the nodes share.
#   bash bench/prepare.sh 35B-A3B 27B 9B
# For each model: the Hugging Face weights; Megatron-Bridge's checkpoint; MegatronMIMO's (9B, 27B);
# and 50 steps of 128 rows exported from Bridge's CORD-v2 loader, which rdsp and TorchTitan replay.
# Finished steps are skipped on a rerun.
set -euo pipefail
for size in "$@"; do
  MODEL=Qwen3.5-$size
  . "$(dirname "$0")/lib/common.sh"
  LOGS=$BENCH/logs/prepare/$size
  mkdir -p "$DATA_DIR/hf" "$LOGS"

  run "$LOGS/download.log" in_venv "$RDSP_VENV" . env HF_HOME="$DATA_DIR/hf" python -c \
    "import huggingface_hub as h; h.snapshot_download('Qwen/$MODEL', allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja'])"

  [ -d "$DATA_DIR/megatron/$MODEL" ] || run "$LOGS/convert.log" container \
    "python scripts/conversion/setup_conversion.py import --hf-model Qwen/$MODEL --megatron-path /workspace/megatron/$MODEL"

  if [ "$size" != 35B-A3B ] && [ ! -d "$DATA_DIR/mimo/$MODEL" ]; then
    tp=1; [ "$size" = 27B ] && tp=4   # the 27B runs out of memory converting on one GPU
    run "$LOGS/convert-mimo.log" container "python -m torch.distributed.run --nproc_per_node=$((tp + 1)) \
examples/conversion/convert_megatron_mimo.py import --hf-model Qwen/$MODEL --megatron-path /workspace/mimo/$MODEL \
--component language=tp=$tp,dp=1,rank_offset=0 --component images=tp=1,dp=1,rank_offset=$tp --torch-dtype bfloat16"
  fi

  [ -f "$DATA_DIR/rows/$MODEL/stats.json" ] || run "$LOGS/export.log" container \
    "python /rdsp/bench/compare/lib/export_bridge_batches.py --out /workspace/rows/$MODEL --steps 50 --recipe $RECIPE $BRIDGE_DATA"
  [ -n "${DRY:-}" ] || sudo chown -R "$(id -u):$(id -g)" "$DATA_DIR"   # the container writes as root
done
