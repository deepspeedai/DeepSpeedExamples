#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
#
# Step time of the four arms at each model's ac length: one probe per cell (warmup + 3 timed steps, optimizer step
# included), 8K tile budget, tile_forward for the tiling arms. Results: $OUT_DIR/speed/<arm>_<tag>_<len>.json
source "$(dirname "$0")/common.sh"
mkdir -p "$OUT_DIR/speed"
for cell in "${MODELS[@]}"; do
    IFS=: read -r M TAG L <<< "$cell"
    for ARM in "${ARMS[@]}"; do
        MAX_PROBES=1 sft_eval "$M" "$ARM" "$L" "$OUT_DIR/speed/${ARM}_${TAG}_${L}.json"
    done
done
