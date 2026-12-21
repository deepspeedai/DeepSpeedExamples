#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
#
# HBM breakdown by component: one CUDA memory snapshot per model and arm at the model's ac length, attributed to
# checkpoint boundaries, GDN / attention / MLP / norm working sets, loss and ZeRO buffers by tools/profile_components.py.
# Snapshots go to SNAP_DIR (default /tmp/tiledremat_snapshots; several GB each). Results: $OUT_DIR/components/*.txt
source "$(dirname "$0")/common.sh"
SNAP_DIR="${SNAP_DIR:-/tmp/tiledremat_snapshots}"
mkdir -p "$OUT_DIR/components" "$SNAP_DIR"
export MEMSNAP_MAX_ENTRIES="${MEMSNAP_MAX_ENTRIES:-6000000}"
for cell in "${MODELS[@]}"; do
    IFS=: read -r M TAG L <<< "$cell"
    for ARM in "${ARMS[@]}"; do
        wait_free
        echo "######## MEMSNAP ${ARM} ${TAG} len=${L} $(date -u +%H:%M:%S) ########"
        EVAL_LOSS="$(eval_loss "$M")" timeout 5400 "${LAUNCH[@]}" "$PY" "$TOOLS/ap_memsnap_pr484head.py" --model "$M" --arm "$ARM" --length "$L" $(tile_flag "$ARM") \
            --out "$SNAP_DIR/${ARM}_${TAG}.pickle"
        [ -f "$SNAP_DIR/${ARM}_${TAG}.pickle" ] && "$PY" "$TOOLS/profile_components.py" "$SNAP_DIR/${ARM}_${TAG}.pickle" \
            > "$OUT_DIR/components/${ARM}_${TAG}.txt" 2>&1
    done
done
