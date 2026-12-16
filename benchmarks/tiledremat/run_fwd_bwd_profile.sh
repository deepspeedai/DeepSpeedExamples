#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
#
# Forward + backward time, GPU busy / idle, kernel categories and peak HBM for the four arms on one model and length,
# with the fused norm off and on (two repeats each). Defaults: Qwen/Qwen3.5-4B at 229,376 tokens.
#   MODEL, LENGTH, TOKEN_BUDGET   Results: $OUT_DIR/fwd_bwd/prof_<arm>_fused<0|1>_rep<N>.json
source "$(dirname "$0")/common.sh"
MODEL="${MODEL:-Qwen/Qwen3.5-4B}" LENGTH="${LENGTH:-229376}"
mkdir -p "$OUT_DIR/fwd_bwd"
for REP in 1 2; do
    for ARM in "${ARMS[@]}"; do
        for FUSED in 0 1; do
            wait_free
            echo "######## PROFILE ${ARM} fused=${FUSED} rep${REP} $(date -u +%H:%M:%S) ########"
            ARCTIC_FUSED_ADD_RMS_NORM=$FUSED timeout 3600 "${LAUNCH[@]}" "$PY" "$TOOLS/ap_tiling_profile.py" --model "$MODEL" --length "$LENGTH" \
                --arm "$ARM" $(tile_flag "$ARM") --token-budget "${TOKEN_BUDGET:-8192}" \
                --out "$OUT_DIR/fwd_bwd/prof_${ARM}_fused${FUSED}_rep${REP}.json"
        done
    done
done
