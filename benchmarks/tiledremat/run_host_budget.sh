#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
#
# Offload and tiling + offload walls under a per-GPU host-memory budget: the node's host RAM split over its GPUs, minus
# each GPU's share of what gc already keeps on the host (optimizer state, gradients), which ZeRO would shard. A probe that
# otherwise passes fails as host_over_budget when its activation host use (worker RSS - gc RSS) exceeds the budget.
#   NODE_HOST_GB    host RAM per node in GB (default 1900)      GPUS_PER_NODE  (default 8)
# Host memory is measured as worker RSS, so it includes the pinned pool's rounding: PyTorch's caching host allocator
# rounds each pinned buffer up to a power of two.
# Results: $OUT_DIR/host_budget/<arm>_<tag>.json
source "$(dirname "$0")/common.sh"
DIR="$OUT_DIR/host_budget"
mkdir -p "$DIR"
for cell in "${MODELS[@]}"; do
    IFS=: read -r M TAG L <<< "$cell"
    # gc host RSS (length-independent)
    MAX_PROBES=1 sft_eval "$M" gc 32768 "$DIR/gc_rss_${TAG}.json" > /dev/null
    RSS=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['history'][0]['host_rss_gib'])" "$DIR/gc_rss_${TAG}.json")
    export EVAL_HOST_BASELINE_GIB=$RSS
    export EVAL_HOST_BUDGET_GIB=$(awk -v n="${NODE_HOST_GB:-1900}" -v g="${GPUS_PER_NODE:-8}" -v r="$RSS" \
        'BEGIN {printf "%.1f", n * 1e9 / g / 2^30 - r / g}')
    echo "HOST_BUDGET ${TAG}: gc RSS ${RSS} GiB, activation budget ${EVAL_HOST_BUDGET_GIB} GiB"
    for ARM in offload tiling_offload; do
        MAX_PROBES=${MAX_PROBES:-9} sft_eval "$M" "$ARM" "${START:-$L}" "$DIR/${ARM}_${TAG}.json"  # climb from the gc length
    done
    unset EVAL_HOST_BUDGET_GIB EVAL_HOST_BASELINE_GIB
done
