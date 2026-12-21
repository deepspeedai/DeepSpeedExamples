#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
#
# Max packed sequence length (wall) per model and arm: climb by 1.25x from a start length, then bisect to 8K tokens.
# Starts default to the latest-stack walls on one H200; set START_SCALE (e.g. 0.8) to start below them on other GPUs.
# Arm "ac" runs as the harness arm "gc".
# Set MAX_PROBES=1 to only re-probe each wall (step time, peak HBM and host RSS at the wall).
# Results: $OUT_DIR/walls/<arm>_<tag>.json
source "$(dirname "$0")/common.sh"
mkdir -p "$OUT_DIR/walls"
# model:tag:ac:tiling:offload:tiling_offload (walls on one H200, 139.8 GiB)
WALLS=(
    "Qwen/Qwen3-4B:q3_4b:491520:603192:1346560:2601768" "Qwen/Qwen3.5-4B:q35_4b:270336:368640:688128:1988438"
    "allenai/Olmo-Hybrid-7B:olmo_hybrid_7b:237568:335872:417792:811008"
    "ibm-granite/granite-4.2-8b:granite42_8b:303104:319488:1163264:1531904"
    "Qwen/Qwen3-8B:q3_8b:327680:364544:1094656:1569792" "Qwen/Qwen3.5-9B:q35_9b:180224:212992:591872:1261568"
    "Qwen/Qwen3.5-27B:q35_27b:51200:57344:290960:708608" "Qwen/Qwen3-32B:q3_32b:90112:106496:434176:816000"
)
if [ -n "${MODELS_FILTER:-}" ]; then
    mapfile -t WALLS < <(printf '%s\n' "${WALLS[@]}" | grep -E -- "$MODELS_FILTER")
fi
for cell in "${WALLS[@]}"; do
    IFS=: read -r M TAG W_GC W_T W_O W_TO <<< "$cell"
    for pair in "gc:$W_GC" "tiling:$W_T" "offload:$W_O" "tiling_offload:$W_TO"; do
        IFS=: read -r ARM W <<< "$pair"
        START=$(awk -v w="$W" -v s="${START_SCALE:-1}" 'BEGIN {printf "%d", w * s}')
        sft_eval "$M" "$ARM" "$START" "$OUT_DIR/walls/${ARM}_${TAG}.json"
    done
done
