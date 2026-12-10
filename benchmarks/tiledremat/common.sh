#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
#
# Shared setup for the tiled-rematerialization SFT benchmarks. Source it from the run_*.sh scripts.
#
# Required:
#   DS_DIR   DeepSpeed checkout on branch sfc-gh-truwase/tiled-remat (deepspeedai/DeepSpeed)
#   AP_DIR   Arctic Platform checkout on branch stas/tiled-act (Snowflake-AI-Research/Arctic-Platform)
# Optional:
#   PYTHON   Python of an environment with Arctic Platform's dependencies (default: python)
#   OUT_DIR  where results go (default: ./results)
#   GPU      CUDA device to use (default: 0)
#   HF_HOME  Hugging Face cache (default: the Hugging Face default)
set -uo pipefail
: "${DS_DIR:?set DS_DIR to a DeepSpeed checkout on branch sfc-gh-truwase/tiled-remat}"
: "${AP_DIR:?set AP_DIR to an Arctic Platform checkout on branch stas/tiled-act}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLS="$HERE/tools"
PY="${PYTHON:-python}"
OUT_DIR="${OUT_DIR:-$PWD/results}"
mkdir -p "$OUT_DIR"
ulimit -c 0
export PYTHONPATH="$DS_DIR:$AP_DIR${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export PYTHONFAULTHANDLER=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTORCH_ALLOC_CONF=expandable_segments:True
# Fused Triton add + RMSNorm for the fp32-parity (Qwen3.5) norms; with it, tiled remat leaves those norms unchunked.
export ARCTIC_FUSED_ADD_RMS_NORM="${ARCTIC_FUSED_ADD_RMS_NORM:-1}"
echo "DS=$(git -C "$DS_DIR" rev-parse --short HEAD) AP=$(git -C "$AP_DIR" rev-parse --short HEAD) GPU=$CUDA_VISIBLE_DEVICES OUT=$OUT_DIR"

# The six models, with the gc length used for the speed and component runs (the longest length gc reaches with a
# peak at or under ~120 GiB on one H200) and the latest-stack walls (tokens) as search starts: model:tag:gc_len.
MODELS=(
    "Qwen/Qwen3.5-4B:q35_4b:229376" "Qwen/Qwen3-4B:q3_4b:425984" "Qwen/Qwen3-8B:q3_8b:278528"
    "Qwen/Qwen3.5-9B:q35_9b:147456" "Qwen/Qwen3.5-27B:q35_27b:40960" "Qwen/Qwen3-32B:q3_32b:73728"
)
ARMS=(gc tiling offload tiling_offload)

tile_flag() { case $1 in tiling|tiling_offload) echo "--tile-forward";; esac; }

# Wait until the GPU has released the previous worker's memory and the host has drained its pinned buffers.
wait_free() {
    local used avail
    for _ in $(seq 1 90); do
        used=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
        avail=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
        [ "${used:-0}" -lt 2000 ] && [ "${avail:-0}" -gt "${MIN_HOST_AVAIL_GIB:-200}" ] && return 0
        sleep 10
    done
    echo "NOT_FREE gpu_used=${used}MiB host_avail=${avail}GiB"
}

# One wall search (or, with MAX_PROBES=1, one probe) through the Arctic Platform SFT eval harness:
#   sft_eval <model> <arm> <start_length> <out.json>   (TOKEN_BUDGET, MAX_PROBES from the environment)
sft_eval() {
    local model=$1 arm=$2 start=$3 out=$4
    wait_free
    echo "######## ${arm} ${model} start=${start} $(date -u +%H:%M:%S) ########"
    timeout "${PROBE_TIMEOUT_S:-28800}" "$PY" "$TOOLS/eval_budget_wrapper.py" "${TOKEN_BUDGET:-8192}" --model "$model" \
        --arm "$arm" $(tile_flag "$arm") --start-length "$start" --max-probes "${MAX_PROBES:-6}" --out "$out"
    echo "EXIT=$?"
}
