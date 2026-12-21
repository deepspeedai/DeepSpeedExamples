#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
#
# Shared setup for the tiled-rematerialization SFT benchmarks. Source it from the run_*.sh scripts.
#
# Required:
#   DS_DIR   DeepSpeed checkout on branch sfc-gh-truwase/tiled-remat (deepspeedai/DeepSpeed)
#   AP_DIR   Arctic Platform checkout on branch stas/tiled-act (Snowflake-AI-Research/Arctic-Platform); for Olmo Hybrid
#            and Granite, branch tjruwase/sft-ce-last-hidden (stas/tiled-act plus a tiled-loss fix)
# Optional:
#   PYTHON   Python of an environment with Arctic Platform's dependencies (default: python)
#   OUT_DIR  where results go (default: ./results)
#   GPU      CUDA device to use (default: 0)
#   HF_HOME  Hugging Face cache (default: the Hugging Face default)
#   EXACT_PIN    1 (default) pins host memory at its exact size (needs PyTorch >= 2.14); 0 keeps power-of-two rounding
#   CPU_BIND     1 (default) binds each run to the GPU's NUMA node with numactl; 0 launches unbound
#   NUMA_NODE    NUMA node to bind to (default: the GPU's, from sysfs)
#   OMP_THREADS  OpenMP threads for the CPU optimizer (default: the physical cores of NUMA_NODE)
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
# Exact-size pinned host memory. PyTorch's caching host allocator rounds every pinned buffer up to a power of two, which
# can nearly double the host memory of offloaded activations and of the CPU optimizer state;
# pinned_max_round_threshold_mb:0 (PyTorch >= 2.14) allocates the requested size and still caches freed buffers.
ALLOC_CONF=expandable_segments:True
if [ "${EXACT_PIN:-1}" = 1 ]; then
    if "$PY" -c 'import sys, torch; sys.exit(tuple(int(v) for v in torch.__version__.split("+")[0].split(".")[:2]) < (2, 14))'; then
        ALLOC_CONF+=,pinned_max_round_threshold_mb:0
    else
        echo "WARNING: PyTorch < 2.14; pinned host buffers keep power-of-two rounding"
    fi
fi
export PYTORCH_CUDA_ALLOC_CONF=$ALLOC_CONF PYTORCH_ALLOC_CONF=$ALLOC_CONF
# Fused Triton add + RMSNorm for the fp32-parity (Qwen3.5) norms; with it, tiled remat leaves those norms unchunked.
export ARCTIC_FUSED_ADD_RMS_NORM="${ARCTIC_FUSED_ADD_RMS_NORM:-1}"

# CPU optimizer threads. DeepSpeed CPU Adam runs in the harness's Ray worker, which defaults to one OpenMP thread and no
# CPU binding; on one thread the optimizer step can take longer than forward + backward (about 120 s against 21 s on
# Qwen3.5-27B). Give it the physical cores of the GPU's NUMA node and bind there. Memory is preferred, not bound, to that
# node, so offloaded activations can still use the others.
gpu_numa_node() {
    local bus node
    bus=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=pci.bus_id --format=csv,noheader | head -1)
    bus=$(echo "${bus#0000}" | tr '[:upper:]' '[:lower:]')
    node=$(cat "/sys/bus/pci/devices/$bus/numa_node" 2>/dev/null || echo -1)
    if [ "${node:--1}" -ge 0 ] 2>/dev/null; then echo "$node"; else echo 0; fi
}
NUMA_NODE="${NUMA_NODE:-$(gpu_numa_node)}"
if [ -z "${OMP_THREADS:-}" ]; then
    OMP_THREADS=$(lscpu -p=CORE,NODE 2>/dev/null | grep -v '^#' | awk -F, -v n="$NUMA_NODE" '$2 == n' | sort -u | wc -l)
    [ "${OMP_THREADS:-0}" -gt 0 ] || OMP_THREADS=$(nproc)
fi
# Prefix for every Python launch, e.g. "${LAUNCH[@]}" "$PY" script.py
LAUNCH=(env OMP_NUM_THREADS="$OMP_THREADS")
if [ "${CPU_BIND:-1}" = 1 ]; then
    if command -v numactl > /dev/null; then
        LAUNCH+=(numactl --cpunodebind="$NUMA_NODE" --preferred="$NUMA_NODE")
    else
        echo "WARNING: numactl not found; the CPU optimizer runs unbound"
    fi
fi
echo "DS=$(git -C "$DS_DIR" rev-parse --short HEAD) AP=$(git -C "$AP_DIR" rev-parse --short HEAD) GPU=$CUDA_VISIBLE_DEVICES OUT=$OUT_DIR"
echo "ALLOC_CONF=$ALLOC_CONF LAUNCH=${LAUNCH[*]}"

# The eight models, with the ac length used for the speed and component runs (the longest length ac reaches with a
# peak at or under ~120 GiB on one H200): model:tag:gc_len. Set MODELS_FILTER to a regex to run a subset.
MODELS=(
    "Qwen/Qwen3-4B:q3_4b:425984" "Qwen/Qwen3.5-4B:q35_4b:229376" "allenai/Olmo-Hybrid-7B:olmo_hybrid_7b:204800"
    "ibm-granite/granite-4.2-8b:granite42_8b:253952" "Qwen/Qwen3-8B:q3_8b:278528" "Qwen/Qwen3.5-9B:q35_9b:147456"
    "Qwen/Qwen3.5-27B:q35_27b:40960" "Qwen/Qwen3-32B:q3_32b:73728"
)
if [ -n "${MODELS_FILTER:-}" ]; then
    mapfile -t MODELS < <(printf '%s\n' "${MODELS[@]}" | grep -E -- "$MODELS_FILTER")
fi
ARMS=(gc tiling offload tiling_offload)

tile_flag() { case $1 in tiling|tiling_offload) echo "--tile-forward";; esac; }

# Loss path per model. Liger fuses the LM head and cross-entropy for the Qwen models; it refuses Granite and has no
# patcher for Olmo Hybrid, so those use Arctic Platform's tiled loss (tools/eval_budget_wrapper.py, EVAL_LOSS=tiled).
# An explicit EVAL_LOSS in the environment wins.
eval_loss() {
    if [ -n "${EVAL_LOSS+x}" ]; then echo "$EVAL_LOSS"; return; fi
    case $1 in allenai/Olmo-Hybrid*|ibm-granite/*) echo tiled;; esac
}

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
    EVAL_LOSS="$(eval_loss "$model")" timeout "${PROBE_TIMEOUT_S:-28800}" "${LAUNCH[@]}" "$PY" "$TOOLS/eval_budget_wrapper.py" "${TOKEN_BUDGET:-8192}" --model "$model" \
        --arm "$arm" $(tile_flag "$arm") --start-length "$start" --max-probes "${MAX_PROBES:-6}" --out "$out"
    echo "EXIT=$?"
}
