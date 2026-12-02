#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
# mimo_9b.sh <step> [layout] [steps]: MegatronMIMO vs rdsp on Qwen3.5-9B, 8x H100, on the box
# after bench/setup_node.sh and the 9B export (bridge_9b.sh prep). Logs in logs/<layout>/.
#
#   convert              HF -> MegatronMIMO checkpoint for 9B (once)
#   mimo <layout> [n]    MegatronMIMO, n steps (50)      -> logs/<layout>/mimo.log
#   rdsp <layout> [n]    rdsp, the same grids, n steps   -> logs/<layout>/rdsp.log
#   sweep <layout>       MegatronMIMO, 15 steps          -> logs/sweep/<layout>.log
#   best <language>      the fastest vision layout for that language grid (median of
#                        steps 6-15, MIMO), counting the 1-GPU vision run from its 50-step log
#
# Layout name: 9b_<vision>_<language>. Language on ranks 0-3, the vision encoder after it.
#   vision:   v1 (1 GPU), vtp2, vtp4, vdp2, vtp2dp2
#   language: tp2pp2dp1 (1 row per microbatch, 64 microbatches)
#             tp2pp1dp2 (2 rows per microbatch, 1 per DP copy, 32 microbatches)
# Both systems: every row padded to 2048 (MIMO's default; rdsp --pad-multiple 0), MIMO's
# per-microbatch loss mean (rdsp --loss microbatch-mean), no recompute, rdsp's vision
# encoder eager (no torch.compile), 64 rows per step.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
RDSP=$(cd "$HERE/../.." && pwd)
L=$HERE/logs
export MODEL=Qwen3.5-9B
RUNS=$RDSP/bench/common/runs.sh
DATA=exported:$HOME/mimo/cord_steps-$MODEL

spec() {  # spec <layout>: sets IMG, VGPUS, VSTAGE, LANG, MBS, ROWS, MICRO, STAGES
  local v=${1#9b_}; local l=${v#*_}; v=${v%%_*}
  case $v in
    v1)      IMG=tp=1,pp=1,dp=1; VGPUS=1; VSTAGE=0:gpus=1,zero=1 ;;
    vtp2)    IMG=tp=2,pp=1,dp=1; VGPUS=2; VSTAGE=0:gpus=2,tp=2,zero=1 ;;
    vtp4)    IMG=tp=4,pp=1,dp=1; VGPUS=4; VSTAGE=0:gpus=4,tp=4,zero=1 ;;
    vdp2)    IMG=tp=1,pp=1,dp=2; VGPUS=2; VSTAGE=0:gpus=2,zero=1 ;;
    vtp2dp2) IMG=tp=2,pp=1,dp=2; VGPUS=4; VSTAGE=0:gpus=4,tp=2,zero=1 ;;
    *) echo "unknown vision layout $v" >&2; exit 1 ;;
  esac
  case $l in
    tp2pp2dp1) LANG=tp=2,pp=2,dp=1; MBS=1; ROWS=1; MICRO=64
               STAGES="--stages 3 --cuts 0,balanced --stage $VSTAGE --stage 1:gpus=2,tp=2,zero=1 --stage 2:gpus=2,tp=2,zero=1" ;;
    tp2pp1dp2) LANG=tp=2,pp=1,dp=2; MBS=2; ROWS=2; MICRO=32
               STAGES="--stages 2 --cuts 0 --stage $VSTAGE --stage 1:gpus=4,tp=2,zero=1" ;;
    *) echo "unknown language layout $l" >&2; exit 1 ;;
  esac
}

mimo_run() {  # mimo_run <layout> <steps> <log dir> <log name>; NSYS_DELAY/NSYS_DURATION trace it
  spec "$1"
  mkdir -p "$3"
  env LOGS="$3" STEPS="$2" MIMO_NAME="$4" MIMO_GPUS=$((4 + VGPUS)) MIMO_MBS=$MBS \
      MIMO_LANGUAGE="$LANG,rank_offset=0" MIMO_IMAGES="$IMG,rank_offset=4" bash "$RUNS" mimo-layout
}

rdsp_run() {  # rdsp_run <layout> <steps> <log name> [profiler prefix...]
  local layout=$1 steps=$2 name=$3; shift 3
  spec "$layout"; mkdir -p "$L/$layout"
  (unset LD_LIBRARY_PATH && . "$HOME/venv/bin/activate" && . "$HOME/cuda_env.sh" && \
   env DS_BUILD_OPS=0 HF_HOME=$HOME/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
   "$@" python "$RDSP/train_vl.py" --model "Qwen/$MODEL" --dataset "$DATA" $STAGES \
     --rows $ROWS --microbatches $MICRO --seq 2048 --pad-multiple 0 \
     --steps "$steps" --lr 1e-5 --betas 0.9,0.95 --eps 1e-8 --weight-decay 0.0 \
     --grad-dtype fp32 --loss microbatch-mean --liger \
     --prefetch --sharded-loss --drop-padding-mask) 2>&1 | tee "$L/$layout/$name.log"
}

case "${1:-}" in
  convert)
    mkdir -p "$L"
    sudo docker run --gpus all --rm --ipc=host --shm-size=64g --ulimit memlock=-1 \
      -v "$HOME/hf:/root/.cache/huggingface" -v "$HOME/mimo:/workspace" \
      -e HF_HOME=/root/.cache/huggingface -w /opt/Megatron-Bridge nvcr.io/nvidia/nemo:26.08 bash -c \
      "python -m torch.distributed.run --nproc_per_node=2 examples/conversion/convert_megatron_mimo.py \
         import --hf-model Qwen/$MODEL --megatron-path /workspace/$MODEL-mimo \
         --component language=tp=1,dp=1,rank_offset=0 --component images=tp=1,dp=1,rank_offset=1 \
         --torch-dtype bfloat16" 2>&1 | tee "$L/convert.log"
    sudo chown -R "$(id -u):$(id -g)" "$HOME/hf" "$HOME/mimo" ;;
  mimo)  mimo_run "$2" "${3:-50}" "$L/$2" mimo ;;
  sweep) mimo_run "$2" 15 "$L/sweep" "$2" || true ;;
  rdsp)  rdsp_run "$2" "${3:-50}" rdsp ;;
  best)
    python3 - "$L" "$2" <<'PY'
import glob, os, re, statistics, sys
logs_dir, lang = sys.argv[1], sys.argv[2]
logs = {f"9b_v1_{lang}": f"{logs_dir}/9b_v1_{lang}/mimo.log"}
logs.update({os.path.basename(p)[:-4]: p for p in glob.glob(f"{logs_dir}/sweep/9b_*_{lang}.log")})
med = {}
for name, path in logs.items():
    t = [float(m[2]) for m in re.finditer(r"iteration +(\d+)/ +\d+ .*?per iteration \(ms\): ([\d.]+)",
                                         open(path).read()) if 6 <= int(m[1]) <= 15]
    if len(t) >= 5:
        med[name] = statistics.median(t) / 1e3
for name, s in sorted(med.items(), key=lambda kv: kv[1]):
    print(f"{name} {s:.2f}", file=sys.stderr)
print(min(med, key=med.get))
PY
    ;;
  *) sed -n 2,20p "$0"; exit 1 ;;
esac
