#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
# prep.sh [9B] [27B], on node 1 of a pair with ~/env2.sh and ~/key2.pem in place: both nodes
# ready for the 16-GPU matrix on Qwen3.5-35B-A3B and the dense models named.
#   1. bench/qwen35_35b/prep.sh: environments, NeMo container, TorchTitan, 35B weights, Bridge's
#      35B checkpoint, its rows at 128 a step, NCCL check over both nodes, the Ray cluster; the
#      rows are linked as cord_steps-Qwen3.5-35B-A3B-128, the name the matrix reads
#   2. each dense model: weights on both nodes; Bridge's checkpoint, MIMO's checkpoint and
#      Bridge's rows at 128 a step (cord_steps-<model>-128), made on node 1 and copied to node 2
# A rerun skips finished steps (each leaves a .done file or its stats.json). Logs in
# bench/matrix16/logs/prep/; "=== PREP DONE" or "=== PREP FAILED <step>" at the end.
set -uo pipefail   # no -e: each step checks its own exit code and says which one failed
RDSP=~/rdsp
. ~/env2.sh
LOGS=$RDSP/bench/matrix16/logs/prep; mkdir -p "$LOGS"
SSH2="ssh -i $HOME/key2.pem -o StrictHostKeyChecking=no -o BatchMode=yes ubuntu@$PRIV2"
RSYNC2="rsync -a -e 'ssh -i $HOME/key2.pem -o StrictHostKeyChecking=no'"
mark() { echo "=== $* $(date -u +%H:%M:%S)"; }
step() { echo "--- $* $(date -u +%H:%M:%S)"; }
fail() { mark "PREP FAILED $*"; exit 1; }
copy2() {  # copy2 <dir under ~/mimo>: the same directory on node 2
  $SSH2 "mkdir -p ~/mimo/$(dirname "$1")" < /dev/null
  eval "$RSYNC2" "$HOME/mimo/$1/" "ubuntu@$PRIV2:mimo/$1/"
}

step "START 35B prep"
if ! grep -q "^=== PREP DONE" "$LOGS/prep35.log" 2>/dev/null; then
  bash "$RDSP/bench/qwen35_35b/prep.sh" > "$LOGS/prep35.log" 2>&1
  grep -q "^=== PREP DONE" "$LOGS/prep35.log" || fail "35B (logs/prep/prep35.log)"
fi
grep -E "bus bandwidth|Selected|network" "$LOGS/prep35.log" | head -5
for node in "" "$SSH2"; do
  $node ln -sfn cord_steps-Qwen3.5-35B-A3B "$HOME/mimo/cord_steps-Qwen3.5-35B-A3B-128" < /dev/null
done
step "END 35B prep"

CONTAINER="sudo docker run --gpus all --rm --ipc=host --shm-size=64g --ulimit memlock=-1 \
  -v $HOME/hf:/root/.cache/huggingface -v $HOME/mimo:/workspace -v $RDSP:/rdsp \
  -e HF_HOME=/root/.cache/huggingface -e PYTHONUNBUFFERED=1 -w /opt/Megatron-Bridge nvcr.io/nvidia/nemo:26.08"
for size in "$@"; do
  MODEL=Qwen3.5-$size
  case $size in
    9B)  RECIPE=qwen35_vl_9b_sft_4gpu_h100_bf16_config CONVERT_TP=1 ;;
    27B) RECIPE=qwen35_vl_27b_sft_16gpu_h100_bf16_config CONVERT_TP=4 ;;
    *) fail "unknown model $size (9B or 27B)" ;;
  esac
  step "START $size weights"
  DL="unset LD_LIBRARY_PATH; . ~/venv/bin/activate; HF_HOME=~/hf python -c \"import huggingface_hub as h; \
h.snapshot_download('Qwen/$MODEL', allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja'])\""
  $SSH2 "$DL" < /dev/null > "$LOGS/download$size-node2.log" 2>&1 &
  D2=$!
  bash -c "$DL" > "$LOGS/download$size-node1.log" 2>&1; rc1=$?
  wait $D2; rc2=$?
  [ $rc1 = 0 ] && [ $rc2 = 0 ] || fail "$size download: node 1 exit $rc1, node 2 exit $rc2"
  step "END $size weights"

  step "START $size checkpoints and rows"
  if [ ! -f "$HOME/mimo/std/$MODEL.done" ]; then
    $CONTAINER bash -c "python scripts/conversion/setup_conversion.py import --hf-model Qwen/$MODEL \
      --megatron-path /workspace/std/$MODEL" > "$LOGS/convert$size.log" 2>&1; rc=$?
    sudo chown -R "$(id -u):$(id -g)" "$HOME/hf" "$HOME/mimo"
    [ $rc = 0 ] || fail "$size Bridge checkpoint exit $rc"
    touch "$HOME/mimo/std/$MODEL.done"
  fi
  if [ ! -f "$HOME/mimo/$MODEL-mimo.done" ]; then
    env MODEL=$MODEL CONVERT_TP=$CONVERT_TP LOGS="$LOGS" bash "$RDSP/bench/common/runs.sh" convert-mimo \
      > /dev/null 2>&1; rc=$?
    mv "$LOGS/convert-mimo.log" "$LOGS/convert-mimo$size.log" 2>/dev/null
    [ $rc = 0 ] || fail "$size MIMO checkpoint exit $rc"
    touch "$HOME/mimo/$MODEL-mimo.done"
  fi
  ROWS=cord_steps-$MODEL-128
  if [ ! -f "$HOME/mimo/$ROWS/stats.json" ]; then
    env MODEL=$MODEL RECIPE=$RECIPE GBS=128 STEPS=50 EXPORT_NAME=$ROWS LOGS="$LOGS" \
      bash "$RDSP/bench/common/runs.sh" export > /dev/null 2>&1; rc=$?
    mv "$LOGS/export.log" "$LOGS/export$size.log" 2>/dev/null
    [ $rc = 0 ] && [ -f "$HOME/mimo/$ROWS/stats.json" ] || fail "$size rows export exit $rc"
  fi
  cat "$HOME/mimo/$ROWS/stats.json"; echo
  for d in "std/$MODEL" "$MODEL-mimo" "$ROWS"; do
    copy2 "$d" || fail "copy $d to node 2"
  done
  step "END $size checkpoints and rows"
done
mark "PREP DONE"
