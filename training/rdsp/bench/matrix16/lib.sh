# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
# lib.sh: sourced by run.sh before each configs.tsv command. The runner sets MODEL
# (Qwen3.5-9B, -27B or -35B-A3B), LOG (this run's log: logs/<stage>/<model>/<framework>/<id>.log)
# and STEPS. Every helper launches one framework on both nodes, from node 1 in ~/rdsp, and
# leaves node 1's log at $LOG; where Megatron prints its iteration times on node 2 (Bridge,
# MIMO), node 2's log is copied next to it as $LOG.node2. DRY=1 prints what would run.
#   m16_rdsp <train_vl.py flags...>           rdsp, any layout
#   m16_rdsp_pp8 [flags...]                    TP1 x PP8 x DP2, measured cut
#   m16_rdsp_vision <K> [flags...]            vision encoder alone on K GPUs, then 2-GPU stages
#   m16_bridge <tp> <pp> [overrides...]        Megatron-Bridge, the model's recipe at TP x PP
#   m16_titan <config>                         TorchTitan, a cord_qwen35.py config
#   m16_mimo <images> <language> <mbs> <n0> <n1>   Megatron-MIMO, patched launcher
#   m16_unsupported <cause>                   a cell that cannot run, with its measured cause
# M16_ROWS: rows per microbatch for the rdsp helpers (default: one per data-parallel copy of
# the first stage). MB_ROWS: rows per GPU per microbatch for TorchTitan.
M16=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# Bridge without its NaN checks and with 8 data workers, as the blog's 35B Bridge run, and
# with Transformer Engine's fused cross-entropy (the perf recipes' default)
M16_BRIDGE_FAST="rerun_state_machine.check_for_nan_in_loss=false ddp.check_for_nan_in_grad=false \
dataset.num_workers=8 model.cross_entropy_fusion_impl=te"

_m16_do() {  # _m16_do <command...>: run it, or print it under DRY=1
  if [ -n "${DRY:-}" ]; then echo "$*"; else "$@"; fi
}

m16_setup() {  # the settings every matrix run shares, then two_node.sh's
  : "${MODEL:?MODEL}" "${LOG:?LOG}"
  export GBS=128 EXPORT_NAME=${EXPORT_NAME:-cord_steps-$MODEL-128}
  . "$M16/../common/two_node.sh"
  export LOGS
  LOGS=$(dirname "$LOG")
  ID=$(basename "$LOG" .log)
  mkdir -p "$LOGS"
}

_m16_fetch() {  # _m16_fetch: node 2's copy of $LOG, next to it as $LOG.node2
  if [ -n "${DRY:-}" ]; then echo "fetch $LOG"; return 0; fi
  . ~/env2.sh
  scp -q -i "$HOME/key2.pem" -o StrictHostKeyChecking=no -o BatchMode=yes \
    "ubuntu@$PRIV2:$LOG" "$LOG.node2" || true
}

m16_rdsp() {
  m16_setup
  _m16_do rdsp "$ID" "$@"
}

m16_rdsp_pp8() {
  m16_setup
  local rows=${M16_ROWS:-2}
  _m16_do rdsp "$ID" --stages 8 --cuts measured $(vision_first 2) $(stage_flags 1 7 2) \
    --rows "$rows" --microbatches $((GBS / rows)) "$@"
}

m16_rdsp_vision() {
  m16_setup
  local k=${1:?K}; shift
  if [ $(((16 - k) % 2)) != 0 ] || [ $((k % 2)) != 0 ]; then
    echo "K=$k does not split into a vision stage and 2-GPU language stages" >&2
    return 1
  fi
  local stages=$(((16 - k) / 2)) rows=${M16_ROWS:-$k}
  # stage 0 holds the vision encoder alone: it keeps its activations (VISION_RC=1 recomputes
  # its blocks); RECOMPUTE=1 covers the language stages
  local first="--stage 0:gpus=$k,tp=1,zero=1"
  [ "${VISION_RC:-0}" = 1 ] && first="$first,recompute_blocks=0"
  [ "${VISION_COMPILE:-0}" = 1 ] && first="$first,compile_vision=1"  # torch.compile its blocks
  _m16_do rdsp "$ID" --stages $((stages + 1)) --cuts 0,measured $first \
    $(stage_flags 1 "$stages" 2) --rows "$rows" --microbatches $((GBS / rows)) "$@"
}

m16_bridge() {
  m16_setup
  local tp=${1:?tp} pp=${2:?pp}; shift 2
  local tp1="" rc=""
  [ "$tp" = 1 ] && tp1=$MEG_TP1
  [ "$RECOMPUTE" = 1 ] && rc=$MEG_RC
  _m16_do bash "$BOTH" env MODEL="$MODEL" RECIPE="$RECIPE" GBS="$GBS" STEPS="$STEPS" \
    LOGS="$LOGS" NET="$NET" GRAD_REDUCE_FP32=false CUSTOM_NAME="$ID" CUSTOM_TP="$tp" \
    CUSTOM_PP="$pp" CONTAINER_ENV="${CONTAINER_ENV:-}" BRIDGE_REPLAY="${BRIDGE_REPLAY:-0}" \
    MEGATRON_EXTRA="$MEG_COMMON $M16_BRIDGE_FAST $tp1 $rc $*" bash "$RUNS" custom-megatron
  local rc=$?
  _m16_fetch
  return $rc
}

m16_titan() {
  m16_setup
  local config=${1:?config}
  _m16_do bash "$BOTH" env MODEL="$MODEL" EXPORT_NAME="$EXPORT_NAME" LOGS="$LOGS" \
    STEPS="$STEPS" NET="$NET" NAME="-$ID" MB_ROWS="${MB_ROWS:-1}" \
    NSYS_DELAY="${NSYS_DELAY:-}" NSYS_DURATION="${NSYS_DURATION:-}" \
    bash "$RDSP/bench/torchtitan/run_two_node.sh" run "$config"
  local rc=$?
  _m16_do cp "$LOGS/run-$config-$ID-node0.log" "$LOG"
  [ -n "${DRY:-}" ] && echo "copy $LOGS/run-$config-$ID-node0.log $LOG"
  return $rc
}

m16_mimo() {
  m16_setup
  local images=${1:?images} language=${2:?language} mbs=${3:?mbs} n0=${4:?n0} n1=${5:?n1}
  _m16_do bash "$BOTH" env MODEL="$MODEL" GBS="$GBS" STEPS="$STEPS" LOGS="$LOGS" \
    MIMO_PATCH=1 MIMO_NAME="$ID" MIMO_GPUS=$((n0 + n1)) MIMO_MBS="$mbs" MIMO_NPROC0="$n0" \
    MIMO_NPROC1="$n1" MIMO_LANGUAGE="$language" MIMO_IMAGES="$images" \
    MIMO_RECOMPUTE="${MIMO_RECOMPUTE:-0}" MIMO_REPLAY="${MIMO_REPLAY:-0}" MIMO_PIN="${MIMO_PIN:-0}" MIMO_EXTRA="--num-workers 8 ${MIMO_EXTRA:-}" \
    bash "$RUNS" mimo-layout
  local rc=$?
  _m16_fetch
  return $rc
}

m16_unsupported() {  # the cell's log holds its cause; table.py shows it as failed
  m16_setup
  echo "NotSupportedError: $*" | tee "$LOG"
  return 1
}
