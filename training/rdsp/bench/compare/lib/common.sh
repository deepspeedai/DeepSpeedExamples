# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
# Sourced by the table scripts after they set MODEL: the settings every run shares and one
# launcher per system. DRY=1 prints each command instead of running it.
#
#   recipe <log> <recipe> [flags...]                        an rdsp recipe, from one node of the Ray cluster
#   rdsp <log> <train_vl.py flags...>                       rdsp on another layout, the same way
#   bridge <log> <tp> <pp> [overrides...]                   Megatron-Bridge, on every node
#   mimo <log> <images> <language> <rows> <gpus on node 0> <gpus on node 1>
#                                                           MegatronMIMO, on every node
#   titan <log> <config>                                    TorchTitan, on every node

BENCH=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
RDSP=$(cd "$BENCH/../.." && pwd)
DATA_DIR=${DATA_DIR:-$HOME/rdsp-bench}   # weights, checkpoints and rows (prepare.sh)
LOGS=${LOGS:-$BENCH/logs}
RDSP_VENV=${RDSP_VENV:-$HOME/venv}       # setup.sh
TITAN_DIR=${TITAN_DIR:-$HOME/torchtitan} TITAN_VENV=${TITAN_VENV:-$HOME/tt_venv}
NEMO=nvcr.io/nvidia/nemo:26.08
NNODES=${NNODES:-1} NODE_RANK=${NODE_RANK:-0} MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
STEPS=${STEPS:-15}   # results.py reports the median of steps 6-15
GBS=128 SEQ=2048     # rows a step, tokens a row

case ${MODEL:?set MODEL} in
  Qwen3.5-9B) RECIPE=qwen35_vl_9b_sft_4gpu_h100_bf16_config ;;
  Qwen3.5-27B) RECIPE=qwen35_vl_27b_sft_16gpu_h100_bf16_config ;;
  Qwen3.5-35B-A3B) RECIPE=qwen35_vl_35b_a3b_sft_16gpu_h100_bf16_config ;;
  *) echo "unknown MODEL $MODEL" >&2; exit 1 ;;
esac

# rdsp: every run trains with these
RDSP_FLAGS="--seq $SEQ --pad-multiple 0 --lr 1e-5 --betas 0.9,0.95 --eps 1e-8 --weight-decay 0.0 \
--grad-dtype bf16 --master-dtype remainder --fused-adam --optimizer-group-numel 250000000 \
--loss token-mean --liger --prefetch --sharded-loss --drop-padding-mask"

# Megatron-Bridge: the same optimizer and data, Megatron's other defaults (warm-up, decay,
# clipping, the MTP head) off; BF16 gradients with the 16-bit-remainder master; no router
# load-balancing loss; NaN checks off; 8 data workers; a 60-minute timeout for the first step
BRIDGE_DATA="model.seq_length=$SEQ dataset.seq_length=$SEQ dataset.source.dataset_name=cord_v2 \
dataset.dataloader_type=single train.global_batch_size=$GBS dataset.pad_to_max_length=true"
BRIDGE_TRAIN="$BRIDGE_DATA train.micro_batch_size=1 checkpoint.pretrained_checkpoint=/workspace/megatron/$MODEL \
checkpoint.save=null model.mtp_num_layers=null model.calculate_per_token_loss=true model.recompute_granularity=null \
optimizer.lr=1e-5 optimizer.min_lr=1e-5 optimizer.adam_beta1=0.9 optimizer.adam_beta2=0.95 optimizer.adam_eps=1e-8 \
optimizer.weight_decay=0.0 optimizer.clip_grad=0.0 scheduler.lr_warmup_iters=0 scheduler.lr_decay_style=constant \
scheduler.start_weight_decay=0.0 scheduler.end_weight_decay=0.0 ddp.grad_reduce_in_fp32=false \
ddp.use_distributed_optimizer=true ddp.average_in_collective=false validation.eval_iters=0 logger.log_interval=1"
BRIDGE_COMMON="mixed_precision=null model.bf16=true model.fp16=false model.params_dtype=bf16 \
model.pipeline_dtype=bf16 optimizer.bf16=true optimizer.fp16=false optimizer.params_dtype=bf16 \
optimizer.use_precision_aware_optimizer=true optimizer.main_grads_dtype=bf16 optimizer.main_params_dtype=fp32 \
optimizer.store_param_remainders=true optimizer.exp_avg_dtype=fp32 optimizer.exp_avg_sq_dtype=fp32 \
model.moe_router_load_balancing_type=none model.moe_aux_loss_coeff=0.0 dist.distributed_timeout_minutes=60 \
rerun_state_machine.check_for_nan_in_loss=false ddp.check_for_nan_in_grad=false dataset.num_workers=8 \
model.cross_entropy_fusion_impl=te"
BRIDGE_RECOMPUTE="model.recompute_granularity=full model.recompute_method=uniform model.recompute_num_layers=1"

# MegatronMIMO: the same optimizer and data; its launcher is patched for BF16 gradients and the
# remainder master (patch_mimo.py)
MIMO_TRAIN="--hf-model Qwen/$MODEL --dataset-name cord_v2 --seq-length $SEQ --global-batch-size $GBS \
--dataloader-type single --pretrained-checkpoint /workspace/mimo/$MODEL --lr 1e-5 --min-lr 1e-5 \
--adam-beta1 0.9 --adam-beta2 0.95 --weight-decay 0.0 --start-weight-decay 0.0 --end-weight-decay 0.0 \
--clip-grad 0.0 --lr-warmup-iters 0 --log-interval 1 --experiment-root /workspace/runs --num-workers 8"

run() {  # run <log> <command...>: the command, its output also written to <log>
  local log=$1; shift
  if [ -n "${DRY:-}" ]; then echo "$*"; return 0; fi
  mkdir -p "$(dirname "$log")"
  "$@" 2>&1 | tee "$log"
  return "${PIPESTATUS[0]}"
}

in_venv() {  # in_venv <venv> <dir> <command...>
  (unset LD_LIBRARY_PATH && . "$1/bin/activate" && cd "$2" && shift 2 && exec "$@")
}

container() {  # container <command>: in the NeMo container, with the host's NCCL_* and FI_* settings
  local opts="" kv
  [ "$NNODES" -gt 1 ] && opts="--network host --privileged"
  for kv in $(env | grep -oE '^(NCCL|FI)_[A-Za-z0-9_]+'); do opts="$opts -e $kv"; done
  for kv in ${CONTAINER_ENV:-}; do opts="$opts -e $kv"; done
  ${DOCKER:-sudo docker} run --gpus all --rm --ipc=host --shm-size=64g --ulimit memlock=-1 $opts \
    -v "$DATA_DIR:/workspace" -v "$DATA_DIR/hf:/root/.cache/huggingface" -v "$RDSP:/rdsp" \
    -e HF_HOME=/root/.cache/huggingface -e PYTHONUNBUFFERED=1 -w /opt/Megatron-Bridge \
    -e TRITON_CACHE_DIR=/workspace/.cache/triton -e TORCHINDUCTOR_CACHE_DIR=/workspace/.cache/inductor \
    "$NEMO" bash -c "$*"
}

torchrun_args() {  # torchrun_args <port> [processes on this node]
  echo "--nnodes $NNODES --node_rank $NODE_RANK --master_addr $MASTER_ADDR --master_port $1 \
--nproc_per_node ${2:-$GPUS_PER_NODE}"
}

stages() {  # stages <first> <count> <gpus each> [extra keys]: --stage flags, TP1, ZeRO-1
  local s
  for ((s = $1; s < $1 + $2; s++)); do printf -- '--stage %s:gpus=%s,tp=1,zero=1%s ' "$s" "$3" "${4:+,$4}"; done
}

rdsp() {
  local name=$1; shift
  run "$LOGS/$name.log" in_venv "$RDSP_VENV" "$RDSP" env HF_HOME="$DATA_DIR/hf" DS_BUILD_OPS=0 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True RAY_ADDRESS="${RAY_ADDRESS:-auto}" \
    python train_vl.py --model "Qwen/$MODEL" --dataset "exported:$DATA_DIR/rows/$MODEL" \
    --steps "$STEPS" $RDSP_FLAGS --moe-experts "${MOE_EXPERTS:-hf}" "$@"
}

recipe() {  # the recipe on the exported rows, for $STEPS steps
  local name=$1 file=$2; shift 2
  run "$LOGS/$name.log" in_venv "$RDSP_VENV" "$RDSP" env HF_HOME="$DATA_DIR/hf" DS_BUILD_OPS=0 \
    RAY_ADDRESS="${RAY_ADDRESS:-auto}" DATA="exported:$DATA_DIR/rows/$MODEL" \
    bash "recipes/$file" --steps "$STEPS" "$@"
}

bridge() {
  local name=$1 tp=$2 pp=$3; shift 3
  local launcher=scripts/training/run_recipe.py prefix="" extra=""
  if [ "${BRIDGE_REPLAY:-0}" = 1 ]; then  # every batch built before step 1
    launcher=/rdsp/bench/compare/lib/bridge_replay.py prefix="BRIDGE_REPLAY_STEPS=$STEPS"
  fi
  [ "$tp" = 1 ] && extra="model.sequence_parallel=false"
  [ "${RECOMPUTE:-0}" = 1 ] && extra="$extra $BRIDGE_RECOMPUTE"
  run "$LOGS/$name-node$NODE_RANK.log" container "$prefix python -m torch.distributed.run \
$(torchrun_args 29411) $launcher --recipe $RECIPE --step_func qwen3_vl_step $BRIDGE_TRAIN \
train.train_iters=$STEPS model.tensor_model_parallel_size=$tp model.pipeline_model_parallel_size=$pp \
$BRIDGE_COMMON $extra $*"
}

mimo() {
  local name=$1 images=$2 language=$3 rows=$4 procs=$5
  [ "$NODE_RANK" = 1 ] && procs=$6
  local launcher=examples/megatron_mimo/qwen35_vl/finetune_qwen35_vl.py
  run "$LOGS/$name-node$NODE_RANK.log" container "cp $launcher /tmp/mimo.py && \
python /rdsp/bench/compare/lib/patch_mimo.py /tmp/mimo.py && MIMO_RECOMPUTE=0 MIMO_REPLAY=1 \
MIMO_PIN=${MIMO_PIN:-1} python -m torch.distributed.run $(torchrun_args 29412 "$procs") /tmp/mimo.py \
$MIMO_TRAIN --train-iters $STEPS --micro-batch-size $rows --run-name $name \
--component language=$language --component images=$images"
}

titan() {
  local name=$1 config=$2 assets
  assets=$(ls -d "$DATA_DIR"/hf/hub/models--Qwen--"$MODEL"/snapshots/* 2>/dev/null | head -1 || true)
  run "$LOGS/$name-node$NODE_RANK.log" in_venv "$TITAN_VENV" "$TITAN_DIR" env \
    PYTHONPATH="$BENCH/torchtitan" HF_ASSETS="$assets" EXPORTED="$DATA_DIR/rows/$MODEL" \
    ROWS=$GBS SEQ=$SEQ STEPS="$STEPS" MB_ROWS="${MB_ROWS:-1}" LOG_RANK=0 \
    PYTORCH_ALLOC_CONF=expandable_segments:True \
    torchrun $(torchrun_args 29413) --local-ranks-filter 0 --role rank --tee 3 \
    -m torchtitan.train --module cord_qwen35 --config "$config"
}
