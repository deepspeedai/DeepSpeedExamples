#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
# Table 1 and Figure 2: Qwen3.5-35B-A3B on 16 GPUs. Usage: bash bench/qwen35_35b.sh <system>
#   rdsp            vision encoder on a 4-GPU stage, 6 language stages of 2 GPUs, Liger's expert kernel
#   rdsp-hf         the same with Hugging Face's experts
#   bridge          Megatron-Bridge: NVIDIA's TP1 x PP2 x EP8 with HybridEP          (on every node)
#   torchtitan      FSDP over 16 GPUs + EP8                                          (on every node)
#   figure2-vision  50 steps, vision encoder on a 4-GPU stage, Hugging Face's experts
#   figure2-pp8     50 steps, 8 stages of 2 GPUs
set -euo pipefail
MODEL=Qwen3.5-35B-A3B
. "$(dirname "$0")/lib/common.sh"
LOGS=$LOGS/qwen35_35b

case "${1:-}" in
  rdsp)
    export MOE_EXPERTS=liger RDSP_P2P_TIMEOUT_S=900   # Liger compiles its kernel on the first step
    rdsp rdsp --stages 7 --cuts 0,measured --stage 0:gpus=4,tp=1,zero=1 $(stages 1 6 2 recompute=1) \
      --rows 4 --microbatches 32 ;;
  rdsp-hf)
    rdsp rdsp-hf --stages 7 --cuts 0,measured --stage 0:gpus=4,tp=1,zero=1 $(stages 1 6 2 recompute=1) \
      --rows 4 --microbatches 32 ;;
  bridge)
    export CONTAINER_ENV="CUDA_DEVICE_MAX_CONNECTIONS=32 NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8 \
NVLINK_DOMAIN_SIZE=8 USE_MNNVL=0"
    bridge bridge 1 2 model.expert_model_parallel_size=8 model.batch_p2p_comm=false \
      model.batch_p2p_sync=false "\"model.pipeline_model_parallel_layout='Et*17|t*23L'\"" \
      model.moe_token_dispatcher_type=flex model.moe_flex_dispatcher_backend=hybridep \
      model.moe_hybridep_num_sms=16 model.moe_permute_fusion_into_hybridep=true ;;
  torchtitan)
    titan torchtitan qwen35_35b_a3b_cord_fsdp16_ep8_bf16 ;;
  figure2-vision)
    STEPS=50 rdsp figure2-vision --stages 7 --cuts 0,measured \
      --stage 0:gpus=4,tp=1,zero=1,recompute=1 $(stages 1 6 2 recompute=1) --rows 4 --microbatches 32 ;;
  figure2-pp8)
    STEPS=50 rdsp figure2-pp8 --stages 8 --cuts measured \
      --stage 0:gpus=2,tp=1,zero=1,recompute_blocks=0 $(stages 1 7 2) --rows 2 --microbatches 64 ;;
  *) sed -n 4,10p "$0"; exit 1 ;;
esac
