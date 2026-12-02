# Benchmark results

Qwen3.5 on CORD-v2, two AWS p5.48xlarge nodes (16 H100, NVLink inside a node, EFA between nodes). Step time is the median time per training step; lower is better. A row with several runs gives their average. Commands and settings: [bench/README.md](../bench/README.md).

## Qwen3.5-35B-A3B

128 rows a step.

| System | Layout | Recompute | Rows per GPU per microbatch | Runs | Step time | Tokens/s per GPU used |
|---|---|---|---|---|---|---|
| rdsp | vision encoder on a 4-GPU stage, then 6 stages of 2 GPUs; Liger's fused expert kernel | every language layer | 2 | 3 | 5.41 s | 3,029 |
| rdsp, Hugging Face experts | the same | every language layer | 2 | 3 | 6.51 s | 2,517 |
| Megatron-Bridge | TP1 × PP2 × EP8 from NVIDIA's H100 recipe, HybridEP communication | none | 1 | 1 | 7.93 s | 2,066 |
| TorchTitan | FSDP over 16 GPUs + EP8 inside each node | none | 1 | 1 | 8.93 s | 1,834 |

- rdsp is 1.47× Megatron-Bridge and 1.65× TorchTitan. With Hugging Face's own experts instead of Liger's kernel, it is 1.22× Megatron-Bridge.
- Without HybridEP, Megatron-Bridge took 8.96 s.
- MegatronMIMO cannot train this model: its MoE checkpoint conversion fails and its launcher has no expert parallelism.

## Qwen3.5-27B

128 rows a step.

| System | Layout | Recompute | Rows per GPU per microbatch | Runs | Step time | Tokens/s per GPU used |
|---|---|---|---|---|---|---|
| rdsp | vision encoder on a 2-GPU stage, then 7 stages of 2 GPUs | every language layer | 1 | 3 | 11.52 s | 1,423 |
| rdsp, FP32 gradients and master | the same | every language layer | 1 | 1 | 11.42 s | 1,435 |
| rdsp | PP8 × DP2, measured cut | every layer | 1 | 3 | 11.95 s | 1,371 |
| TorchTitan | FSDP over each node's 8 GPUs, DP2 across the nodes | every layer | 1 | 1 | 13.36 s | 1,227 |
| Megatron-Bridge | PP8 × DP2, at rdsp's measured cut | every layer | 2 | 1 | 13.39 s | 1,223 |

- rdsp is 1.16× Megatron-Bridge and 1.16× TorchTitan.
- Megatron-Bridge runs at rdsp's cut because its own even split ran out of memory. At one row per GPU it took 16.09 s.
- The FP32 row ran on another pair of the same machines with newer code, so it is not a comparison. Without the 16-bit remainder the fullest stage peaked at 63.0 GiB of 79, against 52.4 GiB with it.

## Qwen3.5-9B

128 rows a step, no recompute. Every system trained on images prepared before step 1.

| System | Layout | Rows per GPU per microbatch | Runs | Step time | Tokens/s per GPU used |
|---|---|---|---|---|---|
| rdsp | vision encoder on a 4-GPU stage, then 6 stages of 2 GPUs | 2 | 1 | 3.17 s | 5,171 |
| Megatron-Bridge | DP16 | 1 | 1 | 3.23 s | 5,073 |
| TorchTitan | FSDP over each node's 8 GPUs, DP2 across the nodes | 1 | 1 | 4.93 s | 3,325 |

- rdsp is 1.02× Megatron-Bridge, a tie, and 1.56× TorchTitan.
- Preparing images while training, its default, took Megatron-Bridge 3.28 s.

## MegatronMIMO

128 rows a step, rdsp on MIMO's own layouts, one pair of machines. MIMO's launcher was patched to use BF16 gradients and the 16-bit-remainder master, as rdsp does. Both systems trained on images prepared before step 1, with each process pinned to its GPU's CPUs.

| Model | Layout | GPUs | System | Runs | Step time | Tokens/s per GPU used |
|---|---|---|---|---|---|---|
| 9B | 8 vision GPUs + DP8 | 16 | rdsp | 3 | 3.55 s | 4,610 |
| 9B | 8 vision GPUs + DP8 | 16 | MegatronMIMO | 2 | 3.71 s | 4,416 |
| 27B | 1 vision GPU + TP4 × PP2, 2 rows a microbatch | 9 | rdsp | 3 | 14.12 s | 2,062 |
| 27B | 1 vision GPU + TP4 × PP2, 2 rows a microbatch | 9 | MegatronMIMO | 2 | 14.90 s | 1,955 |

- rdsp's throughput is 1.04× MIMO's on the 9B and 1.05× on the 27B.
- MIMO trains on the mean loss per microbatch, rdsp on the mean over the step's tokens. The first step's loss agrees within 0.03%.
- Without pinning, MIMO took 3.79 s on the 9B and 15.07 s on the 27B.
- MIMO's most efficient 9B layout, 2 vision GPUs + DP8 on 10 GPUs, took 4.52 s (5,803 tokens/s per GPU; one run, not pinned). rdsp's run on it is left out: three of its ten counted steps took 8–10 s, for an unknown reason.

## rdsp code versions

The tables were not all rerun with the latest code.

| Rows | rdsp code |
|---|---|
| 35B-A3B; 27B except the FP32 row | before the step's data was sent to the stages as arrays (`wire.py`) |
| 27B FP32 row; 9B | with the data sent as arrays |
| MegatronMIMO | later code, with the speed-ups listed under environment variables in GETTING_STARTED |

## TorchTitan with more rows per GPU

TorchTitan ran faster with several rows per GPU per microbatch, but its first-step loss then came out lower than at one row, and lower than every other system's. The cause is unknown, so the tables use its one-row runs.

| Model | Rows per GPU | Step time | First-step loss against one row |
|---|---|---|---|
| 35B-A3B | 8 | 3.95 s | 23% lower |
| 27B | 4 | 7.33 s | 10% lower |
| 9B | 2 | 2.79 s | 0.7% lower |

## Qwen3.5-35B-A3B, 50-step runs

The runs behind the blog's Figure 2: one run each, Hugging Face's experts, 128 rows a step. Both rdsp runs chose their own cuts by timing.

| System | Layout | Recompute | Step time | Tokens/s per GPU |
|---|---|---|---|---|
| rdsp | vision encoder on a 4-GPU stage, then 6 stages of 2 GPUs; 32 microbatches of 4 rows | every layer | 6.38 s | 2,567 |
| Megatron-Bridge | TP1 × PP2 × EP8 from NVIDIA's H100 recipe; 16 microbatches of 8 rows | none | 8.67 s | 1,890 |
| rdsp | PP8 × DP2; 64 microbatches of 2 rows | vision encoder only | 9.60 s | 1,707 |

## Validated layouts

Each layout matches the unsplit model on GPUs, with real DeepSpeed and NCCL (`tests/integration/`): loss within 1e-4 (2e-2 for the bf16 baseline), plus checkpoint resume and recovery from a killed GPU process.

| Layout | Stages | Model |
|---|---|---|
| Two-stage baseline | 1 GPU, 1 GPU | Qwen3-0.6B, bf16 |
| Different data parallelism and ZeRO stage per stage | DP4 with ZeRO-2, DP2 with ZeRO-1, DP2 with ZeRO-0 | tiny model, fp32 |
| Tensor parallelism inside a stage | 1 GPU, TP2, TP2 × DP2 | tiny Qwen3, fp32 |
| Expert parallelism inside a stage, also on the TP GPUs | 1 GPU, EP4, EP2 on TP2 | tiny Qwen3-MoE, fp32 |
| Sequence parallelism inside a stage | SP2, SP2 × DP2, 1 GPU | tiny Qwen3, fp32 |
| All four combined on one 8-GPU node | SP2, TP2, EP2 on TP2, TP2 | tiny Qwen3-MoE, fp32 |
| Vision encoder on the first stage, its own stage, or every GPU | 4 GPUs | tiny Qwen3.5-VL, fp32 |
