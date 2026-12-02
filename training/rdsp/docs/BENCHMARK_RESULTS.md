# Benchmark results

Every result rdsp has published, with its layout and caveats. Step time is the median time per training step; lower is better. The commands and settings behind each number are in [bench/README.md](../bench/README.md).

- [Qwen3.5-9B to 35B-A3B on H100](#qwen35-9b-to-35b-a3b-on-h100)
- [Validated layouts](#validated-layouts)

## Qwen3.5-9B to 35B-A3B on H100

These runs used AWS p5.48xlarge nodes, each with 8× H100 80 GB linked by NVLink. A row with several runs gives their average.

**Code versions.** rdsp's code changed between these tables, and the older tables were not rerun with the newer code.

| Rows | rdsp code |
|---|---|
| 35B-A3B and 27B on two nodes, except the 27B FP32 row | before each step's data was sent to the stages as plain arrays (`wire.py`) |
| 27B FP32 row, 9B on two nodes | with the data sent as arrays |
| MegatronMIMO on two nodes | later code, with the defaults listed under that table |

**Images.** On the 9B and in both two-node MegatronMIMO comparisons, every system trained on images prepared before step 1. Everywhere else, Megatron-Bridge and MegatronMIMO prepare them while they train. rdsp and TorchTitan always replay the rows that Bridge's loader prepared, in the same order.

**TorchTitan rows.** TorchTitan ran faster with several rows per GPU per microbatch, but its first-step loss on the same weights and rows was lower than at one row, and lower than every other system's. The cause is not known and may be in our setup, so the tables use its one-row runs.

| Model | Rows per GPU | TorchTitan step time | First-step loss against one row |
|---|---|---|---|
| 35B-A3B | 8 | 3.95 s | 23% lower |
| 27B | 4 | 7.33 s | 10% lower |
| 9B | 2 | 2.79 s | 0.7% lower |

### Qwen3.5-35B-A3B, 16 GPUs on two nodes

128 rows a step.

| System | Layout | Recompute | Rows per GPU per microbatch | Runs | Step time | Tokens/s per GPU used |
|---|---|---|---|---|---|---|
| rdsp | vision encoder on a 4-GPU stage, then 6 stages of 2 GPUs; Liger's fused expert kernel | every language layer | 2 | 3 | 5.41 s | 3,029 |
| rdsp, Hugging Face experts | the same | every language layer | 2 | 3 | 6.51 s | 2,517 |
| Megatron-Bridge | TP1 × PP2 × EP8 from NVIDIA's H100 recipe, 17 and 23 layers on its two stages, no interleaved stages, HybridEP communication | none | 1 | 1 | 7.93 s | 2,066 |
| TorchTitan | FSDP over 16 GPUs + EP8 inside each node | none | 1 | 1 | 8.93 s | 1,834 |

rdsp is 1.47× Megatron-Bridge and 1.65× TorchTitan. MegatronMIMO cannot train this model: in NeMo 26.08 its MoE checkpoint conversion fails, and its launcher accepts no expert parallelism.

**Read with care:**
- **Single runs.** Megatron-Bridge and TorchTitan ran once each. rdsp's three runs took 5.44, 5.51 and 5.28 s.
- **Expert kernels.** Liger-Kernel is a library of fused GPU kernels for Hugging Face models. rdsp's 1.47× uses its fused expert kernel. With Hugging Face's own experts, rdsp is 1.22× Megatron-Bridge.
- **Bridge's communication.** HybridEP is the Megatron-Core dispatcher that sends tokens to their experts in NVIDIA's 16-GPU H100 recipe. Without it, Bridge took 8.96 s.

### Qwen3.5-27B, 16 GPUs on two nodes

128 rows a step. Every run but the FP32 one used the same two nodes.

| System | Layout | Recompute | Rows per GPU per microbatch | Runs | Step time | Tokens/s per GPU used |
|---|---|---|---|---|---|---|
| rdsp | vision encoder on a 2-GPU stage, then 7 stages of 2 GPUs | every language layer | 1 | 3 | 11.52 s | 1,423 |
| rdsp, FP32 gradients and master | the same | every language layer | 1 | 1 | 11.42 s | 1,435 |
| TorchTitan | FSDP over the 8 GPUs of each node, DP2 across the nodes | every layer | 1 | 1 | 13.36 s | 1,227 |
| Megatron-Bridge | PP8 × DP2, at rdsp's measured cut | every layer | 2 | 1 | 13.39 s | 1,223 |
| rdsp | PP8 × DP2, measured cut | every layer | 1 | 3 | 11.95 s | 1,371 |

rdsp is 1.16× Megatron-Bridge and 1.16× TorchTitan.

**Read with care:**
- **Single runs.** TorchTitan and Megatron-Bridge ran once each. rdsp's three runs of its best layout took 11.63, 11.62 and 11.31 s.
- **Memory without the 16-bit remainder.** The other rdsp rows keep the FP32 master weights as the BF16 weights plus a 16-bit remainder. Without it, the fullest stage peaked at 63.0 GiB of 79 during calibration, against 52.4 GiB with it. The FP32 run used another pair of the same machines and newer code, so its step time is not a comparison.
- **Bridge's cut.** Bridge uses rdsp's measured cut, because its own even split ran out of memory on 8 GPUs. A profile of one node showed Bridge's first stage busy 85% of the time and its other stages waiting 45–56% of theirs. A lighter first stage for Bridge is untested.
- **Rows per microbatch.** Bridge's PP8 × DP2 took 16.09 s at one row per GPU, rdsp's setting on that layout.

### Qwen3.5-9B, 16 GPUs on two nodes

128 rows a step, no recompute.

| System | Layout | Rows per GPU per microbatch | Runs | Step time | Tokens/s per GPU used |
|---|---|---|---|---|---|
| rdsp | vision encoder on a 4-GPU stage, then 6 stages of 2 GPUs | 2 | 1 | 3.17 s | 5,171 |
| Megatron-Bridge | DP16 | 1 | 1 | 3.23 s | 5,073 |
| TorchTitan | FSDP over the 8 GPUs of each node, DP2 across the nodes | 1 | 1 | 4.93 s | 3,325 |

rdsp is 1.02× Megatron-Bridge, a tie, and 1.56× TorchTitan.

**Read with care:**
- **Runs.** Each system ran once. rdsp and Megatron-Bridge ran on the same pair of machines, TorchTitan on another pair of the same type.
- **Images.** Preparing images while training, as Bridge does by default, took Bridge 3.28 s (three runs on another pair) against 3.23 s here.
- **Bridge at two rows per GPU.** It failed with its gradient-reduce and weight-gather overlap on, and was not tried without them.

### MegatronMIMO, two nodes

128 rows a step, rdsp on MIMO's own layouts. All rows come from one pair of machines. MIMO's launcher was patched to use BF16 gradients and the 16-bit-remainder master, as rdsp does. Both systems ran each process on the CPUs of its GPU's socket.

| Model | Layout | GPUs | System | Runs | Step time | Tokens/s per GPU used |
|---|---|---|---|---|---|---|
| 9B | 8 vision GPUs + DP8 | 16 | rdsp | 3 | 3.55 s | 4,610 |
| 9B | 8 vision GPUs + DP8 | 16 | MegatronMIMO | 2 | 3.71 s | 4,416 |
| 27B | 1 vision GPU + TP4 × PP2, 2 rows a microbatch | 9 | rdsp | 3 | 14.12 s | 2,062 |
| 27B | 1 vision GPU + TP4 × PP2, 2 rows a microbatch | 9 | MegatronMIMO | 2 | 14.90 s | 1,955 |

rdsp's throughput is 1.04× MIMO's on the 9B and 1.05× on the 27B. The runs of one row lie within 1% of each other.

**Defaults in this code.** These are on by default and switch off with the variable shown.

| Default | Where it applies | Switch off |
|---|---|---|
| Weight gradients added inside the matmul that computes them | ZeRO 0 and 1 stages without offload or expert parallelism | `RDSP_FUSED_GRAD_ADD=0` |
| One all-reduce for layers that share an input | tensor-parallel stages | `RDSP_SHARE_TP_ALLREDUCE=0` |
| CPU pinning | every stage worker | `RDSP_PIN_CPUS=0` |
| Python heap frozen after the first step | every stage worker | `RDSP_FREEZE_HEAP=0` |

Without clipping or loss scaling, ZeRO's gradient norm is not computed, so `get_global_grad_norm()` returns 0.

**Read with care:**
- **Code.** One of the three 27B rdsp runs predates a change to the loss, which the 27B does not use.
- **Losses.** The first step agrees within 0.03% on both models. Later steps differ between the two systems: on the 27B, the fifth step is 0.103–0.109 with rdsp and 0.082–0.084 with MIMO.
- **Recompute and cut.** On the 27B, rdsp recomputes one block of the first language stage and puts 33 blocks there and 31 on the last one, chosen by timing a few cuts. MIMO recomputes nothing.
- **MIMO's 27B at four rows.** It was not run in these settings. A run with images prepared while training took 17.33 s with full recompute, against 17.24 s at two rows.
- **Pinning.** Without it, MIMO takes 3.79 s on the 9B and 15.07 s on the 27B (one run each).
- **MIMO's most efficient 9B layout.** It is 2 vision GPUs + DP8 on 10 GPUs: 4.52 s, 5,803 tokens/s per GPU (one run, prepared images, not pinned). rdsp's run on it had three steps of 8-10 s among the ten counted, cause not known, so the table leaves it out.
- **Layouts that failed.** Language models on TP4 × PP2 or TP2 × PP4 with eight vision GPUs (9B) stopped with a gradient of the wrong shape (948 rows against 950). With two vision GPUs the 27B stopped on the same error (946 against 972) or on MIMO's rule that the vision encoder's data parallelism may not exceed the language model's. MIMO's 9B layout ran out of memory at two rows per GPU without recompute, and so did rdsp's.

### Qwen3.5-35B-A3B, 50-step runs

Single 50-step runs with Hugging Face's experts, 128 rows a step, on two nodes.

| System | Layout | Recompute | Step time | Tokens/s per GPU |
|---|---|---|---|---|
| rdsp | vision encoder on a 4-GPU stage, then 6 stages of 2 GPUs; 32 microbatches of 4 rows | every layer | 6.38 s | 2,567 |
| Megatron-Bridge | TP1 × PP2 × EP8 from NVIDIA's H100 recipe, 17 and 23 layers on its two stages, no interleaved stages; 16 microbatches of 8 rows | none | 8.67 s | 1,890 |
| rdsp | PP8 × DP2; 64 microbatches of 2 rows | vision encoder only | 9.60 s | 1,707 |

Both rdsp runs chose their own cuts by timing. The vision stage's width, 4, comes from the PP8 × DP2 run.

## Validated layouts

Each layout below matches the unsplit model on GPUs, with real DeepSpeed and NCCL, within the tolerances listed under the table. The tests are in `tests/integration/`.

| Layout | Stages | Model |
|---|---|---|
| Two-stage baseline | 1 GPU, 1 GPU | Qwen3-0.6B, bf16 |
| Different data parallelism on neighbouring stages | 1 GPU, DP2, 1 GPU | tiny model, fp32 |
| Different GPU counts per stage | DP2, DP4, DP2 | tiny model, fp32 |
| Different data parallelism and ZeRO stage per stage | DP4 with ZeRO-2, DP2 with ZeRO-1, DP2 with ZeRO-0 | tiny model, fp32 |
| Tensor parallelism inside a stage (AutoTP) | 1 GPU, TP2, TP2 × DP2 | tiny Qwen3, fp32 |
| Expert parallelism inside a stage (AutoEP), also folded onto TP | 1 GPU, EP4, EP2 on the same GPUs as TP2 | tiny Qwen3-MoE (8 experts, top-2), fp32 |
| Sequence parallelism inside a stage (Ulysses) | SP2, SP2 × DP2, 1 GPU | tiny Qwen3, fp32 |
| The four stage kinds combined, on one 8-GPU node | SP2 with ZeRO-2, TP2 with ZeRO-1, EP2 folded onto TP2, TP2 | tiny Qwen3-MoE, fp32 |
| Vision encoder on the first stage, on its own stage, or on every GPU | 4 GPUs | tiny Qwen3.5-VL, fp32 |

AutoTP and AutoEP are DeepSpeed's automatic tensor and expert parallelism for Hugging Face models.

**What was checked.**
- **Two-stage baseline** (2× L4): loss within 2e-2 (relative) of the unsplit model in bf16, for training and evaluation; the loss decreases; each step reads exactly its microbatches; evaluation leaves the weights unchanged.
- **Every other layout** (8× L4): loss within 1e-4 (relative) of the unsplit model, trained with SGD with momentum; each step reads exactly its microbatches; a checkpoint loads into a fresh pipeline built from different random weights; after one GPU's process is killed, the pipeline recovers.
- **Per-parameter updates** match the unsplit model within 2.4e-5 with TP, SP and the combined layout, and within 3e-4 with EP folded onto TP.
- **Vision placements** (4× L40S): each matches the unsplit model (`tests/integration/test_vl_layouts_gpu.py`).

The 32-GPU, four-node form of the combined layout has not run. Placement across nodes and node-local checkpoints in it are untested.
