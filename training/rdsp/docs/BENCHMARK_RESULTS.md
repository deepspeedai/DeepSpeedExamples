# Benchmark results

Every result rdsp has published, with its layout and caveats. Step time is the median time per training step; lower is better. The commands and settings behind each number are in [GETTING_STARTED.md](GETTING_STARTED.md#reproducing-the-blogs-results).

- [Qwen3.5-9B to 35B-A3B on H100](#qwen35-9b-to-35b-a3b-on-h100)
- [Qwen3.5-2B and 4B on one node](#qwen35-2b-and-4b-on-one-node)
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
| TorchTitan | FSDP over 16 GPUs + EP8 inside each node; 8 microbatches of 16 rows | none | 9.11 s | 1,798 |
| rdsp | PP8 × DP2; 64 microbatches of 2 rows | vision encoder only | 9.60 s | 1,707 |

Both rdsp runs chose their own cuts by timing. The vision stage's width, 4, comes from the PP8 × DP2 run.

### Qwen3.5-27B, 8 GPUs on one node

64 rows a step. rdsp runs eight 1-GPU stages at its measured cut and sets the layers each stage recomputes. Megatron-Bridge runs PP8 at rdsp's measured cut, because its even split runs out of memory, with every layer recomputed. TorchTitan runs FSDP over 8 GPUs with every layer recomputed.

| Rows per microbatch | rdsp | Megatron-Bridge | TorchTitan FSDP |
|---|---|---|---|
| 1 | 10.66 s (1,537 tokens/s per GPU) | 15.13 s (1,083) | 13.16 s (1,245) |
| 2 | 9.28 s | 9.78 s | |
| 4 | 11.33 s | 10.47 s | |
| 8 | out of memory | out of memory | |

**Read with care:**
- **Machines.** rdsp and Bridge ran on the same machine, TorchTitan on another machine of the same type.
- **rdsp with every layer recomputed.** On another machine of the same type, it took 11.09 s at 1 row and 10.03 s at 2 rows.
- **Bridge's spread.** Bridge at 1 row took 14.34–15.13 s across four machines.
- **Bridge's recompute.** At 2 rows per microbatch, Bridge's lighter recompute settings ran out of memory.
- **Other layouts.** Bridge TP2 × PP2 × DP2 took 17.47 s, TorchTitan TP4 × FSDP2 38.16 s.

### Vision encoder alone

The Qwen3.5-27B encoder on one H100, 64 CORD-v2 images, every layer recomputed.

| Per image, median of three runs | Megatron-Bridge | Hugging Face (rdsp) |
|---|---|---|
| Forward and backward, 1 image per call | 173 ms | 114 ms |
| GPU work in that | 74 ms | 62 ms |
| The same at 8 images per call | 75 ms | 65 ms |

In the forward pass, Bridge's encoder runs 1,238 GPU kernels per image and Hugging Face's 782.

### MegatronMIMO, 5 and 9 GPUs

Both systems give the vision encoder one GPU and the language model the same layout, with no recompute. The 9B ran on one node with 64 rows a step. The 27B ran on 9 GPUs of two nodes with 128 rows a step, for 10 steps.

| Model | Language layout | GPUs | rdsp | MIMO | Tokens/s per GPU, rdsp / MIMO |
|---|---|---|---|---|---|
| 9B | TP2 × PP2 | 5 | 8.63 s | 9.32 s | 3,039 / 2,814 |
| 9B | TP2 × DP2 | 5 | 7.73 s | 8.41 s | 3,391 / 3,116 |
| 27B | TP4 × PP2 | 9 | 31.23 s | 30.82 s | 933 / 945 |

rdsp's 27B run had profiling on (`--profile`), which synchronizes the GPU per reading and slows each step.

## Qwen3.5-2B and 4B on one node

rdsp against MegatronMIMO and Megatron-Bridge, training Qwen3.5-2B and 4B on CORD-v2. The first set ran on one AWS g7.48xlarge: 8× RTX PRO 4500 Blackwell, 32 GB, PCIe, no NVLink. A 4B set on 8× H100 with NVLink follows. Settings and commands: [GETTING_STARTED.md](GETTING_STARTED.md#reproducing-the-qwen35-2b-and-4b-results). `python bench/common/summarize.py <log directory>` prints the table rows from a run's logs.

### 8× RTX PRO 4500, PCIe

Median over steps 6–50 of one 50-step run, 64 rows of up to 2,048 tokens a step. Cost assumes $5.32/h for 8 GPUs, prorated to 5 for the MIMO layout.

| Model | Layout | Megatron | rdsp | Step time | Megatron tok/s | rdsp tok/s | Megatron tok/s per GPU | rdsp tok/s per GPU | Megatron $/M tok | rdsp $/M tok |
|---|---|---|---|---|---|---|---|---|---|---|
| 2B | Vision 1 GPU + language TP2×DP2, vs MIMO | 9.64 s | 8.30 s | −14% | 13,595 | 15,796 | 2,719 | 3,159 | 0.068 | 0.058 |
| 2B | TP2×PP2×DP2, vs Bridge | 7.39 s | 5.30 s | −28% | 17,740 | 24,745 | 2,218 | 3,093 | 0.083 | 0.060 |
| 4B | TP2×PP2×DP2, vs Bridge | 10.04 s | 8.69 s | −13% | 13,058 | 15,087 | 1,632 | 1,886 | 0.113 | 0.098 |
| 4B | TP4×PP2×DP1, vs Bridge | 15.93 s | 13.29 s | −17% | 8,229 | 9,866 | 1,029 | 1,233 | 0.180 | 0.150 |

Loss: every pair starts from the same step-0 loss. Over steps 1–49, rdsp's mean difference from Megatron is +0.0005 (2B MIMO layout), +0.003 (4B TP2×PP2×DP2) and −0.0024 (4B TP4×PP2×DP1). Steps 4–5 vary by up to 0.08 between repeated runs of either system, from GPU kernels that aren't bit-for-bit deterministic.

**Read with care:**
- **Second machine.** The 4B Megatron numbers come from a second machine of the same type.
- **Not equal work against Bridge.** Megatron-Bridge pads every row to 2,048 whenever it pipelines (`dataset.pad_to_max_length`, forced when PP > 1). rdsp pads each microbatch to its longest row. So in the vs-Bridge rows Bridge computes about 2 positions per real token against rdsp's 1.1–1.2.
- **MIMO's padding.** It changes MIMO's step time little: 9.60 s with dynamic padding against 9.64 s.

### 8× H100, NVLink

Qwen3.5-4B on one AWS p5.48xlarge: 8× H100 SXM 80 GB, every pair of GPUs linked by NVLink through NVSwitch (`nvidia-smi topo -m`: NV18). Same software, data, settings and recipes as the PCIe set. Cost assumes $22.28/h for 8 GPUs (spot, us-east-2).

| Layout | Megatron | rdsp | Step time | Megatron tok/s | rdsp tok/s | Megatron tok/s per GPU | rdsp tok/s per GPU | Megatron $/M tok | rdsp $/M tok |
|---|---|---|---|---|---|---|---|---|---|
| Vision 1 GPU + language TP2×DP2, vs MIMO | 7.99 s | 7.89 s | −1% | 16,413 | 16,606 | 3,283 | 3,321 | 0.236 | 0.233 |
| TP2×PP2×DP2, vs Bridge | 8.79 s | 6.49 s | −26% | 14,917 | 20,208 | 1,865 | 2,526 | 0.415 | 0.306 |
| TP4×PP2×DP1, vs Bridge | 18.24 s | 12.30 s | −33% | 7,184 | 10,658 | 898 | 1,332 | 0.861 | 0.581 |
| Colocated vision + language TP2×PP2×DP2 (rdsp only) | — | 5.62 s | | | 23,322 | — | 2,915 | | 0.265 |

Loss: every pair starts from the same step-0 loss. Over steps 1–49, rdsp's mean difference from Megatron is +0.003, −0.003 and −0.008, and colocated's from Megatron-Bridge TP2×PP2×DP2 is −0.002.

Per GPU, MIMO's 5-GPU layout is the most efficient here (3,283 and 3,321 tokens/s per GPU). Colocated is the fastest per step and the second most efficient per GPU (2,915).

**Read with care:**
- **One round.** No repeats, so no spread.
- **The host CPU limits launch-heavy runs.** This instance has an AMD EPYC 7R13. A torch-profiler step on rdsp's language GPUs in the MIMO layout shows the CPU busy for the whole step while GPU kernels run for only part of it. The layout is bound by kernel launches, not by the GPUs, which is why it ends in a near-tie. Megatron's TP4×PP2×DP1 (64 one-row microbatches per GPU, 26.7 TFLOP/s per GPU) is slower here than on the PCIe GPUs, most likely for the same reason. That is an inference, since its profiler trace was lost, and it inflates the −33%.
- **rdsp's TP4 split is off on H100.** Stage 0 (vision encoder + 12 layers) is busy 12.1 s per step while stage 1 waits 3.2 s. The balanced estimate doesn't model how much less efficiently the encoder's small matrices run under TP4.
- **Colocated ran without compiling the encoder.** The measured run's per-stage `compile_vision` does not apply to a colocated encoder. `recipes/qwen35-4b-coloc-tp2pp2dp2.sh` compiles it with `--vision-compile` and is unmeasured.
- **NVLink was used by both systems.** With `NCCL_DEBUG=INFO`, every NCCL connection on both sides is `P2P/CUMEM`, with no `SHM` or `NET` fallback.
- **Defaults on both sides.** Megatron's TP communication overlap (`tp_comm_overlap`) is off in its stock recipe, as on PCIe. rdsp has no equivalent.

### The balanced cut

`--cuts balanced` estimates each stage's work before training ([ENGINEERING.md](ENGINEERING.md#balanced-cuts)). We checked it by timing every candidate cut for a few steps. Each cell is the number of decoder layers on stage 0, out of 24 for the 2B and 32 for the 4B:

| Layout | Even split | Balanced | Fastest measured |
|---|---|---|---|
| 2B TP2×PP2×DP2 | 12 | 5 (5.30 s) | 5 |
| 4B TP2×PP2×DP2 | 16 (out of memory) | 13 (8.69 s) | 13 |
| 4B TP4×PP2×DP1 | 16 (14.54 s) | 12 (13.29 s) | 11 (13.15 s) |

Under TP4 the estimate misses by one layer (about 1%): the encoder's small matrices lose efficiency when split four ways, and the estimate doesn't model that. Megatron used its default even split in every run. It accepts uneven splits through flags; we didn't tune them.

### What moved the numbers

rdsp started 40% slower than MegatronMIMO in MIMO's own layout. 2B step time after each change:

| Change | Step time |
|---|---|
| Start: encoder shares the first stage, with recompute | 13.51 s |
| Vision-only first stage: frees enough memory to drop recompute | 11.3 s |
| Prefetch: the next step's data (about 576 MB of images) ships while this step runs; dispatch fell from 1.1 s to 1 ms | 10.3 s (12-step run) |
| `torch.compile` on the vision encoder: its forward and backward fell from 7.8 s to 6.7 s per step | 9.62 s |
| Split-vocabulary loss: TP ranks keep their slice of the 248k-wide logits instead of gathering 2 GB per microbatch | 9.25 s |
| No padding mask: rows pad only on the right, so causal attention ignores the padding anyway, and SDPA picks its flash kernel | 9.05 s |
| bf16 gradients freed after fp32 accumulation (2 bytes per parameter less, as in Megatron), and padding per microbatch (1.71 → 1.20 padded tokens per real token) | 8.30 s |

Same chain for 4B TP2×PP2×DP2: 13.51 s → 11.57 s → 10.58 s → 8.71 s → 8.69 s. The freed gradients removed the out-of-memory errors that had forced recompute, and the balanced cut did the rest.

### Not included

- **4B in MIMO's layout.** Neither system fits it in 32 GB without recompute.
- **2B TP4.** Qwen3.5-2B has 2 key/value heads, which can't be split 4 ways.
- **9B and up.** These need 80 GB-class GPUs in these layouts.
- **Colocated vision on PCIe.** rdsp only; neither Megatron system supports it for Qwen3.5. 4B ran at 9.66 s, slower than TP2×PP2×DP2; 2B didn't fit.
- **Repeats.** One 50-step run per configuration.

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
