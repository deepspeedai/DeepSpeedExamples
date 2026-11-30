# Competitor audit, 2026-11-27

Before any GPU run, two independent reviewers read each competitor's source at the pinned version, its recipes and options, our run list and our earlier logs. Each looked for settings that would make that competitor faster than our list runs it. Neither saw our expected results. This file records what changed in `configs.tsv` and why. Memory figures are the reviewers' estimates from earlier logs, not measurements.

## TorchTitan (3c36a77)

| Change in `configs.tsv` | Why | Source |
|---|---|---|
| 35B: `t35b-fsdp16` replaced by `t35b-ep8-rc-rows8` (EP8, every block recomputed, 8 rows per GPU per microbatch) | The FSDP16 step is communication: NCCL takes about 83% of GPU time, matrix multiplies 6%. One microbatch a step instead of eight gathers the expert weights across the nodes once a step instead of eight times. Estimated about 45 GiB. | `bench_oct10/two_node_35b/results.md` (Nsight section) |
| 35B: `t35b-fsdp16-ep8-rows2` replaced by `t35b-ep8-rc-rows4` | EP8 holds 56.5 GiB at one row, about 24 GiB of it activations, so two rows without recompute would need about 80 GiB. | `bench/qwen35_35b/logs/fsdp16/run-qwen35_35b_a3b_cord_fsdp16_ep8_bf16-node0.log` |
| 35B: added `t35b-ep16` and `t35b-ep16-rc-rows8` (EP16: 16 whole experts a GPU, never gathered) | TorchTitan's mesh allows EP16, and the list already gives Bridge EP16. The all-to-all then crosses EFA. | TorchTitan `torchtitan/config/parallelism.py` (expert_parallel_degree) |
| 9B: `t9b-tp4fsdp4` replaced by `t9b-hsdp2x8` (FSDP inside each node, the nodes replicas) | Each microbatch's gathers and reduce-scatters stay on NVLink; the nodes all-reduce once a step. | TorchTitan `training_engine.py` |
| 9B: `t9b-tp2fsdp8` replaced by `t9b-fsdp16-noreshard-rows2` (`fsdp_reshard_after_forward="never"`) | One weight gather per microbatch instead of two. TorchTitan's TP on this model was 2.7× slower than FSDP (27B TP4 × DP2 38.19 s against FSDP8 with full recompute 14.22 s). | `bench_oct10/gap_round/box_logs_20261019/logs/run-qwen35_27b_cord_tp4dp2.log`, `run-qwen35_27b_cord_fsdp8_rc.log` |
| 27B: `t27b-fsdp16` (no recompute) replaced by `t27b-hsdp2x8-rc` | Without recompute the 27B needs about 46 GiB of activations a row (73.7 GiB at step 1 on FSDP8, before Adam's state). HSDP 2 × 8 gives each GPU the shard and work of the one-node FSDP8 run, which measured 13.16 s at 65.1 GiB: a proven floor. | `fit-qwen35_27b_cord_fsdp8.log`, `bench/torchtitan/logs/run-qwen35_27b_cord_fsdp8_rc_bf16.log` |
| 27B: `t27b-fsdp16-ffnrc-rows2` replaced by `t27b-fsdp16-rc-rows4` | Two rows without full recompute would not fit. Four rows with recompute is 2 accumulation passes instead of 8. | as above |
| Every TorchTitan config: NCCL flight recorder off (`comm.trace_buf_size=0`), structured logging off | Debugging aids, off for timing, as Bridge runs without its NaN checks. | TorchTitan `torchtitan/config/configs.py` (CommConfig, DebugConfig) |

New configs in `bench/torchtitan/cord_qwen35.py`: `qwen35_35b_a3b_cord_fsdp16_ep8_rc_bf16`, `qwen35_35b_a3b_cord_fsdp16_ep16_bf16` and its `_rc_bf16`, `qwen35_9b_cord_hsdp2x8_bf16`, `qwen35_9b_cord_fsdp16_noreshard_bf16`, `qwen35_27b_cord_hsdp2x8_rc_bf16`.

Considered and not taken:
- **CUDA graphs.** `disable_cuda_graphs=True` stays. TorchTitan captures the whole forward and backward pass, which needs fixed shapes, and image sizes vary from row to row.
- **Whole-model compile.** None exists for Qwen3.5 at 3c36a77: the experimental GraphTrainer covers llama3, qwen3 and deepseek_v3. TorchTitan's default compiled regions are already on.
- **`attn_backend="varlen"` (FlashAttention 3).** Small gain: only every fourth decoder layer is full attention, and the vision encoder stays on flex attention, which is already compiled. Taking it would also mean adding FlashAttention 3 to the TorchTitan environment.
- **`fsdp_defer_gradient_reduction`.** It is an alternative to the no-reshard row, but it would accumulate unsharded gradients in BF16 and cost +18 GB.
- **Data path.** `ExportedStepsSource` caches one step file while Grain reads with 16 threads, so threads can evict each other's cache. The logs show no slowdown over a run (35B EP8: 1,841 tokens/s per GPU at steps 6–20, 1,781 after step 30). Revisit only if screening shows TorchTitan's step time drifting.

## Megatron-Bridge v0.6.0 and Megatron-MIMO (NeMo 26.08)

Bugs in our helpers, fixed with tests:
- `m16_bridge` ignored `RECOMPUTE=1` (runs.sh's `STD_TRAIN` also forces `recompute_granularity=null`). Without the fix, the "-rc" rows duplicated other rows, and the 27B PP8 row would have run out of memory: on one node that layout fits only with full recompute.
- Bridge's TP4 × PP4 (16 GPUs, no data parallelism) pipeline crosses the nodes and lacked `model.batch_p2p_comm=false model.batch_p2p_sync=false`. These two flags fixed the 35B pipeline across the nodes (`bench_oct10/gap_round/plan.md`).
- `MIMO_RECOMPUTE` did not reach node 2: `both.sh` hands node 2 only the command. It is now inside the command.
- MIMO needs its microbatch to divide by every component's data-parallel size, so vision on 8 or 4 GPUs forced 8 or 4 rows a microbatch onto a language model with no data parallelism. Every 27B row but one would have run out of memory: 2 rows already peaked at 79.7 GB. The known best, 16.73 s, was missing (`bench_oct10/blog_round/results.md`).

| Change in `configs.tsv` | Why | Source |
|---|---|---|
| 27B: Bridge PP8, one 8-GPU pipeline per node, at rdsp's full measured cut (`layout_from_log.py megatron-layout`), 1 and 2 rows per microbatch, full recompute | On one node, 2 rows took 9.78 s against 15.13 s at 1. A full per-stage layout beat a first/last-only cut, 14.34 s against 16.51 s. Each 2-row Bridge microbatch matches rdsp's 4-row PP8 × DP2 run, so it gets that run's cut. | `bench_oct10/bridge_vs_rdsp/27b_tp1pp8dp1/results/nov21_images_per_pass.md`; `gap_round/box_logs_20261019/logs/bridge-gap-cut1.log` vs `bridge-f3l7-50.log` |
| 27B MIMO: vision on 1 or 2 GPUs, language TP4 × PP2, 1, 2 or 4 rows a microbatch (4 with `MIMO_RECOMPUTE=1`) | 16.73 s at 2 rows on this layout; 17.19 s at 4 rows with recompute, 68.6 GB. | `bench_oct10/blog_round/results.md` |
| 9B Bridge: TP1 × DP16, 1 and 2 rows per microbatch, in place of TP4 × DP4 at 1 row and TP2 × PP2 | Bridge's vision encoder is bound by kernel launches (123 ms per image forward and backward at 1 image a call), and tensor parallelism does not shorten it. TP1 × DP16 gives each GPU 8 images a step instead of 32, and drops the TP traffic. | `bench_oct10/encoder_test/results.md` |
| 9B MIMO: vision on 2 GPUs, language TP2 × DP4 (8 and 16 rows a microbatch) or DP8, in place of the 4-vision-GPU rows | On 5 GPUs, TP2 × DP2 matched TP2 × PP2 (6.07 s against 6.09 s) without pipeline bubbles. More vision GPUs made MIMO slower every time: 8.21, 8.40, 8.79 s. | `bench_oct10/blog_round/results.md`, `bench_oct10/mimo_vs_rdsp/sweep/results.md` |
| 35B Bridge: HybridEP dispatcher (`moe_token_dispatcher_type=flex`, `moe_flex_dispatcher_backend=hybridep`, its environment through `CONTAINER_ENV`) | NVIDIA's measured 16-GPU H100 setup (Bridge v0.7.1's recipe). Its config fields exist in v0.6.0's Megatron-Core. Whether NeMo 26.08 ships the HybridEP library is unverified: if not, the run fails at start, and the cell keeps its other rows. | Bridge v0.7.1 `recipes/qwen_vl/h100/qwen35_vl.py` |
| 35B Bridge: CUDA graphs on the router (`cuda_graph_impl=transformer_engine`, scope `moe_router, moe_preprocess`), replacing the duplicate "-rc" row | The perf recipe sets them, then switches them off for variable-length inputs. Ours are a fixed 2,048. | `perf_recipes/qwen_vl/h100/qwen35_vl.py`, `perf_recipes/qwen_vl/common.py` |
| Every Bridge row: TE's fused cross-entropy | The perf default. The SFT recipes use the native one, which keeps an FP32 vocabulary-sized buffer. | `perf_recipes/qwen_vl/_common.py` |
| 9B and 27B Bridge rows with data parallelism across the nodes: `ddp.overlap_grad_reduce=true ddp.overlap_param_gather=true` | The SFT recipes set both false. | `recipes/qwen_vl/h100/qwen35_vl.py` |
| Every MIMO row: `--num-workers 8` | The launcher's default is 2; Bridge runs with 8. | `examples/megatron_mimo/qwen35_vl/finetune_qwen35_vl.py` |

Considered and not taken:
- **35B Bridge EP8 × DP16 with selective recompute** (`recompute_modules=[moe_act,layernorm,core_attn]`). Without recompute it ran out of memory, and full recompute gave 10.68 s. It is the candidate for the cell's sixth slot if screening leaves room.
- **MIMO's NaN gradient check** stays on. It is hard-coded in the launcher, and turning it off would take a launcher change beyond the one the blog discloses. Listed in `SETTINGS.md`.
- **Bridge v0.7.x options** (vision CUDA graphs, vision recompute apart from the decoder, the MoE padding mask, MIMO sequence packing). Out of scope: the matrix keeps the blog's versions. Two of them would also break equal work: the padding mask skips padding in the MoE layers, and packing skips padding altogether.
- **MIMO on 35B-A3B.** It cannot run even in v0.7.1: the launcher accepts no `ep=`, has no recompute, and hard-codes FP32 gradients and master weights. The cell records that cause.
