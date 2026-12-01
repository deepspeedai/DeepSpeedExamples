# Settings, framework by framework

Every 16-GPU matrix run, as `bench/matrix16/lib.sh` launches it. Versions are the blog's: DeepSpeed commit 53a2ac4 (in 0.19.3), Megatron-Bridge v0.6.0 and MIMO in `nvcr.io/nvidia/nemo:26.08`, TorchTitan 3c36a77, Transformers 5.17.0. Newer releases exist (Bridge v0.7.1 in NeMo 26.10.01, TorchTitan main); the matrix keeps the blog's versions.

## Held equal

| Setting | rdsp | Megatron-Bridge | TorchTitan | Megatron-MIMO |
|---|---|---|---|---|
| Weights | Hugging Face checkpoint | the same, converted (`/workspace/std/<model>`) | the same (`initial_load_in_hf`) | the same, converted (`/workspace/<model>-mimo`) |
| Rows | Bridge's CORD-v2 rows, replayed (`exported:` export, 128 a step) | CORD-v2 through its own loader (`dataset_name=cord_v2`, `dataloader_type=single`) | Bridge's rows, replayed (`cord_data.py`) | CORD-v2 through its own loader (`--dataset-name cord_v2`, `--dataloader-type single`) |
| Sequence | 2,048, every row padded (`--seq 2048 --pad-multiple 0`) | 2,048, `dataset.pad_to_max_length=true` | 2,048, as exported | 2,048, padded (MIMO default) |
| Rows a step | 128 | `GBS=128` | `ROWS=128` | `--global-batch-size 128` |
| Optimizer | AdamW, `--fused-adam` | Adam (AdamW form), Megatron distributed optimizer | AdamW, `fused=True` | Adam (AdamW form) |
| Learning rate | 1e-5 constant | `optimizer.lr=1e-5 min_lr=1e-5`, `lr_decay_style=constant` | 1e-5, `decay_ratio=0.0` | `--lr 1e-5 --min-lr 1e-5` |
| Betas, eps | 0.9 / 0.95, 1e-8 | the same | the same | the same (eps: Megatron default 1e-8) |
| Weight decay, clipping, warm-up | none (`gradient_clipping 0.0`) | `weight_decay=0.0`, `clip_grad=0.0`, `lr_warmup_iters=0` | `weight_decay=0.0`, `max_norm=inf`, `warmup_steps=0` | `--weight-decay 0.0 --clip-grad 0.0 --lr-warmup-iters 0` |
| Compute dtype | BF16 | BF16 (`model.bf16=true`) | BF16 (`mixed_precision_param=bfloat16`) | BF16 |
| Gradient reduce dtype | BF16 | BF16 (`ddp.grad_reduce_in_fp32=false`) | BF16 (`_bf16_reduce`) | BF16 (patched launcher) |
| Multi-token prediction | off | off (`mtp_num_layers=null`) | off | off |
| Router load-balancing loss (35B) | none | none (`moe_router_load_balancing_type=none`, `moe_aux_loss_coeff=0.0`) | none (`_without_router_balancing_loss`) | — |
| Steps timed | 15 screening / 50 finals, median of training steps 6–15 / 6–50 | the same | the same | the same |
| Throughput | 128 × 2,048 tokens ÷ median step ÷ 16 GPUs | the same | the same | the same |

## Differences that stay, and why

| Setting | rdsp | Megatron-Bridge | TorchTitan | Megatron-MIMO | Why it stays |
|---|---|---|---|---|---|
| Master weights and optimizer state | BF16 weight + 16-bit remainder, FP32 Adam moments: 14 bytes a parameter | the same (`main_params_dtype=fp32`, `store_param_remainders=true`, FP32 moments) | FP32 weights, FP32 moments (`dtype=float32`, `moment_dtype=parameter`): 16 bytes a parameter | the same as Bridge (patched launcher) | Each framework's own memory option. TorchTitan has no remainder option at 3c36a77. |
| Gradient accumulation dtype | BF16 (`--grad-dtype bf16`) | BF16 (`main_grads_dtype=bf16`) | FP32 across microbatches | BF16 (patched launcher) | TorchTitan accumulates in FP32 under FSDP mixed precision. |
| Loss | mean over the step's supervised tokens (`--loss token-mean`) | the same (`calculate_per_token_loss=true`) | the same | mean per microbatch (fixed in MIMO's launcher) | Changing it would change MIMO's library. |
| Kernels | Hugging Face model, Liger's fused RMSNorm and SwiGLU (`--liger`), rdsp's own chunked loss (`--sharded-loss`), Hugging Face grouped matmul for experts | Transformer Engine, its fused kernels, TE's fused cross-entropy (`cross_entropy_fusion_impl=te`, the perf recipes' default) | its own model and kernels | Bridge's Transformer Engine model | Each framework's own implementation is what's compared. |
| Vision encoder | Hugging Face, not compiled | Bridge's, no CUDA graphs (recipe `cuda_graph_impl=none`) | TorchTitan's, no CUDA graphs (`disable_cuda_graphs=True`: image sizes vary) | Bridge's | The same as the blog. Bridge's vision CUDA graphs for Qwen3.5 arrive in v0.7.0 (out of scope by the version choice). |
| Data loading | replay of exported tensors | live loader, 8 workers; `BRIDGE_REPLAY=1`: its loader builds every batch before step 1 (9B) | replay of exported tensors | live loader, 8 workers (`--num-workers 8`; its default is 2); `MIMO_REPLAY=1`: as Bridge (9B and 27B) | Bridge's and MIMO's own pipelines. Each MIMO vision rank prepares all of a microbatch's images, so MIMO's cost grows with its vision GPUs. |
| NaN checks | DeepSpeed's check of each step's gradients for infinities (its default) | off (`check_for_nan_in_loss=false`, `check_for_nan_in_grad=false`) | none | on (hard-coded in MIMO's launcher) | Turning MIMO's off would take a launcher change beyond the one the blog discloses. |
| CPU placement (MIMO comparison) | each worker on its GPU's socket, by itself; its Python heap frozen after the first step | — | — | `MIMO_PIN=1`: each rank on its GPU's socket (patched launcher), as NVIDIA's recipes do with `numactl`; no heap freeze | Both systems are pinned. rdsp's heap freeze is its own. |
| Loss kernel (MIMO comparison) | Liger's fused cross-entropy where a rank holds the whole vocabulary, rdsp's own on a shard | — | — | its own | Each framework's own implementation is what's compared. |
| Recompute, layout, rows per microbatch, communication options | searched per run (`configs.tsv`, `AUDIT.md`) | searched per run | searched per run | searched per run | The search itself: at most 6 screening configs a cell. |
