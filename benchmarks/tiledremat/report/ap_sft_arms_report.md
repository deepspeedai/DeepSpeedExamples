# AP SFT: speed and max sequence length by arm and model

Qwen3-family models, one H200 per run. Arms: gc (gradient checkpointing), tiling (packed-sequence tiled remat with tile-forward), offload (Arctic activation offload), tiling + offload. Latest stack: AP stas/tiled-act 938c8d91 with the fused norm (ARCTIC_FUSED_ADD_RMS_NORM=1), DS c8bce3196, 8K token budget, single rank, one probe per cell (mean of 3 timed steps). Walls are maximum packed lengths from searches on the latest stack, except the Qwen3 gc and offload walls, which are from the 2026-11-15 AP table and still pass on the latest stack. † marks walls that rely on the causal-conv1d split above 524,288 tokens.

## Step time relative to gc, by model and arm

![Step time relative to gc, by model and arm](charts/chart01.png)

Latest stack (job 20261208T144951Z), at each model's gc length. Bars start at zero; the dashed line is gc. Full steps include the CPU optimizer step, so on the 27B and 32B models ratios within about ±3% are noise.

## Forward-backward time by arm, Qwen3.5-4B

![Forward-backward time by arm, Qwen3.5-4B](charts/chart02.png)

Eager norm (job 20261204). Unprofiled forward-backward only (excludes the CPU optimizer step), mean of two repeats; Qwen3.5-4B is the only model profiled this way.

## Forward-backward time with the eager and the fused norm, Qwen3.5-4B

![Forward-backward time with the eager and the fused norm, Qwen3.5-4B](charts/chart03.png)

Light bar = eager norm, solid bar = fused Triton norm (ARCTIC_FUSED_ADD_RMS_NORM=1, stas/tiled-act 7d4e1865, norm chunked for the tiling arms). Every arm gains 12-14%; peak memory is unchanged. With norm chunking off (938c8d91) tiling drops further to 20.14 s, and a 32K budget to 19.70 s (1.106× gc). The remaining ~1.8 s is mostly a third mixer forward (the layer checkpoint recompute plus the per-tile recompute), independent of tile count.

*Fused Triton add + RMSNorm, Qwen3.5-4B, 229,376 tokens, 8K budget: forward-backward s (mean of two repeats) and peak allocated GiB (unchanged by the fused norm)*

| Arm | eager s | fused s | change | × fused gc | peak GiB |
|---|---|---|---|---|---|
| gc | 20.24 | 17.81 | -2.43 (-12.0%) | 1.000× | 116.48 |
| tiling | 23.78 | 20.54 | -3.25 (-13.6%) | 1.153× | 90.01 |
| offload | 20.88 | 18.45 | -2.43 (-11.6%) | 1.036× | 53.05 |
| tiling + offload | 25.36 | 22.21 | -3.14 (-12.4%) | 1.247× | 24.38 |

*Tiling with the fused norm: budget, norm chunking and forward tiling (one run each); × gc is against fused gc, 17.81 s*

| Tiling config | fwd_bwd s | × gc | peak GiB | kernels |
|---|---|---|---|---|
| 8K, norm chunked (7d4e1865) | 20.54 | 1.153× | 90.01 | 300,249 |
| 8K, norm unchunked (938c8d91) | 20.14 | 1.131× | 90.01 | 272,070 |
| 16K, unchunked | 19.79 | 1.111× | 90.01 | 169,094 |
| 32K, unchunked | 19.70 | 1.106× | 90.01 | 123,409 |
| 8K, unchunked, forward untiled | 20.62 | 1.158× | 108.00 | 186,238 |
| 16K, unchunked, forward untiled | 19.74 | 1.108× | 108.00 | 128,606 |
| 32K, unchunked, forward untiled | 19.65 | 1.103× | 108.00 | 103,225 |

## Max packed sequence length (tokens), by model and arm

![Max packed sequence length (tokens), by model and arm](charts/chart04.png)

Bars start at zero. Labels add the peak HBM allocated in today's probe at that length. Walls that moved on the latest stack: Qwen3.5-9B gc 172,032 → 180,224 and offload 493,568 → 591,872; Qwen3.5-27B offload 250,000 → 290,960 and tiling + offload 536,576 → 708,608; Qwen3-4B tiling 595,000 → 603,192 and tiling + offload 2,569,000 → 2,601,768. The rest were re-searched and held. Qwen3 gc and offload are from the 2026-11-15 table.

## Tokens/s at the matching gc length (8K, current stack)

![Tokens/s at the matching gc length (8K, current stack)](charts/chart05.png)

Tokens per second = gc length ÷ step time, at each model's gc length from the speed job (single rank, 8K).

## Tokens/s at each arm's max length (today's probes; * = 2026-11-15 step time)

![Tokens/s at each arm's max length (today's probes; * = 2026-11-15 step time)](charts/chart06.png)

Tokens per second = probe length ÷ mean step time (3 timed steps, optimizer step included), from one probe per cell at the latest wall on today's stack (AP 938c8d91, fused norm, 8K). Cells marked * are not yet probed and use the 2026-11-15 step time; cells whose wall moved use the passing probe at the new wall.

## Peak HBM allocated at each arm's max length

![Peak HBM allocated at each arm's max length](charts/chart07.png)

Peak torch-allocated HBM during the same probes; the dashed line is the 139.8 GiB an H200 exposes. Most walls peak within 2-6 GiB of it. All walls are re-searched on the latest stack except Qwen3 gc and offload. A low peak at a converged wall (Qwen3.5-27B gc 128.3 GiB, Qwen3-8B tiling + offload 126.0 GiB) means the next step up failed on a single large allocation, not that memory filled gradually.

*Probes at each arm's latest wall, today's stack (AP 938c8d91, fused norm, 8K): step = mean of 3 timed steps; peak HBM = torch max allocated*

| Model | Arm | length | result | step s | tokens/s | × gc | peak HBM GiB | host RSS GiB |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-4B | gc | 270,336 | pass | 33.9 | 7,967 | 1.00× | 135.3 | 76 |
| Qwen3.5-4B | tiling | 368,640 | pass | 45.2 | 8,156 | 1.02× | 137.9 | 76 |
| Qwen3.5-4B | offload | 688,128 | pass | 74.7 | 9,212 | 1.16× | 136.7 | 340 |
| Qwen3.5-4B | tiling + offload | 1,988,438 | pass | 255.7 | 7,775 | 0.98× | 135.0 | 1132 |
| Qwen3-4B | gc | 491,520 | pass | 46.3 | 10,618 | 1.00× | 135.0 | 73 |
| Qwen3-4B | tiling | 603,192 | pass | 57.6 | 10,478 | 0.99× | 136.8 | 74 |
| Qwen3-4B | offload | 1,346,560 | pass | 107.2 | 12,558 | 1.18× | 134.3 | 377 |
| Qwen3-4B | tiling + offload | 2,601,768 | pass | 216.9 | 11,994 | 1.13× | 135.3 | 683 |
| Qwen3-8B | gc | 327,680 | pass | 65.6 | 4,992 | 1.00× | 136.4 | 145 |
| Qwen3-8B | tiling | 364,544 | pass | 72.6 | 5,023 | 1.01× | 137.2 | 145 |
| Qwen3-8B | offload | 1,094,656 | pass | 160.7 | 6,813 | 1.36× | 133.1 | 753 |
| Qwen3-8B | tiling + offload | 1,569,792 | pass | 236.0 | 6,652 | 1.33× | 126.0 | 755 |
| Qwen3.5-9B | gc | 180,224 | pass | 52.4 | 3,439 | 1.00× | 134.8 | 231 |
| Qwen3.5-9B | tiling | 212,992 | pass | 60.6 | 3,514 | 1.02× | 136.6 | 231 |
| Qwen3.5-9B | offload | 591,872 | pass | 111.5 | 5,307 | 1.54× | 136.0 | 759 |
| Qwen3.5-9B | tiling + offload | 1,261,568 | pass | 287.9 | 4,382 | 1.27× | 135.4 | 1287 |
| Qwen3.5-27B | gc | 51,200 | pass | 99.9 | 513 | 1.00× | 128.3 | 527 |
| Qwen3.5-27B | tiling | 57,344 | pass | 134.0 | 428 | 0.84× | 135.9 | 527 |
| Qwen3.5-27B | offload | 290,960 | pass | 234.3 | 1,242 | 2.42× | 135.4 | 1047 |
| Qwen3.5-27B | tiling + offload | 708,608 | pass | 540.5 | 1,311 | 2.56× | 134.8 | 1567 |
| Qwen3-32B | gc | 90,112 | pass | 151.1 | 596 | 1.00× | 131.7 | 568 |
| Qwen3-32B | tiling | 106,496 | pass | 160.3 | 665 | 1.11× | 136.8 | 568 |
| Qwen3-32B | offload | 434,176 | pass | 381.4 | 1,138 | 1.91× | 135.6 | 1096 |
| Qwen3-32B | tiling + offload | 816,000 | pass | 590.8 | 1,381 | 2.32× | 133.9 | 1097 |

## HBM cost per 100Ki tokens, by model and arm

![HBM cost per 100Ki tokens, by model and arm](charts/chart08.png)

GPU memory each arm needs per 100Ki (102,400) tokens of packed sequence, from today's wall probes: (peak − bf16 text weights) ÷ length. The black tick on each gc bar is the checkpoint-boundary term (2 B × hidden × layers, doubled for Qwen3.5's fp32 parity mode). Offload moves the boundaries to the host, so offload's slope is what's left: one layer's recompute + backward working set. Tiling shrinks that working set and leaves the boundaries, so it saves little where boundaries dominate (Qwen3.5-27B: 125 of gc's 156 GiB per 100Ki). Using weights as the fixed term ignores a few GiB of other fixed memory: on Qwen3.5-4B the slopes agree within 3% of the two-point measurement in the table below.

*HBM cost per 100Ki (102,400) tokens (GiB). Boundary term = bf16 checkpoint boundaries per 100Ki tokens (2 B × hidden × layers × boundaries per layer); gc − boundary ≈ one layer's recompute + backward working set, which is also about what offload leaves on the GPU*

| Model | hidden × layers × boundaries | boundary term | bf16 weights GiB | gc | tiling | offload | tiling + offload | gc − boundary |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-4B | 2,560 × 32 × 2 | 31.2 | 7.8 | 48.3 | 36.1 | 19.2 | 6.5 | 17.0 |
| Qwen3-4B | 2,560 × 36 × 1 | 17.6 | 7.5 | 26.6 | 22.0 | 9.6 | 5.0 | 9.0 |
| Qwen3-8B | 4,096 × 36 × 1 | 28.1 | 15.3 | 37.9 | 34.3 | 11.0 | 7.2 | 9.7 |
| Qwen3.5-9B | 4,096 × 32 × 2 | 50.0 | 16.7 | 67.1 | 57.7 | 20.6 | 9.6 | 17.1 |
| Qwen3.5-27B | 5,120 × 64 × 2 | 125.0 | 50.1 | 156.4 | 153.2 | 30.0 | 12.2 | 31.4 |
| Qwen3-32B | 5,120 × 64 × 1 | 62.5 | 61.0 | 80.3 | 72.8 | 17.6 | 9.1 | 17.8 |
| Qwen3.5-4B, two-point | slope between 229,376 tokens and the wall | 47.0 | 35.2 | 18.7 | 6.4 |  |  |  |

## HBM cost per 100Ki tokens by component, at each model's gc length

![HBM cost per 100Ki tokens by component, at each model's gc length](charts/chart09.png)

What the per-token cost is made of: one CUDA memory snapshot per model and arm at the model's gc length (latest stack), with the memory live at the step's peak grouped by the component that allocated it and scaled to 100Ki tokens. Checkpoint boundaries are the layer outputs (Qwen3) or the residual stream plus branch outputs (Qwen3.5 fp32 parity); only the layers whose boundaries are still live at the peak count, so arms that peak at different points of backward differ by a layer or two (e.g. Qwen3.5-4B: 30 layers live under gc, 31 under tiling). Tiled MLP is on in every arm, gc included. ZeRO gradient buffers are a fixed size per model and are left out of the bars (see the table); at short lengths they set the peak (Qwen3.5-27B). Weights and optimizer state are outside the snapshot.

*Dense models (Qwen3: softmax attention in every layer): HBM cost per 100Ki tokens by component (GiB), live at the step-local peak of one step at each model's gc length; ZeRO gradient buffers are a fixed size, in GiB, not per token; peak at = which component and phase was allocating at the peak*

| Model | Arm | checkpoint boundaries | attention working set | MLP working set | norm temporaries | loss | other | total per 100Ki | ZeRO buffers GiB | peak at |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-4B | gc | 17.1 | 5.7 | 0.0 | 1.5 | 0.2 | 1.8 | 26.2 | 0.9 | full_attention backward |
| Qwen3-4B | tiling | 17.1 | 0.0 | 1.0 | 1.0 | 0.7 | 1.5 | 21.2 | 0.9 | mlp recompute |
| Qwen3-4B | offload | 0.0 | 5.7 | 0.0 | 1.5 | 0.2 | 2.3 | 9.6 | 0.9 | full_attention backward |
| Qwen3-4B | tiling + offload | 0.0 | 0.0 | 1.0 | 1.0 | 0.2 | 2.5 | 4.6 | 0.9 | mlp recompute |
| Qwen3-8B | gc | 27.3 | 5.7 | 0.0 | 1.8 | 0.0 | 2.4 | 37.2 | 0.9 | full_attention backward |
| Qwen3-8B | tiling | 27.3 | 0.0 | 1.6 | 1.6 | 0.8 | 2.4 | 33.6 | 0.9 | mlp recompute |
| Qwen3-8B | offload | 0.0 | 5.7 | 0.0 | 1.8 | 0.0 | 3.2 | 10.6 | 0.9 | full_attention backward |
| Qwen3-8B | tiling + offload | 0.0 | 0.0 | 1.6 | 1.6 | 0.0 | 4.0 | 7.1 | 0.9 | mlp recompute |
| Qwen3-32B | gc | 61.5 | 9.7 | 0.0 | 2.8 | 0.0 | 3.6 | 77.6 | 0.9 | full_attention backward |
| Qwen3-32B | tiling | 61.5 | 0.0 | 0.0 | 0.0 | 1.0 | 1.0 | 63.5 | 8.2 | deepspeed zero_grads |
| Qwen3-32B | offload | 0.0 | 9.7 | 0.0 | 2.8 | 0.0 | 4.6 | 17.0 | 0.9 | full_attention backward |
| Qwen3-32B | tiling + offload | 0.0 | 0.0 | 0.0 | 1.0 | 1.0 | 0.1 | 2.0 | 8.2 | deepspeed zero_grads |

*Hybrid GDN models (Qwen3.5: GatedDeltaNet with full attention every 4th layer): HBM cost per 100Ki tokens by component (GiB), live at the step-local peak of one step at each model's gc length; ZeRO gradient buffers are a fixed size, in GiB, not per token; peak at = which component and phase was allocating at the peak*

| Model | Arm | checkpoint boundaries | GDN working set | norm temporaries | loss | tiling glue | other | total per 100Ki | ZeRO buffers GiB | peak at |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-4B | gc | 29.3 | 16.2 | 1.0 | 0.5 | 0.0 | 0.5 | 47.5 | 0.9 | gdn backward |
| Qwen3.5-4B | tiling | 30.3 | 0.0 | 3.4 | 0.5 | 0.5 | 1.0 | 35.7 | 0.9 | norm recompute |
| Qwen3.5-4B | offload | 0.0 | 16.2 | 1.0 | 0.5 | 0.0 | 1.5 | 19.2 | 0.9 | gdn backward |
| Qwen3.5-4B | tiling + offload | 0.0 | 0.0 | 3.4 | 0.5 | 0.5 | 2.0 | 6.4 | 0.9 | norm recompute |
| Qwen3.5-9B | gc | 46.9 | 16.2 | 1.6 | 0.0 | 0.0 | 0.8 | 65.5 | 0.9 | gdn backward |
| Qwen3.5-9B | tiling | 48.4 | 0.0 | 1.6 | 0.0 | 0.0 | 0.8 | 50.8 | 10.4 | deepspeed zero_grads |
| Qwen3.5-9B | offload | 0.0 | 16.2 | 1.6 | 0.0 | 0.0 | 2.4 | 20.1 | 0.9 | gdn backward |
| Qwen3.5-9B | tiling + offload | 0.0 | 0.0 | 5.5 | 0.0 | 0.8 | 3.2 | 9.4 | 0.9 | norm recompute |
| Qwen3.5-27B | gc | 123.0 | 0.0 | 2.0 | 0.0 | 0.0 | 1.0 | 126.0 | 12.8 | deepspeed zero_grads |
| Qwen3.5-27B | tiling | 123.0 | 0.0 | 2.0 | 0.0 | 0.0 | 1.0 | 126.0 | 12.8 | deepspeed zero_grads |
| Qwen3.5-27B | offload | 0.0 | 0.0 | 2.9 | 0.0 | 0.0 | 0.0 | 2.9 | 12.8 | deepspeed zero_grads |
| Qwen3.5-27B | tiling + offload | 0.0 | 0.0 | 2.9 | 0.0 | 0.0 | 0.0 | 2.9 | 12.8 | deepspeed zero_grads |

*Step time at 8K budget at each model's gc length: ratio to gc (seconds), latest stack*

| Model | gc | tiling | offload | tiling + offload |
|---|---|---|---|---|
| Qwen3.5-4B | 1.000× (29.4 s) | 1.129× (33.2 s) | 1.071× (31.5 s) | 1.177× (34.6 s) |
| Qwen3-4B | 1.000× (42.3 s) | 1.054× (44.6 s) | 1.026× (43.4 s) | 1.085× (45.9 s) |
| Qwen3-8B | 1.000× (60.2 s) | 1.032× (62.1 s) | 0.983× (59.2 s) | 1.056× (63.6 s) |
| Qwen3.5-9B | 1.000× (48.4 s) | 1.029× (49.8 s) | 1.010× (48.9 s) | 1.074× (52.0 s) |
| Qwen3.5-27B | 1.000× (104.3 s) | 1.019× (106.3 s) | 1.063× (110.9 s) | 1.027× (107.1 s) |
| Qwen3-32B | 1.000× (143.3 s) | 0.992× (142.1 s) | 0.964× (138.2 s) | 1.015× (145.5 s) |

*Qwen3.5-4B, 229,376 tokens, 8K budget: forward-backward (two repeats), ratio to gc, tokens/s, GPU busy and idle in one profiled step, and optimizer step*

| Arm | fwd_bwd s (rep1 / rep2) | × gc | tokens/s | GPU busy s | GPU idle s | optimizer step s |
|---|---|---|---|---|---|---|
| gc | 20.65 / 20.59 | 1.000× | 11,124 | 20.4 | 0.2 | 11.5 / 11.4 |
| tiling | 24.55 / 24.41 | 1.187× | 9,370 | 23.4 | 1.4 | 11.4 / 11.5 |
| offload | 21.25 / 21.23 | 1.030× | 10,799 | 21.1 | 0.2 | 10.8 / 13.0 |
| tiling + offload | 25.61 / 25.58 | 1.241× | 8,962 | 25.0 | 1.2 | 11.0 / 11.1 |

*Latest max sequence length (tokens): latest = search on the latest stack (AP 938c8d91, fused norm), 11-15 = 2026-11-15 table (Qwen3 gc and offload, which still pass on the latest stack)*

| Model | gc | tiling | offload | tiling + offload |
|---|---|---|---|---|
| Qwen3.5-4B | 270,336 (latest) | 368,640 (latest) | 688,128† (latest) | 1,988,438† (latest) |
| Qwen3-4B | 491,520 (11-15) | 603,192 (latest) | 1,346,560 (11-15) | 2,601,768 (latest) |
| Qwen3-8B | 327,680 (11-15) | 364,544 (latest) | 1,094,656 (11-15) | 1,569,792 (latest) |
| Qwen3.5-9B | 180,224 (latest) | 212,992 (latest) | 591,872† (latest) | 1,261,568† (latest) |
| Qwen3.5-27B | 51,200 (latest) | 57,344 (latest) | 290,960 (latest) | 708,608† (latest) |
| Qwen3-32B | 90,112 (11-15) | 106,496 (latest) | 434,176 (11-15) | 816,000 (latest) |

*Token budget 16K (eager norm, job 20261206) against the 8K latest-stack step times and walls, so the ratios mix the budget change with the fused norm. Tiling + offload walls given as a range are bounds from searches aborted on host OOM. Qwen3.5-27B tiling + offload reached 708,608 at 8K on the latest stack, above the 16K eager-norm 618,496*

| Model | tiling step | tiling wall | tiling + offload step | tiling + offload wall |
|---|---|---|---|---|
| Qwen3.5-4B | 36.4 s (1.097×) | 368,640 (1.000×) | 37.5 s (1.083×) | ≥1,988,438, <2,234,198 |
| Qwen3-4B | 44.4 s (0.995×) | 603,192 (1.000×) | 45.2 s (0.985×) | ≥2,569,000, <3,211,250 |
| Qwen3-8B | 61.7 s (0.994×) | 364,544 (1.000×) | 61.4 s (0.965×) | ≥1,569,792, <1,962,240 |
| Qwen3.5-9B | 54.0 s (1.085×) | 212,992 (1.000×) | 55.1 s (1.060×) | ≥1,261,568, <1,417,216 |
| Qwen3.5-27B | 108.8 s (1.023×) | 57,344 (1.000×) | 111.3 s (1.039×) | 618,496 (0.873×) |
| Qwen3-32B | 146.0 s (1.028×) | 106,496 (1.000×) | 143.7 s (0.988×) | 816,000 (1.000×) |
