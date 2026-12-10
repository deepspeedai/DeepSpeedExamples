# Tiled rematerialization: long-sequence SFT benchmarks

Benchmarks for DeepSpeed's packed-sequence tiled rematerialization ("tiling"), measured through the
[Arctic Platform](https://github.com/Snowflake-AI-Research/Arctic-Platform) (AP) SFT eval harness on one GPU with packed
SFT samples. Each run compares four activation-memory arms:

| arm | what it does |
|---|---|
| `gc` | gradient checkpointing per decoder layer |
| `tiling` | `gc` plus tiled rematerialization of the sequence mixer (softmax attention, or GatedDeltaNet in hybrid models), with `tile_forward` |
| `offload` | `gc` with each layer's checkpoint boundary offloaded to pinned host memory |
| `tiling_offload` | both |

Tiled MLP (4K-token chunks) and fused linear cross-entropy are on in every arm, `gc` included.

Models: Qwen3-4B, Qwen3-8B, Qwen3-32B (dense) and Qwen3.5-4B, Qwen3.5-9B, Qwen3.5-27B (hybrid GatedDeltaNet with fp32
parity norms).

## Results

See [`report/ap_sft_arms_report.md`](report/ap_sft_arms_report.md). It covers step time, forward + backward profiles,
the fused norm, max sequence length, tokens/s and peak HBM at each wall, HBM cost per 100Ki tokens, and the breakdown of
that cost by component. Headline, max packed sequence length on one H200 (139.8 GiB):

| model | gc | tiling | offload | tiling + offload |
|---|---|---|---|---|
| Qwen3.5-4B | 270,336 | 368,640 (1.36×) | 688,128 (2.55×) | 1,988,438 (7.4×) |
| Qwen3-4B | 491,520 | 603,192 (1.23×) | 1,346,560 (2.74×) | 2,601,768 (5.3×) |
| Qwen3-8B | 327,680 | 364,544 (1.11×) | 1,094,656 (3.34×) | 1,569,792 (4.8×) |
| Qwen3.5-9B | 180,224 | 212,992 (1.18×) | 591,872 (3.28×) | 1,261,568 (7.0×) |
| Qwen3.5-27B | 51,200 | 57,344 (1.12×) | 290,960 (5.68×) | 708,608 (13.8×) |
| Qwen3-32B | 90,112 | 106,496 (1.18×) | 434,176 (4.82×) | 816,000 (9.1×) |

The offload arms used the whole host (about 1.9 TB) behind one GPU. On a node where 8 GPUs share that memory, offload
becomes host-bound; `run_host_budget.sh` measures walls under a per-GPU host share.

## Setup

1. DeepSpeed: `deepspeedai/DeepSpeed`, branch `sfc-gh-truwase/tiled-remat` (results above: `c8bce3196`).
2. Arctic Platform: `Snowflake-AI-Research/Arctic-Platform`, branch `stas/tiled-act` (results above: `938c8d91`). Install
   its SFT dependencies in a Python environment (transformers, FlashAttention 3, fla, causal-conv1d).
3. Point the scripts at both checkouts:

   ```bash
   export DS_DIR=/path/to/DeepSpeed AP_DIR=/path/to/Arctic-Platform PYTHON=/path/to/venv/bin/python
   export OUT_DIR=$PWD/results GPU=0          # optional; HF_HOME is honoured if set
   ```

## Scripts

| script | measures |
|---|---|
| `run_speed.sh` | step time of the four arms at each model's gc length |
| `run_walls.sh` | max sequence length per model and arm (climb 1.25×, then bisect to 8K tokens); `MAX_PROBES=1` only re-probes each wall (step time, peak HBM, host RSS); `START_SCALE` scales the start lengths for other GPUs |
| `run_host_budget.sh` | offload and tiling + offload walls under a per-GPU host budget (`NODE_HOST_GB`, `GPUS_PER_NODE`); `KEEP_LAST` for partial offload; `PIN_BACKEND=torch\|native` |
| `run_components.sh` | one CUDA memory snapshot per model and arm, broken down by component |
| `run_fwd_bwd_profile.sh` | forward + backward time, GPU busy and idle, kernel categories and peak HBM, fused norm off and on |

`common.sh` holds the shared setup: model list, environment, and the wait for the previous worker's GPU and host
memory to be released between runs.

## Tools

| file | purpose |
|---|---|
| `tools/eval_budget_wrapper.py` | runs `python -m arctic_platform.sft.eval` with the tiled-remat token budget overridden. During a worker rebuild it also retries a CUDA-context out-of-memory error. `EVAL_HOST_BUDGET_GIB` / `EVAL_HOST_BASELINE_GIB` set an optional per-GPU host budget |
| `tools/test_eval_wrapper_retry.py` | checks the wrapper's rebuild retry and host-budget rule against the harness, with fake errors |
| `tools/ap_tiling_profile.py` | torch.profiler breakdown of one forward + backward, with an unprofiled timed step and peak memory |
| `tools/ap_memsnap_pr484head.py` | CUDA memory snapshot of one training step at a fixed packed length |
| `tools/profile_components.py` | attributes a snapshot's memory at the step peak to model components and training phases |
| `tools/ap_kernel_sites.py` | counts kernel-launching aten ops per Python call site in one forward + backward |

## Notes

- `KEEP_LAST` (partial offload) needs the `DS_ACT_OFFLOAD_KEEP_LAST` setting in
  `deepspeed/runtime/activation_checkpointing/hf_tiled_rematerialization.py`. It is not yet on the DeepSpeed branch.
- With the default `PIN_BACKEND=torch`, PyTorch's caching host allocator rounds every pinned buffer up to a power of two.
  Under a host budget, walls then stop where a layer's checkpoint boundary crosses 1, 2 or 4 GiB. `PIN_BACKEND=native`
  sizes buffers exactly.
- `report/build_report.py` rebuilds the HTML report from the data in `report/data/`. `report/html_to_md.py` converts it to
  Markdown with PNG charts (it uses headless Chrome).
