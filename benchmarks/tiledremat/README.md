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

## Setup

1. DeepSpeed: `deepspeedai/DeepSpeed`, branch `sfc-gh-truwase/tiled-remat` (tested at `c8bce3196`).
2. Arctic Platform: `Snowflake-AI-Research/Arctic-Platform`, branch `stas/tiled-act` (tested at `938c8d91`). Install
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
- With the default `PIN_BACKEND=torch`, PyTorch's caching host allocator rounds every pinned buffer up to a power of two;
  `PIN_BACKEND=native` uses DeepSpeed's own pinning, which sizes buffers exactly.
