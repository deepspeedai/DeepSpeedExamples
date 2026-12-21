# Tiled rematerialization: long-sequence SFT benchmarks

Benchmarks for DeepSpeed's packed-sequence tiled rematerialization ("tiling"), measured through the
[Arctic Platform](https://github.com/Snowflake-AI-Research/Arctic-Platform) (AP) SFT eval harness on one GPU with packed
SFT samples. Each run compares four activation-memory arms:

| arm | what it does |
|---|---|
| `ac` | activation checkpointing per decoder layer (`--arm gc` on the harness) |
| `tiling` | `ac` plus tiled rematerialization of the sequence mixer (softmax attention, or GatedDeltaNet in hybrid models), with `tile_forward` |
| `offload` | `ac` with each layer's checkpoint boundary offloaded to pinned host memory |
| `tiling_offload` | both |

Tiled MLP (4K-token chunks) and fused linear cross-entropy are on in every arm, `ac` included (Olmo Hybrid and
Granite use Arctic Platform's tiled loss instead; see Setup). The arm is named `ac` in these docs to keep it apart from PyTorch garbage collection; the eval harness still takes `--arm gc`.

Models: Qwen3-4B, Qwen3-8B, Qwen3-32B, Granite-4.2-8B (dense) and Qwen3.5-4B, Qwen3.5-9B, Qwen3.5-27B, Olmo-Hybrid-7B
(hybrid GatedDeltaNet; the Qwen3.5 models with fp32 parity norms). `MODELS_FILTER=<regex>` runs a subset, e.g.
`MODELS_FILTER=Qwen`.

## Setup

1. DeepSpeed: `deepspeedai/DeepSpeed`, branch `sfc-gh-truwase/tiled-remat` (tested at `aa7e9d1c5`).
2. Arctic Platform: `Snowflake-AI-Research/Arctic-Platform`, branch `stas/tiled-act` (tested at `91cec5e9`).
   For Olmo-Hybrid-7B and Granite-4.2-8B use branch `tjruwase/sft-ce-last-hidden` instead (tested at `d05c3cb3`, one
   commit on `stas/tiled-act`): liger cannot fuse their LM head and loss, so the scripts send them through AP's tiled
   loss (`sft_ce`, `logits_optimization: memory`; `EVAL_LOSS=tiled`, set automatically), and that branch stops the
   loss from keeping every layer's hidden states and lets liger's other kernels stay on for Granite.
   Install its SFT dependencies in a Python environment (PyTorch 2.14 or later, transformers, FlashAttention 3, fla,
   causal-conv1d), and `numactl` on the host.
3. Point the scripts at both checkouts:

   ```bash
   export DS_DIR=/path/to/DeepSpeed AP_DIR=/path/to/Arctic-Platform PYTHON=/path/to/venv/bin/python
   export OUT_DIR=$PWD/results GPU=0          # optional; HF_HOME is honoured if set
   ```

## Scripts

| script | measures |
|---|---|
| `run_speed.sh` | step time of the four arms at each model's ac length |
| `run_walls.sh` | max sequence length per model and arm (climb 1.25×, then bisect to 8K tokens); `MAX_PROBES=1` only re-probes each wall (step time, peak HBM, host RSS); `START_SCALE` scales the start lengths for other GPUs |
| `run_components.sh` | one CUDA memory snapshot per model and arm, broken down by component |
| `run_fwd_bwd_profile.sh` | forward + backward time, GPU busy and idle, kernel categories and peak HBM, fused norm off and on |

`common.sh` holds the shared setup: model list, environment, the launch prefix described under Notes, and the wait for
the previous worker's GPU and host memory to be released between runs.

## Tools

| file | purpose |
|---|---|
| `tools/eval_budget_wrapper.py` | runs `python -m arctic_platform.sft.eval` with the tiled-remat token budget overridden. During a worker rebuild it also retries a CUDA-context out-of-memory error |
| `tools/test_eval_wrapper_retry.py` | checks the wrapper's rebuild retry against the harness, with fake errors (no GPU needed). It is a plain script, not a pytest module: run it with `$PYTHON tools/test_eval_wrapper_retry.py` from the Arctic Platform checkout, with `PYTHONPATH=$DS_DIR:$AP_DIR`; it prints `WRAPPER_RETRY_OK` |
| `tools/ap_tiling_profile.py` | torch.profiler breakdown of one forward + backward, with an unprofiled timed step and peak memory. The output JSON nests the timings under `unprofiled` (`fwd_bwd_s`, `step_s`, `peak_allocated_gib`) and `profiled` (`wall_s`, `gpu_busy_s`, kernel `categories`); the log's `PROFILE_RESULT` line has a flat summary |
| `tools/ap_memsnap_pr484head.py` | CUDA memory snapshot of one training step at a fixed packed length |
| `tools/profile_components.py` | attributes a snapshot's memory at the step peak to model components and training phases |
| `tools/sft_client_example.py` | the same setup as an ordinary Arctic Platform SFT job (see below) |

## Using the setup in your own training job

The scripts above drive Arctic Platform's SFT eval harness. `tools/sft_client_example.py` runs the same configuration
through Arctic Platform's public SFT client instead: `ArcticSFTClient` with its default on-prem backend (an in-process
Ray server on the same machine) and one training GPU. Each arm is a set of `ds_worker_config` options, with ZeRO-2 and
the optimizer offloaded to CPU in `ds_config`:

| arm | `ds_worker_config` (in addition to `attn_implementation`, `use_liger`, `tiled_mlp_token_chunk_size: 4096`) |
|---|---|
| `ac` | `enable_gradient_checkpointing: true` |
| `tiling` | ac plus `tiled_remat_token_budget: 8192`, `tiled_remat_tile_forward: true` |
| `offload` | ac plus `ac_config: {offload_config: {enabled: true}}` |
| `tiling_offload` | both |

Run it with the environment `common.sh` sets up (fused norm, exact-size pinning, CPU-optimizer launch):

```bash
source common.sh
"${LAUNCH[@]}" "$PY" tools/sft_client_example.py --model Qwen/Qwen3.5-4B --arm tiling_offload --length 229376
```

It packs UltraChat to exactly `--length` tokens and prints loss, grad norm and step time for each of `--steps` steps.

## Notes

- The offload arms use Arctic Platform's own activation-offload engine (`activation_offload.engine: arctic`), which keeps
  each layer's checkpoint boundary in pinned host memory.
- **CPU optimizer threads.** The optimizer runs on the CPU (DeepSpeed CPU Adam) inside the harness's Ray worker, which
  defaults to one OpenMP thread and no CPU binding. `common.sh` launches every run under
  `OMP_NUM_THREADS=<physical cores of the GPU's NUMA node> numactl --cpunodebind=<node> --preferred=<node>`, which takes
  the optimizer step from 10-138 s to 1-6 s on these models. Override with `OMP_THREADS` and `NUMA_NODE`, or set
  `CPU_BIND=0` to launch unbound. From Arctic Platform `a45157b6` on, the worker sets its own threads and NUMA binding
  (job options `worker_cpus` and `cpu_binding`, harness flags `--worker-cpus` and `--cpu-binding`) and claims its CPUs
  from Ray, so the prefix is no longer needed; it is harmless, because the worker keeps an `OMP_NUM_THREADS` it
  inherits.
- **Exact-size pinned host memory.** PyTorch's caching host allocator rounds each pinned buffer up to a power of two.
  With PyTorch 2.14 or later, `common.sh` sets `PYTORCH_ALLOC_CONF=pinned_max_round_threshold_mb:0`, which pins the
  requested size and still caches freed buffers. It lowered peak host memory at the walls by 14-40% with offload and up
  to 33% for the CPU optimizer state, with GPU memory and walls unchanged. Set `EXACT_PIN=0` to keep the rounding.
