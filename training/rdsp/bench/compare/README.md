# Comparisons

Megatron-Bridge, TorchTitan and MegatronMIMO against rdsp, with the settings of the PyTorch blog post "Ray-based Pipeline Parallelism in DeepSpeed": Qwen3.5 on CORD-v2, two nodes of 8 H100 GPUs. Results: [docs/BENCHMARK_RESULTS.md](../../docs/BENCHMARK_RESULTS.md).

| Script | What it runs |
|---|---|
| `qwen35_35b.sh` | Table 1 and Figure 2: Qwen3.5-35B-A3B |
| `qwen35_27b.sh` | Table 2: Qwen3.5-27B |
| `qwen35_9b.sh` | Table 3: Qwen3.5-9B |
| `mimo.sh` | Table 4: rdsp on MegatronMIMO's layouts |
| `setup.sh` | sets up a node |
| `prepare.sh` | downloads the weights, converts the Megatron checkpoints, exports the training rows |
| `../results.py` | step time and tokens/s per GPU from the logs |

## Setup

On every node:

```bash
bash bench/compare/setup.sh                       # rdsp and the NeMo container
bash bench/compare/setup.sh torchtitan            # TorchTitan, for its runs
bash bench/compare/prepare.sh 35B-A3B 27B 9B      # into ~/rdsp-bench (DATA_DIR)
```

rdsp runs on a Ray cluster across the nodes: `rdsp setup` on node 0, then `rdsp setup --join <node 0>` on the others ([../README.md](../README.md)).

## Run

Each script takes the system to run. rdsp runs from node 0 only; its main rows run the 16-GPU recipes in [recipes/](../../recipes) on the exported rows. Megatron-Bridge, MegatronMIMO and TorchTitan run on every node at the same time, with torchrun's variables:

```bash
bash bench/compare/qwen35_35b.sh rdsp

NNODES=2 NODE_RANK=0 MASTER_ADDR=<node 0 address> bash bench/compare/qwen35_35b.sh bridge   # node 0
NNODES=2 NODE_RANK=1 MASTER_ADDR=<node 0 address> bash bench/compare/qwen35_35b.sh bridge   # node 1

python bench/results.py bench/compare/logs/qwen35_35b/*.log
```

Run a script without arguments to list its systems. Each run is 15 steps; `results.py` reports the median of steps 6–15. Logs go to `bench/compare/logs/`. `DRY=1` prints a run's command without running it.

Network settings (`NCCL_*`, `FI_*`) in your environment reach every system, including the Megatron container.

## Settings

Every system trains the same weights on the same rows: 128 rows a step, every row padded to 2,048 tokens. rdsp and TorchTitan replay the rows Megatron-Bridge's loader exported, in the same order.

| | rdsp | Megatron-Bridge | TorchTitan | MegatronMIMO |
|---|---|---|---|---|
| Optimizer | AdamW, lr 1e-5 constant, betas 0.9/0.95, eps 1e-8, no weight decay, clipping or warm-up | the same | the same | the same |
| Precision | BF16 compute and gradients | the same | BF16, FP32 gradient accumulation | the same (patched launcher) |
| Master weights | BF16 weight + 16-bit remainder, FP32 Adam state | the same | FP32 | the same (patched launcher) |
| Loss | mean over the step's tokens | the same | the same | mean per microbatch |
| Kernels | Hugging Face model, Liger-Kernel | Transformer Engine | its own | Transformer Engine |
| Layout | best of up to 6 tried per model | the same | the same | MIMO's own layouts |

Software: DeepSpeed 53a2ac4, Megatron-Bridge v0.6.0 and MegatronMIMO in NeMo 26.08, TorchTitan 3c36a77, Transformers 5.17.0.
