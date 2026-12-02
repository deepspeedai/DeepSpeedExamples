# Getting started

## Install

Linux with CUDA GPUs and Python 3.12. On every node:

```bash
bash install.sh && source .venv/bin/activate
```

It installs rdsp with DeepSpeed (`gpu`) and what the training scripts use (`train`: Accelerate, Datasets, Liger-Kernel, the Qwen3.5 linear-attention kernels) into `.venv`. By hand: `pip install -e ".[gpu,train]"`. On macOS the Liger and linear-attention kernels are left out (they need Linux).

## Train with the rdsp command

```bash
rdsp setup                    # first node: starts a Ray cluster, prints the join command
rdsp setup --join <address>   # every other node
rdsp nodes                    # every node and GPU in the cluster
rdsp train                    # asks for the model, data and steps
```

`rdsp train` finds every GPU in the cluster, picks a layout and shows the command before it runs it. Equal stages each stay inside one node, as few as fit in memory, one row per GPU per microbatch. On 16 GPUs, Qwen3.5-9B, 27B and 35B-A3B get their published layouts. Without a cluster it uses this machine's GPUs.

| `rdsp train` flag | Meaning |
|---|---|
| `--model` | a Hugging Face id; vision-language models run `train_vl.py`, text models `train.py` |
| `--dataset` | `cord-v2`, `synthetic` or `exported:DIR`; text models: `wikitext` or `synthetic` |
| `--steps`, `--batch` | training steps (default 50) and rows a step (default 8 per GPU) |
| `--cpu` | a small text model (default SmolLM2-135M) on this machine's CPU, two stages, to try rdsp without GPUs |
| `--dry-run` | print the command only |
| `-- <flags>` | passed to the training script; your own `--stages` and `--stage` replace the picked layout |

## Run a recipe

Each script in `recipes/` is one tested layout. Extra flags override the recipe's.

| Recipe | Layout | GPUs |
|---|---|---|
| `qwen35-2b-tp2pp2dp2.sh` | 2 stages, each TP2 × DP2 | 8 |
| `qwen35-2b-vision1-tp2dp2.sh` | vision encoder on 1 GPU, language TP2 × DP2 | 5 |
| `qwen35-4b-tp2pp2dp2.sh` | 2 stages, each TP2 × DP2 | 8 |
| `qwen35-4b-tp4pp2dp1.sh` | 2 stages, each TP4 | 8 |
| `qwen35-4b-vision1-tp2dp2.sh` | vision encoder on 1 GPU, language TP2 × DP2 | 5 (80 GB) |
| `qwen35-4b-coloc-tp2pp2dp2.sh` | vision encoder on every GPU, 2 stages of TP2 × DP2 | 8 (80 GB) |
| `qwen3-text-pp.sh` | Qwen3-0.6B, text only: a ZeRO-2 stage and a TP2 stage | 4 |

```bash
./recipes/qwen35-2b-tp2pp2dp2.sh --steps 200
```

## Train your own model

`train_vl.py` trains vision-language models and `train.py` text models, both from a Hugging Face id.

| Flag | Meaning |
|---|---|
| `--model Qwen/Qwen3.5-4B` | the Hugging Face model |
| `--dataset cord-v2` | `cord-v2`, `synthetic`, or `exported:DIR` (`train_vl.py`) |
| `--stages 2` | number of pipeline stages |
| `--stage 0:gpus=4,tp=2,zero=1` | one stage's GPUs and layout; other keys: `sp`, `ep`, `recompute`, `offload`, `compile` |
| `--cuts balanced` | where to cut: `balanced` (default), `measured`, `even`, or layer numbers such as `5,18`; a first cut of `0` gives the vision encoder its own stage |
| `--colocated-vision` | run the vision encoder on every GPU instead |
| `--rows 2 --microbatches 32` | rows per microbatch and microbatches per step |
| `--master-dtype remainder` | exact fp32 master weights in 2 bytes a parameter (with `--grad-dtype bf16`) |
| `--untie-embeddings` | needed when the input embedding and output head share a weight and land on different stages |

To use rdsp from your own code, see the Python example in the [README](../README.md#python-api). `train_batch()` takes an iterator of `(inputs, labels)` pairs, where `inputs` is a tensor or a dict of tensors.

## Environment variables

| Variable (default) | Effect |
|---|---|
| `RDSP_PLACEMENT_TIMEOUT_S` (600) | seconds a stage waits for its GPUs |
| `RDSP_P2P_TIMEOUT_S` (300) | seconds a stage waits on a neighbour before the step fails |
| `RDSP_PROFILE=1` | prints each stage's forward, backward, wait and optimizer time per step |
| `RDSP_TORCH_PROFILE=<step>` | writes a torch profiler table for that training step to the temp folder |
| `RDSP_NSIGHT_STEPS=<first>:<last>` | limits an Nsight Systems capture (`-c cudaProfilerApi`) to those steps |
| `RDSP_FUSED_GRAD_ADD`, `RDSP_SHARE_TP_ALLREDUCE`, `RDSP_PIN_CPUS`, `RDSP_FREEZE_HEAP` (on) | speed-ups; `0` turns one off |

## Reproducing the blog's results

The commands and settings behind every published number are in [bench/compare/README.md](../bench/compare/README.md).
