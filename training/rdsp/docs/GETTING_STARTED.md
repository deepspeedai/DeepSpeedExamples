# Getting started

## Install

Linux with CUDA GPUs, Python 3.12, from this folder:

```bash
pip install -e ".[gpu,train]"
```

`gpu` adds DeepSpeed. `train` adds what `train.py`, `train_vl.py` and the recipes use: Accelerate, Datasets, Liger-Kernel and the Qwen3.5 linear-attention kernels.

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

## Several nodes

Start a Ray cluster across the nodes, then run the training script on the first node with `RAY_ADDRESS=auto`. It passes its `RDSP_*` and `NCCL_*` variables to the workers. `bench/cluster/ray_cluster.sh` does this on AWS with EFA.

## Reproducing the blog's results

The commands and settings behind every published number are in [bench/README.md](../bench/README.md).
