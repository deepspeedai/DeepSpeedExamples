# Getting started

## Install

Linux with CUDA GPUs and Python 3.12. On every node:

```bash
bash install.sh && source .venv/bin/activate
```

It installs rdsp with DeepSpeed (`gpu`) and what the training scripts use (`train`: Accelerate, Datasets, Liger-Kernel, the Qwen3.5 linear-attention kernels) into `.venv`. By hand: `pip install -e ".[gpu,train]"`. On macOS the Liger and linear-attention kernels are left out (they need Linux).

## Train with the rdsp command

```bash
rdsp setup                     # first node: starts a Ray cluster, prints the join command
rdsp setup --join <address>    # every other node: the command the first node printed
rdsp nodes                     # every node and GPU in the cluster
rdsp train Qwen/Qwen3.5-9B     # train on every GPU
```

When Ray's token authentication is on, the join command the first node prints carries `--token`: Ray refuses a node without it. Keep the token among your nodes.

`rdsp train MODEL` prints the layout and the command it runs, and asks before running (`-y` skips the question). Run without a model on a terminal, it asks for one. Without a cluster it uses this machine's GPUs, and without GPUs it offers the CPU.

How it decides the parallelism you don't set:
- `-tp` (GPUs splitting each layer) is 1.
- `-pp` (pipeline stages) is the fewest whose share of the model fits in half a GPU's memory, each stage inside one node. The memory estimate is bf16 weights, fp32 gradients, and fp32 master weights and Adam state split over a stage's copies.
- `-dp` (copies of each stage) takes the remaining GPUs. Each copy gets one row per microbatch, and each stage at least two microbatches.
- Blocks recompute in backward when the training state leaves little room for activations.
- The cuts between stages balance the stages' parameter counts. With `--tune`, rdsp first times every stage for a few steps at learning rate 0 and re-cuts by the times within each GPU's memory. A vision-language model's vision encoder then also gets a stage of its own, with as many GPUs as the timing calls for.

On the CPU (`--cpu`), each device is a worker process (2 by default, `--devices` for more). The processes share the machine's memory, so each gets half of it divided by their number, and its cores, so each runs on the cores divided by their number. Stages take no tensor parallelism there, and the command says `procs=` where a GPU run says `gpus=`.

| Flag | Meaning |
|---|---|
| `MODEL` | a Hugging Face id; vision-language models run `train_vl.py`, text models `train.py` |
| `-pp`, `-tp`, `-dp` | pipeline stages, GPUs per layer, copies of each stage; together they use every device |
| `--devices N` | use N GPUs instead of all, or N CPU processes with `--cpu` |
| `--tune` | time the stages first and re-cut by the times; vision encoders get their own stage |
| `--data` | `cord-v2` or `exported:DIR` for vision-language models, `wikitext` for text, `synthetic` for either |
| `--steps`, `--batch-size`, `--seq-len`, `--lr` | training steps (50), rows a step (8 a GPU), tokens a row (2048), learning rate |
| `--cpu` | train on this machine's CPU: small text models, to try rdsp out |
| `--dry-run` | print the command only |
| `-- FLAGS` | passed to the training script as they are |

## Run a recipe

Each script in `recipes/` is one tested layout. Extra flags override the recipe's. The 16-GPU recipes run from the first node of a two-node cluster (`rdsp setup`).

| Recipe | Layout | GPUs |
|---|---|---|
| `qwen35-2b-tp2pp2dp2.sh` | 2 stages, each TP2 × DP2 | 8 |
| `qwen35-2b-vision1-tp2dp2.sh` | vision encoder on 1 GPU, language TP2 × DP2 | 5 |
| `qwen35-4b-tp2pp2dp2.sh` | 2 stages, each TP2 × DP2 | 8 |
| `qwen35-4b-tp4pp2dp1.sh` | 2 stages, each TP4 | 8 |
| `qwen35-4b-vision1-tp2dp2.sh` | vision encoder on 1 GPU, language TP2 × DP2 | 5 (80 GB) |
| `qwen35-4b-coloc-tp2pp2dp2.sh` | vision encoder on every GPU, 2 stages of TP2 × DP2 | 8 (80 GB) |
| `qwen35-9b-vision4-pp6dp2.sh` | vision encoder on 4 GPUs, 6 language stages of 2 GPUs | 16 (80 GB) |
| `qwen35-27b-vision2-pp7dp2.sh` | vision encoder on 2 GPUs, 7 language stages of 2 GPUs, recompute | 16 (80 GB) |
| `qwen35-35b-a3b-vision4-pp6dp2.sh` | vision encoder on 4 GPUs, 6 language stages of 2 GPUs, recompute, Liger's expert kernel | 16 (80 GB) |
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
