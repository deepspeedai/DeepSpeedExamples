# Getting started

Install rdsp, train with a recipe, and rerun the published benchmarks.

## Install

Linux, CUDA GPUs, Python 3.12. On a fresh node:

```bash
bash bench/setup_node.sh
```

It builds `~/venv` with torch 2.13.0, Transformers 5.17.0, Ray 2.59.0, DeepSpeed at commit 53a2ac4 (every result was measured with it), rdsp and the Qwen3.5 kernels, and pulls the NeMo container the Megatron comparisons run in. To install by hand, run its `uv pip install` lines in your own environment. DeepSpeed 0.19.3 is the first PyPI release that includes that commit (`pip install "deepspeed>=0.19.3"`).

## Run a recipe

Terms: a *stage* is a contiguous slice of the model on its own GPUs, and a *cut* is the layer where one stage ends. PP is the number of stages; TP splits each layer's matrices across GPUs; DP gives copies of a stage different rows, with ZeRO splitting their optimizer state; EP splits a mixture-of-experts layer's experts. A *microbatch* is the rows a stage processes at a time. TP2×PP2×DP2 is 2 stages of 4 GPUs, each TP2 × DP2.

Each script in `recipes/` is one layout with a published result, plus a text-only starting point. The first 2–5 steps compile and are slower.

| Recipe | Layout | GPUs |
|---|---|---|
| `qwen35-2b-vision1-tp2dp2.sh` | vision encoder on 1 GPU + language TP2×DP2 | 5 |
| `qwen35-2b-tp2pp2dp2.sh` | 2 stages, each TP2×DP2 | 8 |
| `qwen35-4b-tp2pp2dp2.sh` | 2 stages, each TP2×DP2 | 8 |
| `qwen35-4b-tp4pp2dp1.sh` | 2 stages, each TP4 | 8 |
| `qwen35-4b-vision1-tp2dp2.sh` | vision encoder on 1 GPU + language TP2×DP2 | 5, 80 GB each |
| `qwen35-4b-coloc-tp2pp2dp2.sh` | vision encoder on every GPU + 2 stages of TP2×DP2 | 8, 80 GB each |
| `qwen3-text-pp.sh` | Qwen3-0.6B: stage 0 DP2 (ZeRO-2), stage 1 TP2 | 4 |

```bash
./recipes/qwen35-2b-tp2pp2dp2.sh
./recipes/qwen35-2b-tp2pp2dp2.sh --steps 200 --lr 2e-5   # extra flags override the recipe
```

## Change the model, data or layout

**Model.** `--model` takes a Hugging Face id: `train_vl.py` for vision-language models, `train.py` for text models. Each stage loads only its own weights.

**Data.** `train_vl.py --dataset` takes `cord-v2` (images scaled to at most `--max-pixels`), `exported:DIR` (rows exported from Megatron-Bridge's loader by `bench/common/runs.sh export`, as the benchmarks use) or `synthetic`. With `--pad-multiple N --pad-per-microbatch`, as in the recipes, each microbatch is padded to its longest row instead of `--seq`. For your own data, pass `engine.train_batch` an iterator of `(inputs, labels)` entries, as `train_vl.py` does: inputs are a tensor or a dict of tensors (vision models add `pixel_values` and `image_grid_thw`), and each call reads exactly one step's microbatches.

**Layout.** Validated layouts are listed in `src/ray_deepspeed_pipeline/support_matrix.py`.

- `--stages N --stage S:gpus=G,tp=T,zero=Z`: N stages; stage S's GPU count, tensor parallelism and ZeRO stage, with data parallelism G / T. Other keys: `sp`, `ep`, `fold`, `recompute=1`, `recompute_blocks=N` (only the stage's first N decoder layers, plus its vision encoder), `offload=1`, `compile=1`, `compile_vision=1`.
- `--cuts balanced` (default) estimates the cuts from the model and the first batch. `--cuts measured` then times every stage for `--calibration-steps` steps at learning rate 0 and re-cuts within each GPU's memory. `--cuts even` splits evenly; `--cuts 5,18` sets the cuts by hand.
- A first cut of `0` (`--cuts 0`, `0,balanced` or `0,measured`) gives the vision encoder a stage of its own. `--colocated-vision` runs it on every GPU instead.
- `--master-dtype remainder` (with `--grad-dtype bf16`, ZeRO 1 or 2) stores the exact fp32 master weights as the bf16 weights plus a 16-bit remainder: 2 bytes per parameter instead of 4.

**Out of memory.** Cheapest fix first: `--master-dtype remainder --grad-dtype bf16`; a lower first cut, such as `--cuts 4`, since stage 0 holds the vision encoder and the most microbatches in flight; more data parallelism; `recompute=1` on the full stage (about 30% more compute there), or `recompute_blocks=N`.

## Environment variables

| Variable | Effect |
|---|---|
| `RDSP_PLACEMENT_TIMEOUT_S` (600) | How long a stage waits for its GPUs |
| `RDSP_P2P_TIMEOUT_S` (300) | How long a stage waits on a neighbour's send or receive before the step fails |
| `RDSP_ALIVE_TIMEOUT_S` (60) | How long `load_checkpoint()` waits for each stage actor; a silent one is rebuilt |
| `RDSP_PROFILE=1` | Per rank and step: forward, backward, waiting and optimizer time (as `train_vl.py --profile`; slows steps) |
| `RDSP_TORCH_PROFILE=<step>` | A torch profiler kernel table for that step in `/tmp/rdsp_torch_profile_stage<s>_rank<r>.txt` |

**Several nodes.** Start Ray on each node with NCCL's network settings in that shell (on AWS with EFA, `bench/cluster/ray_cluster.sh`), then run `train_vl.py` on the first node with `RAY_ADDRESS=auto`; it passes its `RDSP_*`, `NCCL_*` and similar variables to the workers. Stages fill the driver's node first, and a stage wider than a node keeps each tensor-parallel group inside one node.

## Reproducing the blog's results

### What every run shares

| | |
|---|---|
| Software | DeepSpeed 53a2ac4 (rdsp), Megatron-Bridge v0.6.0 in the NeMo 26.08 container (also MegatronMIMO), TorchTitan 3c36a77 on torch 2.16.0.dev20261012, Hugging Face Transformers 5.17.0 |
| Hardware | AWS p5.48xlarge: 8× H100 80GB, NVLink, 32 EFA cards; two nodes in one cluster placement group |
| Data | CORD-v2, every row padded to 2,048 tokens; rdsp and TorchTitan replay the rows Megatron-Bridge's loader exports, in the same order. Megatron-Bridge and MegatronMIMO prepare images while they train, except where `BRIDGE_REPLAY=1` (the two-node 9B) and `MIMO_REPLAY=1` (the two-node 9B and 27B) make their own loaders build every batch before step 1 |
| Optimizer | AdamW, learning rate 1e-5 constant, betas 0.9 / 0.95, eps 1e-8; no weight decay, clipping or warm-up |
| Loss | Mean over the step's supervised tokens. MegatronMIMO trains on the mean per microbatch; in its earlier runs rdsp did too |
| Precision | rdsp and Bridge: BF16 gradients, FP32 master weights stored as BF16 plus a 16-bit remainder (`bench/common/meg_extra_bf16.txt` for Bridge). TorchTitan: FP32 weights and gradients, reduced in BF16. MegatronMIMO: as rdsp in the two-node runs (patched launcher). Its earlier 9B runs: FP32 gradients and master weights on both |
| Step time | The two-node runs: median of steps 6–15 of a 15-step run (`bench/matrix16/table.py`); a row with several runs is their average. The earlier runs: median over steps 6–50 of one 50-step run (`bench/common/medians.py`) |
| 35B only | Router load-balancing loss and multi-token prediction off on every system; no tokens dropped |

### Setting up the nodes

Use the AWS Deep Learning Base OSS NVIDIA Driver GPU AMI (Ubuntu 22.04) with a 500 GB disk. Put this folder at `~/rdsp` on every node (`ln -s "$PWD" ~/rdsp`) and run everything from there, in bash. Node 1 also needs `~/env2.sh` (`export PRIV1=<node 1 private IP> PRIV2=<node 2 private IP>`) and `~/key2.pem`, an SSH key for `ubuntu` on node 2. Then `bash bench/qwen35_27b/prep.sh` on node 1 sets up both nodes: the environments, the 35B and 27B weights, Megatron-Bridge's checkpoints and exported rows, an NCCL check and the two-node Ray cluster. A rerun skips finished steps. `bench/README.md` lists every script.

The two-node runs below use `bash bench/matrix16/prep.sh 9B 27B` instead, which also prepares the 9B and MegatronMIMO's checkpoints and needs a 1 TB disk. `bench/matrix16/` holds the run list (`configs.tsv`, and `extra.tsv` for the runs outside the search), the settings (`SETTINGS.md`) and the search each framework got (`AUDIT.md`). `M16_LOGS=<folder>` gives a repeat its own logs.

### Qwen3.5-35B-A3B, 16 GPUs on two nodes

128 rows a step. The blog's Table 1.

```bash
MOE_EXPERTS=liger RDSP_P2P_TIMEOUT_S=900 bash bench/matrix16/run.sh screen '^r35b-v4$' 15
M16_LOGS=$PWD/bench/matrix16/logs-hf bash bench/matrix16/run.sh screen '^r35b-v4$' 15   # Hugging Face experts
bash bench/matrix16/run.sh screen '^(b35b-pp2ep8-hybridep|t35b-fsdp16-ep8)$' 15
python3 bench/matrix16/table.py bench/matrix16/logs/screen --stage screen
```

| System | Layout | Recompute | Rows per GPU per microbatch | Runs | Step time | Tokens/s per GPU used |
|---|---|---|---|---|---|---|
| rdsp | vision encoder on a 4-GPU stage, then 6 stages of 2 GPUs; Liger's fused expert kernel | every language layer | 2 | 3 | 5.41 s | 3,029 |
| rdsp, Hugging Face experts | the same | every language layer | 2 | 3 | 6.51 s | 2,517 |
| Megatron-Bridge | TP1 × PP2 × EP8 from NVIDIA's H100 recipe, layers 17 \| 23, no interleaving, hybrid expert-parallel communication | none | 1 | 1 | 7.93 s | 2,066 |
| TorchTitan | FSDP over 16 GPUs + EP8 inside each node | none | 1 | 1 | 8.93 s | 1,834 |

rdsp is 1.47× Megatron-Bridge and 1.65× TorchTitan. MegatronMIMO cannot train this model: in NeMo 26.08 its MoE checkpoint conversion fails, and its launcher accepts no expert parallelism.

**Read with care:**
- **Single runs.** Megatron-Bridge and TorchTitan ran once each. rdsp's three runs took 5.44, 5.51 and 5.28 s.
- **Expert kernels.** rdsp's 1.47× uses Liger's fused experts. With Hugging Face's it is 1.22× Megatron-Bridge.
- **Bridge's communication.** Without the hybrid expert-parallel settings it took 8.96 s.
- **TorchTitan with several rows per GPU.** It was faster (3.95 s at eight rows), but its first-step loss on the same weights and rows was 23% lower than at one row, and lower than every other system's. The cause is not known and may be in our setup, so the table has the one-row run.
- **Code.** rdsp's runs predate the step data travelling as arrays (`wire.py`).

### Qwen3.5-35B-A3B, earlier runs and the blog's Figure 2

Single 50-step runs with Hugging Face's experts. Figure 2 uses the two rdsp runs' calibration steps. 128 rows a step. On node 1:

```bash
RECOMPUTE=1 K=4 bash bench/qwen35_35b/rdsp_vision_stage.sh   # -> logs/vision_stage/rdsp-k4-rc.log
bash bench/qwen35_35b/rdsp_pp8dp2.sh                          # -> logs/pp8dp2/rdsp.log
bash bench/qwen35_35b/torchtitan.sh fsdp16-ep8-bf16
. bench/common/two_node.sh                                    # Megatron-Bridge: MEG_COMMON, MEG_TP1
FAST="rerun_state_machine.check_for_nan_in_loss=false ddp.check_for_nan_in_grad=false dataset.num_workers=8"
NV="\"model.pipeline_model_parallel_layout='Et*17|t*23L'\" model.cross_entropy_fusion_impl=te"
bash bench/cluster/both.sh env MODEL=Qwen3.5-35B-A3B RECIPE=qwen35_vl_35b_a3b_sft_16gpu_h100_bf16_config \
  GBS=128 STEPS=50 LOGS=$HOME/rdsp/bench/qwen35_35b/logs/pp2ep8 NET=efa GRAD_REDUCE_FP32=false \
  CUSTOM_NAME=bridge-pp2ep8-nv CUSTOM_TP=1 CUSTOM_PP=2 \
  MEGATRON_EXTRA="$MEG_COMMON $MEG_TP1 $FAST model.expert_model_parallel_size=8 model.batch_p2p_comm=false model.batch_p2p_sync=false $NV" \
  bash bench/common/runs.sh custom-megatron
```

| System | Layout | Recompute | Step time | Tokens/s per GPU |
|---|---|---|---|---|
| rdsp | vision encoder on a 4-GPU stage, then 6 stages of 2 GPUs; 32 microbatches of 4 rows | every layer | 6.38 s | 2,567 |
| Megatron-Bridge | TP1 × PP2 × EP8 from NVIDIA's H100 recipe, layers 17 \| 23, no interleaving; 16 microbatches of 8 rows | none | 8.67 s | 1,890 |
| TorchTitan | FSDP over 16 GPUs + EP8 inside each node; 8 microbatches of 16 rows | none | 9.11 s | 1,798 |
| rdsp | PP8 × DP2; 64 microbatches of 2 rows | vision encoder only | 9.60 s | 1,707 |

Both rdsp runs measure their own cuts. The vision stage's width, 4, comes from the PP8 × DP2 log (`python3 bench/common/layout_from_log.py vision-width bench/qwen35_35b/logs/pp8dp2/rdsp.log 16`).

### Qwen3.5-27B, 8 GPUs on one node

64 rows a step, on node 1 with the Ray cluster down (`. ~/env2.sh && bash bench/cluster/ray_cluster.sh down $PRIV1 $PRIV2`). rdsp runs eight 1-GPU stages with `--cuts measured`. `ROWS` is the rows per microbatch. `RC_PER` is the layers each stage recomputes, out of 6, 9, 9, 9, 9, 9, 8 and 5 at the calibration cut, so `6,8,7,7,6,5,3,0` keeps the activations of 0, 1, 2, 2, 3, 4, 5 and 5 layers. Without it every layer is recomputed. Megatron-Bridge runs PP8 at rdsp's measured cut (its even split runs out of memory), every layer recomputed; in its layout `E` is the embedding, `t*9` nine layers, `L` the loss. TorchTitan runs on another machine of the same type.

```bash
T=bench/qwen35_27b; mkdir -p $T/logs/pp8
rdsp27() {   # rdsp27 <log name> <settings...>
  ( unset LD_LIBRARY_PATH && . ~/venv/bin/activate && . ~/cuda_env.sh && \
    env "${@:2}" DS_BUILD_OPS=0 HF_HOME=$HOME/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      DATA=exported:$HOME/mimo/cord_steps-Qwen3.5-27B bash $T/rdsp_tune.sh ) > $T/logs/pp8/$1.log 2>&1
}
rdsp27 rdsp-rows1 ROWS=1 RC_PER=6,8,7,7,6,5,3,0
rdsp27 rdsp-rows2 ROWS=2 RC_PER=6,8,7,7,6,5,3,0
rdsp27 rdsp-rows4 ROWS=4 RC_PER=6,9,8,8,8,7,5,4
RC_ALL="model.recompute_granularity=full model.recompute_method=uniform model.recompute_num_layers=1"
FAST="rerun_state_machine.check_for_nan_in_loss=false ddp.check_for_nan_in_grad=false dataset.num_workers=8"
bridge27() {  # bridge27 <rows per microbatch> <rdsp's measured cut>
  NAME=-mbs$1 MEG_RC="$RC_ALL \"model.pipeline_model_parallel_layout='$2'\" $FAST model.batch_p2p_sync=false train.micro_batch_size=$1" \
    bash bench/qwen35_27b/pp8.sh bridge
}
bridge27 1 'Et|t*9|t*9|t*9|t*9|t*9|t*10|t*8L'
bridge27 2 'Et|t*9|t*9|t*9|t*9|t*10|t*10|t*7L'
bridge27 4 'Et*2|t*9|t*10|t*9|t*10|t*9|t*10|t*5L'
bash bench/torchtitan/run.sh run qwen35_27b_cord_fsdp8_rc_bf16   # TorchTitan FSDP over 8 GPUs, every layer recomputed
bash bench/torchtitan/run.sh run qwen35_27b_cord_tp4dp2          # TorchTitan TP4 × FSDP2
```

If a rerun measures another cut (the second `stages (blocks):` line of the rdsp log), give Bridge that one. At 2 rows per microbatch, Bridge's lighter recompute settings (`recompute_method=block` with 8 or 9 layers, `recompute_granularity=selective`) ran out of memory.

| Rows per microbatch | rdsp | Megatron-Bridge | TorchTitan FSDP |
|---|---|---|---|
| 1 | 10.66 s (1,537 tokens/s per GPU) | 15.13 s (1,083) | 13.16 s (1,245) |
| 2 | 9.28 s | 9.78 s | |
| 4 | 11.33 s | 10.47 s | |
| 8 | out of memory | out of memory | |

rdsp and Bridge ran on the same machine. On another machine of the same type, rdsp with every layer recomputed (no `RC_PER`) took 11.09 s at 1 row and 10.03 s at 2 rows. Bridge at 1 row took 14.34–15.13 s across four machines. Bridge TP2 × PP2 × DP2 took 17.47 s, TorchTitan TP4 × FSDP2 38.16 s.

### Qwen3.5-27B, 16 GPUs on two nodes

128 rows a step. The blog's Table 2. Every run but the FP32 one used the same two nodes. On node 1, with the Ray cluster up:

```bash
bash bench/matrix16/run.sh screen '^(r27b-v2|r27b-pp8-rows4|b27b-pp8-rdspcut-mbs2|t27b-hsdp2x8-rc)$' 15
M16_CONFIGS=$PWD/bench/matrix16/extra.tsv bash bench/matrix16/run.sh screen '^(r27b-pp8-rc|r27b-v2-fp32)$' 15   # rdsp on PP8 × DP2; FP32
python3 bench/matrix16/table.py bench/matrix16/logs/screen --stage screen
```

| System | Layout | Recompute | Rows per GPU per microbatch | Runs | Step time | Tokens/s per GPU used |
|---|---|---|---|---|---|---|
| rdsp | vision encoder on a 2-GPU stage, then 7 stages of 2 GPUs | every language layer | 1 | 3 | 11.52 s | 1,423 |
| rdsp, FP32 gradients and master | the same | every language layer | 1 | 1 | 11.42 s | 1,435 |
| TorchTitan | FSDP over the 8 GPUs of each node, DP2 across the nodes | every layer | 1 | 1 | 13.36 s | 1,227 |
| Megatron-Bridge | PP8 × DP2, at rdsp's measured cut | every layer | 2 | 1 | 13.39 s | 1,223 |
| rdsp | PP8 × DP2, measured cut | every layer | 1 | 3 | 11.95 s | 1,371 |

rdsp is 1.16× Megatron-Bridge and 1.16× TorchTitan.

**Read with care:**
- **Single runs.** TorchTitan and Megatron-Bridge ran once each. rdsp's three runs of its best layout took 11.63, 11.62 and 11.31 s.
- **Memory without the 16-bit remainder.** The FP32 run's fullest stage peaked at 63.0 GiB of 79 during calibration, against 52.4 GiB with the remainder. It ran on another pair of the same machines, with the step data travelling as arrays (`wire.py`), which the other rdsp rows predate, so its step time is not a comparison.
- **Bridge's cut.** It comes from rdsp's measured cut, because Bridge's even split ran out of memory on 8 GPUs. A profile of one node showed Bridge's first stage busy 85% of the time and its other stages waiting 45–56% of theirs. A lighter first stage for Bridge is untested.
- **Rows per microbatch.** Bridge's PP8 × DP2 took 16.09 s at one row per GPU, rdsp's setting on that layout.
- **TorchTitan with several rows per GPU.** It was faster (7.33 s at four), but its first-step loss on the same weights and rows was 10% lower than at one row, and lower than every other system's. The cause is not known and may be in our setup, so the table has the one-row run.

### Qwen3.5-9B, 16 GPUs on two nodes

128 rows a step, no recompute. The blog's Table 3.

```bash
bash bench/matrix16/run.sh screen '^(r9b-v4|t9b-hsdp2x8)$' 15
M16_CONFIGS=$PWD/bench/matrix16/extra.tsv bash bench/matrix16/run.sh screen '^b9b-replay$' 15
python3 bench/matrix16/table.py bench/matrix16/logs/screen --stage screen
```

| System | Layout | Rows per GPU per microbatch | Runs | Step time | Tokens/s per GPU used |
|---|---|---|---|---|---|
| rdsp | vision encoder on a 4-GPU stage, then 6 stages of 2 GPUs | 2 | 1 | 3.17 s | 5,171 |
| Megatron-Bridge | DP16 | 1 | 1 | 3.23 s | 5,073 |
| TorchTitan | FSDP over the 8 GPUs of each node, DP2 across the nodes | 1 | 1 | 4.93 s | 3,325 |

rdsp is 1.02× Megatron-Bridge, a tie, and 1.56× TorchTitan.

**Read with care:**
- **Runs.** Each system ran once. rdsp and Megatron-Bridge ran on the same pair of machines, TorchTitan on another pair of the same type.
- **Images.** All three trained on images prepared before step 1. Preparing them while training, as Bridge does by default, took it 3.28 s (three runs on another pair) against 3.23 s here.
- **Bridge at two rows per GPU.** It failed with the overlap settings on, and was not tried without them.
- **TorchTitan with several rows per GPU.** It was faster (2.79 s at two rows), but its first-step loss on the same weights and rows was 0.7% lower than at one row, and lower than every other system's. The cause is not known and may be in our setup, so the table has the one-row run.
- **Code.** In rdsp's runs the step data travels as arrays (`wire.py`).

### MegatronMIMO, two nodes

128 rows a step, rdsp on MIMO's own layouts. The blog's Table 4. The launcher is patched as for the earlier 27B runs below: BF16 gradients and the 16-bit-remainder master, as rdsp.

```bash
X=$PWD/bench/matrix16/extra.tsv
for M16_LOGS in bench/matrix16/logs/rep1 bench/matrix16/logs/rep2 bench/matrix16/logs/rep3; do
  export M16_LOGS
  M16_CONFIGS=$X bash bench/matrix16/run.sh screen '^(r9b-mimo-v8-l1d8|r27b-mimo-rows2)$' 15
  M16_CONFIGS=$X bash bench/matrix16/run.sh screen '^(m9b-v8-replay-pin|m27b-mbs2-replay-pin)$' 15
done
M16_CONFIGS=$X bash bench/matrix16/run.sh screen '^(m9b-v8-replay|m27b-mbs2-replay)$' 15         # unpinned, below
M16_CONFIGS=$X bash bench/matrix16/run.sh screen '^(m9b-v2-replay|r9b-mimo-v2-l1d8)$' 15         # 10 GPUs, below
```

All rows come from one pair of machines. Both systems had their images prepared before step 1 (`MIMO_REPLAY=1` for MIMO) and ran each process on the CPUs of its GPU's socket (`MIMO_PIN=1` for MIMO; rdsp does it by itself).

| Model | Layout | GPUs | System | Runs | Step time | Tokens/s per GPU used |
|---|---|---|---|---|---|---|
| 9B | 8 vision GPUs + DP8 | 16 | rdsp | 3 | 3.55 s | 4,610 |
| 9B | 8 vision GPUs + DP8 | 16 | MegatronMIMO | 2 | 3.71 s | 4,416 |
| 27B | 1 vision GPU + TP4 × PP2, 2 rows a microbatch | 9 | rdsp | 3 | 14.12 s | 2,062 |
| 27B | 1 vision GPU + TP4 × PP2, 2 rows a microbatch | 9 | MegatronMIMO | 2 | 14.90 s | 1,955 |

rdsp's throughput is 1.04× MIMO's on the 9B and 1.05× on the 27B. The runs of one row lie within 1% of each other.

**Read with care:**
- **Code.** rdsp's runs here use later code than the tables above, which were not repeated with it. One of the three 27B runs predates a change to the loss, which the 27B does not use.
- **Switches.** New since the tables above, on by default, for ZeRO 0 and 1 without offload or expert parallelism: gradients added inside the matmul (`RDSP_FUSED_GRAD_ADD=0` turns it off). For tensor-parallel stages: one all-reduce for layers sharing an input (`RDSP_SHARE_TP_ALLREDUCE=0`). For every stage worker: CPU pinning (`RDSP_PIN_CPUS=0`) and a frozen Python heap after the first step (`RDSP_FREEZE_HEAP=0`). Without clipping or loss scaling ZeRO's gradient norm is not computed, so `get_global_grad_norm()` returns 0.
- **Losses.** The first step agrees within 0.03% on both models. Later steps differ between the two systems: on the 27B, the fifth step is 0.103–0.109 with rdsp and 0.082–0.084 with MIMO.
- **Recompute and cut.** On the 27B rdsp recomputes one block of the first language stage and puts 33 blocks there and 31 on the last one, chosen by timing a few cuts. MIMO recomputes nothing.
- **MIMO's 27B at four rows.** It was not run in these settings. An earlier run with images prepared while training took 17.33 s with full recompute, against 17.24 s at two rows.
- **Pinning.** Without it, MIMO takes 3.79 s on the 9B and 15.07 s on the 27B (one run each).
- **MIMO's most efficient 9B layout.** It is 2 vision GPUs + DP8 on 10 GPUs: 4.52 s, 5,803 tokens/s per GPU (one run, prepared images, not pinned). rdsp's run on it had three steps of 8-10 s among the ten counted, cause not known, so the table leaves it out.
- **Layouts that failed.** Language models on TP4 × PP2 or TP2 × PP4 with eight vision GPUs (9B) stopped with a gradient of the wrong shape (948 rows against 950). With two vision GPUs the 27B stopped on the same error (946 against 972) or on MIMO's rule that the vision encoder's data parallelism may not exceed the language model's. MIMO's 9B layout ran out of memory at two rows per GPU without recompute, and so did rdsp's.

### Vision encoder alone

The Qwen3.5-27B encoder on one H100, 64 CORD-v2 images, every layer recomputed. From `bench/encoder`; run the Bridge line in the NeMo container with this folder mounted at `/rdsp`, as `bench/common/runs.sh` does:

```bash
mkdir -p logs && python grids.py logs/grids.json 64
python enc_bench.py --impl bridge --modes fwdbwd --recompute --grids logs/grids.json --out logs/bridge-rc.json
python enc_bench.py --impl hf --hf-attn sdpa --modes fwdbwd --recompute --grids logs/grids.json \
  --out logs/hf-rc.json
```

| Per image, median of three runs | Megatron-Bridge | Hugging Face (rdsp) |
|---|---|---|
| Forward and backward, 1 image per call | 173 ms | 114 ms |
| GPU work in that | 74 ms | 62 ms |
| The same at 8 images per call | 75 ms | 65 ms |

Without `enc_bench.py --modes fwdbwd --recompute` it also times the forward pass: 1,238 GPU kernels per image for Bridge, 782 for Hugging Face.

### MegatronMIMO, earlier runs

Both systems give the vision encoder one GPU and the language model the same layout, with no recompute. Qwen3.5-9B on one node, 64 rows a step:

```bash
bash bench/mimo/bridge_9b.sh prep && bash bench/mimo/mimo_9b.sh convert   # weights, rows, MIMO's checkpoint
for L in 9b_v1_tp2pp2dp1 9b_v1_tp2pp1dp2; do                              # language TP2 × PP2, then TP2 × DP2
  bash bench/mimo/mimo_9b.sh mimo $L && bash bench/mimo/mimo_9b.sh rdsp $L
done
```

These write `bench/mimo/logs/<layout>/mimo.log` and `rdsp.log`. The published TP2 × PP2 rdsp run had 26 steps (`mimo_9b.sh rdsp 9b_v1_tp2pp2dp1 26`). rdsp counts steps from 0, so its medians start at step 5 (`MEDIAN_FIRST=5`, and `MEDIAN_MIN=21` for 26 steps).

Qwen3.5-27B on 9 GPUs of two nodes, 128 rows a step, 10 steps. MIMO's example launcher runs out of memory here as shipped. `MIMO_PATCH=1` runs a patched copy (`bench/mimo/patch_mimo.py`; `bench/mimo/patch.diff` shows the edit) with BF16 gradients and the 16-bit-remainder master, as rdsp. MIMO's library is unchanged.

```bash
. ~/env2.sh
MODEL=Qwen3.5-27B RECIPE=qwen35_vl_27b_sft_16gpu_h100_bf16_config GBS=128 STEPS=50 \
  EXPORT_NAME=cord_steps-Qwen3.5-27B-128 bash bench/common/runs.sh export
MODEL=Qwen3.5-27B CONVERT_TP=4 bash bench/common/runs.sh convert-mimo
rsync -a -e "ssh -i ~/key2.pem" ~/mimo/cord_steps-Qwen3.5-27B-128 ~/mimo/Qwen3.5-27B-mimo ubuntu@$PRIV2:mimo/
bash bench/cluster/both.sh env MODEL=Qwen3.5-27B GBS=128 STEPS=10 LOGS=$HOME/rdsp/bench/mimo/logs/27b_v1_tp4pp2dp1 \
  MIMO_PATCH=1 MIMO_NAME=mimo-9gpu-10 MIMO_GPUS=9 MIMO_MBS=1 MIMO_NPROC0=8 MIMO_NPROC1=1 \
  MIMO_LANGUAGE=tp=4,pp=2,dp=1,rank_offset=0 MIMO_IMAGES=tp=1,pp=1,dp=1,rank_offset=8 \
  bash bench/common/runs.sh mimo-layout
bash bench/cluster/ray_cluster.sh up $PRIV1 $PRIV2
RDSP_ARGS=--profile bash bench/mimo/rdsp_27b.sh
```

MIMO prints its step times on node 2, in `~/both-<time>.log`: take steps 4–10 with `MEDIAN_FIRST=4 MEDIAN_MIN=5 python3 bench/common/medians.py bridge <log>`. `rdsp_27b.sh` prints its own median. The published rdsp run had `--profile` on, which synchronizes the GPU per reading.

| Model | Language layout | GPUs | rdsp | MIMO | Tokens/s per GPU, rdsp / MIMO |
|---|---|---|---|---|---|
| 9B | TP2 × PP2 | 5 | 8.63 s | 9.32 s | 3,039 / 2,814 |
| 9B | TP2 × DP2 | 5 | 7.73 s | 8.41 s | 3,391 / 3,116 |
| 27B | TP4 × PP2 | 9 | 31.23 s | 30.82 s | 933 / 945 |

## Reproducing the Qwen3.5-2B and 4B results

Results: [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md). One node with 8 GPUs of at least 32 GB (80 GB for the 4B `noncoloc` and `coloc` layouts) and about 300 GB of disk, after `bash bench/setup_node.sh`:

```bash
MODEL=Qwen3.5-2B bash bench/qwen35_small/bench.sh noncoloc tp2
MODEL=Qwen3.5-4B bash bench/qwen35_small/bench.sh tp2 tp4
```

`noncoloc` pairs MegatronMIMO with the `vision1-tp2dp2` recipe, `tp2` and `tp4` pair Megatron-Bridge with the `tp2pp2dp2` and `tp4pp2dp1` recipes, and `coloc` runs the colocated recipe alone. Logs and `summary.txt` go to `~/bench/<model>/r<round>/`.
