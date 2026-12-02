# Getting started

Install rdsp, train with a recipe, and rerun the published benchmarks. The results themselves are in [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md).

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

**Data.** `train_vl.py --dataset` takes `cord-v2` (images scaled to at most `--max-pixels`), `exported:DIR` (rows exported from Megatron-Bridge's loader by `bench/common/runs.sh export`, as the benchmarks use) or `synthetic`. With `--pad-multiple N --pad-per-microbatch`, as in the recipes, each microbatch is padded to its longest row instead of `--seq`.

**Your own data.** Pass `engine.train_batch` an iterator of `(inputs, labels)` entries, as `train_vl.py` does. Inputs are a tensor or a dict of tensors; vision models add `pixel_values` and `image_grid_thw`. Each call reads exactly one step's microbatches.

**Layout.** The layouts checked against the unsplit model are listed in [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md#validated-layouts).

- `--stages N --stage S:gpus=G,tp=T,zero=Z`: N stages; stage S's GPU count, tensor parallelism and ZeRO stage, with data parallelism G / T. Other keys: `sp`, `ep`, `fold` (expert parallelism on the tensor-parallel GPUs), `recompute=1`, `recompute_blocks=N` (only the stage's first N decoder layers, plus its vision encoder), `offload=1`, `compile=1`, `compile_vision=1`.
- `--cuts balanced` (default) estimates the cuts from the model and the first batch. `--cuts measured` then times every stage for `--calibration-steps` steps at learning rate 0 and re-cuts within each GPU's memory. `--cuts even` splits evenly; `--cuts 5,18` sets the cuts by hand.
- A first cut of `0` (`--cuts 0`, `0,balanced` or `0,measured`) gives the vision encoder a stage of its own. `--colocated-vision` runs it on every GPU instead.
- `--master-dtype remainder` (with `--grad-dtype bf16`, ZeRO 1 or 2) stores the exact fp32 master weights as the bf16 weights plus a 16-bit remainder: 2 bytes per parameter instead of 4.

**Out of memory.** Try these in order, cheapest first:
1. `--master-dtype remainder --grad-dtype bf16`.
2. A lower first cut, such as `--cuts 4`. Stage 0 holds the vision encoder and the most microbatches in flight.
3. More data parallelism.
4. `recompute=1` on the full stage (about 30% more compute there), or `recompute_blocks=N`.

## Environment variables

| Variable (default) | Effect |
|---|---|
| `RDSP_PLACEMENT_TIMEOUT_S` (600) | How long a stage waits for its GPUs |
| `RDSP_HARD_PLACEMENT_S` (120) | How long a stage waits for GPUs on the node it was planned on, before it takes GPUs on any node |
| `RDSP_P2P_TIMEOUT_S` (300) | How long a stage waits on a neighbour's send or receive before the step fails |
| `RDSP_ALIVE_TIMEOUT_S` (60) | How long `load_checkpoint()` waits for each stage actor; a silent one is rebuilt |
| `RDSP_FUSED_GRAD_ADD` (on) | The matmul that computes a weight gradient also adds it into the stored gradient, on ZeRO 0 and 1 stages without offload or expert parallelism; `0` switches it off |
| `RDSP_SHARE_TP_ALLREDUCE` (on) | On tensor-parallel stages, layers that read the same input share one all-reduce of its gradient; `0` switches it off |
| `RDSP_PIN_CPUS` (on) | Each stage worker runs on the CPUs of its GPU's socket; `0` switches it off |
| `RDSP_FREEZE_HEAP` (on) | Each stage worker hides its Python objects from the garbage collector after its first step; `0` switches it off |
| `RDSP_PROFILE=1` | Per rank and step: forward, backward, waiting and optimizer time (as `train_vl.py --profile`; slows steps) |
| `RDSP_TORCH_PROFILE=<step>` | A torch profiler kernel table for that training step (0-based) in `rdsp_torch_profile_stage<s>_rank<r>_<pid>.txt` in the temporary directory (usually `/tmp`) |
| `RDSP_NSIGHT_STEPS=first:last` | With Nsight Systems started with `-c cudaProfilerApi`, captures only those steps of each worker (0-based, inclusive); a single number captures one step |

**Several nodes.** Start Ray on each node with NCCL's network settings in that shell (on AWS with EFA, `bench/cluster/ray_cluster.sh`). Then run `train_vl.py` on the first node with `RAY_ADDRESS=auto`; it passes its `RDSP_*`, `NCCL_*` and similar variables to the workers. Stages fill the driver's node first, and a stage wider than a node keeps each tensor-parallel group inside one node.

## Reproducing the blog's results

"Table 1" to "Table 4" and "Figure 2" below refer to the PyTorch blog post "Ray-based Pipeline Parallelism in DeepSpeed", which is not yet published. This section gives the settings and the commands. The results and their caveats are in [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md#qwen35-9b-to-35b-a3b-on-h100).

### Settings

- **Hardware.** AWS p5.48xlarge: 8× H100 80GB, NVLink, 32 EFA cards. Two-node runs use two nodes in one cluster placement group.
- **Software.** DeepSpeed 53a2ac4 (rdsp), Megatron-Bridge v0.6.0 in the NeMo 26.08 container (also MegatronMIMO), TorchTitan 3c36a77 on torch 2.16.0.dev20261012, Hugging Face Transformers 5.17.0. Newer releases exist (Bridge v0.7.1 in NeMo 26.10.01, TorchTitan main); the runs keep these versions.
- **Step time.** The runs behind Tables 1 to 4: median of steps 6–15 of a 15-step run (`bench/matrix16/table.py`); a row with several runs is their average. The other runs: median over steps 6–50 of one 50-step run (`bench/common/medians.py`), unless their section says otherwise.

The table gives each framework's settings, as `bench/matrix16/lib.sh` launches the runs behind Tables 1 to 4.

| Setting | rdsp | Megatron-Bridge | TorchTitan | MegatronMIMO |
|---|---|---|---|---|
| Weights | Hugging Face checkpoint | the same, converted | the same (`initial_load_in_hf`) | the same, converted |
| Data | CORD-v2 rows exported by Bridge's loader, replayed in the same order (`--dataset exported:DIR`) | CORD-v2 through its own loader, 8 workers, images prepared while it trains. `BRIDGE_REPLAY=1` (Table 3): the loader builds every batch before step 1 | Bridge's rows, replayed (`cord_data.py`) | CORD-v2 through its own loader, 8 workers (its default is 2). `MIMO_REPLAY=1` (Table 4): as Bridge |
| Sequence | 2,048, every row padded (`--seq 2048 --pad-multiple 0`) | 2,048 (`dataset.pad_to_max_length=true`) | 2,048, as exported | 2,048, padded (MIMO default) |
| Rows a step | 128 | the same | the same | the same |
| Optimizer | AdamW (`--fused-adam`) | Adam in AdamW form, Megatron distributed optimizer | AdamW, `fused=True` | Adam in AdamW form |
| Optimizer settings | 1e-5 constant; betas 0.9 / 0.95, eps 1e-8; no weight decay, clipping or warm-up | the same | the same | the same |
| Compute and gradient reduction | BF16 | BF16 (`ddp.grad_reduce_in_fp32=false`) | BF16 | BF16 (patched launcher) |
| Gradient accumulation | BF16 (`--grad-dtype bf16`) | BF16 (`main_grads_dtype=bf16`) | FP32 across microbatches | BF16 (patched launcher) |
| Master weights and Adam state | BF16 weight + 16-bit remainder, FP32 moments: 14 bytes a parameter | the same (`store_param_remainders=true`, `bench/common/meg_extra_bf16.txt`) | FP32 weights and moments: 16 bytes a parameter | the same as Bridge (patched launcher) |
| Loss | mean over the step's supervised tokens (`--loss token-mean`) | the same (`calculate_per_token_loss=true`) | the same | mean per microbatch, fixed in MIMO's launcher |
| Kernels | Hugging Face model; Liger-Kernel (a library of fused kernels for Hugging Face models) for RMSNorm and SwiGLU (`--liger`); rdsp's chunked loss (`--sharded-loss`); Hugging Face's grouped matmul for experts, or Liger-Kernel's fused experts with `MOE_EXPERTS=liger` | Transformer Engine and its fused kernels; TE's fused cross-entropy (`cross_entropy_fusion_impl=te`) | its own model and kernels | Bridge's Transformer Engine model |
| Loss kernel, MIMO comparison | Liger-Kernel's fused cross-entropy where a rank holds the whole vocabulary, rdsp's own on a shard | — | — | its own |
| Vision encoder | Hugging Face's, not compiled | Bridge's, no CUDA graphs | TorchTitan's, no CUDA graphs (image sizes vary) | Bridge's |
| NaN checks | DeepSpeed's default check of each step's gradients for infinities | off (`check_for_nan_in_loss=false`, `check_for_nan_in_grad=false`) | none | on, hard-coded in MIMO's launcher |
| CPU placement, MIMO comparison | each worker on its GPU's socket, by itself; Python heap frozen after the first step | — | — | `MIMO_PIN=1`: each rank on its GPU's socket (patched launcher), as NVIDIA's recipes do with `numactl`; no heap freeze |
| Multi-token prediction | off | off (`mtp_num_layers=null`) | off | off |
| Router load-balancing loss, 35B | none; no tokens dropped | none (`moe_router_load_balancing_type=none`, `moe_aux_loss_coeff=0.0`) | none | cannot run the 35B |
| Recompute, layout, rows per microbatch, communication options | searched per run, at most 6 screening configurations per model (`bench/matrix16/configs.tsv`) | the same | the same | the same |

Why the remaining differences stay:
- **Memory options.** Each framework uses its own. TorchTitan has no remainder option at 3c36a77, and accumulates in FP32 under FSDP mixed precision.
- **MIMO's loss.** Changing it would change MIMO's library.
- **Kernels and vision encoder.** Each framework's own implementation is what is compared. Bridge's vision CUDA graphs for Qwen3.5 arrive in v0.7.0, after the version used here.
- **Data loading.** Bridge and MIMO use their own pipelines. Each MIMO vision rank prepares all of a microbatch's images, so MIMO's cost grows with its vision GPUs.
- **MIMO's NaN check.** Turning it off would need a second change to MIMO's launcher.
- **CPU placement.** Both systems are pinned in the MIMO comparison. The heap freeze is rdsp's own.

**MIMO's launcher patch.** MIMO's example launcher runs out of memory on the 27B as shipped. `MIMO_PATCH=1` in `bench/common/runs.sh` runs a copy patched by `bench/mimo/patch_mimo.py`, with BF16 gradients and the 16-bit-remainder master, as rdsp. MIMO's library is unchanged.

### Setting up the nodes

Use the AWS Deep Learning Base OSS NVIDIA Driver GPU AMI (Ubuntu 22.04) with a 500 GB disk. Put this folder at `~/rdsp` on every node (`ln -s "$PWD" ~/rdsp`) and run everything from there, in bash.

Node 1 also needs `~/rdsp_nodes.sh` (`export PRIV1=<node 1 private IP> PRIV2=<node 2 private IP>`) and an SSH key for node 2 (`NODE2_KEY`, default `~/.ssh/id_ed25519`; `NODE2_USER`, default your user name). [bench/cluster/nodes.sh](../bench/cluster/nodes.sh) reads them. Then `bash bench/qwen35_27b/prep.sh` on node 1 sets up both nodes: the environments, the 35B and 27B weights, Megatron-Bridge's checkpoints and exported rows, an NCCL check and the two-node Ray cluster. A rerun skips finished steps. [bench/README.md](../bench/README.md) lists every script.

The runs behind Tables 1 to 4 use `bash bench/matrix16/prep.sh 9B 27B` instead, which also prepares the 9B and MegatronMIMO's checkpoints and needs a 1 TB disk. [bench/matrix16/README.md](../bench/matrix16/README.md) explains the run list and what was run. Every script writes its logs under a `logs/` folder next to it, which git ignores. For these runs, `M16_LOGS=<folder>` gives a repeat its own folder.

### Qwen3.5-35B-A3B, 16 GPUs on two nodes

128 rows a step. The blog's Table 1. On node 1, with the Ray cluster up:

```bash
MOE_EXPERTS=liger RDSP_P2P_TIMEOUT_S=900 bash bench/matrix16/run.sh screen '^r35b-v4$' 15
M16_LOGS=$PWD/bench/matrix16/logs/hf-experts bash bench/matrix16/run.sh screen '^r35b-v4$' 15   # Hugging Face experts
bash bench/matrix16/run.sh screen '^(b35b-pp2ep8-hybridep|t35b-fsdp16-ep8)$' 15
python3 bench/matrix16/table.py bench/matrix16/logs/screen --stage screen
```

`b35b-pp2ep8-hybridep` is Bridge with HybridEP, the expert-parallel token dispatcher from NVIDIA's 16-GPU H100 recipe. Results: [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md#qwen35-35b-a3b-16-gpus-on-two-nodes).

### Qwen3.5-27B, 16 GPUs on two nodes

128 rows a step. The blog's Table 2. Every run but the FP32 one used the same two nodes. On node 1, with the Ray cluster up:

```bash
bash bench/matrix16/run.sh screen '^(r27b-v2|r27b-pp8-rows4|b27b-pp8-rdspcut-mbs2|t27b-hsdp2x8-rc)$' 15
M16_CONFIGS=$PWD/bench/matrix16/extra.tsv bash bench/matrix16/run.sh screen '^(r27b-pp8-rc|r27b-v2-fp32)$' 15   # rdsp on PP8 × DP2; FP32
python3 bench/matrix16/table.py bench/matrix16/logs/screen --stage screen
```

Results: [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md#qwen35-27b-16-gpus-on-two-nodes).

### Qwen3.5-9B, 16 GPUs on two nodes

128 rows a step, no recompute. The blog's Table 3. Every system trains on images prepared before step 1 (`b9b-replay` sets `BRIDGE_REPLAY=1` for Bridge).

```bash
bash bench/matrix16/run.sh screen '^(r9b-v4|t9b-hsdp2x8)$' 15
M16_CONFIGS=$PWD/bench/matrix16/extra.tsv bash bench/matrix16/run.sh screen '^b9b-replay$' 15
python3 bench/matrix16/table.py bench/matrix16/logs/screen --stage screen
```

Results: [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md#qwen35-9b-16-gpus-on-two-nodes).

### MegatronMIMO, two nodes

128 rows a step, rdsp on MIMO's own layouts. The blog's Table 4. MIMO runs with the launcher patch described under Settings. Both systems train on images prepared before step 1 (`MIMO_REPLAY=1` for MIMO) and run each process on the CPUs of its GPU's socket (`MIMO_PIN=1` for MIMO; rdsp does it by itself). All rows come from one pair of machines.

```bash
X=$PWD/bench/matrix16/extra.tsv
for M16_LOGS in bench/matrix16/logs/rep1 bench/matrix16/logs/rep2 bench/matrix16/logs/rep3; do
  export M16_LOGS
  M16_CONFIGS=$X bash bench/matrix16/run.sh screen '^(r9b-mimo-v8-l1d8|r27b-mimo-rows2)$' 15
  M16_CONFIGS=$X bash bench/matrix16/run.sh screen '^(m9b-v8-replay-pin|m27b-mbs2-replay-pin)$' 15
done
M16_CONFIGS=$X bash bench/matrix16/run.sh screen '^(m9b-v8-replay|m27b-mbs2-replay)$' 15         # MIMO unpinned
M16_CONFIGS=$X bash bench/matrix16/run.sh screen '^(m9b-v2-replay|r9b-mimo-v2-l1d8)$' 15         # 10 GPUs
```

Results: [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md#megatronmimo-two-nodes).

### Qwen3.5-35B-A3B, 50-step runs

Single 50-step runs with Hugging Face's experts, 128 rows a step. The blog's Figure 2 uses the two rdsp runs' calibration steps. On node 1:

```bash
RECOMPUTE=1 K=4 bash bench/qwen35_35b/rdsp_vision_stage.sh   # rdsp, vision encoder on a 4-GPU stage
bash bench/qwen35_35b/rdsp_pp8dp2.sh                          # rdsp, PP8 × DP2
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

Both rdsp runs measure their own cuts. The vision stage's width, 4, comes from the PP8 × DP2 run: `python3 bench/common/layout_from_log.py vision-width <that run's log> 16`. Results: [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md#qwen35-35b-a3b-50-step-runs).

### Qwen3.5-27B, 8 GPUs on one node

64 rows a step, on node 1 with the Ray cluster down (`. ~/rdsp_nodes.sh && bash bench/cluster/ray_cluster.sh down $PRIV1 $PRIV2`). TorchTitan runs on another machine of the same type.

- **rdsp** runs eight 1-GPU stages with `--cuts measured`. `ROWS` is the rows per microbatch.
- **`RC_PER`** is the layers each stage recomputes, out of 6, 9, 9, 9, 9, 9, 8 and 5 at the calibration cut. So `6,8,7,7,6,5,3,0` keeps the activations of 0, 1, 2, 2, 3, 4, 5 and 5 layers. Without it every layer is recomputed.
- **Megatron-Bridge** runs PP8 at rdsp's measured cut (its even split runs out of memory), every layer recomputed. In its layout `E` is the embedding, `t*9` nine layers, `L` the loss.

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

If a rerun measures another cut (the second `stages (blocks):` line of rdsp's output), give Bridge that one. The lighter Bridge recompute settings tried at 2 rows per microbatch were `recompute_method=block` with 8 or 9 layers, and `recompute_granularity=selective`. Results: [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md#qwen35-27b-8-gpus-on-one-node).

### Vision encoder alone

The Qwen3.5-27B encoder on one H100, 64 CORD-v2 images, every layer recomputed. Run these from `bench/encoder`. Run the Bridge line in the NeMo container with this folder mounted at `/rdsp`, as `bench/common/runs.sh` does:

```bash
mkdir -p logs && python grids.py logs/grids.json 64
python enc_bench.py --impl bridge --modes fwdbwd --recompute --grids logs/grids.json --out logs/bridge-rc.json
python enc_bench.py --impl hf --hf-attn sdpa --modes fwdbwd --recompute --grids logs/grids.json \
  --out logs/hf-rc.json
```

Without `enc_bench.py --modes fwdbwd --recompute`, it also times the forward pass and counts its GPU kernels. Results: [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md#vision-encoder-alone).

### MegatronMIMO, 5 and 9 GPUs

Both systems give the vision encoder one GPU and the language model the same layout, with no recompute. Two settings differ from the runs behind Tables 1 to 4: rdsp trains on the mean per microbatch, as MIMO does, and the 9B runs use FP32 gradients and master weights on both systems.

Qwen3.5-9B on one node, 64 rows a step:

```bash
bash bench/mimo/bridge_9b.sh prep && bash bench/mimo/mimo_9b.sh convert   # weights, rows, MIMO's checkpoint
for L in 9b_v1_tp2pp2dp1 9b_v1_tp2pp1dp2; do                              # language TP2 × PP2, then TP2 × DP2
  bash bench/mimo/mimo_9b.sh mimo $L && bash bench/mimo/mimo_9b.sh rdsp $L
done
```

The published TP2 × PP2 rdsp run had 26 steps (`mimo_9b.sh rdsp 9b_v1_tp2pp2dp1 26`). rdsp counts steps from 0, so its medians start at step 5 (`MEDIAN_FIRST=5`, and `MEDIAN_MIN=21` for 26 steps).

Qwen3.5-27B on 9 GPUs of two nodes, 128 rows a step, 10 steps, with MIMO's launcher patch (`MIMO_PATCH=1`):

```bash
. bench/cluster/nodes.sh
MODEL=Qwen3.5-27B RECIPE=qwen35_vl_27b_sft_16gpu_h100_bf16_config GBS=128 STEPS=50 \
  EXPORT_NAME=cord_steps-Qwen3.5-27B-128 bash bench/common/runs.sh export
MODEL=Qwen3.5-27B CONVERT_TP=4 bash bench/common/runs.sh convert-mimo
rsync -a -e "ssh $SSH_OPTS" ~/mimo/cord_steps-Qwen3.5-27B-128 ~/mimo/Qwen3.5-27B-mimo $NODE2:mimo/
bash bench/cluster/both.sh env MODEL=Qwen3.5-27B GBS=128 STEPS=10 LOGS=$HOME/rdsp/bench/mimo/logs/27b_v1_tp4pp2dp1 \
  MIMO_PATCH=1 MIMO_NAME=mimo-9gpu-10 MIMO_GPUS=9 MIMO_MBS=1 MIMO_NPROC0=8 MIMO_NPROC1=1 \
  MIMO_LANGUAGE=tp=4,pp=2,dp=1,rank_offset=0 MIMO_IMAGES=tp=1,pp=1,dp=1,rank_offset=8 \
  bash bench/common/runs.sh mimo-layout
bash bench/cluster/ray_cluster.sh up $PRIV1 $PRIV2
RDSP_ARGS=--profile bash bench/mimo/rdsp_27b.sh
```

MIMO prints its step times on node 2, in the output of `both.sh` there. Take steps 4–10 with `MEDIAN_FIRST=4 MEDIAN_MIN=5 python3 bench/common/medians.py bridge <that output>`. `rdsp_27b.sh` prints its own median. Results: [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md#megatronmimo-5-and-9-gpus).

## Reproducing the Qwen3.5-2B and 4B results

One node with 8 GPUs of at least 32 GB (80 GB for the 4B `noncoloc` and `coloc` layouts) and about 300 GB of disk, after `bash bench/setup_node.sh`:

```bash
MODEL=Qwen3.5-2B bash bench/qwen35_small/bench.sh noncoloc tp2
MODEL=Qwen3.5-4B bash bench/qwen35_small/bench.sh tp2 tp4
```

`noncoloc` pairs MegatronMIMO with the `vision1-tp2dp2` recipe, `tp2` and `tp4` pair Megatron-Bridge with the `tp2pp2dp2` and `tp4pp2dp1` recipes, and `coloc` runs the colocated recipe alone. Logs and `summary.txt` go to `~/bench/<model>/r<round>/`.

| Setting | rdsp | Megatron-Bridge | MegatronMIMO |
|---|---|---|---|
| Command | its recipe in `recipes/`, with `--prefetch --sharded-loss --drop-padding-mask --pad-per-microbatch`; the vision encoder compiled | `bench/common/runs.sh` | `bench/common/runs.sh` |
| Rows | 64 a step of up to 2,048 tokens, one row per GPU per microbatch: 2 rows × 32 microbatches, or 1 row × 64 on TP4×PP2×DP1 | the same | the same |
| Optimizer | AdamW, learning rate 1e-5 constant, betas 0.9 / 0.95, eps 1e-8; no weight decay, clipping or warm-up | the same | the same |
| Megatron defaults turned off | — | clipping, warm-up, cosine decay, the multi-token-prediction head, the shuffling sampler | the same |
| Precision | bf16 compute; fp32 gradients and optimizer state split over data parallel | the same | the same |
| Recompute | none | none | none |
| Cut | `--cuts balanced`; in MIMO's layout `--cuts 0`, the encoder alone | even split (12 of 24 layers, 16 of 32), not tuned | the encoder alone |
| Padding | each microbatch to its longest row | every row to 2,048 whenever it pipelines (`dataset.pad_to_max_length`, forced when PP > 1) | MIMO's default |
| Loss | token mean; per-microbatch means in MIMO's layout (`--loss microbatch-mean`) | token mean | per-microbatch means; this cannot be changed |
| Embeddings | two copies in the pipeline layouts (`--untie-embeddings`) | input embedding and output layer tied across stages | — |
| Step time | median over steps 6–50 of one 50-step run | the same | the same |

Results: [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md#qwen35-2b-and-4b-on-one-node).
