# bench

The scripts behind the numbers in the PyTorch blog post "Ray-based Pipeline Parallelism in DeepSpeed" (Tables 1–4 and Figure 2): rdsp against Megatron-Bridge, TorchTitan and MegatronMIMO on Qwen3.5, on two AWS p5.48xlarge nodes (16 H100). Results: [docs/BENCHMARK_RESULTS.md](../docs/BENCHMARK_RESULTS.md).

| Folder | What it holds |
|---|---|
| `matrix16/` | the run list (`configs.tsv`, `extra.tsv`), the runner and the results table ([README](matrix16/README.md)) |
| `common/` | settings every run shares (`two_node.sh`), Megatron-Bridge and MegatronMIMO in the NeMo container (`runs.sh`), Bridge's exported rows and their replay, step-time medians |
| `cluster/` | two-node helpers: the second node's address (`nodes.sh`), a command on both nodes, the Ray cluster, NCCL over EFA |
| `qwen35_35b/` | node setup, and the two rdsp runs behind Figure 2 |
| `torchtitan/` | TorchTitan on Bridge's rows |
| `mimo/patch_mimo.py` | MegatronMIMO's launcher with Bridge's memory settings (`MIMO_PATCH=1`) |
| `setup_node.sh` | a fresh node: the pinned versions, rdsp and the NeMo container |

Every script writes its logs into a `logs/` folder next to it, which git ignores.

## Set up the nodes

Use the AWS Deep Learning Base OSS NVIDIA Driver GPU AMI (Ubuntu 22.04) with a 1 TB disk, and put this folder at `~/rdsp` on both nodes. On node 1, put `export PRIV1=<node 1 private IP> PRIV2=<node 2 private IP>` in `~/rdsp_nodes.sh` and give it an SSH key for node 2 (`NODE2_KEY`, default `~/.ssh/id_ed25519`). Then:

```bash
bash bench/matrix16/prep.sh 9B 27B   # both nodes: environments, weights, checkpoints, Bridge's rows, Ray cluster
```

## Run

On node 1, from `~/rdsp`. Each run is 15 steps; `table.py` prints the median of steps 6–15.

```bash
X=$PWD/bench/matrix16/extra.tsv

# Table 1: Qwen3.5-35B-A3B
MOE_EXPERTS=liger RDSP_P2P_TIMEOUT_S=900 bash bench/matrix16/run.sh screen '^r35b-v4$' 15
M16_LOGS=$PWD/bench/matrix16/logs/hf-experts bash bench/matrix16/run.sh screen '^r35b-v4$' 15   # Hugging Face experts
bash bench/matrix16/run.sh screen '^(b35b-pp2ep8-hybridep|t35b-fsdp16-ep8)$' 15

# Table 2: Qwen3.5-27B
bash bench/matrix16/run.sh screen '^(r27b-v2|r27b-pp8-rows4|b27b-pp8-rdspcut-mbs2|t27b-hsdp2x8-rc)$' 15
M16_CONFIGS=$X bash bench/matrix16/run.sh screen '^(r27b-pp8-rc|r27b-v2-fp32)$' 15

# Table 3: Qwen3.5-9B
bash bench/matrix16/run.sh screen '^(r9b-v4|t9b-hsdp2x8)$' 15
M16_CONFIGS=$X bash bench/matrix16/run.sh screen '^b9b-replay$' 15

# Table 4: MegatronMIMO's layouts (then MIMO unpinned, and the 10-GPU layout)
M16_CONFIGS=$X bash bench/matrix16/run.sh screen '^(r9b-mimo-v8-l1d8|r27b-mimo-rows2|m9b-v8-replay-pin|m27b-mbs2-replay-pin)$' 15
M16_CONFIGS=$X bash bench/matrix16/run.sh screen '^(m9b-v8-replay|m27b-mbs2-replay|m9b-v2-replay|r9b-mimo-v2-l1d8)$' 15

python3 bench/matrix16/table.py bench/matrix16/logs/screen --stage screen
```

Rows averaged over several runs repeat the same command with `M16_LOGS=<folder>` for each repeat.

Figure 2 uses the calibration steps of two 50-step rdsp runs:

```bash
RECOMPUTE=1 K=4 bash bench/qwen35_35b/rdsp_vision_stage.sh   # vision encoder on a 4-GPU stage
bash bench/qwen35_35b/rdsp_pp8dp2.sh                          # PP8 × DP2
```

## Settings

Every system trains the same Hugging Face weights on the same CORD-v2 rows: 128 rows a step, every row padded to 2,048 tokens. rdsp and TorchTitan replay the rows Bridge's loader exported, in order.

| Setting | rdsp | Megatron-Bridge | TorchTitan | MegatronMIMO |
|---|---|---|---|---|
| Optimizer | AdamW, lr 1e-5 constant, betas 0.9/0.95, eps 1e-8, no weight decay, clipping or warm-up | the same | the same | the same |
| Precision | BF16 compute, gradients and reduction | the same | BF16; FP32 gradient accumulation | the same (patched launcher) |
| Master weights and Adam state | BF16 weight + 16-bit remainder, FP32 moments | the same | FP32 | the same (patched launcher) |
| Loss | mean over the step's tokens | the same | the same | mean per microbatch (fixed in MIMO) |
| Kernels | Hugging Face model, Liger-Kernel's fused RMSNorm and SwiGLU | Transformer Engine | its own | Transformer Engine |
| Layout, recompute, rows per microbatch | best of at most 6 tries per model (`matrix16/configs.tsv`) | the same | the same | MIMO's own layouts |

Software: DeepSpeed 53a2ac4, Megatron-Bridge v0.6.0 and MegatronMIMO in NeMo 26.08, TorchTitan 3c36a77, Transformers 5.17.0.
