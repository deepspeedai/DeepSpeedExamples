# bench

The benchmark scripts: rdsp against Megatron-Bridge, MegatronMIMO and TorchTitan on Qwen3.5. The commands and settings for each published number are in [docs/GETTING_STARTED.md](../docs/GETTING_STARTED.md#reproducing-the-blogs-results), and the results in [docs/BENCHMARK_RESULTS.md](../docs/BENCHMARK_RESULTS.md). Every script writes its logs into a `logs/` folder next to it, which git ignores.

| Experiment | Scripts |
|---|---|
| Set up a fresh GPU node | `setup_node.sh` |
| The 16-GPU runs behind the headline numbers: 9B, 27B and 35B-A3B on two nodes, every framework | `matrix16/` ([README](matrix16/README.md)): `prep.sh`, `run.sh`, `table.py`, the run lists `configs.tsv` and `extra.tsv` |
| Qwen3.5-2B and 4B on one node, against MIMO and Bridge | `qwen35_small/bench.sh` |
| Qwen3.5-35B-A3B: prepare both nodes | `qwen35_35b/prep.sh` (runs `node_prep.sh` on each) |
| 35B, 50-step runs: rdsp with the vision encoder on its own stage, rdsp TP1 × PP8 × DP2, TorchTitan FSDP over 16 GPUs | `qwen35_35b/rdsp_vision_stage.sh`, `qwen35_35b/rdsp_pp8dp2.sh`, `qwen35_35b/torchtitan.sh` |
| 35B, 50-step run: Bridge TP1 × PP2 × EP8 (NVIDIA's layout) | `common/runs.sh custom-megatron` through `cluster/both.sh` |
| Qwen3.5-27B: prepare both nodes (the 35B prep, then the 27B) | `qwen35_27b/prep.sh` |
| 27B on one node, TP1 × PP8: Bridge or rdsp | `qwen35_27b/pp8.sh` (rdsp side: `rdsp_pp8.sh`), `qwen35_27b/rdsp_tune.sh` (rdsp with recompute set per stage) |
| 9B against MIMO on one node | `mimo/mimo_9b.sh`, after `mimo/bridge_9b.sh prep` |
| 27B against MIMO on 9 GPUs: rdsp's side | `mimo/rdsp_27b.sh` |
| MIMO's launcher with Bridge's memory settings | `mimo/patch_mimo.py`, applied by `MIMO_PATCH=1` in `common/runs.sh` |
| TorchTitan on Bridge's rows | `torchtitan/run.sh` (one node), `torchtitan/run_two_node.sh`, `torchtitan/setup_box.sh` |
| Vision encoder alone | `encoder/enc_bench.py`, `encoder/grids.py` |
| Two-node helpers | `cluster/both.sh`, `ray_cluster.sh`, `efa_env.sh`, `nccl_check.sh` |
| Shared by the scripts above | `common/runs.sh` (Bridge, MIMO and rdsp cases in the NeMo container), `two_node.sh`, `meg_extra_bf16.txt`, `export_bridge_batches.py`, `bridge_replay.py` (Bridge on prepared images), `medians.py`, `summarize.py`, `layout_from_log.py` |
