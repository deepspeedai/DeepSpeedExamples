# Notes for the 16-GPU matrix

- **TorchTitan 3c36a77 has a Qwen3.5-9B model** (`MODEL_FLAVORS["9B"]` in `torchtitan/models/qwen3_5/flavors.py`), so the 9B cell runs.
- **Newer competitor releases exist** (checked 2026-11-27): Megatron-Bridge v0.7.0 (2026-10-30) and v0.7.1 (2026-11-20) in NeMo 26.10 and 26.10.01, and TorchTitan main, 458 commits past 3c36a77. The matrix keeps the blog's versions.
- **MIMO on Qwen3.5-35B-A3B cannot run in any container.** In NeMo 26.08 its MoE checkpoint conversion fails. Bridge v0.7.1 fixes the conversion, but its MIMO launcher still accepts no expert parallelism (`ep=`), has no recompute, and hard-codes FP32 gradients and master weights. Its README lists MoE models as future work. Source: the Bridge and MIMO audit, `AUDIT.md`.
- **MIMO's layouts stay even.** Its microbatch must divide by every component's data-parallel size. The language model gets 8 GPUs (TP4 × PP2, TP2 × PP4, TP2 × DP4, DP8) and the vision encoder 1, 2 or 8. A 12-GPU language model (TP4 × PP3) would need an uneven split of 64 layers; MIMO's launcher was not checked for one, and no row uses it. Layouts that leave GPUs idle still count over 16.
