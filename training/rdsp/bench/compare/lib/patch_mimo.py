# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""patch_mimo.py <copy of finetune_qwen35_vl.py>: MegatronMIMO's Qwen3.5 VL launcher with Megatron-
Bridge's memory settings, so the dense 27B fits on two nodes. Results from it are labeled "MIMO
with our memory settings"; MIMO's library itself is unchanged.

Changes, each asserted to match exactly once in the container's copy (NeMo 26.08):
  1. precision-aware optimizer: bf16 main gradients, fp32 master weights stored as bf16 + 2-byte
     remainders (Bridge's settings in our runs; the launcher fixes fp32 gradients and master)
  2. gradients reduced in bf16 (ddp and the mixed-precision preset both set fp32)
  3. MIMO_RECOMPUTE=1 in the environment: every language-model layer recomputed (full, uniform,
     1 layer); the launcher has no recompute option
  4. MIMO_REPLAY=1 in the environment: MIMO's own loader builds every batch of the run before step
     1 and training reads them from memory, as rdsp and TorchTitan replay prepared rows. Without
     it every MIMO rank prepares images while it trains, each vision rank all of them
  5. MIMO_PIN=1 in the environment: every rank runs on the CPUs of its GPU's socket (GPUs 0-3 on
     NUMA node 0, 4-7 on node 1 of a p5.48xlarge), as NVIDIA's recipes do with numactl
The stock file in the container is untouched: runs.sh copies it to /tmp, patches the copy and runs
that, in a container removed after the run.
"""

import sys

path = sys.argv[1]
src = open(path).read()
EDITS = [
    (
        "    optimizer_cfg.use_precision_aware_optimizer = False\n"
        "    optimizer_cfg.main_grads_dtype = torch.float32\n"
        "    optimizer_cfg.main_params_dtype = torch.float32\n",
        "    optimizer_cfg.use_precision_aware_optimizer = True\n"
        "    optimizer_cfg.main_grads_dtype = torch.bfloat16\n"
        "    optimizer_cfg.main_params_dtype = torch.float32\n"
        "    optimizer_cfg.store_param_remainders = True\n",
    ),
    ("            grad_reduce_in_fp32=True,\n", "            grad_reduce_in_fp32=False,\n"),
    (
        '    cfg.mixed_precision = "bf16_mixed" if not args.fp32 else None\n',
        "    from megatron.bridge.training.mixed_precision import bf16_mixed as _bf16_mixed\n"
        "    _mp = _bf16_mixed()\n"
        "    _mp.grad_reduce_in_fp32 = False\n"
        "    cfg.mixed_precision = _mp if not args.fp32 else None\n",
    ),
    (
        '    if hasattr(standard_provider, "mtp_num_layers"):\n',
        '    if os.environ.get("MIMO_RECOMPUTE") == "1":\n'
        '        standard_provider.recompute_granularity = "full"\n'
        '        standard_provider.recompute_method = "uniform"\n'
        "        standard_provider.recompute_num_layers = 1\n"
        '    if hasattr(standard_provider, "mtp_num_layers"):\n',
    ),
    (
        "        loader_iter: Iterator[dict[str, Any]] = iter(train_loader)\n",
        "        loader_iter: Iterator[dict[str, Any]] = iter(train_loader)\n"
        '        if os.environ.get("MIMO_REPLAY") == "1":\n'
        "            from itertools import islice\n"
        "            _n = cfg.train.train_iters * (\n"
        "                cfg.train.global_batch_size // cfg.train.micro_batch_size\n"
        "            )\n"
        "            _batches = list(islice(loader_iter, _n))\n"
        "            if len(_batches) != _n:\n"
        '                raise RuntimeError(f"MIMO_REPLAY: {len(_batches)} of {_n} batches")\n'
        '            print(f"MIMO_REPLAY: {_n} batches ready before step 1", flush=True)\n'
        "            loader_iter = iter(_batches)\n",
    ),
]
PIN = """
if os.environ.get("MIMO_PIN") == "1":
    _node = int(os.environ["LOCAL_RANK"]) // 4
    _cpus = set()
    for _part in open(f"/sys/devices/system/node/node{_node}/cpulist").read().strip().split(","):
        _first, _, _last = _part.partition("-")
        _cpus.update(range(int(_first), int(_last or _first) + 1))
    os.sched_setaffinity(0, _cpus)
    print(f"MIMO_PIN: rank {os.environ['LOCAL_RANK']} on NUMA node {_node}", flush=True)
"""
if src.count("import os\n") < 1:
    sys.exit("patch_mimo: no 'import os' line")
src = src.replace("import os\n", "import os\n" + PIN, 1)
for old, new in EDITS:
    n = src.count(old)
    if n != 1:
        sys.exit(f"patch_mimo: expected 1 match, found {n}: {old.strip()[:70]!r}")
    src = src.replace(old, new)
open(path, "w").write(src)
print(f"patch_mimo: {len(EDITS) + 1} edits applied to {path}")
