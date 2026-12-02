# Benchmarks

Run rdsp on every GPU of one or more nodes, and time it.

## Run

On every node:

```bash
bash install.sh && source .venv/bin/activate
```

Then start the cluster and train:

```bash
rdsp setup                    # node 0: starts the cluster and prints the join command
rdsp setup --join <node 0>    # every other node
rdsp nodes                    # check that every GPU is there
rdsp train --model Qwen/Qwen3.5-9B --steps 15
```

`rdsp train` picks a layout for the GPUs it finds and prints the command before it runs it. On 16 GPUs it uses the published layout for Qwen3.5-9B, 27B and 35B-A3B.

## Time it

```bash
python bench/results.py train.log
```

It prints the median time of steps 6–15 and tokens/s per GPU (`--gpus` for the GPU count, default 16). Save the run's output with `rdsp train ... | tee train.log`.

## The published results

The published rdsp numbers ([docs/BENCHMARK_RESULTS.md](../docs/BENCHMARK_RESULTS.md)) came from the layouts `rdsp train` uses on 16 H100s, trained on rows exported from Megatron-Bridge's CORD-v2 loader so that every system saw the same data:

```bash
rdsp train --model Qwen/Qwen3.5-35B-A3B --dataset exported:<rows> --steps 15
```

[compare/](compare/README.md) holds the scripts that export those rows and run Megatron-Bridge, TorchTitan and MegatronMIMO.
