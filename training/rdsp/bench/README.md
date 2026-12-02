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
rdsp setup --join <node 0>    # every other node: the command node 0 printed
rdsp nodes                    # check that every GPU is there
rdsp train Qwen/Qwen3.5-9B --steps 15 --tune
```

`rdsp train` picks the layout for the GPUs it finds and prints the command before it runs it. `--tune` times the stages first and re-cuts them; the vision encoder gets its own stage.

## Time it

```bash
python bench/results.py train.log
```

It prints the median time of steps 6–15 and tokens/s per GPU (`--gpus` for the GPU count, default 16). Save the run's output with `rdsp train ... | tee train.log`.

## The published results

The published rdsp numbers ([docs/BENCHMARK_RESULTS.md](../docs/BENCHMARK_RESULTS.md)) trained on rows exported from Megatron-Bridge's CORD-v2 loader, so that every system saw the same data. rdsp's published layouts are recipes: `recipes/qwen35-9b-vision4-pp6dp2.sh`, `qwen35-27b-vision2-pp7dp2.sh` and `qwen35-35b-a3b-vision4-pp6dp2.sh`. [compare/](compare/README.md) holds the scripts that export those rows and run the recipes against Megatron-Bridge, TorchTitan and MegatronMIMO.
