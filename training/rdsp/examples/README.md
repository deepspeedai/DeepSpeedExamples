# Examples

Python scripts that train Qwen3.5 vision-language models with rdsp on 16 GPUs: two nodes of 8 GPUs with 80 GB each. Each script uses the layout of the published results and trains on CORD-v2 receipts.

| Script | Model | Layout |
|---|---|---|
| [qwen35_9b.py](qwen35_9b.py) | Qwen3.5-9B | vision encoder on 4 GPUs, then 6 language stages of 2 GPUs |
| [qwen35_27b.py](qwen35_27b.py) | Qwen3.5-27B | vision encoder on 2 GPUs, then 7 language stages of 2 GPUs, recompute |
| [qwen35_35b_a3b.py](qwen35_35b_a3b.py) | Qwen3.5-35B-A3B | vision encoder on 4 GPUs, then 6 language stages of 2 GPUs, recompute |

[common.py](common.py) holds what they share: loading the model, the CORD-v2 rows and the DeepSpeed config.

## Run

On both nodes, install rdsp and download the model. Every node reads its stages' weights from its own copy, at the same path:

```bash
bash install.sh && source .venv/bin/activate
hf download Qwen/Qwen3.5-27B
```

Start the cluster:

```bash
rdsp setup                  # node 0: prints the join command
rdsp setup --join ...       # node 1: the command node 0 printed
rdsp nodes                  # 16 GPUs
```

Then train, on node 0:

```bash
python examples/qwen35_27b.py
```

## What a script does

1. Loads the model as an empty skeleton. No weights are read until each stage loads its own.
2. Lists the stages: `StageOverride(stage=s, num_gpus=2, recompute=True)` for each.
3. Builds the pipeline with `rdsp.initialize(model, weights, config, loss_fn, pipeline_config)`. The config is an ordinary DeepSpeed config.
4. Times every stage for 3 steps without changing the weights, then cuts the layers again so every stage takes the same time.
5. Trains: each `engine.train_batch(data_iter=data)` is one optimizer step.

`engine.save_checkpoint(dir)` saves every stage and `engine.load_checkpoint(dir)` resumes.

## Your own data

Replace `cord_v2()` in [common.py](common.py) with any endless iterator of `(inputs, labels)` microbatches:

- `inputs`: what the model's processor returns for the microbatch's rows.
- `labels`: the token ids, with -100 where there is no loss.

## Other GPU counts

Change `STAGES`. The GPU counts add up to the GPUs in the cluster, and each stage's GPU count divides `ROWS`. Or let rdsp pick a layout for the GPUs it finds: `rdsp train Qwen/Qwen3.5-9B`.

The published step times ([docs/BENCHMARK_RESULTS.md](../docs/BENCHMARK_RESULTS.md)) come from the [recipes](../recipes) with the same layouts. Those runs trained on rows prepared before step 1. These scripts prepare each image while training.
