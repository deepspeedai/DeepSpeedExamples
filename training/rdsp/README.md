# rdsp: pipeline parallelism on Ray + DeepSpeed

rdsp (`ray_deepspeed_pipeline`) splits a model into pipeline stages and gives each stage its own GPU count and parallel layout. You can split a Hugging Face vision-language model so the vision encoder gets its own stage, and train it from the HF checkpoint without converting it.

![rdsp architecture. The driver cuts the model into stages and sends every GPU its schedule and batch. Each stage has its own group of GPUs, and every GPU is a Ray actor running a DeepSpeed engine. Activations go forward and gradients come back directly between the GPUs of neighbouring stages.](docs/images/architecture.png)

Every stage is a group of Ray actors, one per GPU, each running a stock DeepSpeed engine. Stages pass activations and gradients to each other directly over NCCL. The driver only plans and schedules.

## Results

Qwen3.5 vision-language models on H100 GPUs, trained on CORD-v2. Median time per training step; lower is better.

| Model | GPUs | rdsp | Megatron-Bridge | TorchTitan |
|---|---|---|---|---|
| Qwen3.5-35B-A3B (mixture of experts) | 16, two nodes | **5.41 s** | 7.93 s | 8.93 s |
| Qwen3.5-27B (dense) | 16, two nodes | **11.52 s** | 13.39 s | 13.36 s |
| Qwen3.5-9B (dense) | 16, two nodes | **3.17 s** | 3.23 s | 4.93 s |

That is 1.47× Megatron-Bridge's throughput and 1.65× TorchTitan's on the 35B, 1.16× and 1.16× on the 27B, and 1.02× and 1.56× on the 9B, where 1.02× is a tie. Against MegatronMIMO on MIMO's own layouts, rdsp's throughput is 1.04× on the 9B (16 GPUs) and 1.05× on the 27B (9 GPUs, two rows per microbatch). MIMO cannot train the 35B.

rdsp's 35B and 27B numbers, and its MIMO comparisons, are three runs averaged (MIMO's are two); every other number is one run. Layouts and caveats: [docs/BENCHMARK_RESULTS.md](docs/BENCHMARK_RESULTS.md). Settings and commands: [bench/compare/README.md](bench/compare/README.md).

## Install

Linux with CUDA GPUs and Python 3.12. On every node:

```bash
bash install.sh && source .venv/bin/activate
```

On a Mac it installs everything except the Linux-only GPU kernels. There, `rdsp train --cpu` trains a small text model on the CPU to try rdsp out (about 2 s a step for a 135M model); real training needs NVIDIA GPUs.

## Quickstart

```bash
rdsp setup                    # first node: starts a Ray cluster and prints the join command
rdsp setup --join <address>   # every other node
rdsp train                    # asks for the model and data, picks a layout for every GPU, runs it
```

Each question has a flag (`rdsp train --model Qwen/Qwen3.5-9B --steps 50`), and anything after `--` goes to the training script. On one machine, skip `rdsp setup`. `recipes/` has fixed layouts for Qwen3.5-2B and 4B on 8 GPUs. More: [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md).

## Python API

```python
import ray
import ray_deepspeed_pipeline as rdsp

ray.init()
engine, _, _, _ = rdsp.initialize(
    model=model,                       # HF model built under accelerate.init_empty_weights()
    weights="/path/to/hf/checkpoint",  # each stage loads only its own tensors
    config=ds_config,                  # an ordinary DeepSpeed config
    loss_fn=rdsp.TokenMeanLoss(),      # next-token loss, averaged over the step's tokens
    pipeline_config=rdsp.PipelineConfig(
        stages=2,
        partition=rdsp.BalancedTransformerBlocks(),
        stage_overrides=(
            rdsp.StageOverride(stage=0, num_gpus=4, tp=2),
            rdsp.StageOverride(stage=1, num_gpus=4, tp=2),
        ),
    ),
)
loss = engine.train_batch(data_iter)   # one optimizer step
engine.save_checkpoint("ckpt/", tag="step100")
```

If the input embedding and output layer share a weight and land on different stages, untie them first (`train_vl.py --untie-embeddings`); on one stage they stay tied. The docstrings in `src/ray_deepspeed_pipeline/` give each public name's guarantees and errors. `train_vl.py` is a complete training script.

## Docs

| | |
|---|---|
| [GETTING_STARTED](docs/GETTING_STARTED.md) | Install, recipes, flags, environment variables, reproducing every result |
| [BENCHMARK_RESULTS](docs/BENCHMARK_RESULTS.md) | Every result with its layout and caveats, and the validated layouts |
| [ENGINEERING](docs/ENGINEERING.md) | How it works, model coverage, tests, limitations |
| [bench](bench/README.md) | The benchmark scripts |
