# How rdsp works

rdsp cuts a model's stack of blocks into contiguous stages and puts each stage on its own group of GPUs. Every GPU is a Ray actor running a stock DeepSpeed engine for its stage. Activations go forward and gradients go back over NCCL, directly between neighbouring stages. The driver (your process) holds no weights; it plans and schedules.

## A training step

1. `rdsp.initialize()` turns `PipelineConfig` into a fixed plan: the cuts, each stage's GPUs and DeepSpeed config, and a hash that checkpoints are bound to. Every check runs here, before any actor starts.
2. `train_batch()` reads exactly one step's microbatches and sends each GPU one Ray call holding its stage's 1F1B schedule.
3. Each stage runs forwards and backwards in that order, exchanging boundary tensors with its neighbours.
4. When every stage has finished its backwards, the driver tells all stages to apply their optimizer step.

Backward crosses a stage boundary as `engine.backward((out * grad).sum())`, which gives the stage exactly the incoming gradient through DeepSpeed's public backward.

## Stage layouts

Each stage picks its own GPU count and layout, all ordinary DeepSpeed features:

| | Each GPU of the stage gets |
|---|---|
| DP (any ZeRO stage) | different rows |
| TP (DeepSpeed AutoTP) | a slice of every weight matrix |
| SP (Ulysses) | a stretch of the sequence |
| EP (DeepSpeed AutoEP) | some of the experts |

When neighbouring stages have different layouts, each receiving GPU takes only the pieces of the upstream output that it needs. Nothing is gathered in one place.

## Hugging Face models

`HFModelStage` runs the model's own `forward` on every stage. Blocks the stage doesn't own pass their input through, and a hook feeds in what arrived from upstream. So any Hugging Face model with a stack of blocks works without per-model code. Each stage loads only its own tensors from the checkpoint.

The vision encoder can sit on the first stage (default), on a stage of its own (first cut at 0), or on every GPU (`ColocatedVision`).

## Choosing the cuts

- `BalancedTransformerBlocks` estimates each block's cost from its parameter count and splits so the slowest stage is as fast as possible.
- `measured=` re-cuts from timed calibration steps and keeps each stage within its GPU memory. `train_vl.py --cuts measured` does both.
- `ExplicitCuts` sets the cuts by hand.

## Failures and checkpoints

- A failure before any optimizer step raises `StepFailed`. Weights are unchanged, and calling `train_batch()` again with the same iterator repeats the step exactly.
- A failure during the optimizer step raises `PipelinePoisoned` until `load_checkpoint()`.
- Each stage saves with DeepSpeed's `save_checkpoint`. The driver writes `manifest.json` last, with every file's hash; a checkpoint without it is never loaded. `load_checkpoint()` restarts dead actors before loading.

## Where rdsp changes DeepSpeed's behaviour

DeepSpeed is installed unmodified. rdsp patches these parts at run time, all tied to the tested DeepSpeed version:

- `deepspeed_adapter.py`: frees bf16 gradients once they are in the fp32 buffer; points the remainder master weights at the model's bf16 weights; clears two ZeRO running sums on a retried step; skips an unused gradient copy and an unused gradient norm.
- `fused_grad_accumulation.py`, `tp_input_grads.py`: re-implement AutoTP's linear layers so a matmul adds its weight gradient in place and sibling layers share one all-reduce.

## Limitations

- Run on up to two nodes (16 GPUs).
- 1F1B only; no interleaved stages.
- No gradient clipping: DeepSpeed would clip each stage by its own norm.
- No weights shared across stages; untie them first.
- No SP on the last stage, on the first stage of a vision model, or together with TP.
- Checkpoints live on each node's disk. A stage spanning nodes needs shared storage.
- The balanced cut ignores communication and counts all MoE experts, not the active ones.

## Tests

```bash
pytest -q
```

The CPU suite runs the whole runtime on Ray with a stub engine and checks that a split model matches the unsplit one. On a GPU node the same command also runs the GPU tests: loss and update parity, checkpoint resume and recovery from a killed rank.
