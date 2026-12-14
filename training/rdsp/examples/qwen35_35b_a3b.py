# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""Qwen3.5-35B-A3B (a mixture of experts) on 16 GPUs, two nodes of 8: the vision encoder on a
4-GPU stage, then 6 language stages of 2 GPUs that recompute their activations. How to run
it: README.md."""

import dataclasses

import ray
from common import LOSS, cord_v2, deepspeed_config, load

import ray_deepspeed_pipeline as rdsp

MODEL = "Qwen/Qwen3.5-35B-A3B"
ROWS, MICROBATCHES = 4, 32  # 128 rows a step, 2 rows a GPU per microbatch

# One entry per stage: its GPUs and settings. A stage of 2 GPUs holds two copies of its layers,
# each training on half of every microbatch.
# recompute: keep only each layer's input and redo its forward pass during the backward
# pass, to fit in memory.
STAGES = (
    rdsp.StageOverride(stage=0, num_gpus=4),  # the vision encoder alone
    *(rdsp.StageOverride(stage=s, num_gpus=2, recompute=True) for s in range(1, 7)),
)


def main():
    model, weights, processor = load(MODEL)
    data = cord_v2(processor, ROWS)
    # the stages' processes run on the cluster's nodes, with these settings
    ray.init(
        runtime_env={
            "env_vars": {
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                # Liger compiles its expert kernel during the first step: wait longer
                "RDSP_P2P_TIMEOUT_S": "900",
            }
        }
    )

    def build(partition, lr):
        engine, _, _, _ = rdsp.initialize(
            model=model,
            weights=weights,
            config=deepspeed_config(ROWS, MICROBATCHES, lr),
            loss_fn=LOSS,
            pipeline_config=rdsp.PipelineConfig(
                stages=len(STAGES),
                partition=partition,
                stage_overrides=STAGES,
                prefetch=True,  # send the next step's rows while this one trains
            ),
        )
        return engine

    # Cut the language layers so the stages hold equal parameters, time every stage for a few
    # steps at learning rate 0 (the weights stay as loaded), then cut again by those times.
    partition = rdsp.BalancedTransformerBlocks(vision_stage=True)
    timing = build(partition, lr=0.0)
    measured = timing.measure_stages(data, steps=3, skip=1)
    timing.shutdown()
    engine = build(dataclasses.replace(partition, measured=measured), lr=1e-5)
    print("layers on each stage:", engine.stage_blocks, flush=True)

    for step in range(50):
        loss = engine.train_batch(data_iter=data)  # one optimizer step over all microbatches
        print(f"step {step}  loss {float(loss):.4f}", flush=True)


if __name__ == "__main__":
    main()
