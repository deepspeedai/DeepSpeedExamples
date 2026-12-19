# DeepSpeedExamples — Goal Plan

Plan baseline: 2026-12-20 (Asia/Tokyo), repository revision `c78150475494ffa7659ef75b41a45d8649b9c899`.
Repository purpose: the examples described in [README.md](README.md), including training, inference, compression, and benchmarks using DeepSpeed.
Business reference: none was supplied in the Task Packet; this plan follows the repository purpose.

## Intended outcome

Users can choose a documented example and reproduce its promised entrypoint with clear limits and acceptance evidence. Keep each plan node tied to a user-visible capability; do not turn benchmark runs or broad audits into goals without a specific acceptance need.

## DSX-PLAN-001

- **Plan ID:** DSX-PLAN-001
- **Business reference:** none (repository purpose; none supplied in the Task Packet)
- **Outcome:** Make representative DeepSpeed example entrypoints reproducible in the environments the repository documents.
- **Scope:** Repository examples, beginning with the `training/rdsp` CPU trial.

## Current evidence and priority

- The root README defines this repository as a collection of DeepSpeed training, inference, compression, and benchmark examples.
- The latest recorded repository work at the baseline includes an RDSP follow-up and refactor. [training/rdsp/README.md](training/rdsp/README.md) documents `rdsp train MODEL --cpu` as a small text-model trial.
- [training/rdsp/tests/unit/test_cli.py](training/rdsp/tests/unit/test_cli.py) checks CPU command planning. [training/rdsp/tests/integration/test_ray_local_pipeline.py](training/rdsp/tests/integration/test_ray_local_pipeline.py) exercises the Ray path with a stub engine. The 2-GPU acceptance in [training/rdsp/tests/integration/test_two_stage_baseline.py](training/rdsp/tests/integration/test_two_stage_baseline.py) is hardware-gated.
- The next useful step is to establish the documented local CPU CLI path with an offline, one-step acceptance test. The existing checks above do not themselves demonstrate that user-facing invocation end to end.

## Stages

| Stage | User outcome | Evidence to proceed |
|---|---|---|
| 1 — CPU trial (current) | A user can try the documented RDSP text-training path without CUDA or a model download. | A deterministic test invokes the CLI/runtime with a local tiny text model and synthetic data, completes one optimizer step, and passes in the configured CPU test environment. |
| 2 — GPU acceptance | Users can rely on the supported GPU layouts and training behavior. | Use the repository's existing GPU-gated acceptance only when the required hardware and budget are available; preserve each observed environment and result. |
| 3 — Additional examples | Contributors can improve other example paths from concrete user needs. | Select a specific example and acceptance gap from repository evidence before adding a work item. |

## Re-evaluation conditions

Reuse `DSX-PLAN-001` while the repository purpose and RDSP CPU entrypoint remain the basis for this work. Revisit this node only if the owner changes the purpose or constraints, the documented entrypoint changes, its acceptance completes or fails, or new evidence invalidates the CPU-trial premise. Do not create a second copy of the same plan or work list.
