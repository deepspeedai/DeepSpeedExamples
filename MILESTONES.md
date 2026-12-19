# DeepSpeedExamples — Milestones and Work

Plan baseline: 2026-12-20 (Asia/Tokyo) / `c78150475494ffa7659ef75b41a45d8649b9c899`.
Long-term plan: [GOAL_PLAN.md](GOAL_PLAN.md). Current goal: [GOAL.md](GOAL.md).
Worker instructions: [docs/DOT.md](docs/DOT.md).
Implementation and test sources: `training/rdsp/README.md`, `training/rdsp/docs/GETTING_STARTED.md`, and `training/rdsp/tests/`.

## Architecture and ownership

The root README presents the repository's training, inference, compression, and benchmark examples. For the selected work, `training/rdsp/src/ray_deepspeed_pipeline/cli.py` plans the `rdsp train` invocation and launches the training script; the RDSP package owns its Ray pipeline and tests. DeepSpeed owns its engine implementation. No repo-specific `AGENTS.md`, `LOOP.md`, `ORDER.md`, or existing plan was present at the baseline; common TAS contracts govern readiness and delivery.

## Plan ID and Work ID

| Plan ID | Plan node | Work IDs |
|---|---|---|
| DSX-PLAN-001 | [Reproducible documented example entrypoints](GOAL_PLAN.md#dsx-plan-001) | RDSP-CPU-001 |

| Work ID | Plan reference |
|---|---|
| RDSP-CPU-001 | Plan Ref: DSX-PLAN-001 |

## Milestones

| ID | User outcome | Work | Completion gate | Standard work unit |
|---|---|---|---|---|
| M1 | A user can try the documented RDSP CPU training entrypoint without CUDA or network access. | RDSP-CPU-001 | The local offline CLI/runtime acceptance completes one optimizer step in the configured CPU test environment. | About 30 minutes, including focused verification and delivery preparation. |

Dependencies are local Python/Ray/RDSP test dependencies already available through the repository's configured environment. The work does not require GPU capacity, downloaded model weights, or a benchmark run. There is one ready work item; no parallel work is planned.

## Work card

### Work RDSP-CPU-001
Status: ready
Task: Add a deterministic offline CPU end-to-end acceptance test for the documented `rdsp train MODEL --cpu` path, using a locally created tiny text model and synthetic data.
Acceptance: The actual CLI and runtime complete one optimizer step without CUDA, network access, or model downloads, and the focused test passes rather than skipping in the configured CPU test environment.

## Work scope and evidence

- Inputs and target: `training/rdsp/README.md`, `training/rdsp/src/ray_deepspeed_pipeline/cli.py`, `training/rdsp/train.py`, and the existing CPU tests under `training/rdsp/tests/`.
- Existing evidence: `training/rdsp/tests/unit/test_cli.py` checks the planned CPU command; `training/rdsp/tests/integration/test_ray_local_pipeline.py` exercises the local Ray pipeline with stub engines; `training/rdsp/tests/integration/test_two_stage_baseline.py` requires two CUDA devices.
- Minimal verification: run the new offline CPU acceptance and the affected RDSP CLI tests. The repository's documented RDSP suite command is `pytest -q` from `training/rdsp`; use it if the focused change or configured CI requires broader coverage. Record actual exit status and whether hardware-gated tests were skipped.
- Boundary: no large model or dataset, external model download, GPU run, benchmark, or dependency installation outside the existing task environment. If the current environment cannot run the CPU path, report the exact missing dependency or resource and leave the work waiting with evidence.
- Delivery: commit only this work's files and use the configured TAS non-draft PR route. Do not push to a default branch or merge directly.
