# DeepSpeedExamples — Milestones and Work

Plan basis: 2026-12-21 / `c78150475494ffa7659ef75b41a45d8649b9c899`.
Long-term direction: [docs/GOAL_LONG_TERM.md](docs/GOAL_LONG_TERM.md).
Short-term order: [ORDER.md](ORDER.md). Worker instructions: [docs/DOT.md](docs/DOT.md).

## Scope

This work wave clarifies one existing RDSP test boundary. It does not change DeepSpeed runtime behavior, example code, dependencies, CI, or training workloads.

## Plan and milestone

- Plan ID: `PLAN-EXAMPLES-REPRODUCIBLE`
- Milestone: `M1-RDSP-TEST-GUIDANCE` — RDSP readers can distinguish the CPU/Gloo stage-engine sync test from stub-engine tests and understand when it runs.

## Work card

Plan Ref: `PLAN-EXAMPLES-REPRODUCIBLE`

### Work rdsp-cpu-test-docs
Status: ready
Task: Clarify the existing CPU stage-engine sync test's DeepSpeed import and skip boundary in training/rdsp/docs/ENGINEERING.md, including the targeted command from training/rdsp and how it differs from the stub-engine CPU suite.
Acceptance: The guide names training/rdsp/tests/unit/test_stage_engine_sync.py and `DS_ACCELERATOR=cpu pytest -q tests/unit/test_stage_engine_sync.py` (run from training/rdsp), says the test uses one-rank Gloo and runs only when DeepSpeed imports successfully, distinguishes it from the stub-engine suite, and keeps the full `pytest -q` instructions accurate; changed Markdown links and structure validate without running product tests.

## Evidence and boundaries

- `training/rdsp/tests/unit/test_stage_engine_sync.py` defaults `DS_ACCELERATOR` to `cpu`, uses `pytest.importorskip("deepspeed")`, and initializes one-rank Gloo.
- `training/rdsp/docs/ENGINEERING.md` documents the full `pytest -q` suite and its CPU stub-engine coverage.
- `training/rdsp/pyproject.toml` defines the RDSP test configuration and development dependencies.
- No business ID or business acceptance reference was supplied. Preserve that absence.
- Do not claim the targeted test passes unless the dispatched worker runs it and records the result. If only the optional DeepSpeed import is unavailable, the test skips; that is not a pass.
- No product test is required for the documentation-only Work. If its scope changes to code or test behavior, replan through the existing TAS route.
