# DeepSpeedExamples — Milestones and Work

Plan basis: 2026-12-21 / `c78150475494ffa7659ef75b41a45d8649b9c899`.
Long-term direction: [docs/GOAL_LONG_TERM.md](docs/GOAL_LONG_TERM.md).
Current plan: [ORDER.md](ORDER.md). Worker instructions: [docs/DOT.md](docs/DOT.md).
These are planning observations; execution status and latest PR/run evidence must be rechecked when a Work is dispatched.

## Structure and execution boundary

The repository README presents examples across applications, training, inference, compression, and benchmarks. This work wave touches only the RDSP engineering documentation. It does not alter DeepSpeed runtime behavior, example code, CI, or training workloads.

## Plan ID and Work ID

| Plan ID | Plan node | Work IDs |
| --- | --- | --- |
| PLAN-EXAMPLES-REPRODUCIBLE | [Example-specific guidance](docs/GOAL_LONG_TERM.md#plan-examples-reproducible) | rdsp-cpu-test-docs |

## Milestone

| ID | User outcome | Target Work | Completion gate | Standard work unit |
| --- | --- | --- | --- | --- |
| M1-RDSP-TEST-GUIDANCE | RDSP readers can distinguish the CPU/Gloo stage-engine regression test from stub-engine tests and understand when it runs. | rdsp-cpu-test-docs | The existing engineering guide states the exact targeted command, import/skip condition, CPU/Gloo setup, and distinction from the stub-engine suite; links and structure validate. | About 30 minutes |

No parallel Work is needed. The single Work has no prerequisite beyond the existing RDSP test and documentation.

## Work card

### Work rdsp-cpu-test-docs
Status: ready
Task: Clarify the existing CPU stage-engine sync test's DeepSpeed import and skip boundary in training/rdsp/docs/ENGINEERING.md, including its targeted command from training/rdsp and how it differs from the stub-engine CPU suite.
Acceptance: The guide names training/rdsp/tests/unit/test_stage_engine_sync.py and `DS_ACCELERATOR=cpu pytest -q tests/unit/test_stage_engine_sync.py` (run from training/rdsp), says the test uses one-rank Gloo and runs only when DeepSpeed imports successfully, distinguishes it from the stub-engine suite, and keeps the full `pytest -q` instructions accurate; changed Markdown links and structure validate without running product tests.

## Work details and evidence

### Scope and evidence

- Plan Ref: PLAN-EXAMPLES-REPRODUCIBLE
- **Outcome:** One focused change to `training/rdsp/docs/ENGINEERING.md` that makes the existing regression test's CPU and optional-dependency behavior clear.
- **Source evidence:** `training/rdsp/docs/ENGINEERING.md` documents `pytest -q` and describes the CPU stub-engine suite; `training/rdsp/tests/unit/test_stage_engine_sync.py` sets the CPU accelerator by default, initializes one-rank Gloo, and uses `pytest.importorskip("deepspeed")`; `training/rdsp/pyproject.toml` declares DeepSpeed as an optional extra.
- **Change boundary:** Do not change the test, dependencies, CI, or other examples. Do not claim a test passed unless the dispatched worker runs it and records its result.
- **Verification:** Documentation-only content and relative links; no product suite is required for this task. If the change alters code or test behavior, stop and re-scope it through the existing TAS route.
- **Dependencies and wait:** No project-side dependency. If the required DeepSpeed import cannot be reproduced when the worker later verifies behavior, preserve the documentation-only task and record that environment limitation rather than treating a skip as a pass.
- **Delivery:** Use the configured TAS publication route for a non-draft PR and hand it to the existing merge scope. Do not merge directly or change repository gates.
- **Duplicate-work observation:** On 2026-12-21, no open PR matching `test_stage_engine_sync` or `rdsp CPU test` was returned for `microsoft/DeepSpeedExamples`; recheck current PR/run state at dispatch.

## Completion and replanning

- Mark this Work done only after its acceptance and required PR handoff are verified. Preserve the stable IDs while repairing in-scope documentation issues.
- If the work is blocked by an unavailable dependency or permission gate, record that exact condition and keep unrelated repository state unchanged.
- After this one Work is accepted, select another Work only from new, concrete evidence tied to the repository purpose; do not generate a placeholder backlog.
- There is no comparison or conditional Work in this wave. Runtime progress and raw test evidence belong in the existing task/run record, not in this plan.
