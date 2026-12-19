# DeepSpeedExamples — Milestones and Work Items

<!-- BEGIN: GENERATED -->

Plan reviewed: 2026-12-19 Asia/Tokyo. Baseline: c78150475494ffa7659ef75b41a45d8649b9c899.
Long-term plan: GOAL.md. Implementation and acceptance source: training/rdsp/tests/unit/test_stage_engine_sync.py, training/rdsp/pyproject.toml, training/rdsp/docs/ENGINEERING.md, and .github/workflows/formatting.yml.
Worker instructions: docs/DOT.md.

## Structure and execution boundary

The repository documents and tests DeepSpeed examples. The current work connects one RDSP regression test to pull-request CI. The repository owns the test and workflow; DeepSpeed owns the engine implementation. No model training, GPU execution, model download, or DeepSpeed runtime change is in scope.

## Plan ID and Work ID

| Plan ID | Plan node | Work IDs |
|---|---|---|
| PLAN-DSX-RDSP-SYNC-CI | [CPU CI gate for the stage synchronization regression](GOAL.md#plan-id-and-business-references) | DSX-RDSP-SYNC-CI-01 |

## Milestones

| ID | User capability | Work | Completion gate | Active work frame |
|---|---|---|---|---|
| M1 | RDSP pull requests exercise the stage synchronization regression on CPU | DSX-RDSP-SYNC-CI-01 | The focused CI job imports DeepSpeed and both test cases pass with zero skips; normal TAS PR handoff is complete | Approximately 30 minutes; CI wait is separate |

Dependency graph: DSX-RDSP-SYNC-CI-01 has no work-item dependency. CI runner availability is an external execution condition, not permission to switch to GPU or bypass a gate.

## Work cards

### Work DSX-RDSP-SYNC-CI-01
Status: ready
Task: Add a CPU/Gloo pull-request CI check for training/rdsp/tests/unit/test_stage_engine_sync.py, with an explicit DeepSpeed import check so a missing optional dependency cannot silently skip the regression.
Acceptance: For changes to training/rdsp or the workflow, the check imports DeepSpeed and reports both tests passed with zero skips on CPU/Gloo; it downloads no model, uses no GPU, and leaves existing formatting checks intact.

## Work evidence and execution details

- Work ID: DSX-RDSP-SYNC-CI-01.
- Plan Ref: PLAN-DSX-RDSP-SYNC-CI.

- Purpose and output: make the existing stage-engine synchronization regression a required, directly observable CPU CI check.
- Inputs and targets: the regression test, RDSP project dependencies, and the existing GitHub Actions workflow. Keep changes inside .github/workflows and training/rdsp as needed for this gate.
- Bounded actions: confirm the current workflow still lacks this test; add the smallest CPU/Gloo job triggered by RDSP or workflow changes; install the test and DeepSpeed dependencies; fail early if DeepSpeed cannot be imported; run only the focused test module.
- Minimal verification: from training/rdsp, run DS_ACCELERATOR=cpu pytest -q tests/unit/test_stage_engine_sync.py in the configured CPU environment after confirming import deepspeed succeeds. The CI result must show two passed and zero skipped. Keep existing formatting checks passing.
- Start condition and ownership: begin from a current TAS task and the registered DeepSpeedExamples route. Do not modify DeepSpeed or unrelated workflows.
- Wait, failure, and restart: if the CPU runner cannot install or execute the dependency, preserve the exact error and mark the Work waiting; do not fall back to GPU, weaken the check, or call a skip success. Resume from the existing branch and CI result.
- Conditional not-needed rule: if a current pull-request check already proves these exact two tests execute with DeepSpeed imported and zero skips for RDSP changes, record that workflow/run evidence and mark this Work not_needed instead of adding a duplicate job.
- Result delivery: use the registered TAS route and a non-draft PR. Do not push to a default branch, force-push, or merge directly. A green focused check and handoff to the existing merge scope are required for completion.

## Completion and replanning

- Keep pending, ready, in_progress, waiting, done, and not_needed distinct. Mark done only after the focused acceptance evidence and normal PR handoff exist.
- No comparison work is required. Do not add runtime ledgers; the workflow run and PR are the evidence sources.
- When the active goal is satisfied, update this Work and GOAL.md from the same accepted change; set Active Goal and Next Action to none only after the CI gate is in place and its acceptance evidence is recorded.

<!-- END: GENERATED -->
<!-- BEGIN: HUMAN -->
<!-- END: HUMAN -->
