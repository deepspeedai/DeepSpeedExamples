# DeepSpeedExamples — Long-Term Direction

<!-- BEGIN: GENERATED -->

Plan reviewed: 2026-12-19 Asia/Tokyo. Baseline: c78150475494ffa7659ef75b41a45d8649b9c899.
Document roles: GOAL.md holds the active goal and one next action; MILESTONES.md defines work and acceptance; docs/DOT.md gives the assigned worker its execution boundary.

## Purpose and fixed conditions

- Purpose: provide examples for training, inference, compression, benchmarks, and applications that use DeepSpeed (README.md).
- Outcome for this plan: keep a newly added RDSP stage-engine regression test exercised by pull-request validation without requiring a GPU or model download.
- Fixed conditions: preserve repository purpose and runtime behavior; limit work to the RDSP test gate and its CI configuration; follow current TAS task, branch, verification, and publication gates.
- Responsibility: this repository owns its examples, tests, documentation, and CI configuration. DeepSpeed owns its runtime implementation. This plan does not authorize changes to DeepSpeed or another repository.

## Active Goal

Run the RDSP stage-engine synchronization regression in CPU pull-request CI so a missing optional DeepSpeed dependency cannot make the check pass by skipping the test.

## Next Action

Milestone Work: [DSX-RDSP-SYNC-CI-01](MILESTONES.md#work-dsx-rdsp-sync-ci-01)

## Plan ID and business references

| Plan ID | Business ID | Goal ID@Revision | Business Activity ID | Authorized Task/Receipt Ref | Scope | Plan node |
|---|---|---|---|---|---|---|
| PLAN-DSX-RDSP-SYNC-CI | none (no business reference supplied) | none | none | none | .github/workflows and training/rdsp test configuration | CPU CI gate for the stage synchronization regression; see MILESTONES.md#work-dsx-rdsp-sync-ci-01 |

Plan ID is stable across wording, commit, and retry changes. Reassess this node only if the RDSP test, its dependency configuration, the applicable CI workflow, repository purpose, or governing acceptance rules change.

## Current path and evidence

| Responsibility | Source | Observed state at baseline | Evidence | Remaining gap |
|---|---|---|---|---|
| Repository purpose | README.md | Lists training and other DeepSpeed example areas | c78150475494ffa7659ef75b41a45d8649b9c899:README.md | No narrower owner or business goal was supplied for this plan. |
| RDSP synchronization regression | training/rdsp/tests/unit/test_stage_engine_sync.py | Two CPU/Gloo tests check that engine forward does not synchronize and that an explicit throughput timer setting is preserved; missing DeepSpeed skips the module | c78150475494ffa7659ef75b41a45d8649b9c899:training/rdsp/tests/unit/test_stage_engine_sync.py | The check can silently skip when DeepSpeed is absent. |
| RDSP dependencies and test entrypoint | training/rdsp/pyproject.toml; training/rdsp/docs/ENGINEERING.md | pytest is a dev dependency, DeepSpeed is in the optional gpu extra, and the documented test entrypoint is pytest -q | c78150475494ffa7659ef75b41a45d8649b9c899:training/rdsp/pyproject.toml; c78150475494ffa7659ef75b41a45d8649b9c899:training/rdsp/docs/ENGINEERING.md | A CPU CI job must install and require the dependency for this focused check. |
| Pull-request workflow | .github/workflows/formatting.yml | Runs pre-commit formatting checks; it does not run pytest | c78150475494ffa7659ef75b41a45d8649b9c899:.github/workflows/formatting.yml | No checked-in workflow currently exercises the focused regression. |

## Earlier plan decisions

No root GOAL.md or MILESTONES.md existed at the baseline. This plan therefore uses only the repository purpose and the concrete test/CI evidence above; it does not infer a business objective or create an ORDER.md.

## Outcome horizon

| Stage | User outcome | Acceptance evidence | Dependency | Entry to next stage |
|---|---|---|---|---|
| Protect the RDSP stage synchronization behavior | Pull requests touching RDSP receive a direct CPU/Gloo regression check | Focused CI job imports DeepSpeed and reports both test cases passed with zero skips | A supported CPU runner can install the project test dependencies | Revisit only when a concrete uncovered regression or changed dependency is evidenced. |

The current work wave is MILESTONES.md. One approximately 30-minute active-work frame includes the focused implementation and local verification; CI wait is separate and is not a calendar-time guarantee.

<!-- END: GENERATED -->
<!-- BEGIN: HUMAN -->
<!-- END: HUMAN -->
