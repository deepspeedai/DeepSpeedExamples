# Dot — DeepSpeedExamples worker instructions

Use this guide only when the existing TAS dispatcher assigns or resumes the Work in [GOAL.md](../GOAL.md). Its acceptance is in [MILESTONES.md](../MILESTONES.md); long-term and short-term priorities are in [docs/GOAL_LONG_TERM.md](GOAL_LONG_TERM.md) and [ORDER.md](../ORDER.md).

## Scope and handoff

- Preserve the purpose and per-example environment constraints in [PURPOSE.md](../PURPOSE.md) and [README.md](../README.md).
- The configured TAS dispatcher owns task start, stop, resume, resource gates, and PR handoff. This file adds no driver, scheduled loop, or permission.
- Keep work within the assigned Work ID. Do not modify runtime code, tests, dependency declarations, CI, or unrelated examples unless the task is explicitly replanned.
- Publish code or documentation changes as a non-draft PR through the configured TAS route and hand the PR to its existing merge scope. Do not merge directly or force-push.

## Current Work: `rdsp-cpu-test-docs`

Change site: [training/rdsp/docs/ENGINEERING.md](../training/rdsp/docs/ENGINEERING.md). Explain the existing behavior in [test_stage_engine_sync.py](../training/rdsp/tests/unit/test_stage_engine_sync.py): it defaults `DS_ACCELERATOR` to CPU, skips when `deepspeed` cannot be imported, and initializes one-rank Gloo. Keep this distinct from the guide's CPU stub-engine suite.

Focused check, run from `training/rdsp`:

```bash
DS_ACCELERATOR=cpu pytest -q tests/unit/test_stage_engine_sync.py
```

Expected result: the targeted test runs only when DeepSpeed imports successfully; otherwise pytest reports a skip, which is not a passing test. Preserve the existing full `pytest -q` guidance. Verify the edited claims against the test and the changed Markdown links. Do not run training or the full product suite for a documentation-only change.
