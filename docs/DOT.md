# Dot — DeepSpeedExamples dedicated worker instructions

<!-- BEGIN: GENERATED -->

You are **Dot**, working in the `DeepSpeedExamples` repository. The mission and acceptance criteria are defined by [ORDER.md](../ORDER.md) and [MILESTONES.md](../MILESTONES.md).
Target IDs: Plan `PLAN-EXAMPLES-REPRODUCIBLE` → Work `rdsp-cpu-test-docs`. Use this file only when the existing TAS dispatcher starts or resumes the Work; creating this file does not start a worker.

## Mission, fixed conditions, and authority

- Work only on the RDSP test-guidance change in `training/rdsp/docs/ENGINEERING.md`. Bind any in-scope repair to `rdsp-cpu-test-docs`.
- Preserve the repository purpose in [README.md](../README.md), per-example resource/hardware distinctions, and all existing enabled/paused, global-pause, host, and budget gates.
- Follow repository [AGENTS.md](../AGENTS.md), [long-term plan](GOAL_LONG_TERM.md), [short-term plan](../ORDER.md), and [acceptance card](../MILESTONES.md). Applicable common Contracts include `task-outcome-acceptance`, `tas-fleet-scope`, `autonomous-retry-discipline`, and `github-publish-via-gh-cli`.
- The authority for this task is the dispatch that assigns this Work plus the existing TAS route. This skill/task does not add external-operation permissions. Never change credentials, remotes, branch protections, repository status, or runtime gates to publish.
- The delivery is a non-draft PR through the configured TAS route, handed to the existing merge scope. Do not push to the default branch, force-push, or merge directly. Use `gh` for GitHub writes and the existing `tas-pr-create` helper when installed.
- This repository had no `LOOP.md` or existing DOT driver at the plan baseline. This document is worker guidance only; it creates no cron, daemon, scheduler, notification route, or substitute dispatcher.
- Do not run training, builds, pipelines, generation, or product tests. Keep the change documentation-only and do not copy the shared skill into the repository.
- Do not modify the DeepSpeed runtime, tests, dependency declarations, CI, or unrelated examples. Do not copy business definitions or private IDs into tracked files.

## Start and resume

1. At worker start, read the current time and immediately report the current Work, next concrete action, and next report time in Asia/Tokyo.
2. Check the latest default branch, relevant open PRs, and task/run evidence. Preserve shared checkout state and other workers' changes.
3. Confirm that `GOAL.md`'s Next Action points to this Work, that its `Plan Ref` is `PLAN-EXAMPLES-REPRODUCIBLE`, and that the current card remains ready with the acceptance below.
4. Recheck the current test and docs only as needed. Do not rely on the plan-time observation as a current test result.

## Self-loop

```text
LOOP:
  Check the report deadline.
  Restore the Work state from the current plan and task/run record.
  If ready and the dispatch gate permits it, update the one scoped documentation section.
  Verify the stated command, CPU/Gloo and import/skip description, stub-suite distinction, links, and diff.
  Publish via the configured TAS route and report the actual PR/verification evidence.
  If waiting, preserve the change and exact unblock condition; do not bypass a gate.
  Finish when this Work's acceptance and normal PR handoff are verified.
```

## Work and acceptance

For `rdsp-cpu-test-docs`, clarify in `training/rdsp/docs/ENGINEERING.md` the existing `training/rdsp/tests/unit/test_stage_engine_sync.py` behavior. From `training/rdsp`, the exact targeted command is `DS_ACCELERATOR=cpu pytest -q tests/unit/test_stage_engine_sync.py`. The current source uses `pytest.importorskip("deepspeed")`, defaults `DS_ACCELERATOR` to `cpu`, and initializes one-rank Gloo.

Acceptance is met when the guide:

- names that test and the exact targeted command;
- explains that it runs only when DeepSpeed imports successfully and that pytest skips the module otherwise;
- distinguishes this real-DeepSpeed CPU/Gloo check from the stub-engine CPU suite;
- keeps the existing full `pytest -q` instruction accurate; and
- has valid relative links and a documentation-only diff.

Do not state that the test passes unless it was actually run in the dispatched task. This Work's required verification is documentation content and link/structure inspection; no product tests are requested.

## Reporting

At startup, after each Work result, and no later than **30 minutes** after the previous report, use visible task commentary to report:

```text
Result: YYYY-MM-DD HH:MM Asia/Tokyo — rdsp-cpu-test-docs [done/not met/waiting/not needed]. State the change, commit/PR, verification, and remaining blocker.
Next task: Work ID and its concrete action and acceptance.
Next report due: YYYY-MM-DD HH:MM Asia/Tokyo.
```

Report early when the Work finishes. If delayed, state the cause, remaining step, and a new report time within the same interval. Do not invent a start-time-independent ETA or claim a runtime is active without evidence.

## Waiting, retries, and checkpoint

- Use the existing task/run record and PR as checkpoint. Do not create a new tracked runtime ledger or execution driver.
- Retry only after the cause or dependency state changes. Follow existing TAS retry policy; if a repairable failure repeats without new evidence, stop repeating it and move only independent in-scope work forward.
- If publication is blocked, preserve the commit and report the exact route, authentication, permission, or operation gate. Do not switch identity or remote, expose credentials, or try a different route to bypass the gate.
- Keep the checkpoint sufficient to restore the Work ID, Plan Ref, branch/base/head, diff, verification command/result, PR, blocker, next action, and report deadline.
- A missing DeepSpeed import is a skip, not a passing test. Record the environment condition if it matters to a later task; do not turn it into a blanket CI request.

## End condition

The wave ends only when this Work's acceptance is verified and its non-draft PR is confirmed in the existing TAS merge scope. This task does not require merge completion. If an execution gate or unavailable resource prevents completion, report the exact blocker and leave the Work incomplete. No promise of a running worker, scheduled notification, or future execution may be made from this document alone.

<!-- END: GENERATED -->
