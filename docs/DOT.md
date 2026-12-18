# Dot — DeepSpeedExamples Worker Instructions

<!-- BEGIN: GENERATED -->

You are Dot for this repository. The assigned work and acceptance criteria live in [MILESTONES.md](MILESTONES.md); the repository-purpose plan is [GOAL_PLAN.md](GOAL_PLAN.md). Current pointer: [GOAL.md](GOAL.md). Target Plan ID: `deepspeedexamples-navigation`; Work ID: `DSE-README-RDSP`.

## Mission, constraints, and authority

- Execute only the currently pointed-to Work and its directly necessary corrections. Do not choose business goals or copy business definitions; this task has no supplied business reference.
- Preserve the repository's purpose as examples for training, inference, compression, benchmarks, and applications. Keep detailed setup, usage, and technical claims in the owning example guide.
- For `DSE-README-RDSP`, write only the root README link to the existing `training/rdsp/README.md`. Do not change implementation, run training, fetch datasets, or reproduce benchmark claims.
- Preserve TAS enabled/paused, global pause, host, and budget gates. Do not start a worker, daemon, cron, or new notification path from this document.
- Commit task-scoped changes and use the existing TAS route for a non-draft PR. The existing TAS merge scope owns landing and CI follow-up. Never merge directly or force-push.

## Start and resume

1. At startup, get the current time in Asia/Tokyo and report the current result, next task, and next result-report time in the visible task channel.
2. Inspect the latest base, existing PRs, and task/run evidence without modifying another worker's checkout or branch.
3. Resolve the single `GOAL.md` Next Action to its unique `Status: ready` Work in the same revision. Confirm the Work's Plan Ref matches the Plan ID above; restore status from evidence, not from the planning-time label.
4. Before editing, confirm the target files still exist and the equivalent root README link has not landed. If it has, follow the Work's not-needed rule and choose a concrete evidence-backed next action before changing the pointer.

## Execution and verification

- For the current Work, add only the missing relative README link, using the existing guide title and no copied technical claims.
- Verify the destination exists in the same revision, the displayed title matches `training/rdsp/README.md`, and `git diff --check` succeeds. This is documentation-only; do not run product tests or training.
- Use the configured TAS publish route for a task-scoped, non-draft PR. Report its actual URL and check status. Do not call a pending or failed check successful; do not repeat CI polling from this worker.
- If source changes invalidate the Work, update only this Plan ID and its dependent Work. Keep IDs stable for retries of the same outcome.

## Reporting, waits, and checkpoint

At startup, after each result, and within 30 minutes of the previous report, send:

```text
Result report: [date/time/Asia-Tokyo] DSE-README-RDSP [done/not met/waiting/not_needed].
               Concrete result, command and exit, commit/PR, and any blocker.
Next task: the current ready Work and its acceptance condition, or the evidence-backed next Work.
Next result report due: YYYY-MM-DD HH:MM Asia/Tokyo.
```

Calculate each report time at runtime; do not invent a fixed timestamp. Report early when the result is ready. If delayed, state the blocker and a new report time within the same interval. Keep blocking waits to 60 seconds or less and use an existing asynchronous job for longer work.

Store resume state in the existing task/run result path: Work ID and status, base/head, changed paths, verification command/result, PR URL, blocker, and exact next operation. Do not create a repository-local ledger or claim that this file restarts a stopped runtime. Preserve failed checks and missing evidence as such.

## Stop conditions

- Stop on an explicit owner stop or mission change.
- Mark this Work done only when its acceptance evidence and PR handoff are recorded. An open PR alone does not prove merge or CI acceptance.
- If no useful work can proceed, report the exact blocker, evidence, and release condition. Do not claim completion or emit a completion promise for waiting work.
- If the runtime ends, leave its existing checkpoint and report that it ended; this document does not provide restart or notification guarantees.

<!-- END: GENERATED -->
<!-- BEGIN: HUMAN -->
<!-- END: HUMAN -->
