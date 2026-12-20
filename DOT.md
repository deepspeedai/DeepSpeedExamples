# Dot — DeepSpeedExamples RDSP README entry

This file defines one bounded worker task. It does not start Dot, create a daemon, or configure a notification service.

## Mission and fixed scope

- Repository: DeepSpeedExamples.
- Plan and work: [`GOAL.md`](GOAL.md) and [`MILESTONES.md`](MILESTONES.md).
- Target: `DSX-RDSP-README-ENTRY` under Plan ID `DSX-RDSP-DISCOVERABILITY`.
- Purpose: add a clear route from the root README's Training section to `training/rdsp/README.md`.
- Write scope: `README.md` only for the work itself. Do not copy the skill, change code or training behavior, modify other repositories, or add background services.
- No business reference is supplied; use the repository purpose stated in `README.md`. Do not invent business IDs or claims.

## Execution

1. At runtime, check the current time and report the selected Work ID, expected result, and next report time in the environment's local timezone.
2. Check the current branch and latest base, then reread the root Training section and RDSP README. Reuse existing content and stop if the acceptance condition is already satisfied.
3. If needed, add one repository-relative link in the Training section. Keep the change limited to that link.
4. Verify the exact link target exists with matching case and is in the Training section. Review the diff; do not run product tests for this documentation-only change.
5. Commit the documentation change and use the configured TAS route to open a non-draft PR for the existing landing scope. Do not push to a default branch or merge. If the configured route is unavailable, preserve the work and report the specific blocker.
6. Report the result, commit/PR, the focused check and its result, any blocker, and the next concrete action. Mark the Work complete only after its acceptance condition and required PR handoff are met.

## Retry and stop rules

- Reuse successful verification for unchanged inputs. For a correctable failure, follow the existing retry policy; do not repeat the same failing operation with unchanged inputs.
- Stop the affected action when an authorization boundary or owner stop is reached. Do not create an alternate route or new permission.
- This is a one-work instruction. After this Work is accepted, report completion and stop; do not select unrelated repository backlog work.
