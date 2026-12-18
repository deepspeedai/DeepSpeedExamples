# DeepSpeedExamples — Milestones and Work

Plan base: 2026-12-19 / `c78150475494ffa7659ef75b41a45d8649b9c899`.
Long-term plan: [GOAL_PLAN.md](GOAL_PLAN.md). Worker guidance: [DOT.md](DOT.md).

## Scope and ownership

The root README owns repository navigation. The RDSP guide owns its detailed installation, usage, and technical claims. This work adds one link and does not change code, run training, or copy the guide's benchmark claims.

## Plan ID and Work ID

| Plan ID | Plan node | Work IDs |
|---|---|---|
| `deepspeedexamples-navigation` | [Long-term direction](GOAL_PLAN.md#plan-id-and-business-references) | `DSE-README-RDSP` |

## Milestones

| ID | User outcome | Work IDs | Completion gate | Standard work unit |
|---|---|---|---|---|
| M1 | Readers can find the RDSP training guide from the root README | `DSE-README-RDSP` | The root-relative link resolves and its label reflects the guide title; `git diff --check` passes | 30 minutes including focused verification and PR preparation |

Dependency graph: `DSE-README-RDSP` has no predecessor. No parallel work is selected because the root README is the sole write target.

## Work card

### Work DSE-README-RDSP
Status: ready
Task: Add one concise link to `training/rdsp/README.md` in the root README Training section, using the guide's existing title and avoiding copied setup or benchmark claims.
Acceptance: The root README contains a relative link that resolves to the tracked RDSP guide, its label matches the guide title, and `git diff --check` exits successfully.

## Work details

- **Plan Ref:** `deepspeedexamples-navigation`.
- **Deliverable:** One root README link to the existing RDSP guide; no duplicate instructions.
- **Inputs and target:** Root `README.md` and `training/rdsp/README.md` only.
- **Work:** Check the latest base and open PRs for an already-landed or in-progress equivalent; add only the missing link if it remains absent.
- **Verification and evidence:** Confirm the destination exists at the same revision, the link text matches the guide heading, and run `git diff --check`. Do not run product tests for this docs-only change.
- **Dependency and start condition:** Ready when the two source files remain present and no equivalent change has landed.
- **Owner and write scope:** This repository's root README only. TAS controls dispatch and merge; the worker uses the configured non-draft PR route and does not merge.
- **Wait, failure, and resume:** If the guide moved or an equivalent change landed, preserve the evidence, re-evaluate this Plan ID and its dependent Work, and choose a new evidence-backed action before moving the GOAL pointer.
- **Conditional not-needed rule:** If the root link is already present in the latest base, mark this Work not-needed only after verifying the same destination and title; select a concrete next action from current repository evidence before clearing the GOAL pointer.

## Completion and replanning

Record the actual command, result, commit, and PR in the existing task/run result path. Do not add a repository-local execution ledger. Replan only from a changed source, a verified acceptance outcome, or a concrete new navigation gap. This wave ends after the link check and PR handoff; TAS handles merge and its CI gate.
