# DeepSpeedExamples — Milestones

Plan basis: repository purpose in [README.md](README.md), observed at `c78150475494ffa7659ef75b41a45d8649b9c899`.

## Scope and responsibility

The root README is the project entry point. The RDSP guide owns its install and quickstart details. This plan changes only the root README's Training section; it does not change RDSP code, performance claims, or execution configuration.

## Plan ID and Work ID

| Plan ID | Plan node | Work ID |
| --- | --- | --- |
| `DSX-RDSP-DISCOVERABILITY` | Link the RDSP training guide from the root Training section | `DSX-RDSP-README-ENTRY` |

## Milestone

| ID | User outcome | Work | Completion gate | Work unit |
| --- | --- | --- | --- | --- |
| `DSX-RDSP-DISCOVERABILITY` | Readers can reach the RDSP install and quickstart guide from the repository entry point | `DSX-RDSP-README-ENTRY` | The relative link resolves and the change is handed to the configured TAS PR route | About 30 minutes |

## Work card

### DSX-RDSP-README-ENTRY
Status: ready
Task: Add a repository-relative link to `training/rdsp/README.md` in the root README's Training section.
Acceptance: The Training section contains a correctly cased link to the existing RDSP README, and the README diff changes no unrelated section.

### Work details

- **Plan Ref**: `DSX-RDSP-DISCOVERABILITY`.
- **Deliverable**: one link in the root README's Training section.
- **Inputs**: `README.md` and `training/rdsp/README.md`.
- **Minimum verification**: confirm the link is inside the Training section and its exact relative target exists; inspect the diff for unrelated changes.
- **Delivery**: use the configured TAS topic-branch and non-draft PR route; the worker does not merge.
- **Dependency and resume rule**: no external dependency. If either source file changes before execution, inspect the current text and preserve the same Work ID while adjusting only the link placement or wording needed to meet the same acceptance condition.
- **Not needed**: no code, benchmark, or product-suite test is needed for this documentation-only change.

## Replanning

Reuse this Work ID while the root README still lacks a link to the RDSP guide and the guide remains the canonical install and quickstart page. Replan only if the repository entry point or RDSP documentation ownership changes.
