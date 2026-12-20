# DeepSpeedExamples milestones

<!-- BEGIN: GENERATED -->

Plan basis: [GOAL_PLAN.md](GOAL_PLAN.md), base commit `c78150475494ffa7659ef75b41a45d8649b9c899`.
Worker instructions: [docs/DOT.md](docs/DOT.md).

## Plan ID and Work ID

| Plan ID | Plan node | Work ID | Plan Ref |
|---|---|---|---|
| DSE-PLAN-001 | Improve discovery of existing training examples from the repository entry point | DSE-RDSP-README | DSE-PLAN-001 |

## Milestone

| ID | User-visible outcome | Work | Acceptance gate | Active work estimate |
|---|---|---|---|---|
| DSE-M1 | Users can reach the rdsp training guide from the repository README | DSE-RDSP-README | The root README training section links to the existing guide, and the link target remains present | About 30 minutes |

## Evidence and boundary

- [README.md](README.md) has a generic Training paragraph and does not link to a concrete training example.
- [training/rdsp/README.md](training/rdsp/README.md) already contains the rdsp Quickstart and links to its detailed documentation.
- This work changes only the root README training entry. The rdsp guide remains the canonical source for setup and usage.
- No business ID or business reference was supplied. The work is grounded in the repository purpose in `README.md`.
- The validation is limited to reviewing the changed link and diff, checking that its tracked target exists, and running `git diff --check`; no product suite is needed for this documentation-only work.

## Work

### Work DSE-RDSP-README
Status: ready
Task: Add one discoverability link from the root README Training section to the existing rdsp guide without copying its install or Quickstart instructions.
Acceptance: The root README Training section links to `training/rdsp/README.md`; that tracked target exists in the same commit, and the target guide remains the source for rdsp setup and usage.

## Completion and state

Ready records task eligibility only. The worker verifies the acceptance condition and sends the change through the existing TAS route; this readiness work does not change repository execution state or start the worker.

<!-- END: GENERATED -->
<!-- BEGIN: HUMAN -->
<!-- END: HUMAN -->
