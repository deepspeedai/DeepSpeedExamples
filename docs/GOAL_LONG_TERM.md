# DeepSpeedExamples — Long-term plan

<!-- BEGIN: GENERATED -->

Plan reviewed: 2026-12-21. Baseline observed: `c78150475494ffa7659ef75b41a45d8649b9c899`.
Document roles: this file is the repository-wide direction; `ORDER.md` selects the current short-term plan; `MILESTONES.md` owns Work IDs and acceptance; `GOAL.md` selects one ready Work; `docs/DOT.md` gives its execution instructions.

## Purpose and fixed conditions

- Purpose: provide examples that use DeepSpeed for training, inference, compression, benchmarks, and applications, as stated in `README.md`.
- Long-term outcome: users can find an example for their task, understand its prerequisites and limits, and follow example-specific instructions that accurately describe how to run and validate it.
- Fixed conditions: preserve each example's hardware, data, dependency, and resource requirements; do not imply that one example's validation covers the repository. This plan does not change runtime, CI, enabled/paused state, host assignment, budget, or publication permissions.
- Ownership boundary: this repository owns its examples and their instructions. DeepSpeed's linked repository owns the library/runtime; example-specific external models and datasets remain external dependencies.
- Business references: none were supplied by the task packet. The plan follows the repository purpose in `README.md` and introduces no business goal or activity.

## Plan ID and purpose correspondence

| Plan ID | Business ID | Goal ID@Revision | Business Activity ID | Authorized task/receipt | Scope | Plan node |
| --- | --- | --- | --- | --- | --- | --- |
| PLAN-EXAMPLES-REPRODUCIBLE | none (not supplied) | none (not supplied) | none (not supplied) | none (not supplied) | examples and their user-facing instructions | Keep examples discoverable and make run/validation claims traceable to example-specific evidence |

### PLAN-EXAMPLES-REPRODUCIBLE

Keep the examples useful as executable demonstrations by making their instructions and validation claims clear, accurate, and specific to the required environment. Reuse existing tests, run commands, and result documentation. Add broader validation only when a concrete example-level need and a suitable resource path are evidenced.

Re-evaluate this plan only if the owner changes the repository purpose or constraints, an example's acceptance evidence changes, or new evidence shows that the selected plan node no longer advances the README purpose. Wording changes, dates, and HEAD movement alone do not invalidate the Plan ID.

## Current structure and evidence

| Responsibility | Source | Observed state at baseline | Evidence date | Remaining gap |
| --- | --- | --- | --- | --- |
| Repository discovery | `README.md` | Categories and links to example instructions are listed. | 2026-12-21 | Instructions and validation are maintained by individual examples, so claims must stay example-specific. |
| Project-level CI | `.github/workflows/formatting.yml` | The root workflow runs pre-commit formatting checks. | 2026-12-21 | No repository-wide runtime validation is established by this workflow. |
| RDSP tests | `training/rdsp/docs/ENGINEERING.md` | The documented command is `pytest -q`; CPU tests use a stub engine and GPU tests run on GPU nodes. | 2026-12-21 | The separate stage-engine sync test requires an importable DeepSpeed package and skips when pytest cannot import it. Its CPU/Gloo boundary is not explained in the test summary. |

The RDSP evidence above is limited to RDSP. It does not establish validation coverage for other examples. No canonical plan documents were present at the baseline, so there is no prior Plan ID or plan decision to carry forward.

## Stages and next-wave condition

| Stage | User outcome | Required evidence | Remaining cause/dependency | Condition to advance |
| --- | --- | --- | --- | --- |
| Example-specific run guidance | Users can tell which checks apply to a selected example and what those checks require. | Example documentation and its referenced test/command agree on dependencies, hardware, and skip behavior. | Existing instructions can omit a test's optional dependency or execution boundary. | Fix a concrete, evidenced mismatch or ambiguity in one example's instructions; do not add a blanket CI requirement. |
| Reproducible example use | Users can reproduce supported outcomes using the example's stated environment and commands. | The example's own acceptance evidence and any published result details. | Hardware, model, and dataset availability vary across examples. | Revisit only when a concrete failure or user-facing gap supplies a testable acceptance condition. |

The current work wave is [MILESTONES.md](../MILESTONES.md), selected through `ORDER.md`. Future example work is split only after its input, need, and acceptance are known.

<!-- END: GENERATED -->
