# DeepSpeedExamples plan

<!-- BEGIN: GENERATED -->

Reviewed against base commit `c78150475494ffa7659ef75b41a45d8649b9c899` on 2026-12-20.

## Purpose and fixed scope

- Repository purpose: provide training, inference, compression, benchmark, and application examples using DeepSpeed, as described in [README.md](README.md).
- Business reference: none was supplied in this task packet, so this plan starts from the repository purpose.
- Keep each example's own guide as the source for its setup and usage. Do not copy training instructions into the root README.
- Do not change example behavior, repository enabled/paused state, or execution gates as part of this plan.

## Plan ID and outcome

**Plan ID: DSE-PLAN-001** — make the existing training examples easier to discover from the repository entry point while leaving their detailed instructions in their own guides.

The first bounded outcome is to link the existing rdsp pipeline-parallelism guide from the root README training section. The plan reuses the guide's current Quickstart and docs index; it does not create a second set of usage instructions.

## Current evidence

- The root README's Training section currently gives a generic pointer to individual folders without linking a specific example.
- [training/rdsp/README.md](training/rdsp/README.md) already describes rdsp, provides its Quickstart, and links to its detailed guides.
- The base commit has no existing `GOAL.md`, `GOAL_PLAN.md`, `MILESTONES.md`, `ORDER.md`, or `DOT.md` plan spine to reuse.

## Reassessment

Revisit this plan when the linked README task is accepted, the repository purpose or root training index changes, or new evidence invalidates the example's discoverability need. Keep other example areas out of this work unless a later task supplies evidence and scope for them.

<!-- END: GENERATED -->
<!-- BEGIN: HUMAN -->
<!-- END: HUMAN -->
