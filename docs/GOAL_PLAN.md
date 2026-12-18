# DeepSpeedExamples — Long-term Direction

Plan reviewed: 2026-12-19. Base: `c78150475494ffa7659ef75b41a45d8649b9c899`.
Document roles: this file records the repository-purpose plan; [GOAL](GOAL.md) selects one ready Work; [MILESTONES](MILESTONES.md) defines its acceptance; [DOT](DOT.md) gives the existing worker actionable guidance.

## Purpose and fixed conditions

- **Purpose:** Maintain useful examples for training, inference, compression, benchmarks, and applications built with DeepSpeed, as stated in [README.md](../README.md).
- **Current outcome:** Make the maintained RDSP training guide discoverable from the root Training section without copying its setup, usage, or benchmark details.
- **Scope:** The root `README.md` link and its existing destination `training/rdsp/README.md`.
- **Fixed conditions:** No business reference was supplied. Do not invent or copy business goals, change example behavior, start training, or alter TAS enablement, pause, host, or budget gates. Use the existing PR route; do not merge directly.
- **Ownership:** Each example's own README owns its detailed instructions and claims. This repository owns its examples and root navigation. TAS owns dispatch and merge gates.

## Plan ID and business references

| Plan ID | Business ID | Goal ID@Revision | Business Activity ID | Authorized Task/Receipt Ref | Scope | Plan node |
|---|---|---|---|---|---|---|
| `deepspeedexamples-navigation` | `none` (not supplied) | `none` (not supplied) | `none` (not supplied) | `none` (not supplied) | Root README and existing RDSP guide | Improve navigation to maintained example guidance |

The Plan ID is stable across retries and wording changes. No business identifier or definition is inferred. Reassess this node only if the README purpose, the target guide, a relevant acceptance result, or the same-revision GOAL/MILESTONES/DOT links change.

## Current structure and evidence

| Repository responsibility | Evidence at base | State | Remaining cause |
|---|---|---|---|
| Explain the repository's example areas | [README.md](../README.md) lists applications, training, inference, compression, and benchmarks; its Training section points readers generically to individual folders | Implemented | No direct root link identifies the maintained RDSP guide |
| Provide detailed RDSP setup and usage | [training/rdsp/README.md](../training/rdsp/README.md) contains install, quickstart, API, and documentation links | Implemented | The root README does not link to this guide |

There was no canonical plan, GOAL, MILESTONES, or DOT at the supplied base. The current execution wave is [MILESTONES.md](MILESTONES.md). This is a one-link navigation change; it does not claim example-wide validation or alter the RDSP guide's technical content.

## Staged outcomes

| Stage | User outcome | Required evidence | Dependency or gap | Next-wave entry condition |
|---|---|---|---|---|
| S1 | A reader can find the RDSP guide from the repository's Training entry point | Root-relative link resolves to the maintained guide and its label matches the guide | The target guide exists but is not linked from the root README at base | Complete `DSE-README-RDSP` with the path and content check recorded |
| S2 | Additional navigation changes address demonstrated reader needs | A concrete broken or missing entry point tied to user-facing evidence | No further navigation gap is selected in this plan | Replan only when a specific gap or acceptance result supplies evidence |
