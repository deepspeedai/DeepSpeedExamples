# Worker Instructions

## Scope and entry

This repository contains DeepSpeed examples and applications. Start from [AGENTS.md](../AGENTS.md), then follow the relevant example's README and local dependency instructions. Use [GOAL.md](GOAL.md) and [MILESTONES.md](MILESTONES.md) for the current work state. When they contain no ready Work ID, wait for a concrete owner-approved outcome instead of choosing an example to change.

Preserve each example's documented model, dataset, dependency, device, and resource assumptions. Keep edits local to the requested example and its consumers. Do not add a driver, schedule, or large model/data/GPU run unless the accepted Work requires it.

## Verification and handoff

For a ready Work ID, run its focused acceptance check from the affected example's existing instructions. The repository formatting check is `pre-commit run --all-files`, as configured by [.github/workflows/formatting.yml](../.github/workflows/formatting.yml); the standard guard check is `python3 tools/commit_guard.py` from the repository root. Record results against that Work in [MILESTONES.md](MILESTONES.md), distinguishing passed, failed, and unverified checks.

Use the configured TAS publication route and hand a non-draft PR to its existing merge scope. Do not merge directly or change a machine-level hook path to bypass a real integration gate. The shared catalog and skill linked from [AGENTS.md](../AGENTS.md) own common operating rules.
