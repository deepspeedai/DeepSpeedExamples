# DeepSpeedExamples Worker Guidance

## Scope

Follow the assigned task and preserve the repository's role as examples for DeepSpeed training, inference, compression, benchmarks, and applications. Prefer the owning example's local README and existing scripts; avoid broad changes across unrelated examples.

## Refactoring procedure

For a change to an example, start from its linked entry in the root [README](../README.md), inspect that example's README and implementation, and make the smallest change that preserves its documented invocation and outputs. Check the affected local documentation links and run only the example's documented focused check when one exists. Do not invent test commands when none are documented.

## Acceptance and handoff

Use the assigned task's acceptance conditions. For repository changes, commit the task-scoped change and use the registered TAS publication route for a non-draft PR; the existing TAS merge scope handles landing. Never treat a local commit as completion. See [AGENTS](../AGENTS.md), [GOAL](GOAL.md), and [MILESTONES](MILESTONES.md).
