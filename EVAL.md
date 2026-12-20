# Evaluation

Follow the ordering rationale in [ORDER.md](ORDER.md). For each ready Work ID in [docs/MILESTONES.md](docs/MILESTONES.md), compare the changed example with its local README and verify the Work's stated acceptance conditions. Use the narrowest existing check that covers the change; do not treat an unrun model, dataset download, or GPU example as verified.

The repository formatting workflow runs `pre-commit run --all-files` as defined in [.github/workflows/formatting.yml](.github/workflows/formatting.yml). Check commit-guard rules with `python3 tools/commit_guard.py`. Record the actual commands, results, and any unverified requirements under the corresponding Work ID.
