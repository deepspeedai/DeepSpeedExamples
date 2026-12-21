# Acceptance

Use the acceptance criteria on the linked Work card in [MILESTONES.md](MILESTONES.md). Verify a change against its existing example instructions and source evidence, using the narrowest relevant check. For documentation changes, inspect required claims and changed relative links; do not run model, dataset, GPU, training, or repository-wide suites unless the task's acceptance requires them. Run the commit guard with `python3 tools/commit_guard.py` when the staged standard files are present.
