# Repository relations
Repository: DeepSpeedExamples

## tas-repository-standard
- Status: confirmed
- Relationship: consumer of shared repository operating standards
- Responsibility: DeepSpeedExamples owns its purpose, example-specific worker guidance, and local readiness state; tas-repository-standard owns the reusable standard catalog and maintenance skill.
- Canonical sources: tas-repository-standard:registry/standards.yaml; tas-repository-standard:skills/repository-standard-maintenance/SKILL.md; DeepSpeedExamples:AGENTS.md; DeepSpeedExamples:docs/DOT.md
- Change rule: When the shared catalog or maintenance skill changes, inspect this repository's AGENTS.md, docs/DOT.md, COMMIT_GUARD.json, and tools/commit_guard.py, then rerun the applicable wiring and guard checks.
- Evidence: DeepSpeedExamples:README.md sha256:831b66688b5e4c912085eabd60051d0b52087a0266dc8f796b0f8a7aeed55ca5
- Evidence: DeepSpeedExamples:AGENTS.md sha256:25863e153a118ae47acced5731501a28d0020b11756acdf3d17e450be7ad59a9
- Evidence: tas-repository-standard:skills/repository-standard-maintenance/SKILL.md sha256:a74791d3546e22fe64d318a1799b581a39f9695da17199f9d269da772bd43b7e
