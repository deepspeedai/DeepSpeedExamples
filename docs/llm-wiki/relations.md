# Repository relations
Repository: DeepSpeedExamples

## tas-repository-standard
- Status: confirmed
- Relationship: source/consumer
- Responsibility: tas-repository-standard owns the shared repository standard and maintenance skill; DeepSpeedExamples owns its purpose, plans, example-specific worker guidance, and local commit-guard rules.
- Canonical sources: tas-repository-standard:registry/standards.yaml; tas-repository-standard:skills/repository-standard-maintenance/SKILL.md; DeepSpeedExamples:AGENTS.md; DeepSpeedExamples:COMMIT_GUARD.json
- Change rule: when the shared repository-standard rollout changes, apply only its applicable roles here and preserve this repository's example-specific constraints and existing TAS route.
- Evidence: DeepSpeedExamples:AGENTS.md sha256:7695a83334058b949a4dc7424b977b74ef2e7ee645870df8871557c212a15ee0
- Evidence: tas-repository-standard:skills/repository-standard-maintenance/SKILL.md sha256:9f96375bfe83e9c27da508203bfe56ce3a0b1ba0471fc37233afa2624eb40dc0
