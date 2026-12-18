# Repository relations
Repository: DeepSpeedExamples

## tas_autopilot
- Status: confirmed
- Relationship: operator/operated; TAS dispatched this task and owns fleet dispatch and PR merge gates.
- Responsibility: DeepSpeedExamples owns its example code and reader-facing documentation. tas_autopilot owns the managed dispatch and readiness/landing control plane.
- Canonical sources: tas_autopilot:AUTOMATION.md; tas_autopilot:tas_autopilot/control_plane/repo_intent.py; contracts:registry/principles/tas-fleet-scope.yaml; DeepSpeedExamples:README.md.
- Change rule: when GOAL or MILESTONES readiness formats change, inspect the TAS same-revision parser and verify the exact published revision; when the TAS route changes, follow its current AUTOMATION.md and Contracts source.
- Evidence: DeepSpeedExamples:README.md sha256:831b66688b5e4c912085eabd60051d0b52087a0266dc8f796b0f8a7aeed55ca5
- Evidence: tas_autopilot:AUTOMATION.md sha256:859992f5a823d6bacd640584621ebb075aed2fda1d778fa83f317f9766713114
- Observation: this task was dispatched on a TAS-managed worktree; the root README defines the repository's example responsibility.
- Observation: TAS `repo_intent` resolves the single GOAL pointer against a unique ready Work at one revision.
- Evidence: tas_autopilot:tas_autopilot/control_plane/repo_intent.py sha256:ade0cd677cbd049872447b918f8eb2aa6945ffc2477a7acb6230018b60005ee8
- Evidence: contracts:registry/principles/tas-fleet-scope.yaml sha256:318d3daaf9a118c7fe89a008e72e6103405c87dbdec242bb5beaa8a6a0427cb3
