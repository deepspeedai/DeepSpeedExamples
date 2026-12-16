# DeepSpeedExamples Milestones

Long-term plan: [deepspeed-examples-usability](docs/dev/plans/dot-milestone-loop/long-term-direction.md).
Dedicated worker: [Dot](DOT.md).

## Scope and ownership

Verify and improve the documented entrypoint of one existing example. The repository README is the canonical purpose source. No business reference was supplied.

## Plan ID and Work ID

|Plan ID|Plan node|Work IDs|
|---|---|---|
|`deepspeed-examples-usability`|[Long-term direction](docs/dev/plans/dot-milestone-loop/long-term-direction.md)|`DSE-001`|

## Milestones

|ID|User outcome|Work IDs|Completion gate|Standard work unit|
|---|---|---|---|---|
|M1|A user can verify one representative example's documented run path|`DSE-001`|A source-backed example path, prerequisites, invocation, and minimal existing acceptance check agree|30 minutes|

## Work card

### DSE-001
Status: ready
Task: Verify one README-listed example's prerequisites, invocation, implementation entrypoint, and smallest existing acceptance check; correct only a directly evidenced documentation mismatch.
Acceptance: The selected example path, prerequisites, invocation, and acceptance check are supported by source at the same revision, and any documentation correction passes its narrow applicable check.

- **Plan Ref**: `deepspeed-examples-usability`
- **Purpose**: Make one repository example easier to run reliably, advancing the README's purpose.
- **Inputs and target**: Select one example from the README-listed areas using existing documentation and tests; inspect only its entrypoint, relevant usage documentation, and smallest existing check.
- **Work**: Compare documented prerequisites and command with the implementation; identify the minimal existing acceptance command; make only a directly required documentation correction.
- **Verification and evidence**: Cite the selected README/usage path, implementation entrypoint, and existing test/check; run only the narrow relevant check if documentation changes.
- **Dependency and start condition**: Ready now; README supplies purpose and the tree supplies examples and tests.
- **Owner and write scope**: Only the selected example's documentation within this repository; implementation maintainers own behavior changes.
- **Wait, failure, resume**: If execution requires unavailable hardware, data, or credentials, preserve the limitation and move only that validation to waiting; continue source-verifiable checks.
- **Conditional not-needed rule**: Not applicable.
