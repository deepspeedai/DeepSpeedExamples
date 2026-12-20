# Repository relations
Repository: DeepSpeedExamples

## DeepSpeed
- Status: confirmed
- Relationship: DeepSpeedExamples is a consumer of the DeepSpeed library and contains examples that use it.
- Responsibility: DeepSpeedExamples owns its examples and local usage guides; the linked DeepSpeed repository is the upstream library named by this repository.
- Canonical sources: DeepSpeedExamples:README.md; DeepSpeed:https://github.com/deepspeedai/DeepSpeed
- Change rule: No existing cross-repository change rule was evidenced for this task. This task changes only the root README discovery link and creates no peer-side obligation.
- Evidence: DeepSpeedExamples:README.md sha256:831b66688b5e4c912085eabd60051d0b52087a0266dc8f796b0f8a7aeed55ca5
- Evidence: DeepSpeedExamples:training/rdsp/README.md sha256:3bcd87bed9a30b80c09c167f995ccb4855a4f736d5901adcc0134ff20d267b4e
- Observation: The root README describes examples that use DeepSpeed and links to the DeepSpeed repository; the rdsp guide describes each stage as running a stock DeepSpeed engine.
- Observation: No local DeepSpeed peer checkout was available in the allowed read scope.
