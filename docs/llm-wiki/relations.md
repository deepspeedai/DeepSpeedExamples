# Repository relations
Repository: DeepSpeedExamples

## DeepSpeed
- Status: confirmed
- Relationship: consumer/provider
- Responsibility: DeepSpeedExamples owns examples and their user instructions; the linked DeepSpeed repository is the referenced core library/runtime provider.
- Canonical sources: DeepSpeedExamples:README.md; DeepSpeedExamples:training/rdsp/pyproject.toml; https://github.com/deepspeedai/DeepSpeed
- Change rule: when RDSP's DeepSpeed adapter or tested dependency behavior changes, inspect the affected tests and follow the `pytest -q` guidance in `training/rdsp/docs/ENGINEERING.md`.
- Evidence: DeepSpeedExamples:README.md sha256:db90bbe0a18088cc80e4975fab1bca81605cc868f72e87ad31176067b4aa8ed5
- Evidence: DeepSpeedExamples:training/rdsp/pyproject.toml sha256:405cd3e0f5ab71ddd0cf7e6b4e91154767ab8fa9e239822726bb49e8c281ac61
- Evidence: DeepSpeedExamples:training/rdsp/docs/ENGINEERING.md sha256:5a339d457726ee83051b1ddd73eda81078ca5018ee73d14d516e655b85684f35
- Observation: No peer checkout was found at `$HOME/DeepSpeed` or `$HOME/deepspeed`; the peer-side relations memo remains unverified.
