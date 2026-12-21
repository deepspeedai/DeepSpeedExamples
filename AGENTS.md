# Repository work entrypoint

Read [PURPOSE.md](PURPOSE.md), the [long-term plan](docs/GOAL_LONG_TERM.md), [ORDER.md](ORDER.md), [GOAL.md](GOAL.md), [MILESTONES.md](MILESTONES.md), and [worker instructions](docs/DOT.md) before starting a dispatched task. Use [EVAL.md](EVAL.md) for the shared acceptance method.

Preserve each example's documented hardware, data, dependency, and resource requirements. Use only checks named by the task or the affected example's existing instructions; do not infer repository-wide runtime validation from one example.

The existing TAS dispatcher owns task start, stop, resume, resource gates, and the configured PR handoff. This repository has no separate local driver or continuous loop. Follow its current publication route; do not change repository state or bypass existing gates.

## 共通運用の仕組みへの接続

- [tas-repository-standard catalog](https://github.com/jinno0/tas-repository-standard/blob/main/registry/standards.yaml) is the shared standard source.
- [repository-standard-maintenance skill](https://github.com/jinno0/tas-repository-standard/blob/main/skills/repository-standard-maintenance/SKILL.md) defines the rollout procedure.
- Keep this repository's purpose and work in the local files linked above.
