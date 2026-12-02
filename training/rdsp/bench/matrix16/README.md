# The 16-GPU runs

Qwen3.5-9B, 27B and 35B-A3B on rdsp, Megatron-Bridge, TorchTitan and MegatronMIMO, on the same two p5.48xlarge nodes (16 H100). These runs produced the headline numbers in the [README](../../README.md). Results: [docs/BENCHMARK_RESULTS.md](../../docs/BENCHMARK_RESULTS.md#qwen35-9b-to-35b-a3b-on-h100). Settings and commands: [docs/GETTING_STARTED.md](../../docs/GETTING_STARTED.md#reproducing-the-blogs-results).

## What was run

Every published number from these runs comes from 15-step screening runs, timed over training steps 6–15.

- **The search.** Each framework got at most six screening configurations per model, listed in `configs.tsv`. The docs report each framework's fastest finished run, with two exceptions. TorchTitan's faster runs with several rows per GPU changed its first-step loss, so the docs report its one-row runs. On the 9B, Bridge's row is its run on images prepared before step 1, as the other systems' are.
- **Repeats.** rdsp's 35B-A3B and 27B rows, except the FP32 one, ran three times, each into its own log folder (`M16_LOGS`). The reported step time is the mean of the three medians. The MegatronMIMO comparison rows average three rdsp runs and two MIMO runs.
- **Outside the search.** `extra.tsv` holds the runs the docs report that are not in `configs.tsv`: rdsp on another system's layout or at FP32, and Bridge and MIMO on images prepared before step 1.

`run.sh` and `table.py` also support a 50-step `final` stage. No published number uses it.

## Files

| File | What it holds |
|---|---|
| `configs.tsv` | The search, one run per line: id, model, framework, stage, command. The command ends with `# degrees: gpus=<GPUs used> dp=<data-parallel copies>`, plus `pair=<MIMO run id>` for an rdsp run on MIMO's layout. |
| `extra.tsv` | The runs outside the search. Same columns; run them with `M16_CONFIGS=$PWD/bench/matrix16/extra.tsv`. |
| `lib.sh` | The helpers the commands call, one per framework. |
| `prep.sh` | Sets up both nodes: environments, weights, checkpoints and Bridge's exported rows. |
| `run.sh` | Runs the rows whose id matches a pattern, one at a time, and skips runs that already finished. |
| `limit.py` | The time limit `run.sh` puts on each run. |
| `table.py` | Turns the logs into the table. |

## Run

On node 1 in `~/rdsp`, with both nodes set up and the Ray cluster up:

```bash
bash bench/matrix16/run.sh screen '.*' 15      # every screening run, 15 steps
python3 bench/matrix16/table.py bench/matrix16/logs/screen --stage screen
```

Logs go to `bench/matrix16/logs/screen/<model>/<framework>/<id>.log`, or under `$M16_LOGS` when it is set. Git ignores them.

## How to read the table

- Each cell is tokens/s per GPU at the run's median step time, divided over all 16 GPUs even when a layout leaves some idle. The cell then says how many GPUs it used. The tables in the docs divide by the GPUs used.
- **fastest** marks the row's best. **tie** marks a cell less than 3% behind it.
- A cell that could not run shows why: `failed` with the error line, or `short` when the log stopped early.
