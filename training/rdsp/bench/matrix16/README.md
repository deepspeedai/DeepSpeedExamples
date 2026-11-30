# The 16-GPU matrix

Every Qwen3.5 model (9B, 27B, 35B-A3B) on every framework (rdsp, Megatron-Bridge, TorchTitan, Megatron-MIMO), on the same two p5.48xlarge nodes (16 H100). Each cell is that framework's fastest run from the same number of tries.

## Files

| File | What it holds |
|---|---|
| `configs.tsv` | Every run, one per line: id, model, framework, stage (`screen` or `final`), command. The command ends with `# degrees: gpus=<GPUs used> dp=<data-parallel copies>`, plus `pair=<MIMO run id>` for an rdsp run on MIMO's layout. |
| `extra.tsv` | The runs GETTING_STARTED reports that are outside the search: rdsp on another system's layout or at FP32, and MIMO on 16 GPUs. Same columns; run with `M16_CONFIGS=$PWD/bench/matrix16/extra.tsv`. |
| `lib.sh` | The helpers the commands call, one per framework. |
| `run.sh` | Runs a slice of `configs.tsv` one run at a time, and skips runs that already finished. |
| `table.py` | Turns the logs into the table. |

## Run

On node 1 in `~/rdsp`, with both nodes set up and the Ray cluster up:

```bash
bash bench/matrix16/run.sh screen '.*' 15      # every screening run, 15 steps
python3 bench/matrix16/table.py bench/matrix16/logs/screen --stage screen
bash bench/matrix16/run.sh final '.*' 50       # the finals, 50 steps
python3 bench/matrix16/table.py bench/matrix16/logs/final
```

Logs go to `logs/<stage>/<model>/<framework>/<id>.log`, with the command's full output beside it as `.log.out`. For Bridge and MIMO, node 2's log is copied next to it as `.log.node2`.

## How to read the table

- Each cell is tokens/s per GPU: 128 rows of 2,048 tokens a step, divided by the median step time and by 16. It is always divided by 16, also when a layout leaves some GPUs idle; the cell then says how many it used.
- Every framework's median covers the same training steps: 6–15 for screening, 6–50 for finals.
- **fastest** marks the row's best. **tie** marks a cell less than 3% behind it.
- "Three finals" lists cells less than 5% behind the next one. These get two more finals, and the median of the three counts.
- A cell that could not run shows why: `failed` with the error line, or `short` when the log stopped early.
