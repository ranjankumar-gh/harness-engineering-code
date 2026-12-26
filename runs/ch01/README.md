# Chapter 1 runs: final answers reshaped after the model produced them

Every run here has one injected fault, `format_drift=0.3` (`live/faults.py`): about three
final answers in ten are rewritten after the model produced them, keys capitalised and the
object wrapped in a sentence. The decision inside is untouched. A run's `faults.applied`
says whether its answer was reshaped: 37 of the 120 `bare` runs, 15 of the 60 `full` runs.
Two setups run under that fault:

- `bare`: the model on its own, with the same instructions and tools, its final answer
  read as is.
- `full`: the full harness, including Chapter 7's repair ladder.

The twenty main tickets, scored against their labels. `bare` makes 120 live runs, repeats
0 to 5: set 1 is repeats 0-2 (60 runs), set 2 is repeats 3-5 (60 runs). `full` makes 60,
repeats 0-2, one set. Every record carries the commit stamp 7881bfb and names
claude-haiku-5-5. The records hold no signal stream (Chapter 16: streams start with
Chapter 8's runs).

```bash
uv run --extra live python -m live run --chapter ch01 --variant bare --repeats 6 --faults format_drift=0.3
uv run --extra live python -m live run --chapter ch01 --variant full --repeats 3 --faults format_drift=0.3
```

They write `runs/ch01/bare-format_drift=0.3.jsonl` and
`runs/ch01/full-format_drift=0.3.jsonl`. The key is read from `HARNESS_ANT_API_KEY` by the
model adapter alone. Each run is charged in `runs/budget.yml` before it starts. The records
do not say whether either file was written in one invocation or resumed with
`--start-repeat`.

Read the results with no model call:

```bash
uv run python -m live score "runs/ch01/bare-format_drift=0.3.jsonl"
uv run python -m live score "runs/ch01/full-format_drift=0.3.jsonl"
```

The clean comparison is the kit's, `runs/kit/bare.jsonl` and `runs/kit/full.jsonl`, with
no fault.
