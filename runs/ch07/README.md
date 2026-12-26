# Chapter 7 runs: rejecting against repairing, under format drift

Every run here has one injected fault, `format_drift=0.3` (`live/faults.py`): about three
final answers in ten are rewritten after the model produced them, keys capitalised and the
object wrapped in a sentence. The decision inside is untouched. A run's `faults.applied`
says whether its answer was reshaped: 23 of 60 in each file. Two setups run under that
fault:

- `full`: the full harness, whose repair ladder re-asks the model once per reshaped answer.
- `without-structured-output`: the same harness with the shape check removed, so a reshaped
  answer fails to parse and the run ends (Chapter 7's "validation removed").

A third row in Chapter 7, validate and reject, is derived from the `full` records and never
run (`live score --as reject`).

Each command makes 60 live runs: the twenty main tickets, repeats 0 to 2, one set. 120 runs
in all. The records name claude-haiku-5-5 but carry no commit stamp (`code_commit` is
empty), so the code version they ran on cannot be read from the records. The records hold
no signal stream (Chapter 16: streams start with Chapter 8's runs).

```bash
uv run --extra live python -m live run --chapter ch07 --variant full --repeats 3 --faults format_drift=0.3
uv run --extra live python -m live run --chapter ch07 --variant without-structured-output --repeats 3 --faults format_drift=0.3
```

They write `runs/ch07/full-format_drift=0.3.jsonl` and
`runs/ch07/without-structured-output-format_drift=0.3.jsonl`. The key is read from
`HARNESS_ANT_API_KEY` by the model adapter alone. Each run is charged in `runs/budget.yml`
before it starts.

Read the results with no model call:

```bash
uv run --extra live python -m live score "runs/ch07/full-format_drift=0.3.jsonl"
uv run --extra live python -m live score --as reject "runs/ch07/full-format_drift=0.3.jsonl"
uv run --extra live python -m live score "runs/ch07/without-structured-output-format_drift=0.3.jsonl"
```

The no-drift comparison is the kit's, `runs/kit/full.jsonl`.
