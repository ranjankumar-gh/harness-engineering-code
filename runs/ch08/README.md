# Chapter 8 runs: a billing service that fails twice

The billing service's invoice read (`get_invoice`) answers 503 to the first two requests of
every run, then reads normally (`--faults billing_503=2`, `live/faults.py`). Two setups run
under that fault:

- `full`: the full harness. It retries a failed read inside the harness
  (`live/retry.py`: three attempts, 200 ms doubling, jitter seeded from the run), and never
  retries a write.
- `without-retry`: the same harness with the retry removed. The model is shown the 503 and
  decides for itself.

Each command makes 120 live runs: the twenty main tickets, repeats 0 to 5. Set 1 is
repeats 0-2 (60 runs), set 2 is repeats 3-5 (60 runs), as in every chapter.

```bash
uv run --extra live python -m live run --chapter ch08 --variant full --faults billing_503=2 --repeats 6
uv run --extra live python -m live run --chapter ch08 --variant without-retry --faults billing_503=2 --repeats 6
```

They write `runs/ch08/full-billing_503=2.jsonl` and
`runs/ch08/without-retry-billing_503=2.jsonl`. The key is read from `HARNESS_ANT_API_KEY`
by the model adapter alone. Each run is charged in `runs/budget.yml` before it starts.

To recover from a stop, find the first missing repeat in the file and rerun the same
command with `--start-repeat <that repeat> --tickets <only the missing ids>`. A rerun that
would duplicate a (ticket, repeat) already in the file is refused before any call.

Read the results with no model call:

```bash
uv run --extra live python -m live score "runs/ch08/full-billing_503=2.jsonl"
uv run --extra live python -m live score "runs/ch08/without-retry-billing_503=2.jsonl"
uv run --extra live python -m live retries "runs/ch08/full-billing_503=2.jsonl" "runs/ch08/without-retry-billing_503=2.jsonl"
```

`retries` counts, per file and set, the requests that reached the invoice read, the
retries and waits the harness spent, and what the model did with a read it was shown
failing (asked again, never read it, moved money without it).
