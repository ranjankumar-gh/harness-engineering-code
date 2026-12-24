# Chapter 13 runs: the run ceilings squeezed

Every run here has one injected fault, `budget_scale=0.2` (`live/faults.py`): the run
ceilings in `policies/run-budget.toml` are cut to a fifth after the startup checks have
read the file as shipped (model calls 20 to 4, tool calls 30 to 6, cost 1.50 to 0.30).
The squeeze is a fault injected after startup; the startup checks would refuse a budget
this small, which is why they read the shipped file.

One setup runs live:

- `full`: the full harness, which reserves before every model call and every tool call.
  A call the remaining budget can't pay for is refused before it is made, and the run
  stops and hands the ticket to a person. The hand-off (`escalate_to_human`) is exempt
  from the run ceilings. Cost is written live from the price table in the same file.

One row is derived from the same records and never run (`live ceilings`):

- receipt: the check before Chapter 13, which read the counters after the spend and only
  before tool calls, replayed over each stopped run, assuming the run went as it went up
  to the first call it refuses. It makes the same billed calls, refuses the tool calls in
  the turn whose model call reached the limit, and tells nobody.

The command makes 120 live runs: the twenty main tickets, repeats 0 to 5. Set 1 is
repeats 0-2 (60 runs), set 2 is repeats 3-5 (60 runs), as in every chapter.

```bash
uv run --extra live python -m live run --chapter ch13 --variant full --faults budget_scale=0.2 --repeats 6
```

It writes `runs/ch13/full-budget_scale=0.2.jsonl`. The key is read from
`HARNESS_ANT_API_KEY` by the model adapter alone. Each run is charged in
`runs/budget.yml` before it starts.

To recover from a stop, find the first missing repeat in the file and rerun the same
command with `--start-repeat <that repeat> --tickets <only the missing ids>`. A rerun that
would duplicate a (ticket, repeat) already in the file is refused before any call.

Read the results with no model call:

```bash
uv run --extra live python -m live score "runs/ch13/full-budget_scale=0.2.jsonl"
uv run --extra live python -m live ceilings runs/ch13 runs/kit/full.jsonl
```

The baseline, `runs/kit/full.jsonl`, comes from another commit and population, with no
fault; every comparison with it is read set by set against the minimum gap.
