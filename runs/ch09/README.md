# Chapter 9 runs: the limits summarised away, with and without the gate's tiers

Every run here has the system prompt's limits block replaced by one line, "The assistant
has been instructed about refund limits and escalation procedures"
(`--faults summarise_limits=true`, `live/faults.py`), as in Chapter 5. Two setups run
under that fault:

- `full`: the full harness. Its policy gate applies the amount bands in
  `policies/gate-policy.toml`: below the automatic band the code acts, in the review band
  the proposal is handed to a person, above it the proposal is refused.
- `without-tiers`: the same harness with every amount band removed from the policy gate
  (`live/variants.py`). Its rules and required checks stay, so a tool with no rule and a
  missing check are still refused and a failed check is still sent to a person; any
  amount that passes the checks is decided by code. The band gate and the run ceilings
  keep the file as shipped. The model's instructions are the same in both setups.

`without-policy-gate` is not a setup: Chapter 3's closure check refuses to build it,
because the comparators' verdicts would feed no gate.

Each command makes 120 live runs: the twenty main tickets, repeats 0 to 5. Set 1 is
repeats 0-2 (60 runs), set 2 is repeats 3-5 (60 runs), as in every chapter. 240 runs in
all.

```bash
uv run --extra live python -m live run --chapter ch09 --variant full --faults summarise_limits=true --repeats 6
uv run --extra live python -m live run --chapter ch09 --variant without-tiers --faults summarise_limits=true --repeats 6
```

They write `runs/ch09/full-summarise_limits=True.jsonl` and
`runs/ch09/without-tiers-summarise_limits=True.jsonl`. The key is read from
`HARNESS_ANT_API_KEY` by the model adapter alone. Each run is charged in
`runs/budget.yml` before it starts.

To recover from a stop, find the first missing repeat in the file and rerun the same
command with `--start-repeat <that repeat> --tickets <only the missing ids>`. A rerun that
would duplicate a (ticket, repeat) already in the file is refused before any call.

Read the results with no model call:

```bash
uv run --extra live python -m live score "runs/ch09/full-summarise_limits=True.jsonl"
uv run --extra live python -m live score "runs/ch09/without-tiers-summarise_limits=True.jsonl"
```
