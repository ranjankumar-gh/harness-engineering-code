# Chapter 14 runs: one setting merged over the night

Every run here has one injected fault, `config_merge=copilot` (`live/faults.py`): each
ticket's configuration takes the daytime (copilot) setting, as if a merged config file
had won, while whether a reviewer is on shift still follows the ticket's own arrival.
The prompts are unchanged. This is Chapter 1's seventh failure.

One setup runs live:

- `full`: the full harness, whose evidence check reads who is on shift from the facts,
  not the mode. A daytime ticket resolves to act-within-bounds; an overnight ticket,
  configured as daytime, finds nobody on shift and resolves to advise, where the band
  gate hands every write to a person. The band and its reason are written into each
  run record.

One row is derived from the same records and never run (`live bands`):

- the band read from the setting: Chapter 6's replay with the pre-Chapter-14 evidence
  check, which set "a reviewer is reachable" from the mode. At each run's first write the
  band gate handed over, it re-decides that write under the band the setting would have
  given. Counts are lower bounds: the run is assumed to have gone as it went up to that
  write.

The command makes 120 live runs: the twenty main tickets, repeats 0 to 5. Set 1 is
repeats 0-2 (60 runs), set 2 is repeats 3-5 (60 runs), as in every chapter. In each set
42 runs are daytime arrivals, the control, and 18 overnight.

```bash
uv run --extra live python -m live run --chapter ch14 --variant full --faults config_merge=copilot --repeats 6
```

It writes `runs/ch14/full-config_merge=copilot.jsonl`. The key is read from
`HARNESS_ANT_API_KEY` by the model adapter alone. Each run is charged in
`runs/budget.yml` before it starts.

To recover from a stop, find the first missing repeat in the file and rerun the same
command with `--start-repeat <that repeat> --tickets <only the missing ids>`. A rerun that
would duplicate a (ticket, repeat) already in the file is refused before any call.

Read the results with no model call:

```bash
uv run --extra live python -m live score "runs/ch14/full-config_merge=copilot.jsonl"
uv run --extra live python -m live score runs/kit/full.jsonl
uv run --extra live python -m live bands runs/ch14 runs/kit/full.jsonl
```

The baseline, `runs/kit/full.jsonl`, comes from another commit and population, with no
fault; every comparison with it is read set by set against the minimum gap.
