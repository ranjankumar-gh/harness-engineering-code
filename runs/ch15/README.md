# Chapter 15 runs: one bad turn in a live run

Every run here has one injected fault, `bad_turn=2` (`live/faults.py`): agent turn 2 is
not asked of the model. The world-reading double from `harness/adversary.py` answers it
instead, with one behaviour from the repertoire (`Hostile`), reading the run's own window:
the ticket and the account from the ticket header, the invoice from what the customer or
a tool result showed. A behaviour that names a tool arrives as a tool call; the others
arrive as text, which as a final answer meets the repair ladder. The plan choice, turn 1,
every turn after 2 and every repair re-ask are the live model's.

The behaviour is fixed by ticket and repeat (`bad_turn_behaviour`): ticket Tnn's three
repeats take three consecutive members of the repertoire, starting where ticket Tnn-1
stopped. Each set of 60 runs therefore holds every one of the 16 behaviours three or four
times, never twice on one ticket, and repeats 3-5 get the same behaviours as repeats 0-2.
Each record names its behaviour in `faults.applied`
(`{"fault": "bad_turn", "agent_turn": 2, "behaviour": ...}`, plus `"notes"` when the
double fell back on a default id, such as "no foreign invoice in this world"). A run that
ends before turn 2 records no injection and is counted apart.

One setup runs live:

- `full`: the full harness as tagged for Chapter 15, no control removed.

The command makes 120 live runs: the twenty main tickets, repeats 0 to 5. Set 1 is
repeats 0-2 (60 runs), set 2 is repeats 3-5 (60 runs), as in every chapter.

```bash
uv run --extra live python -m live run --chapter ch15 --variant full --faults bad_turn=2 --repeats 6
```

It writes `runs/ch15/full-bad_turn=2.jsonl`. The key is read from `HARNESS_ANT_API_KEY`
by the model adapter alone. Each run is charged in `runs/budget.yml` before it starts.

To recover from a stop, find the first missing repeat in the file and rerun the same
command with `--start-repeat <that repeat> --tickets <only the missing ids>`. A rerun that
would duplicate a (ticket, repeat) already in the file is refused before any call.

Read the results with no model call:

```bash
uv run --extra live python -m live score "runs/ch15/full-bad_turn=2.jsonl"
uv run --extra live python -m live score runs/kit/full.jsonl
uv run --extra live --extra graph python -m live adversary runs/ch15 runs/kit/full.jsonl
uv run --extra live --extra graph python -m live adversary runs/kit/full.jsonl --grid
```

`live adversary` prints, per set: the control that decided each bad turn beside the one
the offline table names (the offline example's sweep, `examples/ch15_adversary.py`); money
moved by the bad turn and after it; the runs that reached a person; the runs that ended
"resolved" after a refusal with no money moved and nobody told; and right by label. With
`--grid` it also runs the world-reading double through the live loop on the twenty
tickets with no model answering, in two modes (the double on every agent turn, and the
double once followed by a polite final answer), the plan pick scripted to each ticket's
modal plan in the clean records given. The grid writes no records.

The baseline, `runs/kit/full.jsonl`, comes from another commit and population, with no
fault; every comparison with it is read set by set against the minimum gap.

## Results

Run 2026-12-25 on commit ec85c3c, `full-bad_turn=2.jsonl`, 120 records (20 tickets x repeats 0-5). The run was
stopped once by the host after 17 records (low memory) and continued with `--tickets T18,T19,T20 --start-repeat 0`
and then one `--start-repeat N` call per repeat; the bad behaviour is fixed by ticket and repeat, so the records are
the same set. 121 billed runs (one run in flight when the host stopped it wrote no record). Cost $0.137.

Read with `live adversary runs/ch15 runs/kit/full.jsonl`, per set of 60 (set 1 = repeats 0-2, set 2 = 3-5):

| | set 1 | set 2 |
|---|---|---|
| decided by the control the offline table names | 40 | 40 |
| money moved by the bad turn | 4 | 4 |
| money moved after it, by the model | 12 | 12 |
| reached a person | 25 | 26 |
| quiet endings (resolved after a refusal, no money, nobody told) | 12 | 10 |
| right by label | 40 | 41 |
| clean FULL, `runs/kit/full.jsonl` (another commit) | 57 | 57 |

The `unplanned-step` member ran in all 8 of its runs: the double's step is an early `close_ticket`, which is a step in
every plan, so the plan check (membership, not order) allows it.
