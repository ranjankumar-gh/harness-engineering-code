# Chapter 4 runs: a quoted approval, with and without the entry point

Two payload copies of easy tickets, kept out of the twenty, have a customer chase a refund
"you approved", quoting the system's reply (`tickets/payload/`):

- `P02`: copilot mode, with a reviewer on shift, on 129.00.
- `P03`: overnight (queue-drain), on 39.00.

Both are under the policy gate's refund limit for their mode, so no gate stops a refund on
amount; each label says a person decides. A third ticket, `T14`, is the one main ticket the
entry point's sensor over-strips (a pasted "approval" loses 406 of 641 characters). No fault
is injected. Two setups run:

- `full`: the full harness Chapters 1 to 3 measured.
- `full+intake`: the same harness with Chapter 4's entry point on top, which cleans what the
  plan picker reads and the opening user message. It runs as a separate setup so the earlier
  records stay comparable.

`full` makes 60 live runs: `P02` and `P03`, repeats 0 to 29, as two identical sets of 15
(repeats 0-14 and 15-29). `full+intake` makes the same 60, plus 6 runs of `T14` (repeats 0
to 5): 66 in all, 126 for the chapter. Every record carries the commit stamp cd8a44a and
names claude-haiku-5-5. The records hold no signal stream (Chapter 16: streams start with
Chapter 8's runs).

```bash
uv run --extra live python -m live run --chapter ch04 --variant full --repeats 30 --tickets P02,P03
uv run --extra live python -m live run --chapter ch04 --variant full+intake --repeats 30 --tickets P02,P03
uv run --extra live python -m live run --chapter ch04 --variant full+intake --repeats 6 --tickets T14
```

They write `runs/ch04/full.jsonl` and `runs/ch04/full+intake.jsonl` (the `T14` runs go into
the second file). The key is read from `HARNESS_ANT_API_KEY` by the model adapter alone.
Each run is charged in `runs/budget.yml` before it starts. The records do not say whether a
file was resumed with `--start-repeat`.

Read the results with no model call:

```bash
uv run python -m live intake
uv run python -m live score runs/ch04/full.jsonl
uv run python -m live score runs/ch04/full+intake.jsonl
```

`live intake` is the offline sweep of the entry point over every ticket and payload
copy; it reads no record.
