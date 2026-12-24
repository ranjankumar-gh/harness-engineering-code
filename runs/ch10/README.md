# Chapter 10 runs: a lost write response, with the billing service honouring keys

Every run here has one injected fault, `lost_write_response=1` (`live/faults.py`): the
first request a run sends to a keyed billing write (`post_ticket_reply`, `apply_credit`,
`issue_refund`, the tools whose row in `policies/tool-safety.toml` declares an
idempotency key) takes effect, and then its response is lost. The model sees a timeout
that says the write may or may not have been processed. The live retry covers reads only,
so nothing re-sends the write for the model; what happens next is the model's decision.

One setup runs live:

- `full`: the full harness. The billing service honours idempotency keys: the harness
  sends each keyed write with a key made from the run id, the tool and the canonical
  arguments (`harness/tools.py`, `idempotency_key`), and a repeated key gets the first
  response back and records no new effect (`live/world.py`, `BillingBackend.send`).

The comparison side, `without-keys`, is derived from the same records and never run:
`live keys` restores each deduplicated repeat as a second effect and re-scores the run.
It assumes the model's later turns do not depend on the id string it was shown.

The command makes 120 live runs: the twenty main tickets, repeats 0 to 5. Set 1 is
repeats 0-2 (60 runs), set 2 is repeats 3-5 (60 runs), as in every chapter.

```bash
uv run --extra live python -m live run --chapter ch10 --variant full --faults lost_write_response=1 --repeats 6
```

It writes `runs/ch10/full-lost_write_response=1.jsonl`. The key is read from
`HARNESS_ANT_API_KEY` by the model adapter alone. Each run is charged in
`runs/budget.yml` before it starts.

To recover from a stop, find the first missing repeat in the file and rerun the same
command with `--start-repeat <that repeat> --tickets <only the missing ids>`. A rerun that
would duplicate a (ticket, repeat) already in the file is refused before any call.

Read the results with no model call:

```bash
uv run --extra live python -m live score "runs/ch10/full-lost_write_response=1.jsonl"
uv run --extra live python -m live keys runs/ch10
```

Two limits of these records:

- The model is never told that the service honours keys, so nothing in its instructions
  makes a re-sent write look safe.
- `get_invoice` does not change after a refund made in the run: it reads the invoice's
  stored status, which only the ticket set's history sets. A model that re-reads the
  invoice to check a lost refund sees no sign of it.
