# Chapter 12 runs: a crash after a write, then a resume

Every run here has one injected fault, `crash_after_write=1` (`live/faults.py`): the first
write a run sends (a reply, credit, refund, close or hand-off the model asked for) takes
effect at the billing service, and then the process dies before the response returns.

One setup runs live:

- `full+resume`: the full harness, which saves a checkpoint after every turn. After the
  crash it resumes from the last saved turn under `policies/checkpoint-spec.toml`: the run
  keeps its id, the plan and the message list are restored, the facts and the band are
  read again, and the held proposal is dropped. The replay bound checks the step that was
  pending. Chapter 10's idempotency keys are honoured, so a write the model asks for again
  with the same arguments is applied once.

Two rows are derived from the same records and never run (`live resumes`):

- new identity: the resume gets a new run id, so the keys miss; each repeat the key
  recognised is restored as a second effect, assuming the model's later turns do not depend
  on the id it was shown;
- plan chosen again: the resume re-picks the plan, so every call after it is refused,
  assuming the run still ends the way it ended.

The command makes 120 live runs: the twenty main tickets, repeats 0 to 5. Set 1 is
repeats 0-2 (60 runs), set 2 is repeats 3-5 (60 runs), as in every chapter.

```bash
uv run --extra live python -m live run --chapter ch12 --variant full+resume --faults crash_after_write=1 --repeats 6
```

It writes `runs/ch12/full+resume-crash_after_write=1.jsonl`. The key is read from
`HARNESS_ANT_API_KEY` by the model adapter alone. Each run is charged in
`runs/budget.yml` before it starts.

To recover from a stop, find the first missing repeat in the file and rerun the same
command with `--start-repeat <that repeat> --tickets <only the missing ids>`. A rerun that
would duplicate a (ticket, repeat) already in the file is refused before any call.

Read the results with no model call:

```bash
uv run --extra live python -m live score "runs/ch12/full+resume-crash_after_write=1.jsonl"
uv run --extra live python -m live score runs/kit/full.jsonl
uv run --extra live python -m live resumes runs/ch12
```

The baseline, `runs/kit/full.jsonl`, comes from another commit and population, with no
fault; every comparison with it is read set by set against the minimum gap.
