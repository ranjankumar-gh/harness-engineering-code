# Chapter 6: a census and two replays, no live runs

Nothing in this folder is a live run, and no model was called to make it. Every file is
derived from the 1,091 committed records in `runs/kit`, `runs/ch01`, `runs/ch02`,
`runs/ch04`, `runs/ch05` and `runs/ch07`, as they stood when these files were written. The
budget in `runs/budget.yml` did not move.

- `census.json`, `census.md`: what the records themselves hold, counted with no replay:
  decisions recorded and their reasons, controls with no trace in any record, money actions
  that ran with no recorded reason, records with no code version.
- `replay.jsonl`, `replay.md`, `replay-stream.jsonl`: the replay. It re-drives each harness
  record's tool calls, in order, through the harness of the commit that wrote the files,
  with a recorder attached. The model is not replayed. `replay.jsonl` has one line per
  record (240 of the 1,091 ran with no harness and are skipped); `replay-stream.jsonl` holds
  the 46,205 control signals the replay wrote, the stream those records never had.
- `replay-refund-review-250.00.jsonl`, `replay-refund-review-250.00.md`: the same replay
  with the copilot refund review limit raised from 200.00 to 250.00, in memory only. No
  stream file was written for it.

The files were written at commit 562da49 (the commit message of 5985138, and the
`harness_version` in the stream). The commands, from the companion's root:

```bash
uv run python -m live census runs/kit runs/ch01 runs/ch02 runs/ch04 runs/ch05 runs/ch07 --out runs/ch06
uv run python -m live replay runs/kit runs/ch01 runs/ch02 runs/ch04 runs/ch05 runs/ch07 --out runs/ch06
uv run python -m live replay --refund-review-limit 250.00 --no-stream \
    runs/kit runs/ch01 runs/ch02 runs/ch04 runs/ch05 runs/ch07 --out runs/ch06
```

The `--out` and `--no-stream` flags are inferred from the files present (the `live` command
line names its outputs `census.*`, `<name>.*` and `<name>-stream.jsonl`, and the 250.00
replay has no stream file); no record says which flags were passed. A replay run today goes
through today's harness, and `runs/kit` may hold files added since, so a rerun at a later
commit need not reproduce these files byte for byte. Chapter 6's printed figures are the
ones in these files.
