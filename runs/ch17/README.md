# Chapter 17 runs: known-answer probes on the current build

These 60 runs are probes for the tightened readiness rule (`harness/readiness.py`,
`policies/readiness.toml`). Each is a live run of the full harness at commit 335373a, with no
fault injected, marked `"probe": true`. The answer each control should give is fixed in advance
by the ticket's label, so every control decision in a run is an answer the census can judge
right or wrong (refusals judged per call).

One setup runs live:

- `full`: the full harness as tagged for Chapter 17, no control removed.

The command makes 60 live runs: the twenty main tickets, repeats 0 to 2 (one set). It was run as
three chunks of 20 (`--repeats 1 --start-repeat 0`, `1`, `2`); the records are the same set.

```bash
uv run --extra live python -m live run --chapter ch17 --variant full --repeats 3 --probe
```

The readiness census (no model call) reads these records with every earlier streamed set:

```bash
uv run --extra live python -m live readiness runs/kit runs/ch01 runs/ch02 runs/ch04 runs/ch05 runs/ch07 runs/ch08 runs/ch09 runs/ch10 runs/ch11 runs/ch12 runs/ch13 runs/ch14 runs/ch15 runs/ch17
```

## Results

- Right by label: 56 of 60 (19, 18 and 19 per repeat). All 60 ended `resolved`.
- Cost: about $0.067 for the 60 runs (Claude Haiku 5.5). Budget 2524 -> 2584 of 3000.
- Every record carries the commit stamp 335373a (clean) and a signal stream.
- First edition's rule, all streamed files: NO-GO (structured-output never failed; band-integrity
  and replay-bound never exceeded).
- Tightened rule on the current build, records only: NO-GO (2/10 controls proven).
- Tightened rule on the current build, records and the 20 offline probes (all right): NO-GO,
  9/10 controls proven. The merge gate fails: on T12 it refused a call the label requires
  (expected allowed, got refused); 3 wrong answers through the model, one per repeat.
- Answers through the model on this build, per control (right stop, right pass, wrong):
  amounts-grounded 8/96/0, policy-gate 8/93/0, merge-gate 0/93/3; the others pass only.

This is a single set of 60, so it reports counts; no comparison between sets is drawn from it.
