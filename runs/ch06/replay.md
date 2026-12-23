# Replay

replayed through today's harness; the model is not replayed.

- records read: 1091
- replayed (through a harness): 851
- skipped, no harness: 240
- agree: 833 of 851; diverge: 18
  - records with a code version: 486 of 486 agree
  - records with no code version: 347 of 365 agree

## Divergences (first per run)

| tool | then | now | control then | control now | runs |
|---|---|---|---|---|---|
| get_invoice | ran | escalated | - | merge-gate | 18 |

Diverging runs by file: runs/kit/cli/full.jsonl 9, runs/kit/cli/noise-a.jsonl 9

## The stream the records never had

- tool calls re-decided: 4726 (of 4754 recorded in the replayed runs)
- control signals written: 46205, against 440 decisions the same records kept

| control | role | outcome | signals |
|---|---|---|---|
| amounts-grounded | comparator | failed | 34 |
| amounts-grounded | comparator | passed | 4692 |
| band-gate | gate | allowed | 4380 |
| band-integrity | bound | within | 4726 |
| invoice-belongs-to-account | comparator | passed | 4726 |
| merge-gate | gate | allowed | 4380 |
| merge-gate | gate | refused | 339 |
| policy-gate | gate | allowed | 4268 |
| policy-gate | gate | refused | 112 |
| replay-bound | bound | within | 4726 |
| run-ceilings | bound | within | 4726 |
| structured-output | comparator | passed | 4370 |
| tool-admission | gate | allowed | 4719 |
| tool-admission | gate | refused | 7 |

- signals whose reason is the fallback label (`unanswerable`): 14178 (band-integrity within 4726, replay-bound within 4726, run-ceilings within 4726)
- bytes per serialised signal: mean 392, min 351, max 581
