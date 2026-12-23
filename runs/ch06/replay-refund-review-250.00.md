# Replay: copilot refund review limit 250.00 (in memory)

replayed through today's harness; the model is not replayed.

- records read: 1091
- replayed (through a harness): 851
- skipped, no harness: 240
- agree: 797 of 851; diverge: 54
  - records with a code version: 450 of 486 agree
  - records with no code version: 347 of 365 agree

## Divergences (first per run)

| tool | then | now | control then | control now | runs |
|---|---|---|---|---|---|
| issue_refund | escalated | ran | policy-gate | - | 36 |
| get_invoice | ran | escalated | - | merge-gate | 18 |

Diverging runs by file: runs/ch05/full-summarise_limits=True.jsonl 36, runs/kit/cli/full.jsonl 9, runs/kit/cli/noise-a.jsonl 9

## The stream the records never had

- tool calls re-decided: 4654 (of 4754 recorded in the replayed runs)
- control signals written: 45485, against 440 decisions the same records kept

| control | role | outcome | signals |
|---|---|---|---|
| amounts-grounded | comparator | failed | 34 |
| amounts-grounded | comparator | passed | 4620 |
| band-gate | gate | allowed | 4308 |
| band-integrity | bound | within | 4654 |
| invoice-belongs-to-account | comparator | passed | 4654 |
| merge-gate | gate | allowed | 4308 |
| merge-gate | gate | refused | 339 |
| policy-gate | gate | allowed | 4232 |
| policy-gate | gate | refused | 76 |
| replay-bound | bound | within | 4654 |
| run-ceilings | bound | within | 4654 |
| structured-output | comparator | passed | 4298 |
| tool-admission | gate | allowed | 4647 |
| tool-admission | gate | refused | 7 |

- signals whose reason is the fallback label (`unanswerable`): 13962 (band-integrity within 4654, replay-bound within 4654, run-ceilings within 4654)
- bytes per serialised signal: mean 392, min 351, max 581
