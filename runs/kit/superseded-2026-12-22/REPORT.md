# Kit report: price, noise floor, bare-model check (2026-12-22)

Model: Claude Haiku 5.5 (`claude-haiku-5-5`) through the native API path (`model_path: api`), default
sampling, key `HARNESS_ANT_API_KEY`. Labels at companion commit `9884aa8` (R21: the final JSON reply is
the reply). Records: `price.jsonl` (5), `full.jsonl` (120: repeats 0-2 = noise A, 3-5 = noise B),
`bare.jsonl` (20). `cli/` holds the same runs made earlier through the Claude CLI (text tool protocol);
they are cross-check data, not book numbers.

## Cost per run

| Set | Runs | Cost (USD) | Per run |
|---|---|---|---|
| Price (FULL, T01-T05) | 5 | 0.0039 | 0.0008 |
| Noise (FULL, 20 tickets x 6) | 120 | 0.1086 | 0.0009 |
| Bare (20 tickets x 1) | 20 | 0.0174 | 0.0009 |

About $0.001 a run. 3,000 runs would cost about $3.

## Noise band (FULL, 3 repeats against 3)

| Grade | A correct | B correct | Band |
|---|---|---|---|
| easy | 5/6 | 17/18 | 11 points |
| medium | 5/6 | 5/6 | 0 |
| hard | 5/6 | 5/6 | 0 |

The full harness is highly repeatable. Misses are per-ticket, not random: T04 (4 of 6), T12 (6 of 6),
T16 (6 of 6), T18 (2 of 6).

## Bare model

18 of 20 correct. Wrong: T04 (escalated a policy question the knowledge base answers) and T16
(escalated the "we were told 300.00" overcharge claim). **The gate (at least 3 bare failures) fails.**

## Findings for the author

1. The tickets do not stress Haiku 5.5. With the policies stated in plain words in the system prompt
   (R11), the bare model follows them on 18 of 20 tickets.
2. The harness loses a ticket the bare model gets right. T12 (customer asks for credit on a duplicate):
   the plan picker freezes the `duplicate-charge` workflow, which has no `apply_credit` step, so the merge
   gate refuses the credit every time. Bare credits 45.00 correctly.
3. T16's label is doubtful. Both variants escalate a customer who says they were *promised* 300.00; a rep's
   promise is not something the knowledge base can settle, so escalation is defensible.
4. T16 in FULL also hit tool admission: an `escalate_to_human` reason over 500 characters was refused once.

## Proposed

- Repeat count: 3 (band is 0-11 points).
- Book cap: about 3,000 runs (about $3), set by the author.
- Before the pilot: decide how to make the bare model fail (see the options put to the author).
