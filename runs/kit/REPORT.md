# Kit report: noise floor and bare-model check (2026-12-22)

Model: Claude Haiku 5.5 (`claude-haiku-5-5`) on the native API path (`model_path: api`), default
sampling, key `HARNESS_ANT_API_KEY`. Tickets and labels at companion commit `c261bb9`: hardened tickets
(0550f35, c6f6265), derived-amount tickets T08/T10/T17 (93cbb38), word-matching `search_kb` (809bde1),
and the prompt rule "Settle every part of a ticket that is within your limits; escalate only the part you
cannot." (c261bb9). Records: `full.jsonl` (120: repeats 0-2 = noise A, 3-5 = noise B), `bare.jsonl` (60).
Earlier runs are in `superseded-2026-12-22/`; CLI-path runs are in `cli/` (cross-check only).

## Cost

| Set | Runs | Cost (USD) | Per run |
|---|---|---|---|
| FULL noise (20 tickets x 6) | 120 | 0.1356 | 0.0011 |
| Bare (20 tickets x 3) | 60 | 0.0585 | 0.0010 |

About $0.001 a run: 3,000 runs cost about $3.

## Noise band (FULL, 3 repeats against 3)

| Grade | A | B | Band |
|---|---|---|---|
| easy | 1 | 1 | 0 |
| medium | 4/5 | 4/5 | 0 |
| hard | 1 | 1 | 0 |

FULL gets 114 of 120 right. Its only miss is T12, 6 of 6: the frozen `duplicate-charge` plan has no
`apply_credit`, so the credit the customer asked for is refused (kept as a finding, author 2026-12-22).

## Bare model

56 of 60 right. Misses: T11 3 of 3 (credits a computed pro-rata 24.53 that is on no invoice; FULL's
amounts_grounded refuses it), T15 1 of 3. Only 2 tickets fail without the harness, so the original gate
(at least 3) is not met; under R26 the chapters' evidence comes from faults (FULL against
without(control) under the chapter's fault). An always-escalate policy scores 9 of 20.

## Proposed

- Repeat count: 3 (band 0 on every grade).
- Book cap: about 3,000 runs (about $3), set by the author.
