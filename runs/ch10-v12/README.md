# Chapter 10 runs, v1.2: a lost write response, with the world fixed

The same experiment as `runs/ch10/` (exp K, v1.1), re-run after one change to the simulated
world: `get_invoice` now shows a refund made earlier in the same run (`"refunded": true`,
`live/world.py`). Without one, its reply is exactly as before. Designed before it ran (book repo:
`books/harness-engineering-book/docs/v1.2/ch10-world-fix-design.md`). The v1.1 records in
`runs/ch10/` are unchanged.

```bash
uv run --extra live python -m live run --chapter ch10-v12 --variant full --faults lost_write_response=1 --repeats 6
uv run --extra live python -m live score "runs/ch10-v12/full-lost_write_response=1.jsonl"
uv run --extra live python -m live keys "runs/ch10-v12/full-lost_write_response=1.jsonl"
```

120 runs, the twenty main tickets, repeats 0-5 (sets 0-2 and 3-5), claude-haiku-5-5, commit
stamp b654f6c, 2026-12-29. Budget 2824 of 3000. Cost 0.177 USD.

Results, beside v1.1:

| | v1.1 | v1.2 |
|---|---|---|
| Right by the label (sets) | 80/120 (40, 40) | 82/120 (41, 41) |
| Deduplicated repeats | 31, all post_ticket_reply | 28, all post_ticket_reply |
| Money writes re-sent | 0 | 0 |
| Runs whose lost write was a refund | 25 | 24 |
| ... that re-read the invoice after the timeout | 24 | 24 |
| ... that then escalated | 25 | 6 |
| ... that then finished as refunded, no hand-off | 0 | 18 |

The label counts a write whose response was lost as not run (`live.score`: a raised call is
not run, so a re-send would have passed), so every lost-refund run scores wrong in both
editions, including the 18 that read the refund off the invoice and finished. The behaviour
change is in the table; the label total barely moves.

The first limit of the v1.1 records still holds: the model is never told the service honours
keys.
