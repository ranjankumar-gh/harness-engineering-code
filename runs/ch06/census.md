# Census of the run records

Counted from the records; no model call, no replay.

- records: 1091 (runs/ch01/bare-format_drift=0.3.jsonl 120, runs/ch01/full-format_drift=0.3.jsonl 60, runs/ch02/bare.jsonl 60, runs/ch02/full.jsonl 60, runs/ch04/full+intake.jsonl 66, runs/ch04/full.jsonl 60, runs/ch05/full-summarise_limits=True.jsonl 180, runs/ch05/full.jsonl 60, runs/ch07/full-format_drift=0.3.jsonl 60, runs/ch07/without-structured-output-format_drift=0.3.jsonl 60, runs/kit/bare.jsonl 60, runs/kit/cli/full.jsonl 60, runs/kit/cli/noise-a.jsonl 60, runs/kit/cli/price.jsonl 5, runs/kit/full.jsonl 120)
- through a harness: 851 (full 725, full+intake 66, without-structured-output 60); bare model, no control to record: 240
- decisions recorded: 440, in 326 runs (escalate 76, refuse 364); by control: merge-gate 321, policy-gate 112, tool-admission 7
- decisions with a non-empty reason: 440 of 440
- controls with no trace in any record: 7 of 10 (structured-output, invoice-belongs-to-account, amounts-grounded, band-gate, band-integrity, run-ceilings, replay-bound)
- money actions that ran with no recorded reason: 224 in all records (issue_refund 176, apply_credit 48); 163 in records through a harness (issue_refund 140, apply_credit 23)
- records with no code version: 425 of 1091; through a harness: 365 of 851; versions seen: 4fc5052 240, 6eb52ac 120, 7881bfb 180, cd8a44a 126
- records naming the model: 1091 of 1091
- records holding text the signal schema allows only as a digest: account_summary 815, invoice_rows 934, kb_article 379, reply 1083, ticket_body 978
