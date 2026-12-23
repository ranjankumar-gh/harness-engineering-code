# harness-engineering-code

Companion code for *Harness Engineering for Production AI Systems: Sensors, Gates, and Bounds for
LLM Applications That Have to Work When the Model Doesn't*, by Ranjan Kumar.

One Python package, `harness`, that grows across the book. There is a git tag per chapter, so
checking out a tag gives you the package exactly as the book describes it at the end of that
chapter, with the tests that were passing then.

```bash
git tag --list
git checkout ch01-demo-cliff
```

The tags follow reading order. Chapter 17's two modules, `liveness.py` and `readiness.py`, land
before Chapter 4, because Chapters 6, 14, and 16 extend them; Appendix D of the book explains.

## Running it

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

**The test suite runs with no API key, no network, and no model.** Every tag. That is the central
technique of Chapter 15 arriving early: if the model is a seam you can cut, most of what you need
to know about a harness is knowable without it.

### Live runs

The book's measured numbers come from the live kit in `live/`, which drives Claude Haiku 5.5 through
the harness. Only these runs need a key, and they read it from one environment variable,
`HARNESS_ANT_API_KEY`, and nothing else. Install the `live` extra for them. Scoring the committed
records in `runs/` needs the extra too, but no key and no network:

```bash
uv run --extra live python -m live score "runs/ch07/full-format_drift=0.3.jsonl"
uv run --extra live python -m live plant runs/kit/bare.jsonl runs/kit/full.jsonl
```

`score` re-scores a file against the labels. `plant` derives the plant-model numbers from the
records: answers readable first time, tool calls per run, the largest prompt, and the share of each
run's context that nobody on the team wrote. Neither calls a model.

Chapter 6 adds two more that read the records and call nothing:

```bash
uv run --extra live python -m live census runs/kit runs/ch01 runs/ch02 runs/ch04 runs/ch05 runs/ch07
uv run --extra live python -m live replay runs/kit runs/ch01 runs/ch02 runs/ch04 runs/ch05 runs/ch07
uv run --extra live python -m live replay --refund-review-limit 250.00 runs/ch05
```

`census` counts what the records can answer on their own. `replay` re-drives each record's tool
calls through today's harness with a recorder attached, writes the control signals the run never
recorded, and says per record whether today's decisions agree with the recorded ones (agreement, not
correctness). `--refund-review-limit` changes one limit in memory, never in the policy file.

Each chapter's Reproduce block lists its own commands.

## Layout

| Path | What it is | Chapter |
|---|---|---|
| `harness/state.py` | `RunState`, the object every component reads, and `RunContext`, the read-only view | 1 |
| `harness/errors.py` | Every failure the harness raises | 1 |
| `harness/audit.py` | The one-page harness audit | 1 |
| `harness/*.py`, `harness/components/` | The controls each chapter adds: top-level modules, and the components composed into the harness | 3 onward |
| `harness/graph/` | The only framework-aware code in the package | Part II |

Nothing outside `harness/graph/` imports a framework. Delete `graph/` and you still have a working
harness.

## Versions

Python 3.12 or newer. The book was written against 3.13. Version ranges are in `pyproject.toml`,
verified against PyPI on 10 September 2026. Chapter 1 names the exact versions the book was run
against.

## License

The code is MIT-licensed; see `LICENSE`. The book's text and figures are not covered by it.
