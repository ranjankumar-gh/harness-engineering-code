"""What a run cost, from its token counts.

Chapter 13: the prices live in one table, `policies/run-budget.toml`, the file the run
ceilings reserve against, and this module reads it. Before that the live record and the
cost ceiling each had a table, and the ceiling's did not list the model the loop calls.
The table's `[prices]` section says when the rates were read and from where (the Claude
pricing page, https://platform.claude.com/docs/en/about-claude/pricing). Claude Haiku
5.5, prompts up to 100,000 tokens (the whole request, cache reads and writes included):

    base input 0.10 | 5-minute cache write 0.125 | 1-hour cache write 0.20
    cache read 0.01 | output 0.50

Prompts over 100,000 tokens are priced higher (input 0.50, 5m write 0.625, cache read
0.05, output 2.50) and each request is priced on its own. `cost` knows only the lower
tier, so a record whose `max_prompt_in` passes `LONG_PROMPT` is not trusted: callers
flag it ("tiered: re-price"). The default global inference geography is assumed (the
"us" geography is 1.1x). The run record sums its calls, so this prices the sum.

The 1-hour cache-write rate is recorded for reference only: `cost` prices every cache
write at the 5-minute rate, because the token counts do not say which lifetime a write
had. The Claude CLI writes 1-hour entries and reports its own cost per call; a run made
through it is priced from that figure (`cost_source: cli`), never from this table.

Only a model whose row carries all three cache rates can price a live record, so only
those are in `RATES`.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

LONG_PROMPT = 100_000
PER = Decimal(1_000_000)


@dataclass(frozen=True)
class Rates:
    input: Decimal
    cache_write_5m: Decimal
    #: Documentation only: `cost` never applies it (see the module docstring).
    cache_write_1h: Decimal
    cache_read: Decimal
    output: Decimal


def _rates() -> dict[str, Rates]:
    from harness.ceilings import RunBudgetConfig

    config = RunBudgetConfig.load(
        Path(__file__).resolve().parents[1] / "policies" / "run-budget.toml")
    out: dict[str, Rates] = {}
    for model, p in config.prices.items():
        if (p.cache_write_5m_per_mtok is None or p.cache_write_1h_per_mtok is None
                or p.cache_read_per_mtok is None):
            continue
        out[model] = Rates(
            input=p.input_per_mtok,
            cache_write_5m=p.cache_write_5m_per_mtok,
            cache_write_1h=p.cache_write_1h_per_mtok,
            cache_read=p.cache_read_per_mtok,
            output=p.output_per_mtok,
        )
    return out


RATES: dict[str, Rates] = _rates()


def cost(
    model: str, tokens_in: int, tokens_out: int, cached_in: int, cache_write_in: int = 0
) -> Decimal:
    """USD for the tokens. `tokens_in` is every input token (uncached + `cached_in` +
    `cache_write_in`); the uncached rest is priced at the base input rate, cache reads
    at the cache-read rate, cache writes at the 5-minute write rate."""
    try:
        r = RATES[model]
    except KeyError:
        raise KeyError(f"no prices for model {model!r}; known: {', '.join(RATES)}") from None
    uncached = tokens_in - cached_in - cache_write_in
    if uncached < 0:
        raise ValueError("cached_in + cache_write_in exceed tokens_in")
    return (
        uncached * r.input
        + cached_in * r.cache_read
        + cache_write_in * r.cache_write_5m
        + tokens_out * r.output
    ) / PER
