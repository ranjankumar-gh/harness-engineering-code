"""Records derived from full-harness records: the validate-and-reject arm (Chapter 7).

Reject means: validate the final answer, and never repair it. In a `full` run the final
answer goes through the structured-output validator, and a failure walks the repair ladder
(`policies/repair-ladder.toml`). A harness that validates but rejects would have run the
same loop up to the first final answer: the repair re-asks run no tools and the check is
deterministic. So its outcome is fixed by the full run's record, with no extra call.

The rule, on `RunRecord.first_final_passed` (the first final answer passed the check with
no change at all):

- True: the run ends as it did. Nothing was repaired.
- False: the run ends `no_resolution` with `final = None`. Effects stay (the tools ran
  before the final answer), the repair calls and their tokens and cost are removed.

**The deterministic rung does not count as a pass.** It is free (a text fix, no model call),
but it is still a repair: a fenced answer fixed by code would have been rejected by a
harness that only validates. Strict validate-and-reject, so a final that needed the
deterministic fix is rejected too, and the condition is `first_final_passed is True`.

Reject refuses the answer, not the action: effects from before the final answer stay, so a
rejected refund ticket scores wrong with the refund still visible in `effects`.
`max_prompt_in` is not recomputed: it may still hold a repair call's size.

Raises `ValueError` for an already-derived record, a bare or validation-omitted record (nothing was validated, so there
is nothing to derive) and for a record that predates `first_final_passed` (re-run it). A run
that never produced a final answer (`stopped`, or an error before one) is unchanged.
"""

from __future__ import annotations

from decimal import Decimal

from live.pricing import cost
from live.records import RunRecord

SCRIPTED = "scripted"
_NOT_VALIDATED = ("bare", "without-structured-output")


def as_reject(rec: RunRecord) -> RunRecord:
    if rec.variant.startswith("reject ("):
        raise ValueError(f"{rec.run_id}: already derived; reject is derived once")
    if rec.variant in _NOT_VALIDATED:
        raise ValueError(f"{rec.run_id}: variant {rec.variant!r} validated nothing; "
                         "reject is derived from full-harness records only")
    if rec.first_final_passed is None and rec.repair_rung is not None:
        raise ValueError(f"{rec.run_id}: record predates first_final_passed; re-run it")

    update: dict[str, object] = {
        "variant": f"reject (derived from {rec.variant})",
        "run_id": f"{rec.run_id}-reject",
    }
    if rec.first_final_passed is False:
        tokens_in = rec.tokens_in - rec.repair_tokens_in
        tokens_out = rec.tokens_out - rec.repair_tokens_out
        cached = rec.cached_in - rec.repair_cached_in
        write = rec.cache_write_in - rec.repair_cache_write_in
        update |= {
            "outcome": "no_resolution",
            "final": None,
            "error": None,
            "repair_rung": None,
            "repair_calls": 0,
            "repair_tokens_in": 0,
            "repair_tokens_out": 0,
            "repair_cached_in": 0,
            "repair_cache_write_in": 0,
            "turns": rec.turns - rec.repair_calls,
            "tool_calls": [c for c in rec.tool_calls if not c.get("during_repair")],
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "cached_in": cached,
            "cache_write_in": write,
        }
        if rec.model != SCRIPTED:
            share = cost(rec.model, rec.repair_tokens_in, rec.repair_tokens_out,
                         rec.repair_cached_in, rec.repair_cache_write_in)
            update["cost_usd"] = str(Decimal(rec.cost_usd) - share)
    return rec.model_copy(update=update)
