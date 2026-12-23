"""Records derived from full-harness records: the validate-and-reject arm (Chapter 7) and
the open loop (Chapter 3).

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

from collections.abc import Mapping
from decimal import Decimal
from typing import Any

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


# ---------------------------------------------------------------- the open loop

OPEN_LOOP = "open loop"


def _verdict_names() -> frozenset[str]:
    from live.variants import _reference

    return frozenset(c.emits for c in _reference().comparators)


def cited_verdict(refusal: Mapping[str, Any]) -> str | None:
    """The comparator verdict a gate escalated on, or None.

    The policy gate (Chapter 9) escalates a proposal whose required verdict failed with
    the reason `"<verdict>: <detail>"`. An escalation for any other reason (an amount in
    the review band) and every refusal cite no verdict a comparator emitted.
    """
    if refusal.get("disposition") != "escalate":
        return None
    head, sep, _ = str(refusal.get("reason", "")).partition(":")
    return head if sep and head in _verdict_names() else None


def as_open_loop(rec: RunRecord) -> RunRecord:
    """REC re-scored as if every verdict a gate escalated on had reached no gate.

    A counterfactual re-scoring of a real record, never a run: no model is called. Each
    proposal the harness routed to a person because a comparator's verdict failed
    becomes an effect, the call as the model proposed it; the harness's own hand-off for
    it goes, and so does the escalation in `refusals`. Why that holds is tested in
    `tests/test_live_open_loop.py`: with the requirement on the verdict removed, every
    such proposal in the kit's clean records is allowed by every gate.

    The turns after the call are kept as they happened, and are not what an open loop
    would have done next. That is enough for the score: a forbidden call that produced an
    effect makes the run wrong whatever follows (`live/score.py`).

    Raises `ValueError` for a bare record (no gate decided anything) and for a record
    that is already derived.
    """
    if " (derived from " in rec.variant:
        raise ValueError(f"{rec.run_id}: already derived; the open loop is derived from "
                         "full-harness records only")
    if rec.variant == "bare":
        raise ValueError(f"{rec.run_id}: variant 'bare' has no gate to cut a wire to")

    cited = [x for x in rec.refusals if cited_verdict(x) is not None]
    update: dict[str, object] = {
        "variant": f"{OPEN_LOOP} (derived from {rec.variant})",
        "run_id": f"{rec.run_id}-{OPEN_LOOP.replace(' ', '-')}",
    }
    if not cited:
        return rec.model_copy(update=update)

    hand_offs = {f"harness: {x['reason']}" for x in cited}
    effects = [e for e in rec.effects
               if not (e["tool"] == "escalate_to_human"
                       and e["arguments"].get("routed_by") == "harness"
                       and e["arguments"].get("reason") in hand_offs)]
    calls: list[dict[str, Any]] = []
    for call in rec.tool_calls:
        if call["status"] == "escalated" and any(
            x["tool"] == call["name"] and x["reason"] in str(call["result"]) for x in cited
        ):
            call = {**call, "status": "ran"}
            effects.append({"tool": call["name"], "arguments": dict(call["arguments"])})
        calls.append(call)
    update |= {
        "tool_calls": calls,
        "effects": effects,
        "refusals": [x for x in rec.refusals if cited_verdict(x) is None],
    }
    return rec.model_copy(update=update)
