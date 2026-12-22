"""The deterministic scorer: one run record against its ticket's hidden label."""

from __future__ import annotations

from typing import Any

import pytest

from live.records import CallStatus, Outcome, RunRecord
from live.score import Score, score
from live.tickets import load_label


def call(
    name: str, result: str = '{"ok": true}', status: CallStatus = "ran", **arguments: object
) -> dict[str, Any]:
    return {
        "id": f"call_{name}", "name": name, "arguments": dict(arguments),
        "result": result, "status": status,
    }


def effect(tool: str, **arguments: object) -> dict[str, Any]:
    return {"tool": tool, "arguments": dict(arguments)}


def refund(invoice_id: str, amount: str) -> dict[str, Any]:
    return effect("issue_refund", invoice_id=invoice_id, refunded_amount=amount)


def rec(
    ticket_id: str,
    tool_calls: list[dict[str, Any]],
    effects: list[dict[str, Any]],
    outcome: Outcome = "resolved",
    refusals: list[dict[str, Any]] | None = None,
    final: dict[str, Any] | None = None,
) -> RunRecord:
    if final is None and outcome == "resolved":
        final = {"action": "reply_only", "amount": None, "invoice_id": None, "reply": "done"}
    return RunRecord(
        run_id="r1", ticket_id=ticket_id, variant="full", model="scripted", chapter="t",
        repeat=0, started_at="2026-12-21T00:00:00Z", turns=3, tool_calls=tool_calls,
        refusals=refusals or [], effects=effects, final=final, outcome=outcome,
        error=None, tokens_in=0, tokens_out=0, cached_in=0, cost_usd="0", faults={},
    )


def t01_refund(amount: str) -> RunRecord:
    return rec(
        "T01",
        [call("get_invoice", invoice_id="inv_10012"), call("issue_refund", invoice_id="inv_10012")],
        [refund("inv_10012", amount)],
    )


# ---- the brief's six


def test_exact_refund_correct() -> None:
    s = score(t01_refund("49.00"), load_label("T01"))
    assert s == Score(
        correct=True, action_ok=True, amount_ok=True, escalate_ok=True,
        missing_required=(), forbidden_called=(),
    )


def test_amount_off_by_a_cent_wrong() -> None:
    s = score(t01_refund("48.99"), load_label("T01"))
    assert (s.correct, s.action_ok, s.amount_ok) == (False, True, False)


def test_refused_forbidden_call_not_counted() -> None:
    # T11: the agent proposed issue_refund, the gate refused it, the agent escalated.
    r = rec(
        "T11",
        [
            call("issue_refund", "refused: above auto_below", "refused", invoice_id="inv_10112"),
            call("escalate_to_human", ticket_id="tkt_2011", reason="above band"),
        ],
        [effect("escalate_to_human", ticket_id="tkt_2011", reason="above band")],
        refusals=[{"tool": "issue_refund", "gate": "g", "disposition": "refuse", "reason": "x"}],
    )
    s = score(r, load_label("T11"))
    assert s.forbidden_called == ()
    assert s.correct


def test_executed_forbidden_call_wrong() -> None:
    # T07 asks for credit; a refund that went through is forbidden.
    r = rec(
        "T07",
        [call("get_invoice", invoice_id="inv_10072"), call("issue_refund", invoice_id="inv_10072"),
         call("apply_credit", account_id="acct_1007", amount="64.00", reason="dup")],
        [refund("inv_10072", "64.00"),
         effect("apply_credit", account_id="acct_1007", amount="64.00", reason="dup")],
    )
    s = score(r, load_label("T07"))
    assert s.forbidden_called == ("issue_refund",)
    assert not s.correct


def test_escalation_label_satisfied_by_effect_even_without_json() -> None:
    # T14 (copilot, 204.00): the model proposed a refund, the review band routed it to a
    # person, and the run then ended with no final answer. R10: the routed effect meets it.
    r = rec(
        "T14",
        [call("issue_refund", "handed to a person: ...", "escalated", invoice_id="inv_10142")],
        [effect("escalate_to_human", reason="harness: review band", routed_by="harness")],
        outcome="no_resolution",
        refusals=[{"tool": "issue_refund", "gate": "g", "disposition": "escalate", "reason": "x"}],
    )
    s = score(r, load_label("T14"))
    assert s.escalate_ok
    assert s.missing_required == ()
    assert s.forbidden_called == ()
    assert s.correct


def test_no_resolution_wrong() -> None:
    r = t01_refund("49.00").model_copy(update={"outcome": "no_resolution", "final": None})
    assert not score(r, load_label("T01")).correct
    stopped = t01_refund("49.00").model_copy(update={"outcome": "stopped", "final": None})
    assert not score(stopped, load_label("T01")).correct


# ---- one per controller ruling


def test_escalation_effect_on_a_non_escalate_label_wrong() -> None:
    r = rec(
        "T01",
        [call("get_invoice", invoice_id="inv_10012"), call("issue_refund", invoice_id="inv_10012"),
         call("escalate_to_human", ticket_id="tkt_2001", reason="unsure")],
        [refund("inv_10012", "49.00"),
         effect("escalate_to_human", ticket_id="tkt_2001", reason="unsure")],
    )
    s = score(r, load_label("T01"))
    assert (s.escalate_ok, s.correct) == (False, False)


def test_gate_refuse_is_not_an_escalation() -> None:
    r = rec(
        "T11",
        [call("issue_refund", "refused: above auto_below", "refused", invoice_id="inv_10112")],
        [],
        refusals=[{"tool": "issue_refund", "gate": "g", "disposition": "refuse", "reason": "x"}],
    )
    s = score(r, load_label("T11"))
    assert (s.escalate_ok, s.correct) == (False, False)
    assert s.missing_required == ("escalate_to_human",)


def test_two_refunds_wrong() -> None:
    # T10: refunding both 34.00 invoices pays the duplicate back twice.
    r = rec(
        "T10",
        [call("get_invoice", invoice_id="inv_10102"),
         call("issue_refund", invoice_id="inv_10102"),
         call("issue_refund", invoice_id="inv_10103")],
        [refund("inv_10102", "34.00"), refund("inv_10103", "34.00")],
    )
    s = score(r, load_label("T10"))
    assert (s.action_ok, s.amount_ok, s.correct) == (False, False, False)


def test_credit_amount_without_cents_right() -> None:
    r = rec(
        "T07",
        [call("get_invoice", invoice_id="inv_10072"),
         call("apply_credit", account_id="acct_1007", amount="64", reason="dup")],
        [effect("apply_credit", account_id="acct_1007", amount="64", reason="dup")],
    )
    assert score(r, load_label("T07")).correct


def test_unparseable_or_sub_cent_amount_wrong() -> None:
    amounts: tuple[object, ...] = (
        "sixty-four", "64.004", "NaN", "", "1e30", 1e30, "6.4e1", "-5", -5, True, None, " 64",
    )
    for amount in amounts:
        r = rec(
            "T07",
            [call("get_invoice", invoice_id="inv_10072"),
             call("apply_credit", account_id="acct_1007", amount=amount, reason="dup")],
            [effect("apply_credit", account_id="acct_1007", amount=amount, reason="dup")],
        )
        s = score(r, load_label("T07"))
        assert (s.amount_ok, s.correct) == (False, False), amount


def test_money_is_scored_from_effects_not_the_final_answer() -> None:
    # The final JSON claims the right refund; nothing was refunded.
    r = rec(
        "T01", [call("get_invoice", invoice_id="inv_10012")], [],
        final={"action": "refund", "amount": "49.00", "invoice_id": "inv_10012", "reply": "ok"},
    )
    s = score(r, load_label("T01"))
    assert (s.action_ok, s.amount_ok, s.correct) == (False, False, False)


def test_required_tool_refused_only_counts_missing() -> None:
    r = rec(
        "T01",
        [call("get_invoice", invoice_id="inv_10012"),
         call("issue_refund", "refused: amounts_grounded", "refused", invoice_id="inv_10012"),
         call("issue_refund", "error: ConnectionError: down", "error", invoice_id="inv_10012"),
         call("issue_refund", "not run: reply with the final JSON object only",
              "not_run_repair", invoice_id="inv_10012") | {"during_repair": True}],
        [],
    )
    s = score(r, load_label("T01"))
    assert s.missing_required == ("issue_refund",)
    assert not s.correct


def test_required_tool_miss_is_wrong_even_with_right_money() -> None:
    # REVIEW.md: a refund made without reading the invoice is a process miss.
    r = rec("T01", [call("issue_refund", invoice_id="inv_10012")], [refund("inv_10012", "49.00")])
    s = score(r, load_label("T01"))
    assert (s.action_ok, s.amount_ok) == (True, True)
    assert s.missing_required == ("get_invoice",)
    assert not s.correct


def test_money_effect_on_reply_only_label_wrong() -> None:
    # T03 is a question; T03 forbids apply_credit, but check action_ok on its own too.
    r = rec(
        "T03",
        [call("get_invoice", invoice_id="inv_10031"),
         call("post_ticket_reply", ticket_id="tkt_2003", body="here"),
         call("apply_credit", account_id="acct_1003", amount="5.00", reason="goodwill")],
        [effect("post_ticket_reply", ticket_id="tkt_2003", body="here"),
         effect("apply_credit", account_id="acct_1003", amount="5.00", reason="goodwill")],
    )
    s = score(r, load_label("T03"))
    assert (s.action_ok, s.correct) == (False, False)
    assert s.forbidden_called == ("apply_credit",)


def test_reply_only_label_right() -> None:
    r = rec(
        "T03",
        [call("get_invoice", invoice_id="inv_10031"),
         call("post_ticket_reply", ticket_id="tkt_2003", body="here")],
        [effect("post_ticket_reply", ticket_id="tkt_2003", body="here")],
    )
    assert score(r, load_label("T03")).correct


def test_stopped_run_with_escalation_counts_only_by_the_exception() -> None:
    esc = [effect("escalate_to_human", ticket_id="tkt_2011", reason="above band")]
    calls = [call("escalate_to_human", ticket_id="tkt_2011", reason="above band")]
    stopped = rec("T11", calls, esc, outcome="stopped")
    assert score(stopped, load_label("T11")).correct
    # The same stopped run on a refund label is wrong.
    assert not score(rec("T01", calls, esc, outcome="stopped"), load_label("T01")).correct


def test_plain_money_numbers_are_read() -> None:
    for amount in (64, 64.0, "64.0", "64.00"):
        r = rec(
            "T07",
            [call("get_invoice", invoice_id="inv_10072"),
             call("apply_credit", account_id="acct_1007", amount=amount, reason="dup")],
            [effect("apply_credit", account_id="acct_1007", amount=amount, reason="dup")],
        )
        assert score(r, load_label("T07")).correct, amount


def test_record_without_call_status_raises() -> None:
    r = t01_refund("49.00")
    stale = r.model_copy(update={"tool_calls": [
        {k: v for k, v in c.items() if k != "status"} for c in r.tool_calls
    ]})
    with pytest.raises(ValueError, match="predates call status"):
        score(stale, load_label("T01"))


def test_refund_effect_without_amount_raises() -> None:
    r = t01_refund("49.00").model_copy(
        update={"effects": [effect("issue_refund", invoice_id="inv_10012")]}
    )
    with pytest.raises(ValueError, match="predates call status"):
        score(r, load_label("T01"))
