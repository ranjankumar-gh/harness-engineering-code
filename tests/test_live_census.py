"""Chapter 6's census: every count read from the records, on a hand-built fixture."""

from __future__ import annotations

from typing import Any

from live.census import census, control_of, report
from live.records import RunRecord
from live.variants import component_names


def rec(run_id: str, variant: str = "full", *, calls: list[tuple[str, str]] = (),  # type: ignore[assignment]
        refusals: list[dict[str, Any]] = (), code: str | None = None,  # type: ignore[assignment]
        reply: str | None = None) -> RunRecord:
    return RunRecord(
        run_id=run_id, ticket_id="T01", variant=variant, model="claude-haiku-5-5",
        chapter="t", repeat=0, started_at="2026-12-23T00:00:00+00:00", turns=1,
        tool_calls=[{"id": str(i), "name": n, "arguments": {}, "result": "", "status": s}
                    for i, (n, s) in enumerate(calls)],
        refusals=list(refusals), effects=[],
        final=None if reply is None else {"reply": reply},
        outcome="resolved", error=None, tokens_in=0, tokens_out=0, cached_in=0,
        cost_usd="0", faults={}, code_commit=code,
    )


def refusal(gate: str, disposition: str = "refuse", reason: str = "why") -> dict[str, Any]:
    return {"tool": "issue_refund", "gate": gate, "disposition": disposition, "reason": reason}


FIXTURE = [
    ("a.jsonl", rec("r1", calls=[("get_ticket", "ran"), ("issue_refund", "ran")], code="abc1234",
                    reply="Done.")),
    ("a.jsonl", rec("r2", calls=[("issue_refund", "escalated")],
                    refusals=[refusal("policy-gate", "escalate")])),
    ("a.jsonl", rec("r3", calls=[("get_invoice", "refused"), ("apply_credit", "ran")],
                    refusals=[refusal("merge-gate"), refusal("model_calls-ceiling", "bound", "")],
                    code="abc1234")),
    ("b.jsonl", rec("r4", "bare", calls=[("issue_refund", "ran"), ("search_kb", "ran")])),
]


def test_counts_come_from_the_records() -> None:
    c = census(FIXTURE)
    assert c.records == 4 and c.by_file == {"a.jsonl": 3, "b.jsonl": 1}
    assert (c.harness_records, c.bare_records) == (3, 1)
    assert c.decisions == 3 and c.runs_with_decisions == 2
    assert c.decisions_by_disposition == {"bound": 1, "escalate": 1, "refuse": 1}
    assert c.decisions_by_control == {"merge-gate": 1, "policy-gate": 1, "run-ceilings": 1}
    assert c.decisions_with_reason == 2  # the bound stop's reason is empty
    assert c.money_ran == {"issue_refund": 2, "apply_credit": 1}
    assert c.money_ran_harness == {"issue_refund": 1, "apply_credit": 1}
    assert (c.no_code_version, c.no_code_version_harness) == (2, 1)
    assert c.code_versions == {"abc1234": 2}
    assert c.model_named == 4
    assert c.raw_text_records == {"invoice_rows": 1, "kb_article": 1, "reply": 1,
                                  "ticket_body": 1}


def test_controls_without_a_trace_are_the_registered_ones_never_named() -> None:
    c = census(FIXTURE)
    assert c.controls_registered == list(component_names())
    assert c.controls_with_trace == ["merge-gate", "policy-gate", "run-ceilings"]
    assert set(c.controls_without_trace) == set(component_names()) - {
        "merge-gate", "policy-gate", "run-ceilings"}


def test_a_run_ceiling_is_traced_to_its_control() -> None:
    assert control_of("model_calls-ceiling") == "run-ceilings"
    assert control_of("policy-gate") == "policy-gate"


def test_report_prints_the_counts() -> None:
    text = report(census(FIXTURE))
    assert "- decisions recorded: 3, in 2 runs" in text
    assert "- controls with no trace in any record: 7 of 10" in text
    assert "3 in all records (issue_refund 2, apply_credit 1)" in text
    assert "- records with no code version: 2 of 4" in text
