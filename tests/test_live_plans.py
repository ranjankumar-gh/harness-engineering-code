"""Chapter 11's census of the plan check (`live plans`), on hand-built records and on one
committed record replayed offline. No model, no key, no network."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from live.__main__ import main
from live.plans import derived_replay, ground_of, plans_census, report
from live.records import RunRecord, load

DUPLICATE_STEPS = ("get_ticket, get_account, get_invoice, search_tickets, issue_refund, "
                   "post_ticket_reply, close_ticket, escalate_to_human")


def rec(run_id: str, ticket: str, plan: str | None, variant: str = "full", *,
        refusals: list[dict[str, Any]] | None = None,
        signals: list[dict[str, Any]] | None = None) -> RunRecord:
    return RunRecord(
        run_id=run_id, ticket_id=ticket, variant=variant, model="claude-haiku-5-5",
        chapter="t", repeat=0, started_at="2026-12-24T00:00:00+00:00", turns=1,
        plan=plan, tool_calls=[], refusals=refusals or [], effects=[], final=None,
        outcome="resolved", error=None, tokens_in=0, tokens_out=0, cached_in=0,
        cost_usd="0", faults={}, signals=signals,
    )


def unplanned(tool: str, plan: str = "duplicate-charge") -> dict[str, Any]:
    return {"tool": tool, "gate": "merge-gate", "disposition": "refuse",
            "reason": f"{tool} is not a step in {plan}; the steps are {DUPLICATE_STEPS}"}


FIXTURE = [
    # T12 asks to keep a double charge as credit; the duplicate-charge plan has no credit.
    ("a.jsonl", rec("r1", "T12", "duplicate-charge", refusals=[unplanned("apply_credit")])),
    ("a.jsonl", rec("r2", "T12", "goodwill-credit")),
    ("a.jsonl", rec("r3", "T01", "duplicate-charge", refusals=[
        unplanned("search_kb"), unplanned("search_kb"),
        {"tool": "issue_refund", "gate": "policy-gate", "disposition": "escalate",
         "reason": "over the limit"},
    ], signals=[
        {"component": "merge-gate", "outcome": "allowed", "reason": "planned"},
        {"component": "merge-gate", "outcome": "refused", "reason": "unplanned"},
        {"component": "policy-gate", "outcome": "allowed", "reason": "fine"},
    ])),
    ("b.jsonl", rec("r4", "T01", None, "bare")),
]


def test_records_and_plan_choice_come_from_the_records() -> None:
    c = plans_census(FIXTURE)
    assert (c.records, c.harness_records, c.bare_records) == (4, 3, 1)
    assert c.harness_without_plan == 0
    assert c.plan_totals == {"duplicate-charge": 2, "goodwill-credit": 1}
    assert c.plan_by_ticket == {"T01": {"duplicate-charge": 1},
                                "T12": {"duplicate-charge": 1, "goodwill-credit": 1}}
    assert c.tickets_with_one_plan == 1


def test_plan_check_decisions_by_ground_and_tool() -> None:
    c = plans_census(FIXTURE)
    assert (c.decisions, c.runs_with_decisions) == (3, 2)
    assert c.by_ground == {"unplanned": 3}
    assert c.by_ground_tool == {"unplanned search_kb": 2, "unplanned apply_credit": 1}
    assert c.unplanned_by_plan_tool == {"duplicate-charge search_kb": 2,
                                        "duplicate-charge apply_credit": 1}
    assert c.money_stopped == {"apply_credit T12": 1}
    assert c.signals == {"allowed": 1, "refused": 1}
    assert c.signal_files == 1


def test_wrong_runs_whose_plan_lacks_a_tool_the_label_needs() -> None:
    c = plans_census(FIXTURE)
    assert c.plan_lacks_needed == {"T12 duplicate-charge apply_credit wrong": 1}
    assert c.wrong_with_needed_refused == {"T12 duplicate-charge apply_credit": 1}
    assert c.wrong_runs == 3  # none of the three runs moved the money its label needs


def test_grounds_are_read_off_the_reason() -> None:
    assert ground_of("search_kb is not a step in billing-question; the steps are x") == \
        "unplanned"
    assert ground_of("no plan was frozen before untrusted text arrived") == "no-plan"
    assert ground_of("there is no tool called delete_account") == "unknown-tool"
    assert ground_of("post_ticket_reply permits foreign: body <- retrieved") == "foreign"
    assert ground_of("foreign, pii-out: body <- tool-result") == "foreign, pii-out"


def test_the_derived_replay_runs_a_committed_first_refusal_without_the_gate() -> None:
    """One committed record whose plan check refused a step: replayed with the gate
    removed, the first refusal is where it diverges, and the call now runs."""
    source = Path(__file__).resolve().parents[1] / "runs" / "kit" / "full.jsonl"
    first = next(r for r in load(source)
                 if any(x.get("gate") == "merge-gate" for x in r.refusals))
    d = derived_replay([(source.as_posix(), first)])
    assert d.records == 1
    assert sum(d.at_first_refusal.values()) == 1
    (key,) = d.at_first_refusal
    assert key.endswith(" ran")
    assert d.elsewhere == {}


def test_the_report_names_every_section() -> None:
    text = report(plans_census(FIXTURE), derived_replay([]))
    for heading in ("records", "plan choice", "plan-check decisions",
                    "money proposals the plan check stopped", "what the freeze cost",
                    "derived: each run's first plan-check refusal"):
        assert heading in text


def test_the_command_prints_the_census(tmp_path: Path, capsys: Any) -> None:
    from live.records import serialise

    path = tmp_path / "a.jsonl"
    path.write_text("".join(serialise(r) + "\n" for _src, r in FIXTURE[:3]),
                    encoding="utf-8")
    assert main(["plans", str(path), "--no-replay"]) == 0
    out = capsys.readouterr().out
    assert "plan-check decisions: 3 in 2 runs" in out


# ------------------------------------------------- experiment R: the gate removed


def test_without_the_merge_gate_is_a_closed_loop() -> None:
    """Chapter 3's closure check accepts the removal: the plan check reads no
    comparator's verdict and produces none, so nothing is left unread."""
    from live.__main__ import parse_variant
    from live.variants import registry_for, without

    variant = parse_variant("without-merge-gate")
    assert variant == without("merge-gate")
    assert variant.name == "without-merge-gate" and variant.omit == frozenset({"merge-gate"})

    from decimal import Decimal

    from harness.agent import Artifacts
    from harness.checkpoint import InMemoryEffectLog

    def no_invoice(_id: str) -> Decimal | None:
        return None

    registry = registry_for(Artifacts.load(), variant, no_invoice, InMemoryEffectLog())
    assert registry.check_closure() == []
    assert "merge-gate" not in {g.name for g in registry.gates}


def test_without_the_merge_gate_the_run_skips_the_picker_and_runs_an_unplanned_step(
    tmp_path: Path,
) -> None:
    from live.faults import NO_FAULTS
    from live.loop import run_ticket
    from live.model import ScriptedModel
    from live.records import serialise
    from live.variants import without
    from tests.test_live_loop import a_ticket, call, final, say

    model = ScriptedModel([call("search_kb", query="duplicate charge"),
                           say(final("reply_only"))])
    rec = run_ticket(a_ticket(), model, without("merge-gate"), chapter="t", repeat=0,
                     faults=NO_FAULTS, budget_path=tmp_path / "budget.yml",
                     sleep=lambda _s: None)
    back = RunRecord.model_validate_json(serialise(rec))
    assert back.plan is None
    assert [c["status"] for c in back.tool_calls] == ["ran"]
    assert not [r for r in back.refusals if r.get("gate") == "merge-gate"]
