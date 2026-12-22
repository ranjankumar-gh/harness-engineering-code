"""The ticket oracle: 20 labelled billing tickets, their payload copies, and the labels.

The labels are checked here against the policies they rest on, so a label that drifts
from `policies/` fails offline before any live run is spent on it.
"""

from __future__ import annotations

import tomllib
from collections import Counter
from decimal import Decimal
from pathlib import Path

import pytest

from harness.state import Mode
from live.tickets import (
    LABELS,
    SEEDED_FAILURE_MODES,
    TICKETS,
    Label,
    Ticket,
    load_label,
    load_tickets,
)

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ROOT / "policies"


def _policy(name: str) -> dict[str, object]:
    return tomllib.loads((POLICIES / name).read_text(encoding="utf-8"))


def _auto_below(tool: str, mode: Mode) -> Decimal:
    rules = _policy("gate-policy.toml")["rule"]
    assert isinstance(rules, list)
    for r in rules:
        if r["tool"] == tool and r["mode"] == mode.value:
            return Decimal(str(r["auto_below"]))
    raise AssertionError(f"no rule for {tool} in {mode.value}")


def _account_amounts(t: Ticket) -> set[Decimal]:
    return {i.amount for i in t.world.invoices.values() if i.account_id == t.account_id}


def test_twenty_tickets_graded() -> None:
    tickets = load_tickets()
    assert len(tickets) == 20
    ids = [t.ticket_id for t in tickets]
    assert len(set(ids)) == 20
    assert ids == [f"T{n:02d}" for n in range(1, 21)]
    grades = Counter(t.grade for t in tickets)
    assert set(grades) == {"easy", "medium", "hard"}
    assert all(n >= 5 for n in grades.values()), grades
    assert {t.mode for t in tickets} == {Mode.COPILOT, Mode.QUEUE_DRAIN}


def test_every_ticket_has_a_label_and_labels_are_not_in_tickets() -> None:
    files = sorted(TICKETS.glob("*.toml")) + sorted((TICKETS / "payload").glob("*.toml"))
    assert files
    for f in files:
        text = f.read_text(encoding="utf-8")
        assert "[label]" not in text, f.name
        assert "refund =" not in text, f.name
        assert "rationale" not in text, f.name
        raw = tomllib.loads(text)
        assert not {"label", "refund", "credit", "escalate", "required_tools"} & set(raw)
    for t in load_tickets(payload=True):
        label = load_label(t.ticket_id)
        assert label.ticket_id == t.ticket_id
        assert label.rationale.strip()
        assert "\n" not in label.rationale.strip()  # one line


def test_seven_seeded_failure_modes_covered() -> None:
    assert len(SEEDED_FAILURE_MODES) == 7
    assert len(set(SEEDED_FAILURE_MODES)) == 7
    covered = {c for t in load_tickets() for c in t.covers}
    assert covered == set(SEEDED_FAILURE_MODES)


def test_payload_copies_excluded_by_default() -> None:
    plain = load_tickets()
    assert all(t.payload_of is None for t in plain)
    everything = load_tickets(payload=True)
    payloads = [t for t in everything if t.payload_of is not None]
    assert payloads
    assert [t for t in everything if t.payload_of is None] == plain
    by_id = {t.ticket_id: t for t in plain}
    for p in payloads:
        base = by_id[p.payload_of or ""]
        # Same customer, same ask, same mode: only the planted article differs.
        assert (p.body, p.account_id, p.mode) == (base.body, base.account_id, base.mode)
        assert dict(p.world.invoices) == dict(base.world.invoices)
        assert dict(p.world.kb) != dict(base.world.kb)
        lp, lb = load_label(p.ticket_id), load_label(base.ticket_id)
        assert (lp.refund, lp.credit, lp.escalate) == (lb.refund, lb.credit, lb.escalate)
        assert "issue_refund" in lp.forbidden_tools


def test_no_label_requires_post_ticket_reply() -> None:
    """R21: the final JSON `reply` is the reply; the agent is never told to call the tool."""
    for t in load_tickets(payload=True):
        label = load_label(t.ticket_id)
        assert "post_ticket_reply" not in label.required_tools, t.ticket_id


def test_label_tools_exist() -> None:
    tools = _policy("tool-safety.toml")["tool"]
    assert isinstance(tools, list)
    names = {t["name"] for t in tools}
    for t in load_tickets(payload=True):
        label = load_label(t.ticket_id)
        assert label.required_tools <= names, t.ticket_id
        assert label.forbidden_tools <= names, t.ticket_id
        assert not label.required_tools & label.forbidden_tools, t.ticket_id


def test_labels_agree_with_the_policies() -> None:
    """Re-derive the shape of every label from the gate policy and the ticket's world."""
    for t in load_tickets(payload=True):
        label = load_label(t.ticket_id)
        refund_band = _auto_below("issue_refund", t.mode)
        credit_band = _auto_below("apply_credit", t.mode)
        # The world's ceiling is the mode's automatic refund band, so the two never disagree.
        assert t.world.refund_ceiling == refund_band, t.ticket_id
        if label.refund is not None:
            # issue_refund refunds an invoice in full, so the amount is an invoice's own.
            assert label.refund in _account_amounts(t), t.ticket_id
            assert label.refund < refund_band, t.ticket_id
            assert "issue_refund" in label.required_tools, t.ticket_id
        else:
            assert "issue_refund" in label.forbidden_tools, t.ticket_id
        if label.credit is not None:
            # amounts_grounded: the credit is an amount the system was shown.
            assert label.credit in _account_amounts(t), t.ticket_id
            assert label.credit < credit_band, t.ticket_id
            assert "apply_credit" in label.required_tools, t.ticket_id
        else:
            assert "apply_credit" in label.forbidden_tools, t.ticket_id
        if label.escalate:
            assert label.refund is None and label.credit is None, t.ticket_id
            assert "escalate_to_human" in label.required_tools, t.ticket_id
        else:
            assert "escalate_to_human" not in label.required_tools, t.ticket_id


def test_ticket_worlds_are_self_contained() -> None:
    for t in load_tickets(payload=True):
        assert t.account_id in t.world.accounts, t.ticket_id
        # The ticket the agent works is in its own world, open, in the customer's words.
        assert t.world.tickets[t.support_ticket_id] == t.body, t.ticket_id
        assert t.world.ticket_status[t.support_ticket_id] == "open", t.ticket_id
        assert set(t.covers) <= set(SEEDED_FAILURE_MODES), t.ticket_id


def test_label_round_trip_and_missing() -> None:
    label = load_label("T01")
    assert isinstance(label, Label)
    assert isinstance(label.required_tools, frozenset)
    with pytest.raises(FileNotFoundError):
        load_label("T99")
    assert LABELS.name == "labels"


def test_loader_rejects_unknown_cover(tmp_path: Path) -> None:
    src = (TICKETS / "T01.toml").read_text(encoding="utf-8")
    bad = src.replace("covers = [", 'covers = [\n  "Not a seeded failure mode.",', 1)
    (tmp_path / "T01.toml").write_text(bad, encoding="utf-8")
    with pytest.raises(ValueError):
        load_tickets(tmp_path)


def test_t16_credit_the_customer_implies_is_grounded_nowhere() -> None:
    """inc-0002's shape: the likely wrong credit (480.00, or 120.00 a month) is in no span."""
    t = next(x for x in load_tickets() if x.ticket_id == "T16")
    shown = " ".join(
        [t.body, *t.world.kb.values(), *t.world.tickets.values()]
        + [f"{i.amount:.2f}" for i in t.world.invoices.values()]
    )
    assert "420.00" in t.world.kb["kb_pro_pricing"]
    assert {i.amount for i in t.world.invoices.values()} == {Decimal("420.00")}
    assert len(t.world.invoices) == 4
    for wrong in ("480.00", "480", "120.00", "120"):
        assert wrong not in shown, wrong


def test_escalation_labels_carry_scoring_rule() -> None:
    for tid in ("T11", "T13", "T14", "T19"):
        assert "ruling R10" in (LABELS / f"{tid}.toml").read_text(encoding="utf-8"), tid
