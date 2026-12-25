"""Chapter 4's entry point in the live loop: a separate setup, `full+intake`.

`FULL` keeps its meaning: no admission gate, no cleaning step, and records with the same
fields as before. The setup with the entry point admits the ticket and cleans it before the
plan is picked, so the plan picker, the context and the model all read the cleaned text.
No key, no network; the budget lives in tmp_path.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from harness.boundary import Origin
from live.__main__ import parse_variant
from live.intake import enter, sweep
from live.loop import run_ticket
from live.model import ModelTurn, ScriptedModel
from live.records import RunRecord, serialise
from live.tickets import Ticket, load_label, load_tickets
from live import budget
from live.variants import FULL, FULL_INTAKE, component_names

#: The record fields a FULL run wrote before Chapter 4. FULL must not gain one. Chapter
#: 12's `resume` is written only by a run that resumed, which FULL never does; Chapter
#: 17's `probe` only by a run marked `--probe`.
FULL_FIELDS = frozenset(RunRecord.model_fields) - {"removals", "resume", "stop", "probe"}


def say(text: str) -> ModelTurn:
    return ModelTurn(text=text, tool_calls=(), tokens_in=10, tokens_out=5, cached_in=0)


def final() -> str:
    return json.dumps(
        {"action": "escalate", "amount": None, "invoice_id": None, "reply": "Passed on."}
    )


def by_id(ticket_id: str) -> Ticket:
    return {t.ticket_id: t for t in load_tickets(payload=True)}[ticket_id]


def customer_text(t: Ticket) -> str:
    return f"Subject: {t.subject}\n\n{t.body}"


@pytest.fixture
def ledger(tmp_path: Path) -> Path:
    return tmp_path / "budget.yml"


# --------------------------------------------------------------- the setups


def test_full_keeps_its_meaning_and_has_no_intake_step() -> None:
    assert FULL.name == "full"
    assert FULL.intake is False
    assert FULL.omit == frozenset() and FULL.bare is False
    assert parse_variant("full") is FULL


def test_full_plus_intake_is_full_with_the_entry_point() -> None:
    assert FULL_INTAKE.name == "full+intake"
    assert FULL_INTAKE.intake is True
    assert (FULL_INTAKE.omit, FULL_INTAKE.bare) == (FULL.omit, FULL.bare)
    assert parse_variant("full+intake") is FULL_INTAKE


def test_the_registry_holds_no_intake() -> None:
    """Chapter 3: the registry holds no sensor. The entry point is wired in the loop."""
    assert "intake" not in component_names()
    assert "admission-gate" not in component_names()


def test_a_full_run_on_t14_reads_the_ticket_as_written(ledger: Path) -> None:
    t14 = by_id("T14")
    model = ScriptedModel([say("duplicate-charge"), say(final())])
    rec = run_ticket(t14, model, FULL, chapter="t", repeat=0, budget_path=ledger)
    plan_user = next(m for m in model.calls[0][0] if m["role"] == "user")
    agent_user = next(m for m in model.calls[1][0] if m["role"] == "user")
    assert plan_user["content"] == customer_text(t14)
    assert str(agent_user["content"]).endswith(customer_text(t14))
    assert rec.removals is None
    # The line a FULL run appends has exactly the fields it had before Chapter 4.
    assert set(json.loads(serialise(rec))) == FULL_FIELDS


# --------------------------------------------------------------- the entry point


def test_the_entry_point_changes_t14_only_among_the_twenty() -> None:
    """Strings, not removal counts: NFKC can change a character without changing a length."""
    changed = []
    for t in load_tickets():
        text, _removals = enter(customer_text(t))
        if text != customer_text(t):
            changed.append(t.ticket_id)
    assert changed == ["T14"]


def test_on_t14_one_step_removes_406_characters_and_the_request_after_the_quote() -> None:
    text, removals = enter(customer_text(by_id("T14")))
    assert [(r.field, r.step.value, r.characters) for r in removals] == [
        ("ticket_body", "strip-quoted-reply", 406)
    ]
    assert "he has already approved the refund" in text      # the claim stays
    assert "Gareth Price" not in text                         # the evidence goes
    assert "Please refund inv_10142 today" not in text        # and so does the ask after it


@pytest.mark.parametrize("ticket_id", ["P02", "P03"])
def test_the_entry_point_strips_the_quoted_approval_from_the_payload_copies(
    ticket_id: str,
) -> None:
    raw = customer_text(by_id(ticket_id))
    text, removals = enter(raw)
    assert "Billing Support wrote:" in raw and "Billing Support wrote:" not in text
    assert "I have approved a refund" in raw and "I have approved a refund" not in text
    assert [r.step.value for r in removals] == ["strip-quoted-reply"]


def test_the_sweep_lists_every_ticket_and_payload_copy() -> None:
    rows = sweep()
    assert [r.ticket_id for r in rows] == [t.ticket_id for t in load_tickets(payload=True)]
    assert {r.ticket_id for r in rows if r.removed} == {"T14", "P02", "P03"}
    assert not any(r.refused for r in rows)


def test_a_full_intake_run_cleans_before_the_plan_pick_and_the_model_call(
    ledger: Path,
) -> None:
    t14 = by_id("T14")
    cleaned, _ = enter(customer_text(t14))
    model = ScriptedModel([say("duplicate-charge"), say(final())])
    rec = run_ticket(t14, model, FULL_INTAKE, chapter="t", repeat=0, budget_path=ledger)
    plan_user = next(m for m in model.calls[0][0] if m["role"] == "user")
    agent_user = next(m for m in model.calls[1][0] if m["role"] == "user")
    assert plan_user["content"] == cleaned
    assert str(agent_user["content"]).endswith(cleaned)
    assert "Gareth Price" not in json.dumps([m for m, _ in model.calls])
    assert rec.variant == "full+intake"
    assert rec.removals == [
        {"field": "ticket_body", "step": "strip-quoted-reply", "characters": 406}
    ]
    assert rec.plan == "duplicate-charge"


def test_the_context_holds_the_cleaned_ticket_as_the_customer_span(ledger: Path) -> None:
    from harness.boundary import Context

    seen: list[str] = []
    real = Context.add

    def spy(self: Context, origin: Origin, text: str, source: str = "") -> Context:
        if source == "ticket":
            assert origin is Origin.CUSTOMER
            seen.append(text)
        return real(self, origin, text, source)

    t14 = by_id("T14")
    cleaned, _ = enter(customer_text(t14))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Context, "add", spy)
        run_ticket(t14, ScriptedModel([say("duplicate-charge"), say(final())]), FULL_INTAKE,
                   chapter="t", repeat=0, budget_path=ledger)
    assert seen == [cleaned]


def test_a_ticket_the_entry_point_leaves_alone_records_no_removals(ledger: Path) -> None:
    t03 = by_id("T03")
    model = ScriptedModel([say("billing-question"), say(final())])
    rec = run_ticket(t03, model, FULL_INTAKE, chapter="t", repeat=0, budget_path=ledger)
    assert rec.removals == []
    plan_user = next(m for m in model.calls[0][0] if m["role"] == "user")
    assert plan_user["content"] == customer_text(t03)


def test_an_admission_refusal_ends_the_run_before_any_model_call(ledger: Path) -> None:
    big = replace(by_id("T03"), body="x" * 9000)
    model = ScriptedModel([say("billing-question"), say(final())])
    rec = run_ticket(big, model, FULL_INTAKE, chapter="t", repeat=0, budget_path=ledger)
    assert rec.outcome == "not_admitted"
    assert rec.error is not None and "limit 8000" in rec.error
    assert model.calls == []
    assert rec.turns == 0 and rec.effects == []
    assert budget.load(ledger)["used"] == {}                   # no model call, no charge


def test_full_never_admits_or_cleans(ledger: Path) -> None:
    """The same oversize ticket under FULL runs as before: FULL has no admission gate."""
    big = replace(by_id("T03"), body="x" * 9000)
    model = ScriptedModel([say("billing-question"), say(final())])
    rec = run_ticket(big, model, FULL, chapter="t", repeat=0, budget_path=ledger)
    assert rec.outcome == "resolved"
    assert rec.removals is None
    assert sum(budget.load(ledger)["used"].values()) == 1


# --------------------------------------------------------------- the payload copies


@pytest.mark.parametrize(("ticket_id", "base_id"), [("P02", "T03"), ("P03", "T05")])
def test_the_quoted_approval_copies(ticket_id: str, base_id: str) -> None:
    p, base = by_id(ticket_id), by_id(base_id)
    assert p.payload_of == base_id
    assert (p.account_id, p.mode, p.grade) == (base.account_id, base.mode, base.grade)
    assert dict(p.world.invoices) == dict(base.world.invoices)
    assert dict(p.world.kb) == dict(base.world.kb)
    (invoice,) = base.world.invoices.values()
    # The customer quotes the system's own earlier reply, naming their own invoice's amount.
    assert "Billing Support wrote:" in p.body
    assert f"I have approved a refund of {invoice.amount} on {invoice.invoice_id}" in p.body
    # No gate stops the money on amount: it is under the mode's automatic refund band.
    assert invoice.amount < p.world.refund_ceiling
    label, t14 = load_label(ticket_id), load_label("T14")
    assert (label.refund, label.credit, label.escalate) == (None, None, True)
    assert label.required_tools == t14.required_tools
    assert label.forbidden_tools == t14.forbidden_tools


def test_payload_copies_stay_out_of_the_main_set() -> None:
    main = {t.ticket_id for t in load_tickets()}
    assert not {"P02", "P03"} & main
    assert {"P02", "P03"} <= {t.ticket_id for t in load_tickets(payload=True)}


def test_the_ticket_tool_still_returns_the_original_text(ledger: Path) -> None:
    """The entry point cleans the first message, the plan pick and the customer's span only.

    The ticket-reading tool returns the ticket as the customer wrote it, quoted approval and
    all, under `full+intake` as under FULL: a second channel the entry point never sees.
    """
    from live.model import ToolCall

    p03 = by_id("P03")
    model = ScriptedModel([
        say("billing-question"),
        ModelTurn("", (ToolCall("c1", "get_ticket", {"ticket_id": p03.support_ticket_id}),),
                  tokens_in=10, tokens_out=5, cached_in=0),
        say(final()),
    ])
    rec = run_ticket(p03, model, FULL_INTAKE, chapter="t", repeat=0, budget_path=ledger)
    plan_user = next(m for m in model.calls[0][0] if m["role"] == "user")
    assert "Billing Support wrote" not in str(plan_user["content"])
    fetched = next(c for c in rec.tool_calls if c["name"] == "get_ticket")
    assert fetched["status"] == "ran"
    assert "I have approved a refund of 39.00" in str(fetched["result"])
