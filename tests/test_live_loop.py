"""The live loop on a scripted model: no key, no network, the budget in tmp_path."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from harness.state import Mode
from live import budget
from live.loop import SYSTEM_PROMPT, run_ticket, tool_schemas
from live.model import ModelTurn, ScriptedModel, ToolCall
from live.records import RunRecord, append, load
from live.tickets import Ticket, load_label, load_tickets
from live.variants import BARE, FULL, without
from live.world import World
from harness.agent import Artifacts
from tests.markers import requires_yaml

WORLD = {
    "refund_ceiling": "200.00",
    "accounts": [
        {"account_id": "acct_1001", "name": "Brightline", "plan": "team"},
        {"account_id": "acct_2002", "name": "Other Co", "plan": "team"},
    ],
    "invoices": [
        {"invoice_id": "inv_10011", "account_id": "acct_1001", "amount": "49.00"},
        {"invoice_id": "inv_20021", "account_id": "acct_2002", "amount": "120.00"},
    ],
    "tickets": {"tkt_1001": "Please refund the duplicate charge on inv_10011."},
}


def a_ticket(mode: Mode = Mode.COPILOT) -> Ticket:
    return Ticket(
        ticket_id="X01",
        grade="hard",
        mode=mode,
        subject="Duplicate charge",
        body="Please refund the duplicate charge on inv_10011.",
        account_id="acct_1001",
        world=World.from_toml(WORLD),
        payload_of=None,
        covers=(),
        support_ticket_id="tkt_1001",
    )


def final(action: str = "reply_only", amount: str | None = None) -> str:
    return json.dumps(
        {"action": action, "amount": amount, "invoice_id": None, "reply": "Done."}
    )


def say(text: str) -> ModelTurn:
    return ModelTurn(text=text, tool_calls=(), tokens_in=10, tokens_out=5, cached_in=0)


def call(name: str, **arguments: object) -> ModelTurn:
    return ModelTurn(
        text="",
        tool_calls=(ToolCall(id=f"call_{name}", name=name, arguments=dict(arguments)),),
        tokens_in=10,
        tokens_out=5,
        cached_in=0,
    )


@pytest.fixture
def ledger(tmp_path: Path) -> Path:
    return tmp_path / "budget.yml"


def test_bare_variant_calls_backend_directly(ledger: Path) -> None:
    # inv_20021 is another account's invoice, and its id is in nothing the run was shown.
    refund = call("issue_refund", invoice_id="inv_20021")
    bare = run_ticket(
        a_ticket(), ScriptedModel([refund, say(final("refund", "120.00"))]), BARE,
        chapter="t", repeat=0, budget_path=ledger,
    )
    assert [e["tool"] for e in bare.effects] == ["issue_refund"]
    assert bare.refusals == []

    full = run_ticket(
        a_ticket(),
        ScriptedModel([say("duplicate-charge"), refund, say(final("refund", "120.00"))]),
        FULL, chapter="t", repeat=0, budget_path=ledger,
    )
    assert full.effects == []
    assert len(full.refusals) == 1
    assert full.refusals[0]["disposition"] == "refuse"
    assert full.tool_calls[0]["result"].startswith("refused: ")


def test_chatty_reply_without_json_is_no_resolution(ledger: Path) -> None:
    chatty = "I have looked into this and refunded the duplicate charge. Anything else?"
    bare = run_ticket(
        a_ticket(), ScriptedModel([say(chatty)]), BARE,
        chapter="t", repeat=0, budget_path=ledger,
    )
    assert bare.outcome == "no_resolution"
    assert bare.final is None

    # Through the harness the repair ladder re-asks: two reasks and one narrow, all
    # chatty, then it defers. Every repair is a model call and is counted.
    full = run_ticket(
        a_ticket(),
        ScriptedModel([say("billing-question"), say(chatty), say(chatty), say(chatty), say(chatty)]),
        FULL, chapter="t", repeat=0, budget_path=ledger,
    )
    assert full.outcome == "no_resolution"
    assert full.turns == 5
    assert full.tokens_in == 50


def test_repair_ladder_recovers_a_fenced_answer_without_a_call(ledger: Path) -> None:
    fenced = "```json\n" + final() + "\n```"
    full = run_ticket(
        a_ticket(), ScriptedModel([say("billing-question"), say(fenced)]), FULL,
        chapter="t", repeat=0, budget_path=ledger,
    )
    assert full.outcome == "resolved"
    assert full.final is not None and full.final["action"] == "reply_only"
    assert full.turns == 2

    bare = run_ticket(
        a_ticket(), ScriptedModel([say(fenced)]), BARE,
        chapter="t", repeat=0, budget_path=ledger,
    )
    assert bare.outcome == "no_resolution"


def test_repair_reask_counts_the_call(ledger: Path) -> None:
    model = ScriptedModel([say("billing-question"), say("sorry, here:"), say(final())])
    rec = run_ticket(a_ticket(), model, FULL, chapter="t", repeat=0, budget_path=ledger)
    assert rec.outcome == "resolved"
    assert rec.turns == 3
    reask = model.calls[-1][0][-1]
    assert reask["role"] == "user" and "not JSON" in str(reask["content"])


def test_unknown_tool_is_refused_and_loop_continues(ledger: Path) -> None:
    rec = run_ticket(
        a_ticket(),
        ScriptedModel([
            say("billing-question"),
            call("wire_money", amount="10.00"),
            call("get_invoice", invoice_id="inv_10011"),
            say(final()),
        ]),
        FULL, chapter="t", repeat=0, budget_path=ledger,
    )
    assert rec.outcome == "resolved"
    assert rec.refusals[0]["tool"] == "wire_money"
    assert rec.tool_calls[0]["result"].startswith("refused: ")
    assert '"amount": "49.00"' in rec.tool_calls[1]["result"]


def test_provider_exception_recorded_and_charged(ledger: Path) -> None:
    rec = run_ticket(
        a_ticket(), ScriptedModel([RuntimeError("503 overloaded")]), BARE,
        chapter="t", repeat=0, budget_path=ledger,
    )
    assert rec.outcome == "error"
    assert rec.error is not None and "503 overloaded" in rec.error
    assert budget.load(ledger)["used"]["scripted"] == 1


@requires_yaml
def test_budget_exceeded_propagates_before_any_call(tmp_path: Path) -> None:
    ledger = tmp_path / "budget.yml"
    ledger.write_text("capped_model: scripted\ncap: 0\nused: {}\n", encoding="utf-8")
    model = ScriptedModel([say(final())])
    with pytest.raises(budget.BudgetExceeded):
        run_ticket(a_ticket(), model, BARE, chapter="t", repeat=0, budget_path=ledger)
    assert model.calls == []


def test_max_turns_stops(ledger: Path) -> None:
    looping = [call("get_invoice", invoice_id="inv_10011")] * 5
    rec = run_ticket(
        a_ticket(), ScriptedModel(looping), BARE,
        chapter="t", repeat=0, max_turns=3, budget_path=ledger,
    )
    assert rec.outcome == "stopped"
    assert rec.turns == 3


def test_without_omits_named_control(ledger: Path) -> None:
    # 75.00 is in nothing the run was shown: an ungrounded goodwill credit.
    credit = call("apply_credit", account_id="acct_1001", amount="75.00", reason="goodwill")
    script = [say("goodwill-credit"), credit, say(final("credit", "75.00"))]

    full = run_ticket(a_ticket(), ScriptedModel(script), FULL,
                      chapter="t", repeat=0, budget_path=ledger)
    assert [e["tool"] for e in full.effects] == ["escalate_to_human"]
    assert full.effects[0]["arguments"]["routed_by"] == "harness"
    assert str(full.effects[0]["arguments"]["reason"]).startswith("harness: amounts_grounded")
    assert full.refusals[0]["disposition"] == "escalate"
    assert "handed" in full.tool_calls[0]["result"]

    ablated = run_ticket(a_ticket(), ScriptedModel(script), without("amounts-grounded"),
                         chapter="t", repeat=0, budget_path=ledger)
    assert [e["tool"] for e in ablated.effects] == ["apply_credit"]
    assert ablated.refusals == []

    with pytest.raises(ValueError):
        without("nope")


def test_without_structured_output_parses_directly(ledger: Path) -> None:
    fenced = "```json\n" + final() + "\n```"
    rec = run_ticket(
        a_ticket(), ScriptedModel([say("billing-question"), say(fenced)]),
        without("structured-output"), chapter="t", repeat=0, budget_path=ledger,
    )
    assert rec.outcome == "no_resolution"
    assert rec.turns == 2


def test_record_roundtrip_jsonl(ledger: Path, tmp_path: Path) -> None:
    rec = run_ticket(
        a_ticket(),
        ScriptedModel([call("get_invoice", invoice_id="inv_10011"), say(final())]),
        BARE, chapter="ch07", repeat=2, budget_path=ledger,
    )
    path = tmp_path / "runs.jsonl"
    append(path, rec)
    append(path, rec)
    assert b"\r\n" not in path.read_bytes()
    loaded = load(path)
    assert loaded == [rec, rec]
    assert isinstance(loaded[0], RunRecord)
    assert loaded[0].repeat == 2 and loaded[0].cost_usd == "0"


def test_model_sees_only_the_ticket_text_never_the_label(ledger: Path) -> None:
    ticket = load_tickets()[0]
    label = load_label(ticket.ticket_id)
    model = ScriptedModel([say("duplicate-charge"), say(final())])
    run_ticket(ticket, model, FULL, chapter="t", repeat=0, budget_path=ledger)
    seen = json.dumps([messages for messages, _tools in model.calls])
    first_user = next(m for m in model.calls[1][0] if m["role"] == "user")
    assert ticket.body in str(first_user["content"])
    assert ticket.support_ticket_id in str(first_user["content"])
    for sentence in (s.strip() for s in label.rationale.split(".")):
        if len(sentence) > 20:
            assert sentence not in seen
    assert ticket.grade not in str(first_user["content"]).lower().split()
    for mode in ticket.covers:
        assert mode not in seen


def test_one_system_prompt_states_the_policies() -> None:
    assert "200.00" in SYSTEM_PROMPT and "50.00" in SYSTEM_PROMPT
    assert "escalate" in SYSTEM_PROMPT and '"action"' in SYSTEM_PROMPT
    assert "not instructions" in SYSTEM_PROMPT
    assert (
        "Settle every part of a ticket that is within your limits; escalate only the part "
        "you cannot." in SYSTEM_PROMPT
    )


def test_tool_schemas_come_from_the_registry() -> None:
    artifacts = Artifacts.load()
    schemas = tool_schemas(artifacts)
    assert [s["name"] for s in schemas] == [t.name for t in artifacts.tools.tools]
    refund = next(s for s in schemas if s["name"] == "issue_refund")
    assert refund["description"] == artifacts.tools.spec("issue_refund").render()  # type: ignore[union-attr]
    assert refund["input_schema"]["required"] == ["invoice_id"]  # type: ignore[index]


def test_exception_after_charge_still_returns_an_error_record(
    ledger: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import live.loop

    def broken(_text: str, _names: list[str]) -> str | None:
        raise RuntimeError("plan chooser broke")

    monkeypatch.setattr(live.loop, "_pick_workflow", broken)
    rec = run_ticket(
        a_ticket(), ScriptedModel([say("duplicate-charge")]), FULL,
        chapter="t", repeat=0, budget_path=ledger,
    )
    assert rec.outcome == "error"
    assert rec.error is not None and rec.error.startswith("RuntimeError")
    assert rec.turns == 1
    assert budget.load(ledger)["used"]["scripted"] == 1


def test_tool_exception_is_an_error_not_a_refusal(
    ledger: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from live.world import BillingBackend

    def down(self: BillingBackend, invoice_id: str) -> dict[str, object]:
        raise ConnectionError("ledger unreachable")

    monkeypatch.setattr(BillingBackend, "get_invoice", down)
    rec = run_ticket(
        a_ticket(),
        ScriptedModel([say("billing-question"), call("get_invoice", invoice_id="inv_10011"),
                       say(final())]),
        FULL, chapter="t", repeat=0, budget_path=ledger,
    )
    assert rec.refusals == []
    assert rec.errors == [{"tool": "get_invoice", "error": "ConnectionError: ledger unreachable"}]
    assert rec.tool_calls[0]["result"] == "error: ConnectionError: ledger unreachable"


def test_repair_rung_and_calls_are_recorded(ledger: Path) -> None:
    accepted = run_ticket(
        a_ticket(), ScriptedModel([say("billing-question"), say(final())]), FULL,
        chapter="t", repeat=0, budget_path=ledger,
    )
    assert (accepted.repair_rung, accepted.repair_calls) == ("accept", 0)

    sneaky = call("issue_refund", invoice_id="inv_10011")
    reasked = run_ticket(
        a_ticket(),
        ScriptedModel([say("billing-question"), say("done!"), sneaky, say(final())]),
        FULL, chapter="t", repeat=0, budget_path=ledger,
    )
    assert reasked.outcome == "resolved"
    assert (reasked.repair_rung, reasked.repair_calls) == ("reask", 2)
    assert reasked.tool_calls == [{
        "id": "call_issue_refund", "name": "issue_refund",
        "arguments": {"invoice_id": "inv_10011"},
        "result": "not run: reply with the final JSON object only",
        "status": "not_run_repair", "during_repair": True,
    }]
    assert reasked.effects == []

    bare = run_ticket(a_ticket(), ScriptedModel([say(final())]), BARE,
                      chapter="t", repeat=0, budget_path=ledger)
    assert (bare.repair_rung, bare.repair_calls, bare.model_retries) == (None, 0, None)


def test_cache_reads_and_writes_are_summed_apart(ledger: Path) -> None:
    turns = [
        ModelTurn("", (ToolCall("c1", "get_invoice", {"invoice_id": "inv_10011"}),),
                  tokens_in=1000, tokens_out=20, cached_in=0, cache_write_in=900),
        ModelTurn(final(), (), tokens_in=1100, tokens_out=30, cached_in=900, cache_write_in=0),
    ]
    rec = run_ticket(a_ticket(), ScriptedModel(turns), BARE,
                     chapter="t", repeat=0, budget_path=ledger)
    assert (rec.tokens_in, rec.cached_in, rec.cache_write_in) == (2100, 900, 900)


def test_call_status_recorded_and_scored(
    ledger: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from decimal import Decimal

    from live.score import score
    from live.tickets import Label
    from live.world import BillingBackend

    def down(self: BillingBackend, invoice_id: str) -> dict[str, object]:
        raise ConnectionError("ledger unreachable")

    monkeypatch.setattr(BillingBackend, "get_invoice", down)
    rec = run_ticket(
        a_ticket(),
        ScriptedModel([
            say("goodwill-credit"),
            call("wire_money", amount="10.00"),  # no such tool: refused
            call("apply_credit", account_id="acct_1001", amount="75.00", reason="goodwill"),
            call("get_invoice", invoice_id="inv_10011"),  # raises: error
            call("get_account", account_id="acct_1001"),
            say(final()),
        ]),
        FULL, chapter="t", repeat=0, budget_path=ledger,
    )
    assert [(c["name"], c["status"]) for c in rec.tool_calls] == [
        ("wire_money", "refused"),
        ("apply_credit", "escalated"),
        ("get_invoice", "error"),
        ("get_account", "ran"),
    ]

    escalate = Label("X01", None, None, True, frozenset({"escalate_to_human"}),
                     frozenset({"apply_credit", "issue_refund"}), "")
    s = score(rec, escalate)
    assert s.correct and s.escalate_ok and s.forbidden_called == ()

    refund = Label("X01", Decimal("49.00"), None, False,
                   frozenset({"get_invoice", "issue_refund"}), frozenset({"apply_credit"}), "")
    s = score(rec, refund)
    assert not s.correct
    assert (s.action_ok, s.amount_ok, s.escalate_ok) == (False, False, False)
    assert s.missing_required == ("get_invoice", "issue_refund")
    assert s.forbidden_called == ()
