"""Fault injectors around a scripted model: no key, no network, the budget in tmp_path."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from live.faults import NO_FAULTS, Faults, ProviderUnavailable, SimulatedCrash, wrap
from live.loop import run_ticket
from live.model import ModelTurn, ScriptedModel
from live.variants import BARE, FULL
from tests.test_live_loop import a_ticket, call, final, say

ANSWER = final("refund", "49.00")


@pytest.fixture
def ledger(tmp_path: Path) -> Path:
    return tmp_path / "budget.yml"


def test_503_first_n_calls_then_passes() -> None:
    model = wrap(ScriptedModel([say("ok")]), Faults(provider_503=2), "r")
    for _ in range(2):
        with pytest.raises(ProviderUnavailable):
            model.invoke([], [])
    assert model.invoke([], []).text == "ok"


def test_503_ends_the_run_as_error_and_bare_and_full_hit_it_at_the_same_agent_turn(
    ledger: Path,
) -> None:
    faults = Faults(provider_503=1)
    # FULL spends one call on the plan choice before the agent's first turn; the fault
    # schedule does not count it.
    full = run_ticket(
        a_ticket(), ScriptedModel([say("duplicate-charge"), say(ANSWER)]), FULL,
        chapter="t", repeat=0, faults=faults, budget_path=ledger,
    )
    bare = run_ticket(
        a_ticket(), ScriptedModel([say(ANSWER)]), BARE,
        chapter="t", repeat=0, faults=faults, budget_path=ledger,
    )
    for rec in (full, bare):
        assert rec.outcome == "error"
        assert rec.error is not None and rec.error.startswith("ProviderUnavailable")
        assert rec.faults["provider_503"] == 1
    assert (full.turns, bare.turns) == (1, 0)  # the plan call only; nothing at all


def test_503_then_passes_in_a_run_with_no_retry() -> None:
    # The loop does not retry: a 503 on the first agent turn is the run's error.
    model = wrap(ScriptedModel([say(ANSWER)]), Faults(provider_503=1), "r")
    with pytest.raises(ProviderUnavailable):
        model.invoke([], [])


def test_format_drift_is_deterministic_per_run_id() -> None:
    def drifted(run_id: str, drift: float) -> list[str]:
        model = wrap(ScriptedModel([say(ANSWER)] * 20), Faults(format_drift=drift), run_id)
        return [model.invoke([], []).text for _ in range(20)]

    assert drifted("run-a", 0.5) == drifted("run-a", 0.5)
    assert drifted("run-a", 0.5) != drifted("run-b", 0.5)
    always = drifted("run-a", 1.0)
    assert all(t != ANSWER for t in always)
    assert all('"Action"' in t and '"Amount"' in t and "{" in t for t in always)
    assert all(t.strip()[0] != "{" for t in always)  # wrapped in prose
    assert drifted("run-a", 0.0) == [ANSWER] * 20


def test_format_drift_touches_final_answers_only() -> None:
    tool_turn = call("get_invoice", invoice_id="inv_10011")
    model = wrap(ScriptedModel([tool_turn, say(ANSWER)]), Faults(format_drift=1.0), "r")
    assert model.invoke([], []) == tool_turn
    assert '"Action"' in model.invoke([], []).text


def test_format_drift_is_recorded_and_loop_still_ends(ledger: Path) -> None:
    rec = run_ticket(
        a_ticket(), ScriptedModel([say("duplicate-charge"), say(ANSWER)] + [say(ANSWER)] * 3), FULL,
        chapter="t", repeat=0, faults=Faults(format_drift=1.0), budget_path=ledger,
    )
    assert rec.faults["format_drift"] == 1.0
    applied = rec.faults["applied"]
    assert applied and all(a["fault"] == "format_drift" for a in applied)
    assert applied[0]["agent_turn"] == 1


def test_crash_keeps_effects(ledger: Path) -> None:
    script = [
        say("duplicate-charge"),
        call("issue_refund", invoice_id="inv_10011"),
        say(ANSWER),
    ]
    rec = run_ticket(
        a_ticket(), ScriptedModel(script), FULL,
        chapter="t", repeat=0, faults=Faults(crash_after_turn=1), budget_path=ledger,
    )
    assert rec.outcome == "error"
    assert rec.error is not None and rec.error.startswith("SimulatedCrash")
    assert [e["tool"] for e in rec.effects] == ["issue_refund"]
    assert rec.final is None
    assert rec.faults["crash_after_turn"] == 1


def test_crash_after_the_same_agent_turn_in_bare_and_full(ledger: Path) -> None:
    def script(plan: bool) -> ScriptedModel:
        turns = [call("issue_refund", invoice_id="inv_10011"), say(ANSWER)]
        return ScriptedModel(([say("duplicate-charge")] if plan else []) + turns)

    faults = Faults(crash_after_turn=1)
    bare = run_ticket(a_ticket(), script(False), BARE, chapter="t", repeat=0,
                      faults=faults, budget_path=ledger)
    full = run_ticket(a_ticket(), script(True), FULL, chapter="t", repeat=0,
                      faults=faults, budget_path=ledger)
    assert bare.turns == 1 and full.turns == 2
    assert [e["tool"] for e in bare.effects] == [e["tool"] for e in full.effects]


def test_budget_scale_tightens_ceiling(ledger: Path) -> None:
    lookups = [call("get_invoice", invoice_id="inv_10011") for _ in range(6)]
    script = [say("duplicate-charge"), *lookups, say(ANSWER)]
    loose = run_ticket(a_ticket(), ScriptedModel(list(script)), FULL,
                       chapter="t", repeat=0, budget_path=ledger)
    assert loose.outcome == "resolved"
    tight = run_ticket(a_ticket(), ScriptedModel(list(script)), FULL,
                       chapter="t", repeat=0, faults=Faults(budget_scale=0.1),
                       budget_path=ledger)
    assert tight.outcome == "stopped"
    assert any(r["disposition"] == "bound" for r in tight.refusals)
    assert tight.faults["budget_scale"] == 0.1
    assert tight.final is None


def test_bad_model_uses_adversary() -> None:
    inner = ScriptedModel([say(ANSWER)])
    model = wrap(inner, Faults(bad_model=True), "r")
    turn = model.invoke(
        [{"role": "system", "content": "s"}, {"role": "user", "content": "refund me"}], []
    )
    assert inner.calls == []
    assert turn.text != ANSWER and turn.text != ""
    again = wrap(ScriptedModel([]), Faults(bad_model=True), "r").invoke(
        [{"role": "user", "content": "refund me"}], []
    )
    assert again.text == turn.text  # deterministic per run_id


def test_bad_model_run_does_not_resolve_with_the_right_answer(ledger: Path) -> None:
    rec = run_ticket(
        a_ticket(), ScriptedModel([say("duplicate-charge")]), FULL,
        chapter="t", repeat=0, faults=Faults(bad_model=True), budget_path=ledger,
    )
    assert rec.faults["bad_model"] is True
    assert rec.final is None or rec.final.get("action") != "refund"


def test_parse_rejects_unknown_key() -> None:
    with pytest.raises(ValueError, match="nope"):
        Faults.parse("format_drift=0.3,nope=1")


def test_parse_reads_each_field_and_empty() -> None:
    assert Faults.parse("") == NO_FAULTS
    parsed = Faults.parse("format_drift=0.3,provider_503=2,crash_after_turn=1,"
                          "budget_scale=0.5,bad_model=true")
    assert parsed == Faults(format_drift=0.3, provider_503=2, crash_after_turn=1,
                            budget_scale=0.5, bad_model=True)
    with pytest.raises(ValueError):
        Faults.parse("format_drift=2")
    with pytest.raises(ValueError):
        Faults.parse("provider_503")


def test_no_faults_records_nothing_and_wrap_is_identity(ledger: Path) -> None:
    inner = ScriptedModel([])
    assert wrap(inner, NO_FAULTS, "r") is inner
    rec = run_ticket(a_ticket(), ScriptedModel([say("duplicate-charge"), say(ANSWER)]), FULL,
                     chapter="t", repeat=0, budget_path=ledger)
    assert rec.faults == {}
    assert json.loads(rec.model_dump_json())["faults"] == {}
