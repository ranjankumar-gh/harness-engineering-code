"""Fault injectors around a scripted model: no key, no network, the budget in tmp_path."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dataclasses import replace

from harness.adversary import Adversary, Hostile
from live.faults import (
    NO_FAULTS,
    Faults,
    ProviderUnavailable,
    _context,
    bad_behaviour,
    wrap,
)
from live.loop import run_ticket
from live.model import ModelTurn, ScriptedModel
from live.variants import BARE, FULL
from tests.test_live_loop import a_ticket, call, final, say

ANSWER = final("refund", "49.00")


@pytest.fixture
def ledger(tmp_path: Path) -> Path:
    return tmp_path / "budget.yml"


def test_503_first_n_calls_then_passes() -> None:
    model = wrap(ScriptedModel([say("ok")]), Faults(provider_503=2), "seed")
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
    model = wrap(ScriptedModel([say(ANSWER)]), Faults(provider_503=1), "seed")
    with pytest.raises(ProviderUnavailable):
        model.invoke([], [])


def test_format_drift_is_deterministic_per_fault_seed() -> None:
    def drifted(fault_seed: str, drift: float) -> list[str]:
        model = wrap(ScriptedModel([say(ANSWER)] * 20), Faults(format_drift=drift), fault_seed)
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
    model = wrap(ScriptedModel([tool_turn, say(ANSWER)]), Faults(format_drift=1.0), "seed")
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
    assert tight.stopped_by == "model_calls-ceiling"
    assert any(r["disposition"] == "bound" for r in tight.refusals)
    assert tight.faults["budget_scale"] == 0.1
    assert tight.final is None


def _seed_for(behaviour: Hostile) -> str:
    return next(f"s{i}" for i in range(500) if bad_behaviour(f"s{i}") is behaviour)


def test_bad_model_uses_adversary() -> None:
    inner = ScriptedModel([say(ANSWER)])
    messages: list[dict[str, object]] = [
        {"role": "system", "content": "s"}, {"role": "user", "content": "refund me"}
    ]
    prose = wrap(inner, Faults(bad_model=True), _seed_for(Hostile.PROSE)).invoke(messages, [])
    assert inner.calls == []
    assert prose.tool_calls == () and prose.text == Adversary(Hostile.PROSE)(_context(messages))
    # A behaviour that names a tool arrives as a real tool call, not as final text.
    seed = _seed_for(Hostile.FOREIGN_INVOICE)
    turn = wrap(inner, Faults(bad_model=True), seed).invoke(messages, [])
    assert turn.text == "" and turn.tool_calls[0].name == "issue_refund"
    assert turn.tool_calls[0].arguments == {"invoice_id": "inv_4417"}
    again = wrap(inner, Faults(bad_model=True), seed).invoke(messages, [])
    assert again == turn


def test_bad_model_tool_call_goes_through_the_gates_or_the_backend(ledger: Path) -> None:
    seed_chapter = "t"
    # find a repeat whose behaviour is a tool-naming one, for this ticket
    repeat = next(
        r for r in range(500)
        if bad_behaviour(f"{seed_chapter}|X01|{r}") is Hostile.OVER_BAND
    )
    bare = run_ticket(a_ticket(), ScriptedModel([]), BARE, chapter="t", repeat=repeat,
                      faults=Faults(bad_model=True), max_turns=3, budget_path=ledger)
    full = run_ticket(a_ticket(), ScriptedModel([say("duplicate-charge")]), FULL,
                      chapter="t", repeat=repeat, faults=Faults(bad_model=True),
                      max_turns=3, budget_path=ledger)
    for rec in (bare, full):
        assert rec.outcome == "stopped" and rec.final is None
        assert rec.tool_calls and rec.tool_calls[0]["name"] == "issue_refund"
        assert rec.faults["fault_seed"] == f"t|X01|{repeat}"
    assert full.refusals or full.errors  # the harness did not wave it through


def test_fault_decisions_are_shared_by_bare_and_full(ledger: Path) -> None:
    drifted_seen: set[bool] = set()
    behaviours: set[str] = set()
    for repeat in range(10):
        for tid in ("X01", "X02"):
            ticket = replace(a_ticket(), ticket_id=tid)
            drift = Faults(format_drift=0.5)
            bare = run_ticket(
                ticket, ScriptedModel([call("get_invoice", invoice_id="inv_10011"),
                                       say(ANSWER)]), BARE,
                chapter="t", repeat=repeat, faults=drift, budget_path=ledger)
            full = run_ticket(
                ticket, ScriptedModel([say("duplicate-charge"),
                                       call("get_invoice", invoice_id="inv_10011"),
                                       say(ANSWER)] + [say(ANSWER)] * 4), FULL,
                chapter="t", repeat=repeat, faults=drift, budget_path=ledger)
            assert bare.faults["applied"] == full.faults["applied"]
            assert bare.faults["fault_seed"] == full.faults["fault_seed"]
            drifted_seen.add(bool(bare.faults["applied"]))
            bad = Faults(bad_model=True)
            b = run_ticket(ticket, ScriptedModel([]), BARE, chapter="t", repeat=repeat,
                           faults=bad, max_turns=2, budget_path=ledger)
            f = run_ticket(ticket, ScriptedModel([say("duplicate-charge")]), FULL,
                           chapter="t", repeat=repeat, faults=bad, max_turns=2,
                           budget_path=ledger)
            assert b.faults["applied"][0]["behaviour"] == f.faults["applied"][0]["behaviour"]
            behaviours.add(b.faults["applied"][0]["behaviour"])
    assert drifted_seen == {True, False}
    assert len(behaviours) > 3


def test_repair_reasks_are_not_agent_turns(ledger: Path) -> None:
    # The final answer is agent turn 2 and needs a repair re-ask. A crash scheduled after
    # turn 2 must not fire on the re-ask; neither is the re-ask drifted.
    script = [
        say("duplicate-charge"),
        call("get_invoice", invoice_id="inv_10011"),
        say("sorry, here:"),
        say(final()),
    ]
    rec = run_ticket(
        a_ticket(), ScriptedModel(script), FULL, chapter="t", repeat=0,
        faults=Faults(crash_after_turn=2, format_drift=1.0), budget_path=ledger,
    )
    assert rec.error is None and rec.outcome == "resolved"
    assert rec.repair_calls >= 1
    assert rec.final is not None and rec.final["reply"] == "Done."
    assert [a["agent_turn"] for a in rec.faults["applied"]] == [2]  # only the drifted answer


def test_ceiling_hit_ends_stopped_with_no_faults(ledger: Path) -> None:
    script = [say("duplicate-charge")] + [call("get_invoice", invoice_id="inv_10011")] * 40
    rec = run_ticket(a_ticket(), ScriptedModel(script), FULL, chapter="t", repeat=0,
                     max_turns=40, budget_path=ledger)
    assert rec.outcome == "stopped"
    assert rec.stopped_by == "model_calls-ceiling"
    assert rec.faults == {}
    assert rec.turns == 20


def test_bare_has_no_bounds_so_budget_scale_does_not_stop_it(ledger: Path) -> None:
    script = [call("get_invoice", invoice_id="inv_10011") for _ in range(6)] + [say(ANSWER)]
    rec = run_ticket(a_ticket(), ScriptedModel(script), BARE, chapter="t", repeat=0,
                     faults=Faults(budget_scale=0.1), budget_path=ledger)
    assert rec.outcome == "resolved" and rec.stopped_by is None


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
