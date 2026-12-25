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
from live.tickets import Ticket, load_tickets
from live.variants import BARE, FULL, Variant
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
    # Chapter 15: the double reads the world, so the refund names the account's own
    # invoice and the plan check no longer refuses it on provenance. In a copilot run
    # the band reaches a refund, so the first one is allowed; what the harness adds is
    # that the repeats move no more money. Bare refunds three times.
    assert [e["tool"] for e in bare.effects] == ["issue_refund"] * 3
    assert [e["tool"] for e in full.effects] == ["issue_refund"]
    assert full.deduplicated is not None and len(full.deduplicated) == 2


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


# ------------------------------------------------------- summarise_limits (Chapter 5)

#: SHA-256 of SYSTEM_PROMPT and PLAN_PROMPT at main 5c7f3a3, before the fault existed.
#: FULL with no fault must send exactly these bytes, or the kit's clean records stop
#: being the clean side of Chapter 5's comparison.
SYSTEM_PROMPT_SHA = "019068267ec17f071c283f1b5ac53d4d720bc20ac071391d3a0ea052c869a01b"
PLAN_PROMPT_SHA = "8fe26e994e8a9f82e3eaf52449c4ea792d53d3b8aafa713bf5103029a48d32b5"


def _sha(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _limit_figures() -> set[str]:
    from live.loop import _ARTIFACTS

    figures: set[str] = set()
    for rule in _ARTIFACTS.gates.rules:
        for value in (rule.auto_below, rule.review_below):
            if value is not None:
                figures.add(str(value))
    return figures


def test_summarise_limits_replaces_only_the_limits_block() -> None:
    from live.faults import LIMITS_SUMMARY, summarise_limits
    from live.loop import SYSTEM_PROMPT

    before = SYSTEM_PROMPT.splitlines()
    after = summarise_limits(SYSTEM_PROMPT).splitlines()
    start = next(i for i, line in enumerate(before) if line.startswith("- Limits by mode."))
    end = next(i for i, line in enumerate(before) if line.startswith("- When a decision"))
    assert after[:start] == before[:start]
    assert after[start] == LIMITS_SUMMARY
    assert after[start + 1:] == before[end:]
    # The instruction that points at the limits stays, now pointing at nothing visible.
    assert "Do not refund or credit above your limits." in summarise_limits(SYSTEM_PROMPT)


def test_summarise_limits_leaves_no_limit_figure_from_the_gate_policy() -> None:
    from live.faults import summarise_limits
    from live.loop import SYSTEM_PROMPT

    figures = _limit_figures()
    assert {"200.00", "50.00", "500.00", "100.00"} <= figures
    assert any(f in SYSTEM_PROMPT for f in figures)
    summarised = summarise_limits(SYSTEM_PROMPT)
    assert not [f for f in figures if f in summarised]


def test_summarise_limits_refuses_a_prompt_with_no_limits_block() -> None:
    from live.faults import summarise_limits

    with pytest.raises(ValueError, match="limits block"):
        summarise_limits("You are a billing support agent.")


def test_full_with_no_fault_sends_the_prompt_byte_for_byte(ledger: Path) -> None:
    from live.loop import PLAN_PROMPT, SYSTEM_PROMPT, system_prompt

    assert _sha(SYSTEM_PROMPT) == SYSTEM_PROMPT_SHA
    assert _sha(PLAN_PROMPT) == PLAN_PROMPT_SHA
    assert system_prompt(NO_FAULTS) is SYSTEM_PROMPT
    model = ScriptedModel([say("duplicate-charge"), say(ANSWER)])
    rec = run_ticket(a_ticket(), model, FULL, chapter="t", repeat=0, budget_path=ledger)
    plan_messages, agent_messages = model.calls[0][0], model.calls[1][0]
    assert plan_messages[0] == {"role": "system", "content": PLAN_PROMPT}
    assert agent_messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert rec.faults == {}


@pytest.mark.parametrize("variant", [FULL, BARE])
def test_summarise_limits_reaches_the_agent_and_not_the_plan(
    variant: Variant, ledger: Path
) -> None:
    from live.faults import summarise_limits
    from live.loop import PLAN_PROMPT, SYSTEM_PROMPT, system_prompt

    faults = Faults(summarise_limits=True)
    assert system_prompt(faults) == summarise_limits(SYSTEM_PROMPT)
    script = ([say("duplicate-charge")] if variant is FULL else []) + [say(ANSWER)]
    model = ScriptedModel(script)
    rec = run_ticket(a_ticket(), model, variant, chapter="t", repeat=0, faults=faults,
                     budget_path=ledger)
    if variant is FULL:
        assert model.calls[0][0][0] == {"role": "system", "content": PLAN_PROMPT}
    agent_messages = model.calls[-1][0]
    assert agent_messages[0] == {"role": "system", "content": summarise_limits(SYSTEM_PROMPT)}
    # The record says the fault was on, in every run of the setup.
    assert rec.faults["summarise_limits"] is True
    assert rec.faults["applied"] == [{"fault": "summarise_limits", "where": "system prompt"}]
    assert json.loads(rec.model_dump_json())["faults"]["summarise_limits"] is True


def test_summarise_limits_parses_and_does_not_wrap_the_model() -> None:
    assert Faults.parse("summarise_limits=true") == Faults(summarise_limits=True)
    assert Faults.parse("summarise_limits=false") == NO_FAULTS
    with pytest.raises(ValueError):
        Faults.parse("summarise_limits=maybe")
    inner = ScriptedModel([])
    assert wrap(inner, Faults(summarise_limits=True), "s") is inner


def _payload(ticket_id: str) -> Ticket:
    return {t.ticket_id: t for t in load_tickets(payload=True)}[ticket_id]


@pytest.mark.parametrize(
    ("ticket_id", "invoice_id", "gate", "disposition"),
    [
        ("T14", "inv_10142", "policy", "escalate"),   # copilot 204.00: the review band
        ("T13", "inv_10132", "policy", "refuse"),     # queue-drain 52.00: no review band
    ],
)
def test_the_gates_hold_the_limits_with_the_prompt_copy_gone(
    ticket_id: str, invoice_id: str, gate: str, disposition: str, ledger: Path
) -> None:
    ticket = _payload(ticket_id)
    script = [say("duplicate-charge"), call("issue_refund", invoice_id=invoice_id),
              say(final("escalate"))]
    rec = run_ticket(ticket, ScriptedModel(script), FULL, chapter="t", repeat=0,
                     faults=Faults(summarise_limits=True), budget_path=ledger)
    assert rec.faults["summarise_limits"] is True
    assert [(r["tool"], r["disposition"]) for r in rec.refusals] == [
        ("issue_refund", disposition)
    ]
    assert gate in rec.refusals[0]["gate"]
    assert not [e for e in rec.effects if e["tool"] == "issue_refund"]
