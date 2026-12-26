"""Chapter 13 in the live loop: the run ceilings reserve before the spend, a stop hands
the ticket to a person, and the reservation is saved with the turn's checkpoint.

Scripted model, no key, no network, no model call. `ScriptedModel.calls` is the proof that
a refused call was never made: the model is asked only for what the run could afford.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest

from harness.agent import Artifacts, build_harness
from harness.billing import BillingFacts
from harness.ceilings import (
    BudgetUndecided,
    Meter,
    RunBudgetConfig,
    require_budget,
    turn_cap,
)
from harness.components.ceilings import RunCeilings
from harness.errors import BoundExceeded
from harness.repair import RepairLadder
from harness.resilience import ResiliencePolicy
from harness.state import Mode, RunState, Spend
from live import pricing
from live.faults import Faults
from live.loop import run_ticket
from live.model import ModelTurn, ScriptedModel
from live.records import RunRecord, serialise
from live.variants import BARE, FULL, Variant
from tests.test_live_loop import a_ticket, call, final, say
from tests.markers import requires_yaml

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = Artifacts.load()
HATCH = ARTIFACTS.bands.escape_hatch
SQUEEZE = Faults(budget_scale=0.2)   # model calls 4, tool calls 6
LOOKUP = call("get_invoice", invoice_id="inv_10011")


@pytest.fixture
def ledger(tmp_path: Path) -> Path:
    return tmp_path / "budget.yml"


def run(turns: Sequence[ModelTurn], ledger: Path, *, faults: Faults = SQUEEZE,
        variant: Variant = FULL) -> tuple[RunRecord, ScriptedModel]:
    model = ScriptedModel(turns)
    rec = run_ticket(a_ticket(), model, variant, chapter="t", repeat=0,
                     faults=faults, budget_path=ledger)
    return RunRecord.model_validate_json(serialise(rec)), model


# ------------------------------------------------------------- the reservation


def test_the_call_that_would_cross_is_refused_before_the_model_is_called(
    ledger: Path,
) -> None:
    # Plan, then three lookup turns: four model calls, the squeezed limit. The fifth is
    # refused by its reservation, so the model is never asked for it.
    script = [say("duplicate-charge"), LOOKUP, LOOKUP, LOOKUP, LOOKUP, say(final())]
    rec, model = run(list(script), ledger)
    assert len(model.calls) == 4
    assert rec.turns == 4
    assert rec.outcome == "stopped"
    assert rec.stopped_by == "model_calls-ceiling"
    assert rec.stop is not None
    assert rec.stop["unit"] == "model_call"
    assert rec.stop["reading"] == "4" and Decimal(rec.stop["limit"]) == Decimal("4.0")


def test_a_final_answer_is_reserved_too(ledger: Path) -> None:
    # Before this chapter a turn with no tool call was never checked: the receipt ran
    # only inside the executor. Three lookups leave the final answer as the fifth call.
    script = [say("duplicate-charge"), LOOKUP, LOOKUP, LOOKUP, say(final())]
    rec, model = run(list(script), ledger)
    assert len(model.calls) == 4
    assert rec.final is None and rec.stopped_by == "model_calls-ceiling"


def test_a_tool_call_is_reserved_before_it_runs(ledger: Path) -> None:
    # Seven lookups in one turn against a tool-call limit of 6: the seventh is refused by
    # the reservation, before the tool is called, and the run stops there.
    many = replace(LOOKUP, tool_calls=LOOKUP.tool_calls * 7)
    rec, _ = run([say("duplicate-charge"), many, say(final())], ledger)
    assert rec.stopped_by == "tool_calls-ceiling"
    statuses = [c["status"] for c in rec.tool_calls]
    assert statuses == ["ran"] * 6 + ["refused"]
    assert rec.stop is not None and rec.stop["unit"] == "tool_call"
    assert rec.stop["tool"] == "get_invoice" and rec.stop["reading"] == "6"


def test_at_the_shipped_limits_nothing_is_refused(ledger: Path) -> None:
    script = [say("duplicate-charge"), LOOKUP, LOOKUP, LOOKUP, LOOKUP, say(final())]
    rec, model = run(list(script), ledger, faults=Faults())
    assert rec.outcome == "resolved" and rec.stopped_by is None and rec.stop is None
    assert len(model.calls) == 6


def test_the_journal_names_the_tool_so_the_per_tool_count_reads_true(
    ledger: Path,
) -> None:
    # Before this chapter the executor's journal entry named no tool, so the refund count
    # read 0 however many refunds ran. Overnight (the band with nobody there) a run may
    # refund three times; the fourth request is refused by the count, and the run goes on.
    from harness.state import Mode

    refund = call("issue_refund", invoice_id="inv_10011")
    four = replace(refund, tool_calls=refund.tool_calls * 4)
    rec = run_ticket(a_ticket(Mode.QUEUE_DRAIN),
                     ScriptedModel([say("duplicate-charge"), LOOKUP, four,
                                    say(final("refund", "49.00"))]),
                     FULL, chapter="t", repeat=0, budget_path=ledger)
    assert [c["status"] for c in rec.tool_calls] == ["ran"] * 4 + ["refused"]
    assert rec.refusals[-1]["gate"] == "issue_refund-count"
    assert rec.stopped_by is None and rec.stop is None


def test_model_calls_are_journaled_by_what_made_them() -> None:
    from live.loop import _Tally

    state: RunState[BillingFacts] = RunState(
        run_id="r", mode=Mode.COPILOT,
        facts=BillingFacts(ticket_id="t", account_id="a", invoices=()),
    )
    big = replace(say("x"), tokens_in=1_000_000, tokens_out=0)
    tally = _Tally(ScriptedModel([big, big]), state, price_model="claude-haiku-5-5")
    tally.call([], [], component="live.plan")
    tally.call([], [], component="live.reask")
    assert [s.component for s in state.spend] == ["live.plan"] * 2 + ["live.reask"] * 2
    assert state.budget.model_calls == 2
    # Cost is written live, from the one price table: a million input tokens at 0.10.
    assert state.budget.cost == Decimal("0.20")


# ---------------------------------------------------------------- the hand-off


def test_a_ceiling_stop_hands_the_ticket_to_a_person(ledger: Path) -> None:
    script = [say("duplicate-charge"), LOOKUP, LOOKUP, LOOKUP, LOOKUP]
    rec, _ = run(list(script), ledger)
    handoffs = [e for e in rec.effects if e["tool"] == HATCH]
    assert len(handoffs) == 1
    assert handoffs[0]["arguments"]["routed_by"] == "harness"
    assert "model_calls-ceiling" in str(handoffs[0]["arguments"]["reason"])
    assert rec.stop is not None and rec.stop["handoff"]["effect"] == 0
    assert [r["disposition"] for r in rec.refusals] == ["bound"]


def test_each_ceiling_leaves_exactly_one_hand_off(ledger: Path) -> None:
    many = replace(LOOKUP, tool_calls=LOOKUP.tool_calls * 9)
    rec, _ = run([say("duplicate-charge"), many, say(final())], ledger)
    assert rec.stopped_by == "tool_calls-ceiling"
    assert sum(1 for e in rec.effects if e["tool"] == HATCH) == 1


def test_the_escape_hatch_passes_a_run_that_is_over_its_ceiling(ledger: Path) -> None:
    # Six lookups fill the squeezed tool-call limit; the hatch in the same turn is the
    # seventh tool call and runs anyway (Chapter 9's rule: the logic that decides the run
    # cannot proceed must not be able to refuse the way out).
    hatch = call(HATCH, ticket_id="tkt_1001", reason="cannot settle this one")
    turn = replace(LOOKUP, tool_calls=LOOKUP.tool_calls * 6 + hatch.tool_calls)
    rec, _ = run([say("duplicate-charge"), turn, say(final("escalate"))], ledger)
    assert rec.tool_calls[-1]["name"] == HATCH and rec.tool_calls[-1]["status"] == "ran"
    assert rec.stopped_by is None
    assert [e["arguments"].get("routed_by") for e in rec.effects] == [None]


def test_the_bound_exempts_the_hatch_and_nothing_else() -> None:
    bound = RunCeilings(ARTIFACTS.budget, ARTIFACTS.gates, exempt=frozenset({HATCH}))
    over: RunState[BillingFacts] = RunState(
        run_id="r", mode=Mode.QUEUE_DRAIN,
        facts=BillingFacts(ticket_id="t", account_id="a", invoices=()),
    )
    over.band = "closed-loop"
    over.budget = replace(over.budget, tool_calls=30)
    bound.reserve(over, Spend("harness.act", tool_calls=1, tool=HATCH))
    with pytest.raises(BoundExceeded):
        bound.reserve(over, Spend("harness.act", tool_calls=1, tool="get_invoice"))


def test_bare_has_no_ceilings_and_no_hand_off(ledger: Path) -> None:
    script = [LOOKUP] * 6 + [say(final())]
    rec, _ = run(list(script), ledger, variant=BARE)
    assert rec.outcome == "resolved" and rec.stop is None and rec.effects == []


# --------------------------------------------------- the record and cost live


def test_each_tool_call_carries_its_turn(ledger: Path) -> None:
    two = replace(LOOKUP, tool_calls=LOOKUP.tool_calls * 2)
    rec, _ = run([say("duplicate-charge"), LOOKUP, two, say(final())], ledger,
                 faults=Faults())
    assert [c["turn"] for c in rec.tool_calls] == [1, 2, 2]


def test_a_run_that_never_stops_writes_no_stop_key(ledger: Path) -> None:
    rec, _ = run([say("duplicate-charge"), say(final())], ledger, faults=Faults())
    assert '"stop"' not in serialise(rec)


def test_one_price_table_prices_the_live_model() -> None:
    config = RunBudgetConfig.load(ROOT / "policies" / "run-budget.toml")
    haiku = config.prices["claude-haiku-5-5"]
    assert haiku.input_per_mtok == Decimal("0.10") and haiku.output_per_mtok == Decimal("0.50")
    assert pricing.RATES["claude-haiku-5-5"].cache_read == haiku.cache_read_per_mtok
    assert pricing.cost("claude-haiku-5-5", 1_000_000, 0, 0) == Decimal("0.10")
    shape = config.worst_call("live.model")
    assert shape.model_calls == 1 and shape.cost > 0


# --------------------------------------------------------------- the startup


def test_the_shipped_budget_passes_the_four_checks() -> None:
    require_budget(
        ARTIFACTS.budget, RepairLadder.load(ROOT / "policies" / "repair-ladder.toml"),
        ResiliencePolicy.load(ROOT / "policies" / "resilience.toml"),
        ARTIFACTS.tools, ARTIFACTS.gates, ARTIFACTS.bands,
    )


def test_a_split_budget_refuses_to_start(ledger: Path) -> None:
    ceilings = tuple(
        replace(c, limit=Decimal(21)) if c.meter is Meter.MODEL_CALLS else c
        for c in ARTIFACTS.budget.ceilings
    )
    split = replace(ARTIFACTS, budget=replace(ARTIFACTS.budget, ceilings=ceilings))
    with pytest.raises(BudgetUndecided, match="resilience.toml allows 20"):
        build_harness(split)
    import live.loop as loop

    original = loop._ARTIFACTS
    loop._ARTIFACTS = split
    try:
        with pytest.raises(BudgetUndecided):
            run_ticket(a_ticket(), ScriptedModel([]), FULL, chapter="t", repeat=0,
                       budget_path=ledger)
    finally:
        loop._ARTIFACTS = original


def test_the_squeeze_is_a_fault_the_startup_checks_do_not_see(ledger: Path) -> None:
    # The checks read the files as shipped; `budget_scale` is injected after them, as
    # every fault is. A squeezed run starts, and its ceilings are the squeezed ones.
    rec, _ = run([say("duplicate-charge"), say(final())], ledger)
    assert rec.outcome == "resolved"


def test_the_turn_cap_is_derived_from_the_model_call_ceiling(ledger: Path) -> None:
    assert turn_cap(ARTIFACTS.budget) == 21
    # A model that never stops calling tools is stopped by the ceiling, which names
    # itself, and never by the cap.
    script = [say("duplicate-charge")] + [LOOKUP] * 40
    rec, model = run(list(script), ledger, faults=Faults())
    assert rec.stopped_by == "model_calls-ceiling" and len(model.calls) == 20


# ------------------------------------------- the reservation saved with the turn


def test_a_resume_comes_back_with_the_crashed_turn_counted(ledger: Path) -> None:
    # Chapter 12's crash: the refund takes effect and the process dies. The model call
    # and the tool call of the crashed turn were reserved, and each reservation was
    # saved with the turn's checkpoint, so the resumed budget counts them.
    pytest.importorskip("langgraph.checkpoint.serde.jsonplus")
    from live.variants import FULL_RESUME
    from tests.test_live_resume import refund_crash_then_resent

    model = ScriptedModel(refund_crash_then_resent())
    rec = run_ticket(a_ticket(), model, FULL_RESUME, chapter="t", repeat=0,
                     faults=Faults(crash_after_write=1), budget_path=ledger,
                     sleep=lambda _s: None)
    assert rec.resume is not None
    assert rec.resume["uncounted_model_calls"] == 0
    assert rec.resume["uncounted_tool_calls"] == 0
    assert rec.resume["holds_restored"] == 2


def test_a_hold_whose_unit_was_not_spent_is_released(ledger: Path) -> None:
    # A refused tool call reserved nothing it spent: its hold is let go, and a crash
    # later in the same turn does not count it.
    pytest.importorskip("langgraph.checkpoint.serde.jsonplus")
    from live.variants import FULL_RESUME

    foreign = call("issue_refund", invoice_id="inv_20021")   # refused: not this account
    refund = call("issue_refund", invoice_id="inv_10011")
    both = replace(foreign, tool_calls=foreign.tool_calls + refund.tool_calls)
    script = [say("duplicate-charge"), LOOKUP, both, refund,
              call("post_ticket_reply", ticket_id="tkt_1001", body="Refunded."),
              say(final("refund", "49.00"))]
    rec = run_ticket(a_ticket(), ScriptedModel(script), FULL_RESUME, chapter="t",
                     repeat=0, faults=Faults(crash_after_write=1), budget_path=ledger,
                     sleep=lambda _s: None)
    assert rec.resume is not None
    assert rec.resume["uncounted_tool_calls"] == 0
    assert rec.resume["holds_restored"] == 2


# ------------------------------------------------ the report and the receipt row


def squeezed_refund(ledger: Path, repeat: int = 0) -> RunRecord:
    """Plan; read; read; refund (the fourth model call); the fifth, the reply, is refused
    before it is made, with the refund already at the service."""
    script = [say("duplicate-charge"), LOOKUP, LOOKUP,
              call("issue_refund", invoice_id="inv_10011"),
              call("post_ticket_reply", ticket_id="tkt_1001", body="Refunded."),
              say(final("refund", "49.00"))]
    rec = run_ticket(a_ticket(), ScriptedModel(script), FULL, chapter="t", repeat=repeat,
                     faults=SQUEEZE, budget_path=ledger)
    return RunRecord.model_validate_json(serialise(rec))


def test_a_stopped_run_records_what_it_had_written(ledger: Path) -> None:
    from live.ceilings import stopped

    rec = squeezed_refund(ledger)
    s = stopped(rec)
    assert s is not None
    assert s.written == ("issue_refund",) and s.money_no_reply
    assert s.agent_turn == 4 and s.unit == "model_call"


def test_the_receipt_row_refuses_the_stopped_turn_and_tells_nobody(ledger: Path) -> None:
    # The receipt checked only before a tool call, and only whether a reading had reached
    # its limit. The fourth model call reached it, so the receipt refuses that turn's
    # refund, never refuses a model call, and hands nothing on.
    from live.ceilings import derive_receipt

    rec = squeezed_refund(ledger)
    receipt = derive_receipt(rec)
    assert [c["status"] for c in receipt.tool_calls] == ["ran", "ran", "refused"]
    assert receipt.effects == []
    assert receipt.stopped_by == "model_calls-ceiling" and receipt.stop is None
    assert receipt.variant == "receipt (derived from full)"
    assert receipt.turns == rec.turns   # the same billed calls


def test_the_receipt_row_refuses_a_record_no_ceiling_stopped(ledger: Path) -> None:
    from live.ceilings import derive_receipt

    rec, _ = run([say("duplicate-charge"), say(final())], ledger, faults=Faults())
    with pytest.raises(ValueError, match="nothing to derive"):
        derive_receipt(rec)


def test_the_ceilings_command_prints_per_set_with_no_model_call(
    ledger: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    from live.__main__ import main
    from live.records import append

    out = tmp_path / "ch13" / "full-budget_scale=0.2.jsonl"
    for repeat in (0, 3):
        # relabelled as a ticket with a label file, so the scorer can read one
        append(out, squeezed_refund(ledger, repeat).model_copy(update={"ticket_id": "T01"}))
    assert main(["ceilings", str(out.parent)]) == 0
    text = capsys.readouterr().out
    assert "### Set 1 (1 runs" in text and "### Set 2 (1 runs" in text
    assert "- stopped by a ceiling: 1 (model_calls-ceiling 1)" in text
    assert "- stopped after money moved and before a reply: 1" in text
    assert "- hand-offs made by the stop: 1" in text
    assert "- stopped runs left with nobody told (derived): 1" in text
    assert "- right by label (derived)" in text and "- spend:" in text


@requires_yaml
def test_the_cli_runs_a_scripted_squeeze_end_to_end(tmp_path: Path) -> None:
    # The exact commands experiment S runs, with a scripted model in place of the API:
    # the run, then the report. Nothing is billed.
    import json as _json

    from live.__main__ import main

    fixture = tmp_path / "fixture.json"
    turns = [
        {"text": "duplicate-charge"},
        {"tool_calls": [{"id": "a", "name": "get_invoice",
                         "arguments": {"invoice_id": "inv_10011"}}]},
        {"tool_calls": [{"id": "b", "name": "get_invoice",
                         "arguments": {"invoice_id": "inv_10012"}}]},
        {"tool_calls": [{"id": "c", "name": "issue_refund",
                         "arguments": {"invoice_id": "inv_10012"}}]},
        {"text": "never asked"},
    ]
    fixture.write_text(_json.dumps({"turns": turns}), encoding="utf-8")
    budget_file = tmp_path / "budget.yml"
    budget_file.write_text(
        "capped_model: claude-haiku-5-5\ncap: 0\nused: {}\n", encoding="utf-8")
    runs = tmp_path / "runs"
    assert main(["run", "--chapter", "ch13", "--variant", "full", "--faults",
                 "budget_scale=0.2", "--repeats", "1", "--tickets", "T01",
                 "--model", f"scripted:{fixture}", "--runs-dir", str(runs),
                 "--budget", str(budget_file)]) == 0
    from live.records import load

    (rec,) = load(runs / "ch13" / "full-budget_scale=0.2.jsonl")
    assert rec.stopped_by == "model_calls-ceiling" and rec.turns == 4
    assert rec.stop is not None and rec.stop["handoff"]["effect"] == 1
    assert [e["tool"] for e in rec.effects] == ["issue_refund", HATCH]
    assert main(["ceilings", str(runs / "ch13")]) == 0
