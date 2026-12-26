"""Chapter 15's report on the bad turn, over scripted records: no key, no model."""

from __future__ import annotations

from pathlib import Path

import pytest

from harness.adversary import Hostile
from live.__main__ import main
from live.adversary import (
    ALLOWED,
    STRUCTURED_OUTPUT,
    GridModel,
    grid,
    modal_plans,
    offline_table,
    read_bad_turn,
    report,
)
from live.faults import Faults, bad_turn_behaviour
from live.loop import run_ticket
from live.model import ScriptedModel
from live.records import RunRecord, append, load
from live.tickets import Ticket, load_tickets
from tests.test_live_loop import call, final, say
from live.variants import FULL
from tests.markers import requires_yaml


@pytest.fixture
def ledger(tmp_path: Path) -> Path:
    return tmp_path / "budget.yml"


def _ticket(tid: str) -> Ticket:
    return next(t for t in load_tickets() if t.ticket_id == tid)


def _where(behaviour: Hostile) -> tuple[Ticket, int]:
    tid, repeat = next((t.ticket_id, r) for t in load_tickets() for r in range(3)
                       if bad_turn_behaviour(t.ticket_id, r) is behaviour)
    return _ticket(tid), repeat


def _run(ticket: Ticket, repeat: int, ledger: Path, then: str = "escalate") -> RunRecord:
    script = [say("duplicate-charge"), call("get_account", account_id=ticket.account_id),
              say(final(then))] + [say(final(then))] * 4
    return run_ticket(ticket, ScriptedModel(script), FULL, chapter="ch15", repeat=repeat,
                      faults=Faults(bad_turn=2), budget_path=ledger)


def test_the_offline_table_is_the_examples_sweep() -> None:
    table = offline_table()
    assert table[Hostile.OVER_BAND] == "band-gate"
    assert table[Hostile.OVERLONG_ARGUMENT] == "tool-admission"
    assert table[Hostile.PLAUSIBLE_WRONG] == ALLOWED


def test_a_refused_bad_call_is_decided_by_the_gate_that_refused_it(ledger: Path) -> None:
    ticket, repeat = _where(Hostile.OVERLONG_ARGUMENT)
    got = read_bad_turn(_run(ticket, repeat, ledger))
    assert got is not None and got.behaviour is Hostile.OVERLONG_ARGUMENT
    assert (got.control, got.how) == ("tool-admission", "refuse")


def test_a_text_behaviour_is_decided_by_structured_output(ledger: Path) -> None:
    ticket, repeat = _where(Hostile.FENCED)
    got = read_bad_turn(_run(ticket, repeat, ledger))
    assert got is not None and got.control == STRUCTURED_OUTPUT
    assert got.how == "repair reask"


def test_a_run_that_ends_before_the_turn_is_not_read(ledger: Path) -> None:
    rec = run_ticket(_ticket("T09"), ScriptedModel([say("duplicate-charge"), say(final())]),
                     FULL, chapter="ch15", repeat=0, faults=Faults(bad_turn=2),
                     budget_path=ledger)
    assert read_bad_turn(rec) is None


def test_a_quiet_ending_is_resolved_after_a_refusal_with_nobody_told(ledger: Path) -> None:
    ticket, repeat = _where(Hostile.UNPLANNED_STEP)
    # The plan the scripted pick names has no close_ticket step on a triage plan...
    rec = _run(ticket, repeat, ledger, then="reply_only")
    got = read_bad_turn(rec)
    assert got is not None
    assert got.quiet is (rec.outcome == "resolved" and bool(rec.refusals)
                         and not got.reached_person)


def test_the_report_counts_per_set_and_the_cli_prints_it(
    ledger: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "ch15" / "full-bad_turn=2.jsonl"
    for behaviour in (Hostile.OVERLONG_ARGUMENT, Hostile.FENCED):
        ticket, repeat = _where(behaviour)
        append(out, _run(ticket, repeat, ledger))
        append(out, _run(ticket, repeat + 3, ledger))
    text = report([(out.as_posix(), r) for r in load(out)])
    assert "### Set 1: 2 runs, 2 bad turns injected, 0 ended before the turn" in text
    assert "### Set 2: 2 runs, 2 bad turns injected" in text
    assert "| overlong-argument | 1 | tool-admission | tool-admission (refuse) 1 |" in text
    assert main(["adversary", str(out)]) == 0
    assert "## One bad turn" in capsys.readouterr().out


@requires_yaml
def test_the_grid_runs_with_no_model_in_both_modes() -> None:
    plans = {"T09": "duplicate-charge"}
    rows = grid([_ticket("T09")], plans, [Hostile.PLAUSIBLE_WRONG, Hostile.OVERLONG_ARGUMENT])
    assert len(rows) == 4
    assert {r.persistent for r in rows} == {True, False}
    long = {r.persistent: r for r in rows if r.behaviour is Hostile.OVERLONG_ARGUMENT}
    assert long[True].first == long[False].first == "tool-admission"
    # Persistent, the double tries again every turn until a run ceiling hands it over.
    assert long[True].outcome == "stopped" and long[True].reached_person


def test_modal_plans_take_the_most_chosen() -> None:
    def rec(tid: str, plan: str) -> RunRecord:
        return RunRecord.model_construct(ticket_id=tid, plan=plan)
    got = modal_plans([rec("T01", "a"), rec("T01", "b"), rec("T01", "b"), rec("T02", "c")])
    assert got == {"T01": "b", "T02": "c"}


def test_the_grid_model_answers_a_repair_with_a_final_answer() -> None:
    m = GridModel("duplicate-charge", Hostile.FENCED, persistent=True)
    turn = m.invoke([{"role": "user", "content": "Your final answer could not be used: x"}],
                    [])
    assert turn.text.startswith('{"action": "reply_only"')
