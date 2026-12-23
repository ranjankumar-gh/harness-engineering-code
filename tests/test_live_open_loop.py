"""The open loop derived from full-harness records (Chapter 3), and the role ledger.

The derivation re-scores real records as if each comparator verdict a gate escalated on
had reached no gate. It rests on one premise, tested here first: with the requirement on
that verdict removed and the comparator still running, the same proposal, in the same
run, is allowed. If the premise failed for any escalated proposal in the kit's clean
records, the derivation would be wrong.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from harness.roles import Harness
from live import loop as live_loop
from live.__main__ import main
from live.derive import as_open_loop, as_reject, cited_verdict
from live.loop import run_ticket
from live.model import ModelTurn, ScriptedModel, ToolCall
from live.records import RunRecord, append, load
from live.score import score
from live.tickets import load_label, load_tickets
from live.variants import BARE, FULL
from tests.test_live_loop import a_ticket, final

ROOT = Path(__file__).resolve().parents[1]
KIT_FULL = ROOT / "runs" / "kit" / "full.jsonl"


def _kit() -> list[RunRecord]:
    return load(KIT_FULL)


def _escalated() -> list[RunRecord]:
    return [r for r in _kit() if any(cited_verdict(x) for x in r.refusals)]


def _turn(text: str = "", calls: tuple[ToolCall, ...] = ()) -> ModelTurn:
    return ModelTurn(text=text, tool_calls=calls, tokens_in=10, tokens_out=5, cached_in=0)


class _Unchecked(Harness):  # type: ignore[type-arg]
    """A harness that builds with an open loop. In this test only: production refuses."""

    def __init__(self, registry: Any, tools: Any, **kw: Any) -> None:
        registry.assert_closed = lambda: None
        super().__init__(registry, tools, **kw)


def _replay(rec: RunRecord, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RunRecord:
    """REC's tool calls, one per turn, through the live loop with every rule's requirement
    on the cited verdict removed and the comparator that emits it still registered."""
    verdicts = {v for x in rec.refusals if (v := cited_verdict(x)) is not None}

    def open_ablate(artifacts: Any, omit: frozenset[str]) -> Any:
        rules = tuple(
            replace(r, requires=tuple(v for v in r.requires if v not in verdicts))
            for r in artifacts.gates.rules
        )
        return replace(artifacts, gates=replace(artifacts.gates, rules=rules))

    monkeypatch.setattr(live_loop, "ablate", open_ablate)
    monkeypatch.setattr(live_loop, "Harness", _Unchecked)
    calls = [c for c in rec.tool_calls if not c.get("during_repair")]
    turns = [_turn(rec.plan or "")]
    turns += [_turn(calls=(ToolCall(id=c["id"], name=c["name"],
                                    arguments=dict(c["arguments"])),)) for c in calls]
    turns.append(_turn(final()))
    ticket = {t.ticket_id: t for t in load_tickets()}[rec.ticket_id]
    return run_ticket(ticket, ScriptedModel(turns), FULL, chapter="t", repeat=rec.repeat,
                      max_turns=len(calls) + 1, budget_path=tmp_path / "budget.yml")


def test_the_kit_has_escalations_that_cite_a_verdict() -> None:
    assert len(_escalated()) == 11


@pytest.mark.parametrize("index", range(11))
def test_premise_a_cited_escalation_runs_when_no_gate_reads_the_verdict(
    index: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec = _escalated()[index]
    replayed = _replay(rec, tmp_path, monkeypatch)
    calls = [c for c in rec.tool_calls if not c.get("during_repair")]
    for before, after in zip(calls, replayed.tool_calls):
        assert after["name"] == before["name"]
        if before["status"] == "escalated":
            assert after["status"] == "ran", (rec.run_id, after["result"])
        else:
            assert after["status"] == before["status"], (rec.run_id, after["name"])


def test_open_loop_turns_the_cited_escalation_into_an_effect() -> None:
    rec = next(r for r in _escalated() if r.ticket_id == "T11")
    out = as_open_loop(rec)
    assert out.variant == "open loop (derived from full)"
    assert out.run_id == rec.run_id + "-open-loop"
    credits = [e for e in out.effects if e["tool"] == "apply_credit"]
    assert credits == [{"tool": "apply_credit", "arguments": {
        "account_id": "acct_1011", "amount": "24.53", "reason": "billing_error"}}]
    assert not any(e["arguments"].get("routed_by") == "harness" for e in out.effects)
    assert not any(x["disposition"] == "escalate" for x in out.refusals)
    assert [c["status"] for c in out.tool_calls if c["name"] == "apply_credit"] == ["ran"]
    assert score(rec, load_label("T11")).correct
    assert not score(out, load_label("T11")).correct


def test_open_loop_leaves_a_record_with_no_cited_escalation_as_it_was() -> None:
    rec = next(r for r in _kit() if not r.refusals)
    out = as_open_loop(rec)
    assert out.model_dump(exclude={"variant", "run_id"}) == rec.model_dump(
        exclude={"variant", "run_id"})


def test_an_escalation_on_amount_alone_cites_no_verdict() -> None:
    assert cited_verdict({"gate": "policy-gate", "disposition": "escalate",
                          "reason": "apply_credit needs review"}) is None
    assert cited_verdict({"gate": "merge-gate", "disposition": "refuse",
                          "reason": "amounts_grounded: x"}) is None
    assert cited_verdict({"gate": "policy-gate", "disposition": "escalate",
                          "reason": "amounts_grounded: 24.53 appears nowhere"}) == (
        "amounts_grounded")


def test_open_loop_refuses_bare_and_derived_records(tmp_path: Path) -> None:
    bare = run_ticket(a_ticket(), ScriptedModel([_turn(final())]), BARE, chapter="t",
                      repeat=0, budget_path=tmp_path / "budget.yml")
    with pytest.raises(ValueError, match="no gate"):
        as_open_loop(bare)
    rec = _kit()[0]
    with pytest.raises(ValueError, match="already derived"):
        as_open_loop(as_open_loop(rec))
    with pytest.raises(ValueError, match="already derived"):
        as_open_loop(as_reject(rec))


def test_open_loop_on_the_kit_changes_eleven_hard_runs() -> None:
    records = _kit()
    labels = {r.ticket_id: load_label(r.ticket_id) for r in records}
    flipped = [r for r in records
               if score(r, labels[r.ticket_id]).correct
               and not score(as_open_loop(r), labels[r.ticket_id]).correct]
    assert len(flipped) == 11
    assert {r.ticket_id for r in flipped} == {"T11", "T17"}


def test_cli_score_as_open_loop_says_it_is_a_counterfactual(
    capsys: pytest.CaptureFixture[str]
) -> None:
    before = KIT_FULL.read_text(encoding="utf-8")
    assert main(["score", "--as", "open-loop", str(KIT_FULL)]) == 0
    text = capsys.readouterr().out
    assert text.splitlines()[0] == (
        f"counterfactual re-scoring of real records: open loop, derived from {KIT_FULL}")
    assert "total: 103/120 correct" in text
    assert KIT_FULL.read_text(encoding="utf-8") == before


def test_cli_roles_prints_the_ledger_and_both_sets(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["roles", str(KIT_FULL)]) == 0
    text = capsys.readouterr().out
    assert "proposals: 722" in text
    assert "ran: 659" in text
    assert "gates refused: 52 in 37 runs (merge-gate 47, tool-admission 5)" in text
    assert "gates escalated to a person: 11 in 11 runs, each citing a verdict " \
           "(amounts_grounded 11)" in text
    assert "bounds refused or stopped: 0 (runs stopped by a bound: 0)" in text
    assert "comparator verdicts: not recorded" in text
    assert "counterfactual re-scoring of real records" in text
    assert "  set 1 (repeats 0-2): full 57/60 (easy 15/15, medium 12/15, hard 30/30); " \
           "open loop 51/60 (easy 15/15, medium 12/15, hard 24/30)" in text
    assert "  set 2 (repeats 3-5): full 57/60 (easy 15/15, medium 12/15, hard 30/30); " \
           "open loop 52/60 (easy 15/15, medium 12/15, hard 25/30)" in text


def test_cli_roles_on_a_bare_file_exits_2(tmp_path: Path) -> None:
    rec = run_ticket(a_ticket(), ScriptedModel([_turn(final())]), BARE, chapter="t",
                     repeat=0, budget_path=tmp_path / "budget.yml")
    f = tmp_path / "bare.jsonl"
    append(f, rec)
    assert main(["roles", str(f)]) == 2

