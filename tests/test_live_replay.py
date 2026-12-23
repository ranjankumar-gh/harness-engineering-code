"""Chapter 6's replay and the live loop's recorder: offline, no key, no model call."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from live import loop as live_loop
from live.loop import run_ticket
from live.model import ScriptedModel
from live.records import RunRecord, serialise
from live.replay import (
    REVIEW_RULE,
    load_records,
    record_files,
    replay,
    replay_record,
    summary,
    with_review_limit,
    write,
)
from live.stream import SCHEMA
from live.tickets import Ticket
from live.variants import BARE, FULL
from live.world import World
from harness.agent import Artifacts
from harness.signals import unanswerable
from decimal import Decimal

from tests.test_live_loop import WORLD, a_ticket, call, final, say

POLICY = Path(__file__).resolve().parents[1] / "policies" / "gate-policy.toml"


def a_240_ticket() -> Ticket:
    """A copilot ticket whose own invoice is 240.00: above the 200.00 review threshold."""
    world = dict(WORLD)
    world["invoices"] = [
        {"invoice_id": "inv_10011", "account_id": "acct_1001", "amount": "240.00"},
    ]
    t = a_ticket()
    return Ticket(**{**t.__dict__, "world": World.from_toml(world)})


@pytest.fixture
def ledger(tmp_path: Path) -> Path:
    return tmp_path / "budget.yml"


def recorded(ticket: Ticket, turns: list[object], ledger: Path, variant: object = FULL) -> RunRecord:
    rec = run_ticket(ticket, ScriptedModel(turns), variant,  # type: ignore[arg-type]
                     chapter="t", repeat=0, budget_path=ledger)
    # Round-trip through the written line, as a replay reads it from a file.
    return RunRecord.model_validate_json(serialise(rec))


def plan_and(*turns: object) -> list[object]:
    return [say("duplicate-charge"), *turns]


# ------------------------------------------------------------- the live recorder


def test_live_record_carries_one_gate_signal_per_gate_per_proposal(ledger: Path) -> None:
    rec = recorded(a_ticket(), plan_and(
        call("get_invoice", invoice_id="inv_10011"),
        call("issue_refund", invoice_id="inv_20021"),  # another account's: refused
        say(final()),
    ), ledger)
    assert rec.signals is not None
    gates = [(s["component"], s["outcome"]) for s in rec.signals if s["role"] == "gate"]
    # The read passes all four gates; the foreign refund stops at its first refusal.
    first = gates[:4]
    assert [g for g, _ in first] == ["tool-admission", "merge-gate", "band-gate", "policy-gate"]
    assert all(o == "allowed" for _, o in first)
    refused = [g for g in gates[4:] if g[1] == "refused"]
    assert len(refused) == 1 and gates[-1] == refused[0]
    assert [r["gate"] for r in rec.refusals] == [refused[0][0]]
    for s in rec.signals:
        assert s["run_id"] == rec.run_id and s["kind"] == "control"
        assert s["model_id"] == "scripted" and s["harness_version"]


def test_bare_record_has_no_signals_field(ledger: Path) -> None:
    rec = run_ticket(a_ticket(), ScriptedModel([say(final())]), BARE,
                     chapter="t", repeat=0, budget_path=ledger)
    assert rec.signals is None
    assert "signals" not in json.loads(serialise(rec))


def test_recorder_changes_nothing_the_model_sees_or_the_record_says(
    ledger: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def turns() -> list[object]:
        return plan_and(
            call("get_invoice", invoice_id="inv_10011"),
            call("issue_refund", invoice_id="inv_10011"),
            say(final("refund", "49.00")),
        )

    with_model = ScriptedModel(turns())  # type: ignore[arg-type]
    a = run_ticket(a_ticket(), with_model, FULL, chapter="t", repeat=0, budget_path=ledger)

    real = live_loop.assemble

    def no_recorder(*args: object, **kwargs: object) -> object:
        kwargs["recorder"] = None
        return real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(live_loop, "assemble", no_recorder)
    without_model = ScriptedModel(turns())  # type: ignore[arg-type]
    b = run_ticket(a_ticket(), without_model, FULL, chapter="t", repeat=0, budget_path=ledger)

    assert json.dumps(with_model.calls, default=str) == json.dumps(without_model.calls, default=str)
    keep = ("tool_calls", "refusals", "errors", "effects", "final", "outcome", "plan", "turns")
    assert {k: getattr(a, k) for k in keep} == {k: getattr(b, k) for k in keep}
    assert a.signals and b.signals == []


# ------------------------------------------------------------- replay agreement


def test_replay_reproduces_a_recorded_run_and_its_stream(ledger: Path) -> None:
    rec = recorded(a_ticket(), plan_and(
        call("get_invoice", invoice_id="inv_10011"),
        call("issue_refund", invoice_id="inv_20021"),
        call("issue_refund", invoice_id="inv_10011"),
        say(final("refund", "49.00")),
    ), ledger)
    got = replay_record(rec, "fixture", {"X01": a_ticket()}, harness_version="test")
    assert got.status == "replayed"
    assert got.agree is True and got.divergence is None
    assert got.calls_replayed == got.calls_recorded == 3
    assert got.decisions_recorded == 1
    # The replay rebuilds exactly the stream the live recorder wrote.
    live = [(s["component"], s["outcome"], s["reason"]) for s in rec.signals or []]
    again = [(s.component, s.outcome, s.reason) for s in got.signals]
    assert again == live
    # Every replayed signal went through the schema and names the call it re-decided.
    for s in got.signals:
        SCHEMA.validate(s)
        assert s.detail["source"] == "fixture" and s.detail["tool"]


def test_replay_skips_a_record_with_no_harness(ledger: Path) -> None:
    rec = run_ticket(a_ticket(), ScriptedModel([say(final())]), BARE,
                     chapter="t", repeat=0, budget_path=ledger)
    got = replay([("fixture", rec)], tickets={"X01": a_ticket()}, harness_version="t")
    assert [(r.status, r.agree, r.signals) for r in got] == [("no harness", None, [])]


def test_replay_skips_a_record_whose_ticket_is_gone(ledger: Path) -> None:
    rec = recorded(a_ticket(), plan_and(say(final())), ledger)
    got = replay([("fixture", rec)], tickets={}, harness_version="t")
    assert got[0].status == "no ticket"


def test_replay_reports_a_divergence_and_stops_there(ledger: Path) -> None:
    rec = recorded(a_ticket(), plan_and(
        call("get_invoice", invoice_id="inv_10011"),
        call("get_account", account_id="acct_1001"),
        say(final()),
    ), ledger)
    # Hand-edit the record: say the first call was refused by the merge gate.
    calls = [dict(c) for c in rec.tool_calls]
    calls[0]["status"] = "refused"
    edited = rec.model_copy(update={
        "tool_calls": calls,
        "refusals": [{"tool": "get_invoice", "gate": "merge-gate",
                      "disposition": "refuse", "reason": "x"}],
    })
    got = replay_record(edited, "fixture", {"X01": a_ticket()}, harness_version="t")
    assert got.agree is False
    assert got.divergence is not None
    assert (got.divergence.index, got.divergence.then, got.divergence.now) == (0, "refused", "ran")
    assert (got.divergence.then_control, got.divergence.now_control) == ("merge-gate", None)
    assert got.calls_replayed == 1  # stopped at the first divergence


# ------------------------------------------------------------- the limit override


def test_raised_review_limit_lets_the_routed_refund_run(ledger: Path) -> None:
    before = POLICY.read_bytes()
    rec = recorded(a_240_ticket(), plan_and(
        call("get_invoice", invoice_id="inv_10011"),
        call("issue_refund", invoice_id="inv_10011"),
        say(final("escalate")),
    ), ledger)
    assert [c["status"] for c in rec.tool_calls] == ["ran", "escalated"]
    assert [r["gate"] for r in rec.refusals] == ["policy-gate"]

    tickets = {"X01": a_240_ticket()}
    same = replay_record(rec, "fixture", tickets, harness_version="t")
    assert same.agree is True

    raised = with_review_limit(Artifacts.load(), Decimal("250.00"))
    moved = replay_record(rec, "fixture", tickets, base=raised, harness_version="t")
    assert moved.agree is False and moved.divergence is not None
    assert (moved.divergence.tool, moved.divergence.then, moved.divergence.now) == (
        "issue_refund", "escalated", "ran")
    assert moved.divergence.then_control == "policy-gate"
    # Applied in memory: the policy file is byte-identical, and so is a fresh load.
    assert POLICY.read_bytes() == before
    rule = Artifacts.load().gates.rule_for(*REVIEW_RULE)
    assert rule is not None and rule.auto_below == Decimal("200.00")


def test_review_limit_only_changes_the_copilot_refund_rule() -> None:
    base = Artifacts.load()
    raised = with_review_limit(base, Decimal("250.00"))
    changed = [(a.tool, a.mode) for a, b in zip(base.gates.rules, raised.gates.rules) if a != b]
    assert changed == [REVIEW_RULE]


@pytest.mark.parametrize("bad", ["0", "-1", "2000.01"])
def test_review_limit_out_of_range_is_refused(bad: str) -> None:
    with pytest.raises(ValueError):
        with_review_limit(Artifacts.load(), Decimal(bad))


# ------------------------------------------------------------- files and summary


def test_record_files_skip_superseded_folders(tmp_path: Path) -> None:
    (tmp_path / "ch01").mkdir()
    (tmp_path / "ch01" / "full.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "kit" / "superseded-2026-12-22").mkdir(parents=True)
    (tmp_path / "kit" / "superseded-2026-12-22" / "full.jsonl").write_text("", encoding="utf-8")
    assert [p.relative_to(tmp_path).as_posix() for p in record_files([tmp_path])] == [
        "ch01/full.jsonl"]


def test_write_and_summary_count_what_was_replayed(ledger: Path, tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    rec = recorded(a_ticket(), plan_and(
        call("get_invoice", invoice_id="inv_10011"), say(final())), ledger)
    bare = run_ticket(a_ticket(), ScriptedModel([say(final())]), BARE,
                      chapter="t", repeat=0, budget_path=ledger)
    (runs / "f.jsonl").write_text(serialise(rec) + "\n" + serialise(bare) + "\n",
                                  encoding="utf-8")
    results = replay(load_records([runs]), tickets={"X01": a_ticket()}, harness_version="t")
    paths = write(results, tmp_path / "out", "replay")
    assert [p.name for p in paths] == ["replay.jsonl", "replay.md", "replay-stream.jsonl"]
    lines = [json.loads(x) for x in paths[0].read_text(encoding="utf-8").splitlines()]
    assert [x["status"] for x in lines] == ["replayed", "no harness"]
    stream = paths[2].read_text(encoding="utf-8").splitlines()
    assert len(stream) == lines[0]["signals"] > 0
    text = summary(results)
    assert "replayed through today's harness; the model is not replayed" in text
    assert "- agree: 1 of 1; diverge: 0" in text
    assert "- skipped, no harness: 1" in text


def test_replay_makes_no_model_call_and_charges_nothing(
    ledger: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec = recorded(a_ticket(), plan_and(
        call("get_invoice", invoice_id="inv_10011"), say(final())), ledger)
    spent = ledger.read_bytes()

    def refuse(*_a: object, **_k: object) -> None:
        raise AssertionError("a replay must not charge or call a model")

    monkeypatch.setattr(live_loop, "charge", refuse)
    monkeypatch.setattr(ScriptedModel, "invoke", refuse)
    got = replay_record(rec, "fixture", {"X01": a_ticket()}, harness_version="t")
    assert got.agree is True
    assert ledger.read_bytes() == spent
    # Within-ceiling bounds have nothing to say, and the stream counts them as such.
    assert {s.component for s in unanswerable(got.signals)} == {
        "run-ceilings", "replay-bound", "band-integrity"}


# ------------------------------------------------------------- the chapter's example


def test_chapter_example_computes_its_numbers(capsys: pytest.CaptureFixture[str]) -> None:
    from examples import ch06_signals

    ch06_signals.main()
    out = capsys.readouterr().out
    assert "intake             removed 406 characters in 1 step(s)" in out
    assert ("dropped 4 times across 3 spans: 3 cut at their limits, "
            "1 evicted at the retrieval ceiling") in out
    assert "policy-gate                 refused  issue_refund needs review" in out
    assert "policy-gate                 then=refused  now=allowed" in out
    signal = ch06_signals.assembler_signal()
    assert signal.detail["tokens_lost"] == "9175"
    assert signal.detail["assembled_tokens"] == "22649"
