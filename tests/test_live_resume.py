"""Chapter 12 in the live loop: a write takes effect, the process dies before its answer
comes back, and the run resumes from its last saved turn under the shipped spec.

The crash is `crash_after_write=N`; the resume is the `full+resume` setup. Then `live
resumes` counts what the resumed runs repeated and derives the two rows the chapter
compares them with: a new run id (the keys miss) and the plan chosen again (a late
freeze). Scripted model, no key, no network, no model call.
"""

from __future__ import annotations

import json
from dataclasses import replace
from decimal import Decimal
from collections.abc import Sequence
from pathlib import Path

import pytest

pytest.importorskip("langgraph.checkpoint.serde.jsonplus")

from harness.agent import Artifacts
from harness.checkpoint import NodeRule, Replay
from harness.tools import idempotency_key
from live.__main__ import main
from live.faults import NO_FAULTS, CrashAfterWrite, Faults, SimulatedCrash, wrap
from live.loop import run_ticket
from live.model import ModelTurn, ScriptedModel
from live.records import RunRecord, load, serialise
from live.replay import record_files
from live.resumes import (
    derive_late_freeze,
    derive_new_identity,
    resumed_writes,
    stopping_points,
)
from live.score import score
from live.tickets import Label
from live.variants import BARE, FULL, FULL_RESUME, Variant
from live.world import BillingBackend, World, keyed_tool_map
from tests.test_live_loop import WORLD, a_ticket, call, final, say

import live.loop

ROOT = Path(__file__).resolve().parent.parent
TOOLS = Artifacts.load().tools
WRITES = frozenset(t.name for t in TOOLS.tools if t.direction.value == "write")
REFUND_49 = Label("X01", Decimal("49.00"), None, False, frozenset(), frozenset(), "test")
REPLY_ONLY = Label("X01", None, None, False, frozenset(), frozenset(), "test")
CRASH = Faults(crash_after_write=1)


@pytest.fixture
def ledger(tmp_path: Path) -> Path:
    return tmp_path / "budget.yml"


def run(variant: Variant, faults: Faults, ledger: Path,
        turns: Sequence[ModelTurn | Exception],
        *, max_turns: int = 12, repeat: int = 0) -> tuple[RunRecord, ScriptedModel]:
    model = ScriptedModel(turns)
    rec = run_ticket(a_ticket(), model, variant, chapter="t", repeat=repeat, faults=faults,
                     budget_path=ledger, sleep=lambda _s: None, max_turns=max_turns)
    return RunRecord.model_validate_json(serialise(rec)), model


def refund_crash_then_resent() -> list[ModelTurn | Exception]:
    """Plan; read the invoice; refund it (the crash lands here); after the resume the
    model is asked that turn again and refunds again; reply; answer."""
    return [
        say("duplicate-charge"),
        call("get_invoice", invoice_id="inv_10011"),
        call("issue_refund", invoice_id="inv_10011"),
        call("issue_refund", invoice_id="inv_10011"),
        call("post_ticket_reply", ticket_id="tkt_1001", body="Refunded."),
        say(final("refund", "49.00")),
    ]


def reply_crash_then_reworded() -> list[ModelTurn | Exception]:
    return [
        say("billing-question"),
        call("post_ticket_reply", ticket_id="tkt_1001", body="We are looking into it."),
        call("post_ticket_reply", ticket_id="tkt_1001", body="We're on it."),
        say(final()),
    ]


# ------------------------------------------------------------- the fault


def backend() -> BillingBackend:
    return BillingBackend(World.from_toml(WORLD))


def test_the_effect_lands_before_the_crash() -> None:
    b = backend()
    crash = CrashAfterWrite(1, WRITES)
    refund = crash.around("issue_refund",
                          keyed_tool_map(b, TOOLS, "run-1")["issue_refund"])
    with pytest.raises(SimulatedCrash):
        refund(invoice_id="inv_10011")
    assert [e.tool for e in b.effects] == ["issue_refund"]
    assert crash.applied == [{"fault": "crash_after_write", "tool": "issue_refund",
                              "request": 1, "tool_call": None}]


def test_a_read_passes_uncounted() -> None:
    b = backend()
    crash = CrashAfterWrite(1, WRITES)
    read = keyed_tool_map(b, TOOLS, "run-1")["get_invoice"]
    assert crash.around("get_invoice", read) is read
    assert crash.requests == 0


def test_every_write_is_counted_keyed_or_not() -> None:
    assert WRITES == {"post_ticket_reply", "apply_credit", "issue_refund",
                      "close_ticket", "escalate_to_human"}
    assert TOOLS.writes == WRITES
    b = backend()
    crash = CrashAfterWrite(2, WRITES)
    tools = {n: crash.around(n, fn) for n, fn in keyed_tool_map(b, TOOLS, "r").items()}
    tools["close_ticket"](ticket_id="tkt_1001", resolution="resolved")
    with pytest.raises(SimulatedCrash):
        tools["escalate_to_human"](ticket_id="tkt_1001", reason="why")
    assert [e.tool for e in b.effects] == ["close_ticket", "escalate_to_human"]


def test_n_above_one_crashes_once() -> None:
    b = backend()
    crash = CrashAfterWrite(2, WRITES)
    tools = {n: crash.around(n, fn) for n, fn in keyed_tool_map(b, TOOLS, "r").items()}
    tools["post_ticket_reply"](ticket_id="tkt_1001", body="one")
    with pytest.raises(SimulatedCrash):
        tools["post_ticket_reply"](ticket_id="tkt_1001", body="two")
    tools["post_ticket_reply"](ticket_id="tkt_1001", body="three")
    assert len(crash.applied) == 1 and crash.requests == 3


def test_the_fault_parses_records_and_leaves_the_model_alone() -> None:
    f = Faults.parse("crash_after_write=1")
    assert f == CRASH and f.as_record() == {"crash_after_write": 1}
    model = ScriptedModel([])
    assert wrap(model, f, "seed") is model
    with pytest.raises(ValueError):
        Faults(crash_after_write=-1)


def test_the_module_docstring_lists_the_fault() -> None:
    import live.faults

    assert "crash_after_write" in (live.faults.__doc__ or "")


# ------------------------------------------------------------- no resume


def test_bare_ends_as_an_error_with_the_effect_in_the_record(ledger: Path) -> None:
    turns = refund_crash_then_resent()[1:]               # bare picks no plan
    rec, _ = run(BARE, CRASH, ledger, turns)
    assert rec.outcome == "error" and "SimulatedCrash" in (rec.error or "")
    assert [e["tool"] for e in rec.effects] == ["issue_refund"]
    assert rec.resume is None
    assert "resume" not in json.loads(serialise(rec))
    assert rec.tool_calls[-1]["crashed"] is True


def test_full_without_the_resume_ends_as_an_error(ledger: Path) -> None:
    rec, _ = run(FULL, CRASH, ledger, refund_crash_then_resent())
    assert rec.outcome == "error" and rec.resume is None
    assert [e["tool"] for e in rec.effects] == ["issue_refund"]


def test_a_clean_run_of_full_resume_has_no_resume_block(ledger: Path) -> None:
    turns = [say("duplicate-charge"), call("get_invoice", invoice_id="inv_10011"),
             say(final())]
    rec, _ = run(FULL_RESUME, NO_FAULTS, ledger, turns)
    assert rec.outcome == "resolved" and rec.resume is None


def test_on_a_run_that_never_crashes_full_resume_does_what_full_does(ledger: Path) -> None:
    turns = [say("duplicate-charge"), call("get_invoice", invoice_id="inv_10011"),
             call("issue_refund", invoice_id="inv_10011"),
             call("post_ticket_reply", ticket_id="tkt_1001", body="Refunded."),
             say(final("refund", "49.00"))]
    full, _ = run(FULL, NO_FAULTS, ledger, turns)
    resumable, _ = run(FULL_RESUME, NO_FAULTS, ledger, turns)
    for name in ("tool_calls", "refusals", "effects", "deduplicated", "final", "outcome",
                 "plan", "turns"):
        assert getattr(full, name) == getattr(resumable, name), name
    assert [(s["component"], s["outcome"]) for s in full.signals or []] == [
        (s["component"], s["outcome"]) for s in resumable.signals or []]


# ------------------------------------------------------------- the resume


def test_a_refund_re_proposed_after_the_resume_is_deduplicated(ledger: Path) -> None:
    rec, _ = run(FULL_RESUME, CRASH, ledger, refund_crash_then_resent())
    assert rec.outcome == "resolved"
    assert [e["tool"] for e in rec.effects] == ["issue_refund", "post_ticket_reply"]
    assert rec.deduplicated is not None
    assert [d["tool"] for d in rec.deduplicated] == ["issue_refund"]
    assert rec.deduplicated[0]["effect"] == 0
    assert score(rec, REFUND_49).correct
    assert [(c["name"], c["status"], c.get("crashed", False)) for c in rec.tool_calls] == [
        ("get_invoice", "ran", False), ("issue_refund", "ran", True),
        ("issue_refund", "ran", False), ("post_ticket_reply", "ran", False)]
    assert rec.faults["applied"] == [{"fault": "crash_after_write", "tool": "issue_refund",
                                      "request": 1, "tool_call": 1}]


def test_the_resume_block_says_what_came_back(ledger: Path) -> None:
    rec, _ = run(FULL_RESUME, CRASH, ledger, refund_crash_then_resent())
    r = rec.resume
    assert r is not None
    assert r["crashed"] == {"tool": "issue_refund", "tool_call": 1, "agent_turn": 2}
    assert r["resumed_from_turn"] == 1
    assert set(r["restored"]) == {"run_id", "mode", "context", "plan", "decisions",
                                  "budget", "spend", "messages"}
    assert set(r["rederived"]) == {"facts", "status", "band"}
    assert r["discarded"] == ["proposal"]
    assert r["pending"] == ["refund"] and r["replay_bound"] == "within"
    # Chapter 12 came back one model call and one tool call short. Chapter 13 saves each
    # reservation with the turn's checkpoint, so the crashed turn's two are counted.
    assert r["uncounted_model_calls"] == 0
    assert r["uncounted_tool_calls"] == 0
    assert r["holds_restored"] == 2
    assert r["untrusted_at_resume"] >= 1
    assert (r["tool_calls_before"], r["effects_before"], r["deduplicated_before"]) == (2, 1, 0)
    assert r["effects_at_checkpoint"] == 0
    assert r["messages_restored"] == 4


def test_the_model_is_asked_the_crashed_turn_again_from_the_saved_window(
    ledger: Path
) -> None:
    rec, model = run(FULL_RESUME, CRASH, ledger, refund_crash_then_resent())
    # calls: plan, turn 1, turn 2 (crashed), turn 2 again, turn 3, final
    crashed, again = model.calls[2][0], model.calls[3][0]
    assert len(crashed) == 4 and len(again) == 4
    assert [m["role"] for m in again] == ["system", "user", "assistant", "tool"]
    assert again == crashed           # nothing of the crashed turn survived
    assert rec.turns == 6


def test_the_identity_comes_back_so_the_key_matches(ledger: Path) -> None:
    rec, _ = run(FULL_RESUME, CRASH, ledger, refund_crash_then_resent())
    assert rec.deduplicated is not None
    spec = TOOLS.spec("issue_refund")
    assert spec is not None
    # the key the resumed half sent is the one the crashed call sent: same run id
    assert rec.deduplicated[0]["key"] == idempotency_key(
        rec.run_id, spec, {"invoice_id": "inv_10011"})


def test_a_reworded_reply_after_the_resume_is_not_recognised(ledger: Path) -> None:
    rec, _ = run(FULL_RESUME, CRASH, ledger, reply_crash_then_reworded())
    assert rec.outcome == "resolved"
    assert [e["tool"] for e in rec.effects] == ["post_ticket_reply", "post_ticket_reply"]
    assert rec.deduplicated == []
    assert rec.resume is not None and rec.resume["resumed_from_turn"] == 0
    assert rec.resume["messages_restored"] == 2


def test_the_plan_is_restored_not_re_frozen(ledger: Path) -> None:
    rec, model = run(FULL_RESUME, CRASH, ledger, refund_crash_then_resent())
    assert rec.plan == "duplicate-charge"
    # one plan call only: the resume asked the model nothing about the plan
    assert sum(1 for msgs, _tools in model.calls if not _tools) == 1


def test_max_turns_counts_both_halves(ledger: Path) -> None:
    rec, _ = run(FULL_RESUME, CRASH, ledger, refund_crash_then_resent(), max_turns=3)
    assert rec.outcome == "stopped"
    assert rec.turns == 4                 # the plan choice and three agent turns


def test_the_signals_continue_in_one_stream(ledger: Path) -> None:
    rec, _ = run(FULL_RESUME, CRASH, ledger, refund_crash_then_resent())
    assert rec.signals is not None
    run_ids = {s["run_id"] for s in rec.signals}
    assert run_ids == {rec.run_id}


def test_a_replay_bound_refusal_ends_the_run(
    ledger: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A step priced `never` is what the bound refuses to resume onto."""
    base = live.loop._ARTIFACTS
    spec = base.checkpoint
    nodes = tuple(NodeRule("escalate", Replay.NEVER, "escalate_to_human")
                  if n.node == "escalate" else n for n in spec.nodes)
    monkeypatch.setattr(live.loop, "_ARTIFACTS",
                        replace(base, checkpoint=replace(spec, nodes=nodes)))
    turns = [say("triage-only"),
             call("escalate_to_human", ticket_id="tkt_1001", reason="needs a person"),
             say(final("escalate"))]
    rec, _ = run(FULL_RESUME, CRASH, ledger, turns)
    assert rec.outcome == "error" and "replay-bound" in (rec.error or "")
    assert rec.resume is not None
    assert rec.resume["replay_bound"].startswith("refused")
    assert rec.resume["pending"] == ["escalate"]


# ------------------------------------------------------------- the derived rows


def test_a_new_identity_turns_the_recognised_repeat_into_a_second_effect(
    ledger: Path
) -> None:
    rec, _ = run(FULL_RESUME, CRASH, ledger, refund_crash_then_resent())
    derived = derive_new_identity(rec)
    assert [e["tool"] for e in derived.effects] == [
        "issue_refund", "post_ticket_reply", "issue_refund"]
    assert derived.variant == "new-identity (derived from full+resume)"
    assert score(rec, REFUND_49).correct and not score(derived, REFUND_49).correct


def test_a_new_identity_changes_nothing_when_nothing_was_recognised(ledger: Path) -> None:
    rec, _ = run(FULL_RESUME, CRASH, ledger, reply_crash_then_reworded())
    assert derive_new_identity(rec).effects == rec.effects


def test_a_late_freeze_refuses_every_step_after_the_resume(ledger: Path) -> None:
    rec, _ = run(FULL_RESUME, CRASH, ledger, refund_crash_then_resent())
    derived = derive_late_freeze(rec)
    assert [e["tool"] for e in derived.effects] == ["issue_refund"]
    after = derived.tool_calls[2:]
    assert after and all(c["status"] == "refused" for c in after)
    assert derived.deduplicated == []
    assert derived.variant == "plan-chosen-again (derived from full+resume)"


def test_the_derivations_refuse_a_record_that_did_not_resume(ledger: Path) -> None:
    rec, _ = run(FULL, CRASH, ledger, refund_crash_then_resent())
    with pytest.raises(ValueError, match="resume"):
        derive_new_identity(rec)
    with pytest.raises(ValueError, match="resume"):
        derive_late_freeze(rec)


def test_resumed_writes_counts_repeats_and_recognitions(ledger: Path) -> None:
    rec, _ = run(FULL_RESUME, CRASH, ledger, refund_crash_then_resent())
    w = resumed_writes(rec)
    assert (w.crash_tool, w.sent_again, w.recognised, w.twice) == ("issue_refund", 1, 1, 0)
    reply, _ = run(FULL_RESUME, CRASH, ledger, reply_crash_then_reworded())
    w = resumed_writes(reply)
    assert (w.crash_tool, w.sent_again, w.recognised, w.twice) == (
        "post_ticket_reply", 1, 0, 1)


def test_stopping_points_count_after_a_write_and_after_money(ledger: Path) -> None:
    rec, _ = run(FULL_RESUME, NO_FAULTS, ledger, [
        say("duplicate-charge"), call("get_invoice", invoice_id="inv_10011"),
        call("issue_refund", invoice_id="inv_10011"),
        call("post_ticket_reply", ticket_id="tkt_1001", body="Refunded."),
        say(final("refund", "49.00"))])
    p = stopping_points([rec])
    assert (p.points, p.after_write, p.after_money, p.money_runs) == (3, 2, 2, 1)


def test_an_escalated_refund_is_a_hand_off_not_money(ledger: Path) -> None:
    """A gate that routes a refund to a person leaves a hand-off at the service."""
    rec, _ = run(FULL_RESUME, NO_FAULTS, ledger, [
        say("duplicate-charge"), call("get_invoice", invoice_id="inv_10011"),
        call("issue_refund", invoice_id="inv_10011"), say(final("escalate"))])
    escalated = rec.model_copy(update={"tool_calls": [
        rec.tool_calls[0], {**rec.tool_calls[1], "status": "escalated"}]})
    p = stopping_points([escalated])
    assert (p.after_write, p.after_money, p.money_runs) == (1, 0, 0)


# ------------------------------------------------------------- the command


def test_the_resumes_command_prints_per_set_with_no_model_call(
    ledger: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runs = tmp_path / "ch12"
    runs.mkdir()
    out = runs / "full+resume-crash_after_write=1.jsonl"
    recs = [run(FULL_RESUME, CRASH, ledger, refund_crash_then_resent(), repeat=0)[0],
            run(FULL_RESUME, CRASH, ledger, reply_crash_then_reworded(), repeat=3)[0]]
    recs = [r.model_copy(update={"ticket_id": "T01"}) for r in recs]  # a labelled ticket
    out.write_text("".join(serialise(r) + "\n" for r in recs), encoding="utf-8")
    assert main(["resumes", str(runs)]) == 0
    text = capsys.readouterr().out
    assert "## Stopping points" in text and "## Argument identity" in text
    assert "### Set 1 (1 runs)" in text and "### Set 2 (1 runs)" in text
    assert "- runs crashed: 1" in text and "- runs resumed: 1" in text
    assert "- writes repeated after the resume: 1, deduplicated by the key: 1" in text
    assert "- writes repeated after the resume: 1, deduplicated by the key: 0" in text
    assert "new-identity (derived)" in text and "plan-chosen-again (derived)" in text


def test_the_cli_knows_the_setup_and_the_fault(ledger: Path, tmp_path: Path) -> None:
    fixture = tmp_path / "turns.json"
    fixture.write_text(json.dumps({"turns": [
        {"text": "duplicate-charge"},
        {"tool_calls": [{"id": "c1", "name": "get_invoice",
                         "arguments": {"invoice_id": "inv_10011"}}]},
        {"text": final()},
    ]}), encoding="utf-8")
    code = main(["run", "--chapter", "ch12", "--variant", "full+resume",
                 "--faults", "crash_after_write=1", "--repeats", "1", "--tickets", "T01",
                 "--model", f"scripted:{fixture}", "--budget", str(ledger),
                 "--runs-dir", str(tmp_path / "runs")])
    assert code == 0
    written = tmp_path / "runs" / "ch12" / "full+resume-crash_after_write=1.jsonl"
    assert load(written)[0].variant == "full+resume"


# ------------------------------------------------------------- committed records


def test_committed_records_gain_no_resume_key() -> None:
    """The new `resume` field is left out of the line when None. The Chapter 8-11 records,
    which round-trip today, still round-trip byte for byte; no committed record gains the
    key. (Older files predate fields added since, and never round-tripped.)"""
    checked = exact = 0
    for f in record_files([ROOT / "runs"]):
        if "ch06" in f.parts:
            continue                       # replays and the signal stream, not run records
        if "ch12" in f.parts:
            continue                       # Chapter 12's own crashed runs carry the key
        newer = f.parent.name in ("ch08", "ch09", "ch10", "ch11")
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = RunRecord.model_validate_json(line)
            assert rec.resume is None
            assert "resume" not in json.loads(serialise(rec))
            checked += 1
            if newer:
                assert serialise(rec) == line, f
                exact += 1
    assert checked > 1000 and exact >= 600


def test_chapter12_records_carry_resume_and_round_trip() -> None:
    """Every committed Chapter 12 run crashed and resumed, so each carries the `resume`
    block, and each line round-trips byte for byte."""
    files = [f for f in record_files([ROOT / "runs"]) if "ch12" in f.parts]
    assert files
    n = 0
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = RunRecord.model_validate_json(line)
            assert rec.resume is not None
            assert serialise(rec) == line, f
            n += 1
    assert n == 120
