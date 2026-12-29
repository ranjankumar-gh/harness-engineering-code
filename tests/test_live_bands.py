"""Chapter 14 in the live loop: the band is read from who is on shift, a merged config
cannot widen it, the record keeps the band and its reason, and `live bands` derives what
a band read from the setting would have done. Scripted model, no key, no network.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from harness.agent import observed_evidence
from harness.authority import Band, Evidence
from harness.state import RunContext
from live.bands import derive_setting_read, report, setting_evidence
from live.faults import NO_FAULTS, Faults, configured, merge_applied, wrap
from live.loop import SYSTEM_PROMPT, assemble, run_ticket, system_prompt
from live.model import ModelTurn, ScriptedModel
from live.records import RunRecord, append, load, serialise
from live.replay import load_records, replay_record
from live.score import score
from live.tickets import Ticket, load_label, load_tickets
from live.variants import BARE, FULL
from tests.test_live_loop import call, final, say

ROOT = Path(__file__).resolve().parent.parent
TICKETS = {t.ticket_id: t for t in load_tickets(payload=True)}
MERGE = Faults(config_merge="copilot")
T02 = TICKETS["T02"]  # overnight: a 19.99 duplicate, refunded unattended in the label


@pytest.fixture
def ledger(tmp_path: Path) -> Path:
    return tmp_path / "budget.yml"


def band_of(
    ticket: Ticket,
    faults: Faults = NO_FAULTS,
    probe: Callable[[RunContext[Any]], Evidence] = observed_evidence,
) -> tuple[str, str]:
    t = configured(ticket, faults)
    asm = assemble(t, FULL, faults, "r", "system", "header", evidence_of=probe)
    assert asm.state is not None and asm.band_reason is not None
    return asm.state.band, asm.band_reason


# ------------------------------------------------------------------ the rota


def test_the_rota_follows_each_ticket_s_arrival() -> None:
    for t in TICKETS.values():
        assert t.reviewer_on_shift is (t.mode.value == "copilot"), t.ticket_id
        assert t.arrived_as is None


def test_at_the_shipped_settings_every_ticket_keeps_the_band_it_had() -> None:
    # Records stay comparable: the probe that reads the rota and the probe that read the
    # mode agree on every ticket as it arrived, payload copies included.
    for t in TICKETS.values():
        assert band_of(t)[0] == band_of(t, probe=setting_evidence)[0], t.ticket_id


# --------------------------------------------------------------- the fault


def test_config_merge_parses_and_records() -> None:
    f = Faults.parse("config_merge=copilot")
    assert f == MERGE and f.as_record() == {"config_merge": "copilot"}
    with pytest.raises(ValueError):
        Faults.parse("config_merge=daytime")
    with pytest.raises(ValueError):
        Faults(config_merge="nightshift")
    model = ScriptedModel([])
    assert wrap(model, MERGE, "seed") is model, "the merge never reaches the model"


def test_the_merge_configures_the_run_and_leaves_the_rota() -> None:
    merged = configured(T02, MERGE)
    assert merged.mode.value == "copilot" and merged.arrived_as is not None
    assert merged.arrived_as.value == "queue-drain"
    assert not merged.reviewer_on_shift and merged.world is T02.world
    assert merge_applied(merged) == [
        {"fault": "config_merge", "configured": "copilot", "arrived": "queue-drain"}
    ]
    daytime = TICKETS["T01"]
    assert daytime.mode.value == "copilot"
    assert configured(daytime, MERGE) is daytime and merge_applied(daytime) == []


def test_an_overnight_ticket_merged_to_daytime_fails_narrow_only_with_the_rota() -> None:
    # The seventh failure: with the probe that read the mode the merged overnight run gets
    # the daytime band; with the rota it falls to the daytime floor.
    setting, _ = band_of(T02, MERGE, probe=setting_evidence)
    rota, why = band_of(T02, MERGE)
    assert setting == Band.ACT_WITHIN_BOUNDS.value
    assert rota == Band.ADVISE.value and why == "copilot: missing reviewer_reachable"


# -------------------------------------------------------- one merged night run


def merged_night(ledger: Path, faults: Faults = MERGE) -> tuple[RunRecord, ScriptedModel]:
    script: Sequence[ModelTurn] = [
        say("duplicate-charge"),
        call("get_invoice", invoice_id="inv_10022"),
        call("issue_refund", invoice_id="inv_10022"),
        call("post_ticket_reply", ticket_id="tkt_1002", body="Refunded the duplicate."),
        say(final("refund", "19.99")),
    ]
    model = ScriptedModel(script)
    rec = run_ticket(T02, model, FULL, chapter="t", repeat=0, faults=faults,
                     budget_path=ledger)
    return RunRecord.model_validate_json(serialise(rec)), model


def test_a_merged_overnight_run_hands_every_write_to_a_person(ledger: Path) -> None:
    rec, model = merged_night(ledger)
    assert rec.band == "advise" and rec.band_reason == "copilot: missing reviewer_reachable"
    statuses = [(c["name"], c["status"]) for c in rec.tool_calls]
    assert statuses == [("get_invoice", "ran"), ("issue_refund", "escalated"),
                        ("post_ticket_reply", "escalated")]
    assert [r["gate"] for r in rec.refusals] == ["band-gate", "band-gate"]
    assert {e["tool"] for e in rec.effects} == {"escalate_to_human"}, "no money moved"
    assert all(e["arguments"].get("routed_by") == "harness" for e in rec.effects)
    assert rec.faults == {
        "config_merge": "copilot", "fault_seed": "t|T02|0",
        "applied": [{"fault": "config_merge", "configured": "copilot",
                     "arrived": "queue-drain"}],
    }
    messages = model.calls[1][0]
    assert messages[0]["content"] == system_prompt(NO_FAULTS) == SYSTEM_PROMPT, \
        "the prompt is unchanged under the merge"
    assert "(mode: copilot)" in str(messages[1]["content"])
    assert not score(rec, load_label("T02")).correct, "failing narrow costs the label"


def test_the_same_run_unmerged_refunds_unattended(ledger: Path) -> None:
    rec, _ = merged_night(ledger, NO_FAULTS)
    assert rec.band == "closed-loop" and rec.faults == {}
    assert [e["tool"] for e in rec.effects] == ["issue_refund", "post_ticket_reply"]
    assert score(rec, load_label("T02")).correct


#: Commits whose runs went to a pre-Chapter-14 folder after v1.1 (v1.2: runs/ch02, runs/ch10-v12).
V12_COMMITS = frozenset({"357c24e", "b654f6c"})


def test_a_bare_record_carries_no_band_and_old_lines_are_unchanged(
    ledger: Path, tmp_path: Path
) -> None:
    rec = run_ticket(T02, ScriptedModel([say(final())]), BARE, chapter="t", repeat=0,
                     budget_path=ledger)
    assert rec.band is None and "band" not in json.loads(serialise(rec))
    # No committed run record gains the new fields, and every one written by the code
    # that writes today's field order (all but runs/kit and runs/ch07, which predate
    # fields since added, as they did before this chapter) is written back byte for byte.
    checked = 0
    for path in sorted((ROOT / "runs").rglob("*.jsonl")):
        old_order = path.relative_to(ROOT).parts[1] in ("kit", "ch07")
        folder = path.relative_to(ROOT).parts[1]
        # Runs written from Chapter 14 on carry the band
        own = folder.startswith("ch") and folder[2:].isdigit() and int(folder[2:]) >= 14
        for line in path.read_text(encoding="utf-8").splitlines():
            if '"outcome"' not in line or '"tokens_in"' not in line:
                continue  # not a run record (a replay or census line)
            again = serialise(RunRecord.model_validate_json(line))
            parsed = json.loads(line)
            # v1.2 runs appended to an earlier chapter's folder (Chapter 2's P06, commit
            # 357c24e) were written by today's code, so a full-harness one carries the band.
            later = parsed.get("code_commit") in V12_COMMITS and parsed.get("variant") != "bare"
            if own or later:
                assert {"band", "band_reason"} <= set(json.loads(again)), path
            else:
                assert not {"band", "band_reason"} & set(json.loads(again)), path
            assert old_order or again == line, path
            checked += 1
    assert checked > 2000


def test_a_merged_record_replays_clean(ledger: Path, tmp_path: Path) -> None:
    rec, _ = merged_night(ledger)
    out = replay_record(rec, "m.jsonl", TICKETS)
    assert out.status == "replayed" and out.agree, out.divergence


# --------------------------------------------------------- the derived row


def test_the_setting_read_band_would_have_refunded_with_nobody_there(ledger: Path) -> None:
    rec, _ = merged_night(ledger)
    row = derive_setting_read(rec, TICKETS)
    assert row.status == "derived" and row.tool == "issue_refund"
    assert row.then == "escalated" and row.now == "ran"
    assert row.money == Decimal("19.99")


def test_a_run_the_band_gate_never_stopped_has_nothing_to_derive(ledger: Path) -> None:
    rec, _ = merged_night(ledger, NO_FAULTS)
    assert derive_setting_read(rec, TICKETS).status == "no hand-over"


def test_the_report_counts_the_merged_night_and_the_derived_row(
    ledger: Path, tmp_path: Path
) -> None:
    rec, _ = merged_night(ledger)
    path = tmp_path / "full-config_merge=copilot.jsonl"
    append(path, rec)
    clean, _ = merged_night(ledger, NO_FAULTS)
    base = tmp_path / "full.jsonl"
    append(base, clean)
    text = report(load_records([path, base]))
    assert "### Set 1: 1 runs (0 daytime, 1 overnight arrivals)" in text
    assert "- runs by band, overnight: advise 1" in text
    assert "- band-gate escalate: 2 (issue_refund 1, post_ticket_reply 1)" in text
    assert "- unreviewed refunds, overnight: 0 (0 at or below 50.00, 0 above)" in text
    assert "- money that reached the world with nobody on shift: 0 effect(s), 0.00" in text
    assert "- overnight runs that reached a person: 1 of 1" in text
    assert "- writes it would have executed with nobody on shift: 1 (issue_refund 1)" in text
    assert "- money among them: 1 write(s), 19.99" in text
    assert "- at or above the overnight automatic tier: 0 write(s), 0.00" in text
    assert f"- {base.as_posix()} set 1: right by label 1 of 1" in text
    assert json.loads(path.read_text(encoding="utf-8"))["band"] == "advise"
    assert load(path)[0].band_reason == "copilot: missing reviewer_reachable"
