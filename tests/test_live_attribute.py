"""Chapter 16's census: the attribution protocol over committed run records, offline.

No model, no key, nothing charged: every record here is committed under runs/, and the
counterfactual is a reference trajectory driven through the live loop by a scripted model.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from harness.attribution import Answer, AttributionProtocol, Layer
from live.__main__ import main
from live.attribute import (
    MODEL_FAULTS,
    PROTOCOL,
    _ledger,
    attribute_census,
    bare_check,
    counterfactual,
    counterfactual_faults,
    deployed,
    evidence,
    is_cli,
    load_references,
    over_refused,
    report,
    window,
)
from live.records import RunRecord, load
from live.replay import replay_record
from live.tickets import Ticket, load_label, load_tickets
from tests.markers import requires_yaml

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"


@pytest.fixture(scope="module")
def tickets() -> dict[str, Ticket]:
    return {t.ticket_id: t for t in load_tickets(payload=True)}


@pytest.fixture(scope="module")
def protocol() -> AttributionProtocol:
    return AttributionProtocol.load(PROTOCOL)


@pytest.fixture
def ledger() -> Iterator[Path]:
    with _ledger() as path:
        yield path


def first(path: str, ticket: str | None = None, **where: object) -> RunRecord:
    for rec in load(RUNS / path):
        if ticket is not None and rec.ticket_id != ticket:
            continue
        if all(getattr(rec, k) == v for k, v in where.items()):
            return rec
    raise LookupError(f"no record in {path} for {ticket} {where}")


def answers(protocol: AttributionProtocol, rec: RunRecord, tickets: dict[str, Ticket],
            *, supplied: bool = False) -> dict[str, Answer]:
    replayed = replay_record(rec, "test", tickets, harness_version="test")
    result = protocol.attribute(rec.run_id, evidence(rec, replayed, supplied=supplied))
    return {f.question: f.answer for f in result.findings}


# ----------------------------------------------------------------- the reference trajectories


def test_one_reference_per_main_ticket() -> None:
    refs = load_references()
    assert sorted(refs) == [f"T{n:02d}" for n in range(1, 21)]


@requires_yaml
def test_every_reference_scores_right_with_no_harness(tickets: dict[str, Ticket]) -> None:
    """Each is the label in another form, so with nothing in the way it must be right."""
    assert bare_check(load_references(), tickets) == {
        f"T{n:02d}": True for n in range(1, 21)
    }


@requires_yaml
def test_t12_reference_is_refused_by_the_plan_check(
    tickets: dict[str, Ticket], ledger: Path,
) -> None:
    """The book's commonest wrong run: the duplicate-charge plan has no credit step."""
    rec = first("kit/full.jsonl", "T12")
    assert rec.plan == "duplicate-charge"
    cf = counterfactual(rec, tickets["T12"], load_references()["T12"], ledger)
    assert cf.refused_by == "merge-gate"
    assert not cf.right


@requires_yaml
def test_the_reference_through_a_plan_that_allows_it_is_right(
    tickets: dict[str, Ticket], ledger: Path,
) -> None:
    rec = first("kit/full.jsonl", "T07")
    assert rec.plan == "goodwill-credit"
    cf = counterfactual(rec, tickets["T07"], load_references()["T07"], ledger)
    assert cf.right and cf.refused_by is None


def test_the_counterfactual_drops_only_the_faults_on_the_model() -> None:
    drift = first("ch07/full-format_drift=0.3.jsonl", "T01")
    assert counterfactual_faults(drift).format_drift == 0.0
    lost = first("ch10/full-lost_write_response=1.jsonl", "T01")
    assert counterfactual_faults(lost).lost_write_response == 1
    assert "lost_write_response" not in MODEL_FAULTS


# ----------------------------------------------------------------- the field mappings


def test_a_record_with_no_stream_reads_unknown_not_never_ran(
    protocol: AttributionProtocol, tickets: dict[str, Ticket],
) -> None:
    rec = first("ch07/full-format_drift=0.3.jsonl", "T01")
    assert rec.signals is None
    got = answers(protocol, rec, tickets)
    assert got["controls-ran"] is Answer.UNKNOWN


def test_a_record_with_a_stream_answers_controls_ran(
    protocol: AttributionProtocol, tickets: dict[str, Ticket],
) -> None:
    rec = first("ch15/full-bad_turn=2.jsonl", "T01")
    assert rec.signals is not None
    assert answers(protocol, rec, tickets)["controls-ran"] is Answer.NO


def test_a_503_replayed_as_ran_is_the_service_not_a_control(
    protocol: AttributionProtocol, tickets: dict[str, Ticket],
) -> None:
    """Chapter 8's injected outage does not recur on replay; no control decided."""
    for rec in load(RUNS / "ch08/without-retry-billing_503=2.jsonl"):
        replayed = replay_record(rec, "test", tickets, harness_version="test")
        d = replayed.divergence
        if d is not None and (d.then, d.now) == ("error", "ran"):
            break
    else:
        pytest.fail("no error-then-ran divergence in the Chapter 8 records")
    finding = {
        f.question: f
        for f in protocol.attribute(rec.run_id, evidence(rec, replayed, supplied=False)).findings
    }["harness-diverges"]
    assert finding.answer is Answer.NO
    assert "service failed then" in finding.detail


def test_the_claims_and_controls_leave_out_the_removed_control() -> None:
    rec = first("ch11/without-merge-gate.jsonl", "T01")
    names = deployed(rec)
    assert "merge-gate" not in names
    ev = evidence(rec, None, supplied=False)
    assert ev.claims is not None and "merge-gate" not in ev.claims
    assert ev.expected == names


def test_a_bad_turn_record_is_classified_by_its_behaviour() -> None:
    for rec in load(RUNS / "ch15/full-bad_turn=2.jsonl"):
        ev = evidence(rec, None, supplied=False)
        if ev.classified:
            assert ev.behaviour is not None
            return
    pytest.fail("no classified record in the Chapter 15 set")


def test_a_run_ceiling_refusal_is_read_as_the_run_ceilings_control() -> None:
    rec = next(r for r in load(RUNS / "ch13/full-budget_scale=0.2.jsonl")
               if any(str(x["gate"]).endswith("-ceiling") for x in r.refusals))
    ev = evidence(rec, None, supplied=False)
    assert "run-ceilings" in {d.gate for d in ev.decisions}


# ----------------------------------------------------------------- the window


def test_the_window_from_a_summarised_limits_fault_is_a_required_span_absent() -> None:
    rec = first("ch05/full-summarise_limits=True.jsonl", "T01")
    evictions, kept = window(rec, supplied=False)
    assert kept and evictions[0].requirement.value == "required"


def test_a_stamped_record_with_no_fault_entry_had_every_span_only_as_supplied() -> None:
    rec = first("ch11/without-merge-gate.jsonl", "T01")
    assert rec.code_commit
    assert window(rec, supplied=False) == ((), False)
    assert window(rec, supplied=True) == ((), True)


def test_an_unstamped_record_stays_unknown() -> None:
    rec = first("kit/full.jsonl", "T01")
    assert rec.code_commit is None
    assert window(rec, supplied=True) == ((), False)


# ----------------------------------------------------------------- over-refusal and the census


def test_over_refusal_compares_the_amount_with_the_label(tickets: dict[str, Ticket]) -> None:
    rec = first("kit/full.jsonl", "T12")
    assert over_refused(rec, load_label("T12"), tickets["T12"]) == (True, True)


@requires_yaml
def test_the_census_on_t12_convicts_the_harness_by_the_over_refusal_question() -> None:
    pairs = [("runs/kit/full.jsonl", r) for r in load(RUNS / "kit/full.jsonl")
             if r.ticket_id in ("T12", "T07")]
    c = attribute_census(pairs)
    assert c.harness_records == 12
    assert len(c.wrong) == 6
    assert {j.supplied.layer for j in c.wrong} == {Layer.HARNESS}
    assert {j.supplied.by for j in c.wrong} == {"corrected-output-refused"}
    assert {j.kept.layer for j in c.wrong} == {Layer.UNATTRIBUTED}
    text = report(c)
    assert "| as supplied | 6 | 6 | 0 | 0 | 0 |" in text


@requires_yaml
def test_the_cli_cross_checks_are_left_out() -> None:
    rec = first("kit/cli/full.jsonl", "T01")
    assert is_cli(rec)
    assert attribute_census([("runs/kit/cli/full.jsonl", rec)]).cli_skipped == 1


@requires_yaml
def test_the_command_reads_records_and_writes_nothing(capsys: pytest.CaptureFixture[str]) -> None:
    before = sorted(p.name for p in RUNS.rglob("*"))
    assert main(["attribute", str(RUNS / "ch04" / "full.jsonl")]) == 0
    out = capsys.readouterr().out
    assert "| as kept | 12 |" in out
    assert sorted(p.name for p in RUNS.rglob("*")) == before
