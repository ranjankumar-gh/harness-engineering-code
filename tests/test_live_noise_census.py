"""Chapter 16's noise census: same-setup pairs in committed records, counted, never run."""

from __future__ import annotations

from pathlib import Path

from live.__main__ import main
from live.noise_census import noise_census, pair_of, report, setup_of
from live.records import load
from live.tickets import load_label, load_tickets

RUNS = Path(__file__).resolve().parents[1] / "runs"
MAIN = {t.ticket_id: t.grade for t in load_tickets(payload=False)}
LABELS = {tid: load_label(tid) for tid in MAIN}


def test_a_two_set_file_is_one_pair_with_its_gap_and_mixed_tickets() -> None:
    p = pair_of("x", load(RUNS / "ch08/without-retry-billing_503=2.jsonl"), MAIN, LABELS)
    assert p is not None
    assert p.right == (52, 55) and p.gap == 3
    assert p.grade_gap == (2, "hard")
    assert sorted(p.mixed) == ["T03", "T05", "T20"]


def test_a_one_set_file_is_not_a_pair() -> None:
    assert pair_of("x", load(RUNS / "ch01/full-format_drift=0.3.jsonl"), MAIN, LABELS) is None


def test_two_setups_in_one_file_are_not_a_pair() -> None:
    mixed = (load(RUNS / "ch08/full-billing_503=2.jsonl")
             + load(RUNS / "ch08/without-retry-billing_503=2.jsonl"))
    assert len({setup_of(r) for r in mixed}) == 2
    assert pair_of("x", mixed, MAIN, LABELS) is None


def test_payload_copies_in_a_pair_file_are_left_out() -> None:
    recs = load(RUNS / "ch05/full-summarise_limits=True.jsonl")
    assert any(r.ticket_id not in MAIN for r in recs)
    p = pair_of("x", recs, MAIN, LABELS)
    assert p is not None and p.right == (57, 57)


def test_the_census_reads_and_reports() -> None:
    assert noise_census([]) == []
    files = ["ch13/full-budget_scale=0.2.jsonl", "ch11/without-merge-gate.jsonl"]
    got = noise_census([(f, r) for f in files for r in load(RUNS / f)])
    text = report(got)
    assert "- same-setup pairs: 2" in text
    assert "- gaps in total: 0 in 1, 2 in 1" in text


def test_the_command_exits_zero() -> None:
    assert main(["noise-census", str(RUNS / "ch11" / "without-merge-gate.jsonl")]) == 0
