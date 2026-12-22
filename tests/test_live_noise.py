"""The noise band and the verdict, on hand-made records. No model."""

from __future__ import annotations

from live.noise import noise_report, verdict
from live.records import RunRecord
from live.tickets import Grade, Label
from decimal import Decimal

GRADES: dict[str, Grade] = {"E1": "easy", "E2": "easy", "H1": "hard", "H2": "hard"}
# every label wants a reply with no money moved, so a run with no effects is correct
LABELS = {
    t: Label(t, None, None, False, frozenset(), frozenset(), "r") for t in GRADES
}


def rec(ticket: str, good: bool, n: int = 0) -> RunRecord:
    effects = [] if good else [
        {"tool": "apply_credit", "arguments": {"amount": str(Decimal("5.00"))}}
    ]
    return RunRecord(
        run_id=f"{ticket}-{n}", ticket_id=ticket, variant="full", model="m", chapter="kit",
        repeat=n, started_at="t", turns=1, tool_calls=[], refusals=[], effects=effects,
        final={"action": "reply_only"}, outcome="resolved", error=None, tokens_in=0,
        tokens_out=0, cached_in=0, cost_usd="0", faults={},
    )


def runs(pattern: dict[str, bool]) -> list[RunRecord]:
    return [rec(t, ok, i) for i, (t, ok) in enumerate(pattern.items())]


ALL_GOOD = {"E1": True, "E2": True, "H1": True, "H2": True}


def test_noise_band_zero_for_identical_triples() -> None:
    rep = noise_report(runs(ALL_GOOD), runs(ALL_GOOD), LABELS, GRADES)
    assert rep.max_abs_diff == {"easy": 0.0, "hard": 0.0}
    assert rep.rate_a == {"easy": 1.0, "hard": 1.0}


def test_noise_report_diff_per_grade_and_skips_grades_without_tickets() -> None:
    b = runs({"E1": True, "E2": False})
    rep = noise_report(runs({"E1": True, "E2": True}), b, LABELS, GRADES)
    assert rep.max_abs_diff == {"easy": 0.5}
    assert "medium" not in rep.rate_a


def test_verdict_not_shown_inside_band() -> None:
    band = noise_report(runs(ALL_GOOD), runs({**ALL_GOOD, "E2": False}), LABELS, GRADES)
    change = runs({**ALL_GOOD, "E1": False})  # easy differs by 0.5, the band's own 0.5
    assert verdict(runs(ALL_GOOD), change, band, LABELS, GRADES) == "not shown"


def test_verdict_shown_outside_band_on_half_grades() -> None:
    band = noise_report(runs(ALL_GOOD), runs(ALL_GOOD), LABELS, GRADES)
    change = runs({"E1": False, "E2": True, "H1": True, "H2": True})  # easy only
    assert verdict(runs(ALL_GOOD), change, band, LABELS, GRADES) == "shown"  # 1 of 2
    far = runs({"E1": True, "E2": True, "H1": True, "H2": True})
    assert verdict(runs(ALL_GOOD), far, band, LABELS, GRADES) == "not shown"
