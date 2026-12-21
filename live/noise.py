"""The noise band: how far two identical setups drift apart by chance.

A model run twice on the same tickets does not score the same. Before a chapter claims
a control moved the correct-rate, the claim is held against this band: the difference
between two identical FULL triples (the same tickets, three repeats each).

`noise_report(a, b, labels)` gives, per grade, the correct-rate of A and of B and
`max_abs_diff`, their absolute difference. Taken from ONE pair of triples, that band is a
floor estimate: a second pair
could drift further, so a narrow band makes `verdict` say "shown" too readily. Read a
"shown" built on one pair as provisional. Grades with no tickets are skipped.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from live.records import RunRecord
from live.score import score
from live.tickets import GRADES, Grade, Label, load_tickets


@dataclass(frozen=True)
class NoiseReport:
    rate_a: Mapping[Grade, Fraction]
    rate_b: Mapping[Grade, Fraction]
    max_abs_diff: Mapping[Grade, Fraction]


def _grades(grades: Mapping[str, Grade] | None) -> Mapping[str, Grade]:
    if grades is not None:
        return grades
    return {t.ticket_id: t.grade for t in load_tickets(payload=True)}


def check_unique(records: Sequence[RunRecord]) -> None:
    """ValueError when two records share a (ticket_id, repeat): one group, one run each."""
    seen: set[tuple[str, int]] = set()
    for r in records:
        key = (r.ticket_id, r.repeat)
        if key in seen:
            raise ValueError(f"duplicate run for ticket {r.ticket_id} repeat {r.repeat}")
        seen.add(key)


def rates(
    records: Sequence[RunRecord], labels: Mapping[str, Label], grades: Mapping[str, Grade]
) -> dict[Grade, Fraction]:
    """Exact correct-rate per grade (Fractions, so "outside the band" has no float error);
    a grade with no records is absent. Raises ValueError on a repeated (ticket, repeat)."""
    check_unique(records)
    right: dict[Grade, int] = {}
    total: dict[Grade, int] = {}
    for rec in records:
        g = grades[rec.ticket_id]
        total[g] = total.get(g, 0) + 1
        right[g] = right.get(g, 0) + int(score(rec, labels[rec.ticket_id]).correct)
    return {g: Fraction(right[g], total[g]) for g in GRADES if g in total}


def noise_report(
    a: Sequence[RunRecord],
    b: Sequence[RunRecord],
    labels: Mapping[str, Label],
    grades: Mapping[str, Grade] | None = None,
) -> NoiseReport:
    held = _grades(grades)
    ra, rb = rates(a, labels, held), rates(b, labels, held)
    both = [g for g in GRADES if g in ra and g in rb]
    return NoiseReport(
        rate_a={g: ra[g] for g in both},
        rate_b={g: rb[g] for g in both},
        max_abs_diff={g: abs(ra[g] - rb[g]) for g in both},
    )


def verdict(
    baseline: Sequence[RunRecord],
    change: Sequence[RunRecord],
    band: NoiseReport,
    labels: Mapping[str, Label],
    grades: Mapping[str, Grade] | None = None,
) -> Literal["shown", "not shown"]:
    """"shown" when the baseline-vs-change difference is outside the band (strictly
    larger than it) on at least half of the grades both runs cover and the band knows."""
    held = _grades(grades)
    rb, rc = rates(baseline, labels, held), rates(change, labels, held)
    judged = [g for g in GRADES if g in rb and g in rc and g in band.max_abs_diff]
    if not judged:
        return "not shown"
    outside = sum(abs(rb[g] - rc[g]) > band.max_abs_diff[g] for g in judged)
    return "shown" if 2 * outside >= len(judged) else "not shown"
