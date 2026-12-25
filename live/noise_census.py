"""How far two identical sets drift apart, over every setup the book ran twice. Chapter 16.

    python -m live noise-census runs/kit runs/ch01 runs/ch02 ... runs/ch15

A count over committed records, never a run. (`python -m live noise` is the command that
runs two new sets, and bills for them.)

A file counts as one same-setup pair when its records on the twenty main tickets all share
one setup (variant and faults) and one code version, and every ticket has exactly repeats
0 to 5: set 1 is repeats 0-2, set 2 is repeats 3-5, sixty runs each. Payload copies in the
same file are left out, and so are the CLI cross-checks (`live.attribute.is_cli`).

Per pair: right by label in each set, the gap in total and the largest gap on one grade,
counted in runs; and the mixed cells, the tickets whose six runs did not all go the same
way. The gaps are read against Chapter 5's minimum gap (more than 2 runs in each set). One
pair gives one set-to-set comparison, so "in each set" cannot be checked on it: what the
census can say is how often pure drift alone passes 2.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from live.attribute import is_cli
from live.records import RunRecord
from live.score import score
from live.tickets import GRADES, Grade, Label, load_label, load_tickets

#: Chapter 5's minimum gap: a difference must be more than this many runs in each set.
MINIMUM_GAP = 2
REPEATS = frozenset(range(6))


def setup_of(rec: RunRecord) -> tuple[str, str]:
    """The record's setup: its variant and its faults, bookkeeping (seed, applied) left out."""
    faults = {k: v for k, v in rec.faults.items() if k not in ("fault_seed", "applied")}
    return rec.variant, ",".join(f"{k}={faults[k]}" for k in sorted(faults))


@dataclass(frozen=True)
class Pair:
    source: str
    variant: str
    faults: str
    code: str
    right: tuple[int, int]
    #: Right per grade in each set.
    by_grade: dict[Grade, tuple[int, int]]
    #: Per ticket, its six runs in repeat order ("1" right, "0" wrong), for mixed ones.
    mixed: dict[str, str]

    @property
    def gap(self) -> int:
        return abs(self.right[0] - self.right[1])

    @property
    def grade_gap(self) -> tuple[int, Grade | None]:
        """The largest gap on one grade, and the grade (the first in order on a tie)."""
        best: tuple[int, Grade | None] = (0, None)
        for g in GRADES:
            if g in self.by_grade:
                a, b = self.by_grade[g]
                if abs(a - b) > best[0]:
                    best = (abs(a - b), g)
        return best


def pair_of(source: str, records: Sequence[RunRecord], main: dict[str, Grade],
            labels: dict[str, Label]) -> Pair | None:
    """RECORDS (one file) as a same-setup pair, or None if the file is not one."""
    recs = [r for r in records if r.ticket_id in main and not is_cli(r)]
    if not recs:
        return None
    if len({setup_of(r) for r in recs}) != 1 or len({r.code_commit for r in recs}) != 1:
        return None
    reps: dict[str, list[int]] = {}
    for r in recs:
        reps.setdefault(r.ticket_id, []).append(r.repeat)
    if set(reps) != set(main) or any(sorted(v) != sorted(REPEATS) for v in reps.values()):
        return None
    right = [0, 0]
    by_grade: dict[Grade, list[int]] = {}
    runs: dict[str, list[tuple[int, bool]]] = {}
    for r in recs:
        ok = score(r, labels[r.ticket_id]).correct
        s = 0 if r.repeat < 3 else 1
        right[s] += ok
        by_grade.setdefault(main[r.ticket_id], [0, 0])[s] += ok
        runs.setdefault(r.ticket_id, []).append((r.repeat, ok))
    mixed = {
        t: "".join("1" if ok else "0" for _, ok in sorted(v))
        for t, v in sorted(runs.items())
        if 0 < sum(ok for _, ok in v) < len(v)
    }
    variant, faults = setup_of(recs[0])
    return Pair(source, variant, faults, recs[0].code_commit or "none",
                (right[0], right[1]),
                {g: (v[0], v[1]) for g, v in by_grade.items()}, mixed)


def noise_census(records: Sequence[tuple[str, RunRecord]]) -> list[Pair]:
    """Every same-setup pair in RECORDS, (file, record) pairs, in file order."""
    main = {t.ticket_id: t.grade for t in load_tickets(payload=False)}
    labels = {tid: load_label(tid) for tid in main}
    by_file: dict[str, list[RunRecord]] = {}
    for source, rec in records:
        by_file.setdefault(source, []).append(rec)
    pairs = [pair_of(src, recs, main, labels) for src, recs in by_file.items()]
    return [p for p in pairs if p is not None]


def report(pairs: Sequence[Pair]) -> str:
    """The census as Markdown; every number counted from PAIRS."""
    gaps = Counter(p.gap for p in pairs)
    cells = 20 * len(pairs)
    mixed = sum(len(p.mixed) for p in pairs)
    harnessed = [p for p in pairs if p.variant != "bare"]
    lines = [
        "# Noise census: two identical sets, setup by setup",
        "",
        "Counted from the records; no model call. Set 1 is repeats 0-2, set 2 repeats 3-5.",
        "",
        "| file | setup | code | set 1 | set 2 | gap | largest gap on one grade | mixed tickets |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for p in pairs:
        g, grade = p.grade_gap
        setup = p.variant + (f" ({p.faults})" if p.faults else "")
        lines.append(
            f"| {Path(p.source).as_posix()} | {setup} | {p.code} | {p.right[0]} | "
            f"{p.right[1]} | {p.gap} | {g}{f' ({grade})' if grade else ''} | "
            f"{len(p.mixed)}{' ' + ' '.join(f'{t}:{s}' for t, s in p.mixed.items()) if p.mixed else ''} |"
        )
    lines += [
        "",
        f"- same-setup pairs: {len(pairs)}",
        "- gaps in total: " + ", ".join(f"{k} in {gaps[k]}" for k in sorted(gaps)),
        f"- pairs whose gap passes the minimum gap (more than {MINIMUM_GAP}): "
        f"{sum(p.gap > MINIMUM_GAP for p in pairs)}",
        f"- largest gap on one grade: {max((p.grade_gap[0] for p in pairs), default=0)}",
        f"- mixed ticket-and-setup cells: {mixed} of {cells}; through a harness: "
        f"{sum(len(p.mixed) for p in harnessed)} of {20 * len(harnessed)}",
    ]
    return "\n".join(lines) + "\n"
