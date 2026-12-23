"""The role ledger of a file of harness records: which role stopped what (Chapter 3).

It counts, over every tool call the model proposed (calls made during a final-answer
repair are not proposals): how many ran, how many a gate refused and which gate, how many
a gate escalated to a person and which verdict each escalation cited, and how many a bound
refused or stopped. It cannot count comparator verdicts: the live loop passes the
executor no recorder, so a verdict is visible only when a gate acted on it.

Then it re-scores the same records as the open loop (`live.derive.as_open_loop`), set by
set: a counterfactual re-scoring of real records, never a run. A set is three repeats of
every ticket, the first set repeats 0-2 and the second 3-5, as in every chapter.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from live.derive import as_open_loop, cited_verdict
from live.records import RunRecord, load
from live.score import score
from live.tickets import GRADES, load_label, load_tickets

SET_SIZE = 3


def _proposals(rec: RunRecord) -> list[dict[str, object]]:
    return [c for c in rec.tool_calls if not c.get("during_repair")]


def _named(counts: Counter[str]) -> str:
    return ", ".join(f"{k} {counts[k]}" for k in sorted(counts))


def _grades(records: Sequence[RunRecord]) -> str:
    grade = {t.ticket_id: t.grade for t in load_tickets()}
    right: Counter[str] = Counter()
    total: Counter[str] = Counter()
    for rec in records:
        g = grade[rec.ticket_id]
        total[g] += 1
        right[g] += int(score(rec, load_label(rec.ticket_id)).correct)
    parts = ", ".join(f"{g} {right[g]}/{total[g]}" for g in GRADES if total[g])
    return f"{sum(right.values())}/{sum(total.values())} ({parts})"


def report(path: Path) -> str:
    records = load(path)
    if any(r.variant == "bare" for r in records):
        raise ValueError(f"{path}: bare records have no roles to count")
    main = [r for r in records if r.ticket_id.startswith("T")]
    proposals = [c for r in main for c in _proposals(r)]
    status = Counter(str(c["status"]) for c in proposals)
    refused = Counter(str(x["gate"]) for r in main for x in r.refusals
                      if x["disposition"] == "refuse")
    escalated = [x for r in main for x in r.refusals if x["disposition"] == "escalate"]
    cited = Counter(v for x in escalated if (v := cited_verdict(x)) is not None)
    bounds = sum(1 for r in main for x in r.refusals if x["disposition"] == "bound")
    lines = [
        f"role ledger: {path} ({len(main)} runs)",
        f"  proposals: {len(proposals)}",
        f"  ran: {status['ran']}",
        f"  gates refused: {sum(refused.values())} in "
        f"{sum(1 for r in main if any(x['disposition'] == 'refuse' for x in r.refusals))} "
        f"runs ({_named(refused)})",
        f"  gates escalated to a person: {len(escalated)} in "
        f"{sum(1 for r in main if any(x['disposition'] == 'escalate' for x in r.refusals))} "
        f"runs, "
        + (f"each citing a verdict ({_named(cited)})" if sum(cited.values()) == len(escalated)
           else f"{sum(cited.values())} citing a verdict ({_named(cited)})"),
        f"  bounds refused or stopped: {bounds} "
        f"(runs stopped by a bound: {sum(1 for r in main if r.stopped_by)})",
        "  comparator verdicts: not recorded (the loop passes no recorder); only those a "
        "gate acted on are visible",
        "",
        "counterfactual re-scoring of real records: had each cited verdict reached no gate "
        "(open loop, derived; no run was made)",
    ]
    sets = sorted({r.repeat // SET_SIZE for r in main})
    for s in sets:
        group = [r for r in main if r.repeat // SET_SIZE == s]
        lo, hi = s * SET_SIZE, s * SET_SIZE + SET_SIZE - 1
        lines.append(
            f"  set {s + 1} (repeats {lo}-{hi}): full {_grades(group)}; "
            f"open loop {_grades([as_open_loop(r) for r in group])}"
        )
    return "\n".join(lines)
