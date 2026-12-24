"""What a restart would owe, and what the resumed runs repeated. Chapter 12.

    python -m live resumes runs/ch12 runs/kit [more paths ...]

A count over the records, never a run: no model, no key, nothing charged. Three sections.

**Stopping points.** Every record, through a harness and bare apart: the points where a
process could stop after a tool call, how many of them fall after at least one write had
reached the service, and how many after a money write (a refund or a credit). A restart
from the top at any of those points owes every write before it. A write is any tool the
registry declares direction write, plus a hand-off a gate routed to a person.

**Argument identity.** Across repeats of one ticket in one record file (through a
harness), the first write of each kind: how many pairs carried identical arguments. A key
built from the arguments recognises a re-asked write only when they are identical, so
this is the key's question asked of independent repeats, a proxy for a re-asked turn.

**Resumed runs.** Per set (repeats 0-2 set 1, 3-5 set 2), the records that ran with
`crash_after_write`: runs crashed (the setting is in every run; it lands only in a run
that writes), runs resumed, and for each write kind the crash landed on, the runs where
the resumed model sent a write of the kind its crashed turn had made, where the key
recognised it, where it went out twice. Then right by label, and the two rows derived
from the same records:

- **new-identity** (`derive_new_identity`): the resume restored the run id, so a repeat of
  a write that reached the service before the crash carries the same key and is
  deduplicated. With a new run id the key misses, and each such repeat is a second effect.
  Restored as Chapter 10's `derive_without_keys` restores its repeats, and re-scored. The
  one assumption is Chapter 10's: the model's later turns do not depend on the response
  id it was shown.
- **plan-chosen-again** (`derive_late_freeze`): a resume that chose the plan again would
  freeze it on the restored window, which holds the customer's text, and the freeze
  raises (`LatePlan`). With no plan, the merge gate refuses every step: each call after
  the resume becomes refused and leaves no effect, and the run is re-scored. The one
  assumption: the run still ends the way it ended.
"""

from __future__ import annotations

import itertools
import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from live.keys import _money, set_of
from live.records import RunRecord
from live.score import CREDIT, ESCALATE, REFUND, score
from live.tickets import load_label

NEW_IDENTITY = "new-identity"
LATE_FREEZE = "plan-chosen-again"
FAULT = "crash_after_write"
MONEY = frozenset({REFUND, CREDIT})


def _writes() -> frozenset[str]:
    from harness.agent import Artifacts

    return Artifacts.load().tools.writes


def _calls(rec: RunRecord) -> list[dict[str, Any]]:
    return [c for c in rec.tool_calls if not c.get("during_repair")]


# ------------------------------------------------------------ stopping points


@dataclass(frozen=True)
class Points:
    runs: int
    #: Points after a tool call (one per call the model made, repairs excluded).
    points: int
    #: Of those, points after at least one write reached the service.
    after_write: int
    #: Of those, points after a refund or a credit.
    after_money: int
    #: Runs with a money write.
    money_runs: int
    #: Runs with at least one write.
    write_runs: int


def stopping_points(records: Sequence[RunRecord]) -> Points:
    """Where RECORDS could have stopped after a tool call, and what each stop would owe."""
    writes = _writes()
    points = after_write = after_money = money_runs = write_runs = 0
    for rec in records:
        calls = _calls(rec)
        n = len(calls)
        points += n
        # A call a gate escalated left a hand-off at the service, not the write it asked
        # for: an escalated refund moved no money.
        landed = [(i, str(c["name"]) if c["status"] == "ran" else ESCALATE)
                  for i, c in enumerate(calls)
                  if (c["name"] in writes and c["status"] == "ran")
                  or c["status"] == "escalated"]
        if landed:
            write_runs += 1
            after_write += n - landed[0][0]
        money = [i for i, name in landed if name in MONEY]
        if money:
            money_runs += 1
            after_money += n - money[0]
    return Points(len(records), points, after_write, after_money, money_runs, write_runs)


def _pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:.1f}%" if whole else "n/a"


# ---------------------------------------------------------- argument identity


def argument_identity(pairs: Sequence[tuple[str, RunRecord]]) -> dict[str, tuple[int, int]]:
    """Per write tool, (identical, pairs): across repeats of one ticket in one file, the
    first effect of the tool in each run, compared pairwise. Harness-routed hand-offs are
    not the model's write and are left out. Bare records are left out."""
    by: dict[tuple[str, str], list[RunRecord]] = defaultdict(list)
    for src, rec in pairs:
        if rec.variant != "bare":
            by[(src, rec.ticket_id)].append(rec)
    out: dict[str, tuple[int, int]] = {}
    for tool in sorted(_writes()):
        same = total = 0
        for runs in by.values():
            firsts = []
            for rec in runs:
                args = [json.dumps(e["arguments"], sort_keys=True) for e in rec.effects
                        if e["tool"] == tool and e["arguments"].get("routed_by") != "harness"]
                if args:
                    firsts.append(args[0])
            for x, y in itertools.combinations(firsts, 2):
                total += 1
                same += x == y
        out[tool] = (same, total)
    return out


# --------------------------------------------------------------- resumed runs


def crashed(rec: RunRecord) -> dict[str, Any] | None:
    """The `crash_after_write` injection that fired in REC, if one did."""
    applied = rec.faults.get("applied", []) if isinstance(rec.faults, dict) else []
    for a in applied:
        if a.get("fault") == FAULT:
            return dict(a)
    return None


def _resume(rec: RunRecord) -> dict[str, Any]:
    if rec.resume is None:
        raise ValueError(f"{rec.run_id}: the run did not resume; nothing to derive")
    return rec.resume


@dataclass(frozen=True)
class ResumedWrites:
    run_id: str
    crash_tool: str
    #: Write tools whose effect the crashed turn left at the service (the crashed call's
    #: own included): what the restored window does not show the model.
    owed: tuple[str, ...]
    #: Requests to an owed tool that reached the service after the resume.
    sent_again: int
    #: Of those, repeats the service deduplicated by their key.
    recognised: int
    #: Of those, second effects: requests that took effect again.
    twice: int
    #: The money the second effects moved.
    money_twice: Decimal = Decimal(0)
    by_tool: dict[str, int] = field(default_factory=dict)


def resumed_writes(rec: RunRecord) -> ResumedWrites:
    """What REC repeated after its resume, of the writes its crashed turn had made."""
    r = _resume(rec)
    owed = tuple(sorted({str(e["tool"]) for e in
                         rec.effects[r["effects_at_checkpoint"]:r["effects_before"]]}))
    later = rec.effects[r["effects_before"]:]
    again = [d for d in (rec.deduplicated or [])[r["deduplicated_before"]:]
             if d["tool"] in owed]
    twice = [e for e in later if e["tool"] in owed]
    return ResumedWrites(
        run_id=rec.run_id,
        crash_tool=str(r["crashed"]["tool"]),
        owed=owed,
        sent_again=len(again) + len(twice),
        recognised=len(again),
        twice=len(twice),
        money_twice=sum((_money(e) for e in twice), Decimal(0)),
        by_tool=dict(Counter(str(x["tool"]) for x in [*again, *twice])),
    )


def derive_new_identity(rec: RunRecord) -> RunRecord:
    """REC as if the resume had made a new run id: each repeat the service deduplicated
    after the resume, of a write that first took effect before the crash, restored as a
    second effect (appended; the scorer reads counts and amounts, not order)."""
    r = _resume(rec)
    dedup = list(rec.deduplicated or [])
    restored: list[dict[str, Any]] = []
    still: list[dict[str, Any]] = dedup[:r["deduplicated_before"]]
    for d in dedup[r["deduplicated_before"]:]:
        index = d.get("effect")
        if isinstance(index, int) and index < r["effects_before"]:
            first = rec.effects[index]
            restored.append({"tool": first["tool"], "arguments": dict(first["arguments"])})
        else:
            still.append(d)
    return rec.model_copy(update={
        "variant": f"{NEW_IDENTITY} (derived from {rec.variant})",
        "run_id": f"{rec.run_id}-{NEW_IDENTITY}",
        "effects": [*rec.effects, *restored],
        "deduplicated": still,
    })


def derive_late_freeze(rec: RunRecord) -> RunRecord:
    """REC as if the resume had frozen the plan again: the freeze raises on the restored
    window, the run has no plan, and every call after the resume is refused, leaving no
    effect and no repeat at the service."""
    r = _resume(rec)
    cut = r["tool_calls_before"]
    calls = []
    for i, c in enumerate(rec.tool_calls):
        if i >= cut and not c.get("during_repair"):
            c = {**c, "status": "refused",
                 "result": "refused: merge-gate: no plan (a re-freeze raised LatePlan)"}
        calls.append(c)
    return rec.model_copy(update={
        "variant": f"{LATE_FREEZE} (derived from {rec.variant})",
        "run_id": f"{rec.run_id}-{LATE_FREEZE}",
        "tool_calls": calls,
        "effects": list(rec.effects[:r["effects_before"]]),
        "deduplicated": list((rec.deduplicated or [])[:r["deduplicated_before"]]),
    })


def _after_resume(rec: RunRecord) -> int:
    """Calls the model made after the resume (repairs excluded)."""
    r = _resume(rec)
    return sum(1 for c in rec.tool_calls[r["tool_calls_before"]:]
               if not c.get("during_repair"))


def _resumed_section(records: Sequence[RunRecord]) -> list[str]:
    lines = ["## Resumed runs", ""]
    faulted = [r for r in records if isinstance(r.faults, dict) and FAULT in r.faults]
    lines.append(f"records with {FAULT}: {len(faulted)}")
    if not faulted:
        return lines
    labels = {tid: load_label(tid) for tid in {r.ticket_id for r in faulted}}
    for s in sorted({set_of(r.repeat) for r in faulted}):
        group = [r for r in faulted if set_of(r.repeat) == s]
        hit = [r for r in group if crashed(r) is not None]
        resumed = [r for r in group if r.resume is not None]
        refused = [r for r in resumed
                   if str(r.resume and r.resume.get("replay_bound", "")).startswith("refused")]
        writes = [resumed_writes(r) for r in resumed]
        identity = {r.run_id: derive_new_identity(r) for r in resumed}
        freeze = {r.run_id: derive_late_freeze(r) for r in resumed}

        def right(derived: dict[str, RunRecord]) -> int:
            return sum(score(derived.get(r.run_id, r), labels[r.ticket_id]).correct
                       for r in group)

        identity_second = sum(len(identity[r.run_id].effects) - len(r.effects)
                              for r in resumed)
        identity_money = sum(
            (sum((_money(e) for e in identity[r.run_id].effects[len(r.effects):]),
                 Decimal(0)) for r in resumed), Decimal(0))
        late = sum(1 for r in resumed if r.resume and r.resume["untrusted_at_resume"] > 0)
        refused_after = sum(_after_resume(r) for r in resumed)
        freeze_lost = sum(len(r.effects) - len(freeze[r.run_id].effects) for r in resumed)

        lines += [
            "", f"### Set {s} ({len(group)} runs)", "",
            f"- runs crashed: {len(hit)}",
            f"- runs the crash missed (no write reached the service): {len(group) - len(hit)}",
            f"- runs resumed: {len(resumed)}",
            f"- resumes the replay bound refused: {len(refused)}",
            f"- writes repeated after the resume: {sum(w.sent_again for w in writes)}, "
            f"deduplicated by the key: {sum(w.recognised for w in writes)}",
            f"- second effects after the resume (went out twice): "
            f"{sum(w.twice for w in writes)}, money "
            f"{sum((w.money_twice for w in writes), Decimal(0)):.2f}",
            "",
            "| the crash landed on | runs | sent again | recognised by the key "
            "| went out twice | went out twice, new identity (derived) |",
            "|---|---|---|---|---|---|",
        ]
        tools = sorted({w.crash_tool for w in writes})
        for tool in [*tools, "total"]:
            rows = [w for w in writes if tool in ("total", w.crash_tool)]
            ids = {w.run_id for w in rows}
            twice_new = sum(
                1 for r in resumed if r.run_id in ids
                and (resumed_writes(r).twice
                     or len(identity[r.run_id].effects) > len(r.effects)))
            lines.append(
                f"| {tool} | {len(rows)} | {sum(1 for w in rows if w.sent_again)} "
                f"| {sum(1 for w in rows if w.recognised)} "
                f"| {sum(1 for w in rows if w.twice)} | {twice_new} |")
        lines += [
            "",
            f"- right by label, {group[0].variant}: {right({})}/{len(group)}",
            f"- right by label, {NEW_IDENTITY} (derived): {right(identity)}/{len(group)}; "
            f"second effects restored {identity_second}, money {identity_money:.2f}",
            f"- {LATE_FREEZE} (derived): a re-freeze raises in {late} of {len(resumed)} "
            f"resumed runs (untrusted spans in the restored window); calls after the "
            f"resume refused {refused_after}; effects lost {freeze_lost}; right by label "
            f"{right(freeze)}/{len(group)}",
        ]
    lines += [
        "",
        f"{NEW_IDENTITY} and {LATE_FREEZE} are derived, never run. {NEW_IDENTITY}: each "
        "repeat the key recognised after the resume, of a write that took effect before "
        "the crash, restored as a second effect, assuming the model's later turns do not "
        f"depend on the id it was shown. {LATE_FREEZE}: every call after the resume "
        "refused, assuming the run still ends the way it ended.",
    ]
    return lines


def report(pairs: Sequence[tuple[str, RunRecord]]) -> str:
    """The three sections over PAIRS of (file, record)."""
    records = [r for _src, r in pairs]
    harness = [r for r in records if r.variant != "bare"]
    bare = [r for r in records if r.variant == "bare"]
    lines = ["## Stopping points", "",
             f"records: {len(records)}; through a harness {len(harness)}; bare {len(bare)}",
             ""]
    for name, group in (("through a harness", harness), ("bare", bare)):
        if not group:
            continue
        p = stopping_points(group)
        lines.append(
            f"- {name}: {p.points} points after a tool call in {p.runs} runs; after a "
            f"write {p.after_write} ({_pct(p.after_write, p.points)}); after a money write "
            f"{p.after_money} ({_pct(p.after_money, p.points)}, in {p.money_runs} runs)")
    lines += ["", "## Argument identity", "",
              "first write of each kind, pairs of repeats of one ticket in one file "
              "(through a harness):", ""]
    for tool, (same, total) in argument_identity(pairs).items():
        lines.append(f"- {tool}: {same} of {total} identical ({_pct(same, total)})")
    lines += ["", *_resumed_section(records)]
    return "\n".join(lines) + "\n"
