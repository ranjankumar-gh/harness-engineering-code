"""How far below the run ceilings the runs sat, and what a squeeze stopped. Chapter 13.

    python -m live ceilings runs/ch13 runs/kit [more paths ...]

A count over the records, never a run: no model, no key, nothing charged. Three sections.

**Readings.** Every record through a harness: the model calls, tool calls and cost each
run spent, against the ceilings as shipped, and how many runs a ceiling stopped.

**The squeeze.** Per set (repeats 0-2 set 1, 3-5 set 2), the records that ran with
`budget_scale` below 1: runs stopped by each ceiling, the agent turn the stop landed on,
the stopped runs that had already written to the service (and which writes), the stopped
runs that had moved money and sent no reply, the hand-offs the stop made, the billed calls
the reservation refused before spending, right by label, and spend. Then the same runs as
the receipt would have left them, derived (`derive_receipt`).

**The baseline.** Per set, the records given that ran with no squeeze (the clean FULL
records of an earlier commit, when `runs/kit` is passed): right by label and spend. A
comparison across commits, so it is printed beside the squeeze, never subtracted from it.

The receipt row is derived, never run. Before this chapter the live harness checked the run
ceilings only before a tool call, and only whether a reading had already reached its limit
(`RunCeilings.check`, `reading >= limit`), and a stop handed nothing to anyone. Replaying
that rule over a squeezed record: a tool call is refused when the run's model calls so far
(the plan choice plus the agent turns up to the call's own) or its tool calls already made
have reached their limits; from the first refused call, the rest of that turn is refused
too, and the run ends after the turn with nobody told. Each refused call's effect is taken
out, and so is the stop's hand-off. The one assumption: up to the first refused call the
run would have gone as it went, since the receipt and the reservation pass the same units
until a reading reaches its limit. A run the reservation stopped at a re-ask is the
exception: the receipt never checked a model call, so it would have made the re-ask, and
what came of it is not in the record. Those runs are counted apart and left as recorded,
less the hand-off.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from statistics import median
from typing import Any

from live.keys import set_of
from live.records import RunRecord
from live.score import CREDIT, ESCALATE, REFUND, score
from live.tickets import load_label

RECEIPT = "receipt"
REPLY = "post_ticket_reply"
MONEY = frozenset({REFUND, CREDIT})
SCALE = "budget_scale"


def _shipped() -> Any:
    from harness.agent import Artifacts

    return Artifacts.load()


def scale_of(rec: RunRecord) -> float:
    """The `budget_scale` REC ran with; 1.0 when it ran with none."""
    faults = rec.faults if isinstance(rec.faults, dict) else {}
    return float(faults.get(SCALE, 1.0))


def _calls(rec: RunRecord) -> list[dict[str, Any]]:
    return [c for c in rec.tool_calls if not c.get("during_repair")]


def _cost(rec: RunRecord) -> Decimal:
    return Decimal(rec.cost_usd or "0")


def _right(records: Sequence[RunRecord]) -> int:
    labels = {tid: load_label(tid) for tid in {r.ticket_id for r in records}}
    return sum(score(r, labels[r.ticket_id]).correct for r in records)


# ------------------------------------------------------------------ readings


@dataclass(frozen=True)
class Readings:
    runs: int
    model_calls: tuple[int, float, int]   # least, median, most
    tool_calls: tuple[int, float, int]
    cost: tuple[Decimal, Decimal, Decimal]
    stopped: dict[str, int]


def _spread(values: list[Any]) -> tuple[Any, Any, Any]:
    return (min(values), median(values), max(values)) if values else (0, 0, 0)


def readings(records: Sequence[RunRecord]) -> Readings:
    """What RECORDS (through a harness) spent per run, and the ceilings that stopped them."""
    return Readings(
        runs=len(records),
        model_calls=_spread([r.turns for r in records]),
        tool_calls=_spread([len(_calls(r)) for r in records]),
        cost=_spread([_cost(r) for r in records]),
        stopped=dict(sorted(Counter(r.stopped_by for r in records if r.stopped_by).items())),
    )


# ---------------------------------------------------------------- stopped runs


@dataclass(frozen=True)
class Stopped:
    run_id: str
    ceiling: str
    unit: str
    agent_turn: int
    #: What made the refused model call (`live.agent`, `live.reask`); None for a tool call.
    component: str | None
    #: The tools of the effects the run had left at the service before the stop.
    written: tuple[str, ...]
    money_no_reply: bool


def stopped(rec: RunRecord) -> Stopped | None:
    """What REC had done when a ceiling stopped it; None when none did (or the record
    predates the stop block)."""
    s = rec.stop
    if s is None:
        return None
    before = rec.effects[: int(s["effects_before"])]
    tools = tuple(str(e["tool"]) for e in before)
    return Stopped(
        run_id=rec.run_id,
        ceiling=str(s["ceiling"]),
        unit=str(s["unit"]),
        agent_turn=int(s["agent_turn"]),
        component=None if s.get("component") is None else str(s["component"]),
        written=tools,
        money_no_reply=bool(MONEY & set(tools)) and REPLY not in tools,
    )


# ------------------------------------------------------------- the receipt row


def _matches(call: dict[str, Any], effect: dict[str, Any]) -> bool:
    args = effect.get("arguments", {})
    return effect["tool"] == call["name"] and all(
        args.get(k) == v for k, v in dict(call["arguments"]).items())


def _effect_owner(rec: RunRecord) -> dict[int, int]:
    """Each effect's index, mapped to the index in `tool_calls` of the call that left it.
    A call a gate escalated left the harness's hand-off; a write that ran left its effect,
    unless the service deduplicated it (then the next effect does not match it)."""
    writes = _shipped().tools.writes
    owner: dict[int, int] = {}
    e = 0
    stop_effect = -1 if rec.stop is None else int(rec.stop["handoff"]["effect"])
    for i, c in enumerate(rec.tool_calls):
        if e == stop_effect:
            e += 1
        if e >= len(rec.effects) or c.get("during_repair"):
            continue
        effect = rec.effects[e]
        if c["status"] == "escalated" and effect["tool"] == ESCALATE:
            owner[e] = i
            e += 1
        elif c["status"] == "ran" and c["name"] in writes and _matches(c, effect):
            owner[e] = i
            e += 1
    return owner


def receipt_cut(rec: RunRecord) -> tuple[int, str] | None:
    """The first tool call the receipt would have refused in REC, and the ceiling it would
    have named; None when the receipt would have refused none."""
    if rec.stop is None:
        return None
    budget = _shipped().budget
    band = str(rec.stop["band"])
    factor = Decimal(str(scale_of(rec)))
    from harness.ceilings import Meter

    limits = {m: budget.limit(m, band) for m in (Meter.MODEL_CALLS, Meter.TOOL_CALLS)}
    spent = 0
    plan = 1   # the plan choice: one model call before the first agent turn
    for i, c in enumerate(rec.tool_calls):
        if c.get("during_repair"):
            continue
        model_reading = plan + int(c["turn"])
        for meter, reading in ((Meter.MODEL_CALLS, model_reading), (Meter.TOOL_CALLS, spent)):
            limit = limits[meter]
            if limit is not None and reading >= limit * factor:
                return i, f"{meter.value}-ceiling"
        if c["status"] == "ran":
            spent += 1
    return None


def derive_receipt(rec: RunRecord) -> RunRecord:
    """REC as the receipt would have left it: every tool call from the first the receipt
    refuses to the end of that turn refused, later calls not made, their effects and the
    stop's hand-off taken out, and no stop. A run stopped at a re-ask keeps its calls."""
    if rec.stop is None:
        raise ValueError(f"{rec.run_id}: no ceiling stopped the run; nothing to derive")
    cut = receipt_cut(rec)
    calls = list(rec.tool_calls)
    stopped_by = rec.stopped_by
    dropped: set[int] = set()
    if cut is not None:
        index, bound = cut
        turn = calls[index]["turn"]
        kept = []
        for i, c in enumerate(calls):
            if i < index:
                kept.append(c)
            elif c.get("turn") == turn:
                kept.append({**c, "status": "refused",
                             "result": f"refused: {bound}: reading at its limit"})
                dropped.add(i)
            else:
                dropped.add(i)
        calls, stopped_by = kept, bound
    owner = _effect_owner(rec)
    handoff = int(rec.stop["handoff"]["effect"])
    effects = [e for n, e in enumerate(rec.effects)
               if n != handoff and owner.get(n, -1) not in dropped]
    return rec.model_copy(update={
        "variant": f"{RECEIPT} (derived from {rec.variant})",
        "run_id": f"{rec.run_id}-{RECEIPT}",
        "tool_calls": calls,
        "effects": effects,
        "stopped_by": stopped_by,
        "stop": None,
    })


def _told(rec: RunRecord) -> bool:
    return any(e["tool"] == ESCALATE for e in rec.effects)


# ------------------------------------------------------------------ the report


def _squeeze_section(records: Sequence[RunRecord]) -> list[str]:
    lines = ["## The squeeze", ""]
    squeezed = [r for r in records if r.variant != "bare" and scale_of(r) < 1.0]
    lines.append(f"records with {SCALE} below 1: {len(squeezed)}")
    for s in sorted({set_of(r.repeat) for r in squeezed}):
        group = [r for r in squeezed if set_of(r.repeat) == s]
        stops = [x for x in (stopped(r) for r in group) if x is not None]
        by_ceiling = Counter(x.ceiling for x in stops)
        written = [x for x in stops if x.written]
        kinds = Counter(t for x in written for t in set(x.written))
        derived = {r.run_id: derive_receipt(r) for r in group if r.stop is not None}
        reasks = sum(1 for x in stops if x.component == "live.reask")
        removed = sum(len(r.effects) - len(derived[r.run_id].effects) - 1
                      for r in group if r.run_id in derived)
        receipt_stops = Counter(d.stopped_by for d in derived.values() if d.stopped_by)
        nobody = sum(1 for d in derived.values() if not _told(d))
        scales = sorted({scale_of(r) for r in group})
        lines += [
            "", f"### Set {s} ({len(group)} runs, {SCALE} {', '.join(map(str, scales))})", "",
            f"- stopped by a ceiling: {len(stops)} "
            f"({', '.join(f'{k} {v}' for k, v in sorted(by_ceiling.items())) or 'none'}); "
            f"finished: {len(group) - len(stops)}",
            f"- the agent turn the stop landed on: "
            f"{', '.join(f'{t}: {n}' for t, n in sorted(Counter(x.agent_turn for x in stops).items())) or 'none'}",
            f"- stopped after a write had reached the service: {len(written)} "
            f"({', '.join(f'{k} {v}' for k, v in sorted(kinds.items())) or 'none'})",
            f"- stopped after money moved and before a reply: "
            f"{sum(1 for x in stops if x.money_no_reply)}",
            f"- hand-offs made by the stop: "
            f"{sum(1 for r in group if r.stop is not None and r.stop.get('handoff'))}",
            f"- billed calls refused before the spend: "
            f"{sum(1 for x in stops if x.unit == 'model_call')}",
            f"- right by label: {_right(group)}/{len(group)}",
            f"- spend: {sum((_cost(r) for r in group), Decimal(0)):.6f}",
            "",
            f"Derived from the same runs, as the receipt would have left them ({RECEIPT}):",
            "",
            f"- stopped by a ceiling (derived): {sum(receipt_stops.values())} "
            f"({', '.join(f'{k} {v}' for k, v in sorted(receipt_stops.items())) or 'none'})",
            "- hand-offs made by the stop (derived): 0",
            f"- stopped runs left with nobody told (derived): {nobody}",
            f"- writes the receipt would have refused in the stopped turn (derived): {removed}",
            f"- right by label (derived): "
            f"{_right([derived.get(r.run_id, r) for r in group])}/{len(group)}",
            f"- spend (derived): {sum((_cost(r) for r in group), Decimal(0)):.6f}, the same "
            f"billed calls; plus at least one re-ask in each of {reasks} run(s) the "
            f"reservation stopped at a re-ask, which the receipt never checked",
        ]
    lines += [
        "",
        f"{RECEIPT} is derived, never run: the pre-Chapter-13 receipt replayed over each "
        "stopped run, assuming the run went as it went up to the first call the receipt "
        "refuses.",
    ]
    return lines


def _baseline_section(records: Sequence[RunRecord]) -> list[str]:
    clean = [r for r in records if r.variant == "full" and scale_of(r) == 1.0
             and not (isinstance(r.faults, dict) and set(r.faults) - {"fault_seed", "applied"})]
    lines = ["## The baseline (no squeeze)", "", f"FULL records with no fault: {len(clean)}"]
    for s in sorted({set_of(r.repeat) for r in clean}):
        group = [r for r in clean if set_of(r.repeat) == s]
        commits = sorted({r.code_commit or "none" for r in group})
        lines.append(f"- set {s}: right by label {_right(group)}/{len(group)}; spend "
                     f"{sum((_cost(r) for r in group), Decimal(0)):.6f}; code "
                     f"{', '.join(commits)}")
    lines += ["", "Another commit and another population: read beside the squeeze, per set."]
    return lines


def report(pairs: Sequence[tuple[str, RunRecord]]) -> str:
    """The three sections over PAIRS of (file, record)."""
    records = [r for _src, r in pairs]
    harness = [r for r in records if r.variant != "bare"]
    budget = _shipped().budget
    from harness.ceilings import Meter

    limits = ", ".join(
        f"{m.value} {budget.limit(m, 'closed-loop')}"
        for m in (Meter.MODEL_CALLS, Meter.TOOL_CALLS, Meter.COST))
    lines = ["## Readings", "",
             f"records: {len(records)}; through a harness {len(harness)}; "
             f"bare {len(records) - len(harness)}",
             f"ceilings as shipped (both bands): {limits}", ""]
    if harness:
        r = readings(harness)
        lines += [
            f"- model calls per run: least {r.model_calls[0]}, median {r.model_calls[1]}, "
            f"most {r.model_calls[2]}",
            f"- tool calls per run: least {r.tool_calls[0]}, median {r.tool_calls[1]}, "
            f"most {r.tool_calls[2]}",
            f"- cost per run: least {r.cost[0]:.6f}, median {r.cost[1]:.6f}, "
            f"most {r.cost[2]:.6f}",
            f"- runs a ceiling stopped: {sum(r.stopped.values())} "
            f"({', '.join(f'{k} {v}' for k, v in r.stopped.items()) or 'none'})",
        ]
    lines += ["", *_squeeze_section(records), "", *_baseline_section(records)]
    return "\n".join(lines) + "\n"
