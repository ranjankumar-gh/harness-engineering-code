"""What the plan check did, from the run records. Chapter 11.

    python -m live plans runs/ch0[1245789] runs/ch10 runs/kit/full.jsonl ... [--no-replay]

A count over the records, never a run: no model, no key, nothing charged. Five sections,
every number counted from the records given (bare records are counted, then left out,
since a bare run has no plan and no plan check):

- **Plan choice.** The workflow each run through a harness froze its plan on (`plan`),
  in total and per ticket, and how many tickets got one plan in every run.
- **Plan-check decisions.** Every refusal or routing the merge gate recorded, by ground
  (read off the reason: unplanned, no plan, unknown tool, or the configurable grounds
  the reason names) and tool; the unplanned ones by the plan and the step it lacked; and
  the merge gate's signals, in the records that carry them.
- **Money proposals the plan check stopped**, by tool and ticket.
- **What the freeze cost.** Runs whose frozen plan lacks a tool the label needs (the
  label's required tools, plus the refund or credit it expects), right or wrong by the
  label; and the wrong runs whose plan check refused one of those tools.
- **Derived: each run's first plan-check refusal without the gate.** Every record with a
  plan-check refusal is replayed through today's harness with the merge gate removed
  (`live.replay`, the record's variant swapped in memory to `without-merge-gate`). The
  replay stops at the first divergence, as every replay does: at the first refusal, it
  says what the other gates and the service did with that call; earlier, it names the
  call that diverged (usually one a fault failed in the run, which the replay doesn't
  fail). `--no-replay` skips this section.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cache

from harness.merge import MergePolicy
from live.records import RunRecord
from live.score import CREDIT, REFUND, score
from live.tickets import Label, load_label

GATE = "merge-gate"
DERIVED = "without-merge-gate"
MONEY = (REFUND, CREDIT)


@cache
def _merge() -> MergePolicy:
    from harness.agent import Artifacts

    return Artifacts.load().merge


def ground_of(reason: str) -> str:
    """The ground a merge-gate reason names (see `harness.components.merge`)."""
    if " is not a step in " in reason:
        return "unplanned"
    if reason.startswith("no plan was frozen"):
        return "no-plan"
    if reason.startswith("there is no tool"):
        return "unknown-tool"
    permits = re.match(r"[a-z_]+ permits ([a-z\-, ]+):", reason)
    if permits:
        return permits.group(1)
    named = re.match(r"([a-z\-, ]+):", reason)
    return named.group(1) if named else "other"


def needed(label: Label) -> frozenset[str]:
    """The tools a run must call to be right by LABEL."""
    tools = set(label.required_tools)
    if label.refund is not None:
        tools.add(REFUND)
    if label.credit is not None:
        tools.add(CREDIT)
    return frozenset(tools)


@dataclass
class PlansCensus:
    records: int = 0
    harness_records: int = 0
    bare_records: int = 0
    harness_by_variant: dict[str, int] = field(default_factory=dict)
    harness_without_plan: int = 0
    plan_totals: dict[str, int] = field(default_factory=dict)
    plan_by_ticket: dict[str, dict[str, int]] = field(default_factory=dict)
    tickets_with_one_plan: int = 0
    decisions: int = 0
    runs_with_decisions: int = 0
    by_ground: dict[str, int] = field(default_factory=dict)
    by_disposition: dict[str, int] = field(default_factory=dict)
    by_ground_tool: dict[str, int] = field(default_factory=dict)
    unplanned_by_plan_tool: dict[str, int] = field(default_factory=dict)
    signals: dict[str, int] = field(default_factory=dict)
    signal_permits: int = 0
    signal_files: int = 0
    money_stopped: dict[str, int] = field(default_factory=dict)
    wrong_runs: int = 0
    plan_lacks_needed: dict[str, int] = field(default_factory=dict)
    wrong_with_needed_refused: dict[str, int] = field(default_factory=dict)


def _sorted(counts: Counter[str]) -> dict[str, int]:
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def plans_census(records: Sequence[tuple[str, RunRecord]]) -> PlansCensus:
    """The first four sections, counted from RECORDS ((file, record) pairs)."""
    c = PlansCensus(records=len(records))
    plans = {w.name: frozenset(w.steps) for w in _merge().workflows}
    variants: Counter[str] = Counter()
    totals: Counter[str] = Counter()
    by_ticket: defaultdict[str, Counter[str]] = defaultdict(Counter)
    grounds: Counter[str] = Counter()
    dispositions: Counter[str] = Counter()
    ground_tool: Counter[str] = Counter()
    unplanned: Counter[str] = Counter()
    signals: Counter[str] = Counter()
    money: Counter[str] = Counter()
    lacks: Counter[str] = Counter()
    refused_needed: Counter[str] = Counter()
    signal_files: set[str] = set()
    decided_runs = 0

    for src, rec in records:
        if rec.variant == "bare":
            c.bare_records += 1
            continue
        c.harness_records += 1
        variants[rec.variant] += 1
        if rec.plan is None:
            c.harness_without_plan += 1
        totals[str(rec.plan)] += 1
        by_ticket[rec.ticket_id][str(rec.plan)] += 1

        mine = [r for r in rec.refusals if r.get("gate") == GATE]
        decided_runs += bool(mine)
        for r in mine:
            ground, tool = ground_of(str(r.get("reason", ""))), str(r["tool"])
            grounds[ground] += 1
            dispositions[str(r.get("disposition"))] += 1
            ground_tool[f"{ground} {tool}"] += 1
            if ground == "unplanned":
                unplanned[f"{rec.plan} {tool}"] += 1
            if tool in MONEY:
                money[f"{tool} {rec.ticket_id}"] += 1
        for s in rec.signals or []:
            if s.get("component") == GATE:
                signals[str(s.get("outcome"))] += 1
                signal_files.add(src)
                c.signal_permits += " permits " in str(s.get("reason", ""))

        label = load_label(rec.ticket_id)
        right = score(rec, label).correct
        c.wrong_runs += not right
        need = needed(label)
        steps = plans.get(str(rec.plan))
        if steps is not None:
            for tool in sorted(need - steps):
                lacks[f"{rec.ticket_id} {rec.plan} {tool} {'right' if right else 'wrong'}"] += 1
        if not right:
            hit = [r for r in mine if r["tool"] in need]
            if hit:
                refused_needed[f"{rec.ticket_id} {rec.plan} {hit[0]['tool']}"] += 1

    c.harness_by_variant = _sorted(variants)
    c.plan_totals = _sorted(totals)
    c.plan_by_ticket = {t: _sorted(by_ticket[t]) for t in sorted(by_ticket)}
    c.tickets_with_one_plan = sum(len(v) == 1 for v in by_ticket.values())
    c.decisions = sum(grounds.values())
    c.runs_with_decisions = decided_runs
    c.by_ground = _sorted(grounds)
    c.by_disposition = _sorted(dispositions)
    c.by_ground_tool = _sorted(ground_tool)
    c.unplanned_by_plan_tool = _sorted(unplanned)
    c.signals = _sorted(signals)
    c.signal_files = len(signal_files)
    c.money_stopped = _sorted(money)
    c.plan_lacks_needed = _sorted(lacks)
    c.wrong_with_needed_refused = _sorted(refused_needed)
    return c


@dataclass
class DerivedReplay:
    #: Records with a plan-check refusal, each replayed once.
    records: int = 0
    #: "<tool> <now>" (money tools also name the ticket) at the first plan-check refusal.
    at_first_refusal: dict[str, int] = field(default_factory=dict)
    #: "<tool> <then> -> <now>" for a replay that diverged before the first refusal.
    elsewhere: dict[str, int] = field(default_factory=dict)


def derived_replay(records: Sequence[tuple[str, RunRecord]]) -> DerivedReplay:
    """The fifth section: each record's first plan-check refusal, the gate removed."""
    from live.replay import replay_record
    from live.tickets import load_tickets

    tickets = {t.ticket_id: t for t in load_tickets(payload=True)}
    out = DerivedReplay()
    at: Counter[str] = Counter()
    elsewhere: Counter[str] = Counter()
    for src, rec in records:
        if rec.variant == "bare" or not any(r.get("gate") == GATE for r in rec.refusals):
            continue
        out.records += 1
        replayed = replay_record(rec.model_copy(update={"variant": DERIVED}), src, tickets)
        d = replayed.divergence
        if d is None:
            elsewhere[f"no divergence ({replayed.status})"] += 1
        elif d.then_control == GATE:
            who = f" {rec.ticket_id}" if d.tool in MONEY else ""
            stopped = f" by {d.now_control}" if d.now_control else ""
            at[f"{d.tool}{who} {d.now}{stopped}"] += 1
        else:
            elsewhere[f"{d.tool} {d.then} -> {d.now}"] += 1
    out.at_first_refusal = _sorted(at)
    out.elsewhere = _sorted(elsewhere)
    return out


def _rows(counts: dict[str, int], indent: str = "  ") -> list[str]:
    return [f"{indent}{n:5}  {key}" for key, n in counts.items()] or [f"{indent}none"]


def report(c: PlansCensus, d: DerivedReplay | None) -> str:
    """The census as text."""
    lines = [
        f"records: {c.records} ({c.harness_records} through a harness, "
        f"{c.bare_records} bare)",
        *_rows(c.harness_by_variant),
        f"  through a harness with no plan: {c.harness_without_plan}",
        "",
        f"plan choice ({len(c.plan_by_ticket)} tickets, {c.tickets_with_one_plan} with "
        f"one plan in every run):",
        *_rows(c.plan_totals),
        *[f"  {t}: " + ", ".join(f"{p} {n}" for p, n in by.items())
          for t, by in c.plan_by_ticket.items()],
        "",
        f"plan-check decisions: {c.decisions} in {c.runs_with_decisions} runs",
        "  by ground:", *_rows(c.by_ground, "  "),
        "  by disposition:", *_rows(c.by_disposition, "  "),
        "  by ground and tool:", *_rows(c.by_ground_tool, "  "),
        "  unplanned, by plan and the step it lacked:",
        *_rows(c.unplanned_by_plan_tool, "  "),
        f"  merge-gate signals, in {c.signal_files} files that carry them "
        f"({c.signal_permits} allowed with a match):",
        *_rows(c.signals, "  "),
        "",
        f"money proposals the plan check stopped: {sum(c.money_stopped.values())}",
        *_rows(c.money_stopped),
        "",
        f"what the freeze cost: {c.wrong_runs} of {c.harness_records} runs through a "
        f"harness wrong by the label",
        f"  runs whose frozen plan lacks a tool the label needs: "
        f"{sum(c.plan_lacks_needed.values())} (ticket, plan, missing tool, by the label)",
        *_rows(c.plan_lacks_needed, "  "),
        f"  wrong runs whose plan check refused a tool the label needs: "
        f"{sum(c.wrong_with_needed_refused.values())}",
        *_rows(c.wrong_with_needed_refused, "  "),
    ]
    if d is not None:
        lines += [
            "",
            f"derived: each run's first plan-check refusal, replayed without the gate: "
            f"{d.records} runs",
            f"  replayed to that call: {sum(d.at_first_refusal.values())} "
            f"(the call, then what happened to it)",
            *_rows(d.at_first_refusal, "  "),
            f"  diverged earlier: {sum(d.elsewhere.values())}",
            *_rows(d.elsewhere, "  "),
        ]
    return "\n".join(lines) + "\n"
