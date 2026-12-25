"""What band each run got, what the band gate did with it, and what a band read from the
setting would have done. Chapter 14.

    python -m live bands runs/ch14 runs/kit/full.jsonl [more paths ...]

A count over the records, plus one derived row by Chapter 6's replay; no model, no key,
nothing charged. Every number comes from the records it is given.

**The merged night.** Per set (repeats 0-2 set 1, 3-5 set 2), the records that ran with
`config_merge` (Chapter 1's seventh failure: every ticket configured as the daytime mode,
the rota left as each ticket arrived). Daytime tickets are each set's control: the fault
changes nothing for them. For each set:

- runs by band, from each record's `band` (Chapter 14 records it), daytime and overnight
  arrivals apart;
- the band gate's refusals and escalations, by tool;
- unreviewed refunds (an `issue_refund` effect: a refund that went to review was routed to
  a person and never ran), by arrival and by amount: at or below the unattended ceiling
  (closed-loop's `irreversible_ceiling`, 50.00) and above it;
- money that reached the world with nobody on shift, and the overnight runs that reached a
  person (an `escalate_to_human` effect, the model's or the harness's);
- right by label, all tickets, and the daytime tickets alone (the control).

**What the band read from the setting would have done (derived).** Before this chapter the
live probe set "a reviewer is reachable" from the mode, so a run configured as daytime got
act-within-bounds whoever was on shift. For each merged run whose band gate handed a write
to a person or refused it, the record is replayed through the same harness with that probe
(`setting_evidence`), call by call up to and including that first write, and the write is
re-decided: executed, handed to a person, or refused, and the money it would have moved
(a refund's invoice amount, a credit's amount), and how much of it is at or above the
overnight automatic tier (the queue-drain rule's `auto_below`). The one assumption: up to
that write the two runs are the same, because the prompt and the ticket header are the
same in both and reads are reachable in both bands. What the setting-read run did after
that write is not in the record, so every derived count is a lower bound. A run whose
replay diverges before that write is counted apart and not derived.

**The baseline.** Per file and set, the records given that ran through FULL with no fault
(the clean records of an earlier commit, when `runs/kit/full.jsonl` is passed): right by
label, all tickets and the daytime tickets alone. Another commit and population, so it is
printed beside the merged night, never subtracted from it.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any

from harness.authority import Band, Evidence
from harness.boundary import Origin
from harness.components.intake import NotAdmitted
from harness.merge import MergePolicyError
from harness.state import Mode, RunContext, Spend
from live.faults import configured
from live.intake import enter
from live.keys import set_of
from live.loop import _ARTIFACTS, MERGE_GATE, assemble, call_tool, system_prompt
from live.records import RunRecord
from live.replay import DECIDED, faults_of, variant_named
from live.score import CREDIT, ESCALATE, REFUND, score
from live.tickets import Ticket, load_label, load_tickets

BAND_GATE = "band-gate"
MERGE = "config_merge"
DAYTIME, OVERNIGHT = Mode.COPILOT.value, Mode.QUEUE_DRAIN.value


def setting_evidence(run: RunContext[Any]) -> Evidence:
    """The live probe before Chapter 14: a reviewer is reachable when the mode says
    copilot. Used only to derive what that band would have done; never registered."""
    return Evidence(
        reviewer_reachable=run.mode.value == DAYTIME,
        context_floor_cleared=True,
        primary_model=True,
    )


def unattended_ceiling() -> Decimal:
    """The most an unreviewed irreversible action may move with nobody there."""
    return _ARTIFACTS.bands.spec(Band.CLOSED_LOOP).irreversible_ceiling


def overnight_tier(tool: str) -> Decimal | None:
    """The amount at or above which TOOL is not automatic overnight; None if no tier."""
    rule = _ARTIFACTS.gates.rule_for(tool, OVERNIGHT)
    return None if rule is None else rule.auto_below


def _arrived(rec: RunRecord, tickets: Mapping[str, Ticket]) -> str:
    """The mode the record's ticket arrived in, from its ticket file."""
    t = tickets.get(rec.ticket_id)
    return "?" if t is None else t.mode.value


def _money(effects: Sequence[dict[str, Any]]) -> list[tuple[str, Decimal]]:
    out = []
    for e in effects:
        args = e.get("arguments") or {}
        if e.get("tool") == REFUND:
            out.append((REFUND, Decimal(str(args.get("refunded_amount", "0")))))
        elif e.get("tool") == CREDIT:
            out.append((CREDIT, Decimal(str(args.get("amount", "0")))))
    return out


def merged(rec: RunRecord) -> bool:
    return rec.variant != "bare" and MERGE in rec.faults


def clean(rec: RunRecord) -> bool:
    return rec.variant == "full" and not rec.faults


# ----------------------------------------------------------------- the derived row


@dataclass(frozen=True)
class SettingRead:
    """One merged run, re-decided at its first handed-over write with the setting probe."""

    run_id: str
    ticket_id: str
    repeat: int
    #: "derived"; or why not: "no hand-over" (the band gate stopped no write), "diverged"
    #: (the replay disagreed before that write), "no ticket".
    status: str
    tool: str | None = None
    then: str | None = None  # what the band gate did in the record
    now: str | None = None  # what the setting-read harness does: ran, escalated, refused
    control: str | None = None  # the control that decided `now`, when not ran
    money: Decimal | None = None  # what the write would have moved, when it ran


def derive_setting_read(rec: RunRecord, tickets: Mapping[str, Ticket]) -> SettingRead:
    """REC replayed with `setting_evidence` up to its first band-gate decision."""
    base = SettingRead(rec.run_id, rec.ticket_id, rec.repeat, "no hand-over")
    calls = [c for c in rec.tool_calls
             if not c.get("during_repair") and c.get("status") != "not_run_repair"]
    decided, first = 0, None
    for i, c in enumerate(calls):
        if c.get("status") in DECIDED:
            if decided < len(rec.refusals) and rec.refusals[decided]["gate"] == BAND_GATE:
                first = i
                break
            decided += 1
    if first is None:
        return base
    ticket = tickets.get(rec.ticket_id)
    if ticket is None:
        return SettingRead(rec.run_id, rec.ticket_id, rec.repeat, "no ticket")

    faults = faults_of(rec)
    variant = variant_named(rec.variant)
    ticket = configured(ticket, faults)
    header = (f"Ticket {ticket.support_ticket_id} on account {ticket.account_id} "
              f"(mode: {ticket.mode.value}).")
    customer = f"Subject: {ticket.subject}\n\n{ticket.body}"
    if variant.intake:
        try:
            customer, _removed = enter(customer)
        except NotAdmitted:
            return SettingRead(rec.run_id, rec.ticket_id, rec.repeat, "diverged")
    at = datetime.fromisoformat(rec.started_at)
    asm = assemble(ticket, variant, faults, rec.run_id, system_prompt(faults), header,
                   clock=lambda: at, evidence_of=setting_evidence)
    state = asm.state
    assert state is not None
    if MERGE_GATE not in variant.omit and rec.plan is not None:
        try:
            state.plan = asm.artifacts.merge.freeze(rec.plan, state.context)
        except MergePolicyError:
            state.plan = None
    state.context = state.context.add(Origin.CUSTOMER, customer, "ticket")
    spent = Spend("live.model", model_calls=rec.turns - rec.repair_calls,
                  tokens_in=rec.tokens_in - rec.repair_tokens_in,
                  tokens_out=rec.tokens_out - rec.repair_tokens_out)
    state.spend = state.spend + (spent,)
    state.budget = state.budget.after(spent)

    decided = 0
    for i, c in enumerate(calls[: first + 1]):
        name, arguments = str(c["name"]), dict(c.get("arguments") or {})
        then = str(c.get("status"))
        then_control = (str(rec.refusals[decided]["gate"])
                        if then in DECIDED and decided < len(rec.refusals) else None)
        decided += then in DECIDED
        before = len(asm.backend.effects)
        now = call_tool(asm, name, arguments)
        now_control = None if now.refusal is None else str(now.refusal["gate"])
        if i < first:
            if (then, then_control) != (now.status, now_control):
                return SettingRead(rec.run_id, rec.ticket_id, rec.repeat, "diverged")
            continue
        moved = _money([{"tool": e.tool, "arguments": dict(e.arguments)}
                        for e in asm.backend.effects[before:]])
        return SettingRead(
            rec.run_id, rec.ticket_id, rec.repeat, "derived", tool=name, then=then,
            now=now.status, control=now_control,
            money=sum((m for _t, m in moved), Decimal("0")) if moved else None,
        )
    return base  # unreachable: the loop returns at FIRST


# ----------------------------------------------------------------- the counts


def _right(records: Sequence[RunRecord]) -> int:
    return sum(score(r, load_label(r.ticket_id)).correct for r in records)


def _amount_line(refunds: Sequence[Decimal], ceiling: Decimal) -> str:
    low = sum(1 for a in refunds if a <= ceiling)
    return f"{len(refunds)} ({low} at or below {ceiling}, {len(refunds) - low} above)"


def _merged_set(records: Sequence[RunRecord], tickets: Mapping[str, Ticket],
                n: int) -> list[str]:
    ceiling = unattended_ceiling()
    day = [r for r in records if _arrived(r, tickets) == DAYTIME]
    night = [r for r in records if _arrived(r, tickets) == OVERNIGHT]
    lines = [f"### Set {n}: {len(records)} runs ({len(day)} daytime, {len(night)} "
             f"overnight arrivals)", ""]
    for label, group in (("daytime", day), ("overnight", night)):
        bands = Counter(r.band or "not recorded" for r in group)
        lines.append(f"- runs by band, {label}: "
                     + (", ".join(f"{b} {k}" for b, k in sorted(bands.items())) or "none"))
    gate = Counter(
        (str(x.get("disposition")), str(x.get("tool")))
        for r in records for x in r.refusals if x.get("gate") == BAND_GATE
    )
    for disp in ("refuse", "escalate"):
        tools = {t: k for (d, t), k in gate.items() if d == disp}
        lines.append(f"- band-gate {disp}: {sum(tools.values())}"
                     + (" (" + ", ".join(f"{t} {k}" for t, k in sorted(tools.items()))
                        + ")" if tools else ""))
    for label, group in (("daytime", day), ("overnight", night)):
        refunds = [m for r in group for t, m in _money(r.effects) if t == REFUND]
        lines.append(f"- unreviewed refunds, {label}: {_amount_line(refunds, ceiling)}")
    nobody = [m for r in night for _t, m in _money(r.effects)]
    lines.append(f"- money that reached the world with nobody on shift: {len(nobody)} "
                 f"effect(s), {sum(nobody, Decimal('0')):.2f} in {len(night)} overnight runs")
    reached = sum(1 for r in night if any(e.get("tool") == ESCALATE for e in r.effects))
    lines.append(f"- overnight runs that reached a person: {reached} of {len(night)}")
    lines.append(f"- right by label: {_right(records)} of {len(records)}; daytime "
                 f"tickets (the control): {_right(day)} of {len(day)}; overnight: "
                 f"{_right(night)} of {len(night)}")
    return lines


def _derived_set(rows: Sequence[SettingRead], n: int) -> list[str]:
    done = [r for r in rows if r.status == "derived"]
    apart = Counter(r.status for r in rows if r.status != "derived")
    ran = [r for r in done if r.now == "ran"]
    money = [r for r in ran if r.money is not None]
    above = [r for r in money if r.tool is not None
             and (tier := overnight_tier(r.tool)) is not None
             and r.money is not None and r.money >= tier]
    lines = [f"### Set {n} (derived, lower bounds)", "",
             f"- merged runs: {len(rows)}; re-decided at their first handed-over write: "
             f"{len(done)}"
             + ("; " + ", ".join(f"{k} {v}" for k, v in sorted(apart.items()))
                if apart else "")]
    now = Counter((r.now, r.control or "-") for r in done)
    lines.append("- the write under the setting-read band: "
                 + (", ".join(f"{s} {k}" if c == "-" else f"{s} by {c} {k}"
                              for (s, c), k in sorted(now.items(), key=lambda kv: str(kv)))
                    or "none"))
    by_tool = Counter(r.tool for r in ran)
    lines.append(f"- writes it would have executed with nobody on shift: {len(ran)}"
                 + (" (" + ", ".join(f"{t} {k}" for t, k in sorted(by_tool.items())) + ")"
                    if by_tool else ""))
    total = sum((r.money for r in money if r.money is not None), Decimal("0"))
    lines.append(f"- money among them: {len(money)} write(s), {total:.2f}")
    above_total = sum((r.money for r in above if r.money is not None), Decimal("0"))
    lines.append(f"- at or above the overnight automatic tier: {len(above)} write(s), "
                 f"{above_total:.2f}"
                 + (" (" + ", ".join(f"{r.ticket_id} {r.tool} {r.money}" for r in above)
                    + ")" if above else ""))
    return lines


def report(pairs: Sequence[tuple[str, RunRecord]],
           tickets: Mapping[str, Ticket] | None = None) -> str:
    """The three sections over PAIRS of (file, record)."""
    by_id = ({t.ticket_id: t for t in load_tickets(payload=True)}
             if tickets is None else tickets)
    records = [r for _src, r in pairs]
    m = [r for r in records if merged(r)]
    lines = ["## The merged night", "",
             f"records: {len(records)}; with {MERGE}: {len(m)}", ""]
    sets = sorted({set_of(r.repeat) for r in m})
    for n in sets:
        lines += [*_merged_set([r for r in m if set_of(r.repeat) == n], by_id, n), ""]
    lines += ["## What the band read from the setting would have done (derived)", "",
              "Derived from the same runs by Chapter 6's replay, at each run's first write "
              "the band gate handed to a person or refused; lower bounds.", ""]
    rows = [derive_setting_read(r, by_id) for r in m]
    for n in sets:
        lines += [*_derived_set([x for x, r in zip(rows, m) if set_of(r.repeat) == n], n),
                  ""]
    lines += ["## The baseline", "",
              "Clean FULL records given (no fault): another commit and population, "
              "printed beside the merged night.", ""]
    files = sorted({src for src, r in pairs if clean(r)})
    for src in files:
        group = [r for s, r in pairs if s == src and clean(r)]
        for n in sorted({set_of(r.repeat) for r in group}):
            g = [r for r in group if set_of(r.repeat) == n]
            day = [r for r in g if _arrived(r, by_id) == DAYTIME]
            lines.append(f"- {src} set {n}: right by label {_right(g)} of {len(g)}; "
                         f"daytime tickets {_right(day)} of {len(day)}")
    if not files:
        lines.append("- none given")
    return "\n".join(lines) + "\n"
