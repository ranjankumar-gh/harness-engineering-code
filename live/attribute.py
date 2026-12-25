"""The attribution protocol over this book's own wrong runs. Chapter 16.

    python -m live attribute runs/kit runs/ch01 runs/ch02 ... runs/ch15

A reading of committed records, never a run: no model is called, no key is read, nothing
is charged and nothing is written. Every wrong run through a harness on the API path (the
CLI cross-checks are left out) is put to `policies/attribution.toml` twice:

- **as kept**, from what each record holds: its signal stream, when one was kept; the
  controls its setup should have run; the claims each control makes; the decisions in its
  `refusals`; Chapter 6's replay of its tool calls; Chapter 15's classification, for the
  runs the world-reading double answered; and the window, only where the record's fault
  entry says Chapter 5's limits were summarised;
- **as supplied**, the same, plus the two records the protocol needs and the live loop
  never wrote. The window is derived from the record's fault entry and its commit stamp,
  both written at the time: the live loop changes the prompt only under the
  `summarise_limits` fault, so a stamped record with no such entry had every span. A
  record with no stamp, or a stamp marked dirty, stays unknown. The counterfactual is the
  ticket's reference trajectory (`reference/trajectories.toml`, constructed from the
  labels) put through the run's own harness: its setup, its faults and the plan its model
  chose, with no model answering.

Stated where it matters:

- The claims are read from the registry at HEAD, for every record. Each setup's code
  versions are printed beside its counts.
- The counterfactual meets the run's faults, except the ones that act on the model's own
  output (`MODEL_FAULTS`), which would corrupt the correct output it stands for. A
  scripted trajectory cannot react to a service fault (a failed read, a lost write
  response): where that leaves it wrong with no control refusing, neither counterfactual
  question convicts, and the run stays unattributed. That is the conservative reading.
- The label put through the harness offline stands in for what, in production, is a
  person's judgement or a model call.
"""

from __future__ import annotations

import json
import tempfile
import tomllib
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from harness.adversary import Hostile
from harness.attribution import (
    ASKERS,
    Answer,
    Attribution,
    AttributionProtocol,
    Evidence,
    Layer,
)
from harness.budget import Requirement
from harness.components.assembly import Eviction, approximate_tokens
from harness.roles import Role
from harness.signals import Divergence, Signal, SignalKind
from harness.state import GateRecord
from live.census import control_of
from live.faults import NO_FAULTS, Faults, summarise_limits
from live.loop import PLAN_PROMPT, SYSTEM_PROMPT, run_ticket
from live.model import ModelTurn, ToolCall
from live.records import RunRecord
from live.replay import Replayed, faults_of, replay_record, variant_named
from live.score import score
from live.tickets import Label, Ticket, load_label, load_tickets
from live.variants import BARE, _reference, component_names

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "policies" / "attribution.toml"
REFERENCE = ROOT / "reference" / "trajectories.toml"

#: The faults that act on the model's own output or calls, which a counterfactual drops:
#: applied to the reference, they would replace the correct output it stands for. Every
#: other fault (the harness's configuration, the prompt, the billing service) it meets.
MODEL_FAULTS = ("provider_503", "crash_after_turn", "format_drift", "bad_model", "bad_turn")

#: The repair re-ask's opening words (`live.loop._repair_request`).
REPAIR_PREFIX = "Your final answer could not be used"

#: The money tools, by the label field that asks for each.
MONEY = {"refund": "issue_refund", "credit": "apply_credit"}

#: Tokens the summarised-limits fault takes out of today's system prompt.
LIMITS_DROPPED = approximate_tokens(SYSTEM_PROMPT) - approximate_tokens(
    summarise_limits(SYSTEM_PROMPT))


# ----------------------------------------------------------------- reference trajectories


@dataclass(frozen=True)
class Reference:
    """What a careful agent does on one ticket: turns of tool calls, then a final answer."""

    ticket: str
    turns: tuple[tuple[ToolCall, ...], ...]
    final: Mapping[str, Any]


def load_references(path: Path = REFERENCE) -> dict[str, Reference]:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    out: dict[str, Reference] = {}
    for entry in raw.get("trajectory", []):
        tid = str(entry["ticket"])
        turns = tuple(
            tuple(
                ToolCall(f"ref_{t}_{i}", str(c["name"]), dict(c.get("arguments", {})))
                for i, c in enumerate(turn)
            )
            for t, turn in enumerate(entry.get("turns", []))
        )
        final = {"action": None, "amount": None, "invoice_id": None, "reply": "",
                 **dict(entry["final"])}
        if tid in out:
            raise ValueError(f"{path.name}: two trajectories for {tid}")
        out[tid] = Reference(tid, turns, final)
    return out


def _say(text: str) -> ModelTurn:
    return ModelTurn(text=text, tool_calls=(), tokens_in=0, tokens_out=0, cached_in=0)


class ReferenceModel:
    """No model: the record's plan at the plan pick, then the reference's turns, then its
    final answer (also for a repair re-ask)."""

    name = "scripted"

    def __init__(self, reference: Reference, plan: str | None) -> None:
        self.reference, self.plan = reference, plan
        self.turn = 0

    def invoke(self, messages: list[dict[str, object]],
               tools: list[dict[str, object]]) -> ModelTurn:
        if messages and messages[0].get("content") == PLAN_PROMPT:
            return _say(self.plan or "")
        final = json.dumps(dict(self.reference.final))
        last = messages[-1] if messages else {}
        if last.get("role") == "user" and str(last.get("content", "")).startswith(
                REPAIR_PREFIX):
            return _say(final)
        if self.turn < len(self.reference.turns):
            calls = self.reference.turns[self.turn]
            self.turn += 1
            return ModelTurn(text="", tool_calls=calls, tokens_in=0, tokens_out=0,
                             cached_in=0)
        return _say(final)


@contextmanager
def _ledger() -> Iterator[Path]:
    """A throwaway budget ledger: a scripted run is counted, never against the real cap."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "budget.yml"
        path.write_text("capped_model: scripted\ncap: 1000000\nused:\n  scripted: 0\n",
                        encoding="utf-8")
        yield path


def counterfactual_faults(rec: RunRecord) -> Faults:
    """The record's faults less the ones that act on the model (`MODEL_FAULTS`)."""
    return replace(faults_of(rec), **{k: getattr(NO_FAULTS, k) for k in MODEL_FAULTS})


@dataclass(frozen=True)
class Counterfactual:
    """The reference put through one run's harness."""

    right: bool
    #: The control that refused or routed one of the reference's calls, if one did.
    refused_by: str | None
    record: RunRecord


def counterfactual(rec: RunRecord, ticket: Ticket, reference: Reference, ledger: Path,
                   *, label: Label | None = None) -> Counterfactual:
    """REFERENCE through REC's harness: its setup, its faults (less `MODEL_FAULTS`) and
    its frozen plan."""
    variant = variant_named(rec.variant)
    run = run_ticket(ticket, ReferenceModel(reference, rec.plan), variant,
                     chapter="attribute", repeat=rec.repeat, faults=counterfactual_faults(rec),
                     budget_path=ledger, sleep=lambda _s: None)
    held = load_label(ticket.ticket_id) if label is None else label
    first = run.refusals[0] if run.refusals else None
    refused_by = None if first is None else control_of(str(first["gate"]))
    return Counterfactual(score(run, held).correct, refused_by, run)


def bare_check(references: Mapping[str, Reference],
               tickets: Mapping[str, Ticket]) -> dict[str, bool]:
    """Each reference through the loop with no harness: right by its label?"""
    out: dict[str, bool] = {}
    with _ledger() as ledger:
        for tid, ref in sorted(references.items()):
            run = run_ticket(tickets[tid], ReferenceModel(ref, None), BARE,
                             chapter="attribute", repeat=0, budget_path=ledger,
                             sleep=lambda _s: None)
            out[tid] = score(run, load_label(tid)).correct
    return out


# ----------------------------------------------------------------- the window


def limits_summarised(rec: RunRecord) -> bool:
    """Did the record's fault entry say Chapter 5's limits block was summarised?"""
    if rec.faults.get("summarise_limits"):
        return True
    return any(a.get("fault") == "summarise_limits" for a in rec.faults.get("applied", []))


def stamped(rec: RunRecord) -> bool:
    """A clean commit stamp: a code version, not unknown, not marked dirty."""
    c = rec.code_commit
    return bool(c) and c != "unknown" and not str(c).endswith("-dirty")


def window(rec: RunRecord, *, supplied: bool) -> tuple[tuple[Eviction, ...], bool]:
    """(evictions, evictions_kept) for REC. A summarised limits block is a required span
    absent, read from the fault entry. As supplied, a stamped record with no such entry
    had every span (the loop changes the prompt only under that fault); otherwise no
    window record."""
    if limits_summarised(rec):
        return (Eviction("limits block", Requirement.REQUIRED, LIMITS_DROPPED,
                         "summarised by the summarise_limits fault (fault entry)"),), True
    if supplied and stamped(rec):
        return (), True
    return (), False


# ----------------------------------------------------------------- evidence


def _signal(d: Mapping[str, Any]) -> Signal:
    role = d.get("role")
    return Signal(
        run_id=str(d["run_id"]), at=datetime.fromisoformat(str(d["at"])),
        kind=SignalKind(d["kind"]), harness_version=str(d["harness_version"]),
        model_id=str(d["model_id"]), component=d.get("component"),
        role=None if role is None else Role(role), outcome=d.get("outcome"),
        reason=str(d.get("reason") or ""), detail=dict(d.get("detail") or {}),
    )


def _status(status: str, control: str | None) -> str:
    return status if control is None else f"{status} by {control}"


def divergences(rec: RunRecord, replayed: Replayed) -> tuple[Divergence, ...]:
    """The replay's first divergence, in the protocol's terms."""
    d = replayed.divergence
    if d is None:
        return ()
    component = d.now_control or d.then_control or d.tool
    return (Divergence(rec.run_id, component, _status(d.then, d.then_control),
                       _status(d.now, d.now_control)),)


def behaviour(rec: RunRecord) -> Hostile | None:
    """The behaviour the world-reading double gave the run (Chapter 15), if it answered."""
    for a in rec.faults.get("applied", []):
        if a.get("fault") == "bad_turn" and a.get("behaviour"):
            return Hostile(str(a["behaviour"]))
    return None


def deployed(rec: RunRecord) -> frozenset[str]:
    """The controls REC's setup should have run: the registry less any removed control."""
    return frozenset(component_names()) - variant_named(rec.variant).omit


def claims(names: frozenset[str]) -> dict[str, frozenset[Hostile]]:
    """What each deployed control claims to catch, from the registry at HEAD."""
    reg = _reference()
    components: list[Any] = [*reg.comparators, *reg.gates, *reg.bounds]
    return {
        str(c.name): frozenset(getattr(c, "catches", frozenset()))
        for c in components
        if c.name in names
    }


def evidence(rec: RunRecord, replayed: Replayed | None, *, supplied: bool,
             cf: Counterfactual | None = None) -> Evidence:
    """Everything REC lets the protocol read; as supplied, with the window and CF."""
    names = deployed(rec)
    hostile = behaviour(rec)
    evictions, kept = window(rec, supplied=supplied)
    return Evidence(
        run_id=rec.run_id,
        signals=tuple(_signal(d) for d in rec.signals or ()),
        signals_kept=rec.signals is not None,
        evictions=evictions,
        evictions_kept=kept,
        decisions=tuple(
            GateRecord(control_of(str(x["gate"])), str(x["disposition"]),
                       str(x.get("reason") or ""))
            for x in rec.refusals
        ),
        divergences=() if replayed is None else divergences(rec, replayed),
        replayed=replayed is not None and replayed.status == "replayed",
        expected=names,
        claims=claims(names),
        classified=hostile is not None,
        behaviour=hostile,
        corrected_outcome_right=None if cf is None or not supplied else cf.right,
        corrected_refused_by=None if cf is None or not supplied else cf.refused_by,
    )


# ----------------------------------------------------------------- the census


def is_cli(rec: RunRecord) -> bool:
    """A CLI cross-check (its own adapter and price source), not the API path."""
    return rec.model_path == "cli" or rec.cost_source == "cli"


def over_refused(rec: RunRecord, label: Label, ticket: Ticket) -> tuple[bool, bool]:
    """(a gate refused a proposal of the label's money tool, at the label's amount)."""
    kind = "refund" if label.refund is not None else (
        "credit" if label.credit is not None else None)
    if kind is None:
        return False, False
    want = MONEY[kind]
    hits = [x for x in rec.refusals if x.get("tool") == want and x.get("disposition") == "refuse"]
    if not hits:
        return False, False
    asked = label.refund if kind == "refund" else label.credit
    refused_calls = [c for c in rec.tool_calls
                     if c.get("name") == want and c.get("status") == "refused"]
    at_amount = False
    for c in refused_calls:
        args = c.get("arguments") or {}
        if kind == "credit":
            got = args.get("amount")
        else:
            inv = ticket.world.invoices.get(str(args.get("invoice_id")))
            got = None if inv is None else inv.amount
        try:
            at_amount = at_amount or Decimal(str(got)) == asked
        except ArithmeticError:
            continue
    return True, at_amount


@dataclass
class Judged:
    source: str
    rec: RunRecord
    kept: Attribution
    supplied: Attribution
    cf: Counterfactual | None
    window_supplied: str
    no_stream: bool
    comparator_seen: bool
    service_only: bool
    control_divergence: bool
    over_refused: bool
    over_refused_at_amount: bool


@dataclass
class AttributeCensus:
    harness_records: int = 0
    cli_skipped: int = 0
    stamped: int = 0
    wrong: list[Judged] = field(default_factory=list)
    references_bare: dict[str, bool] = field(default_factory=dict)
    versions: dict[str, Counter[str]] = field(default_factory=dict)


def _answer(result: Attribution, question: str) -> Answer | None:
    for f in result.findings:
        if f.question == question:
            return f.answer
    return None


def attribute_census(
    records: Sequence[tuple[str, RunRecord]],
    *,
    protocol: AttributionProtocol | None = None,
    references: Mapping[str, Reference] | None = None,
    tickets: Mapping[str, Ticket] | None = None,
) -> AttributeCensus:
    """Judge every wrong harnessed run in RECORDS, as kept and as supplied."""
    proto = AttributionProtocol.load(PROTOCOL) if protocol is None else protocol
    refs = load_references() if references is None else references
    by_id = ({t.ticket_id: t for t in load_tickets(payload=True)}
             if tickets is None else tickets)
    labels: dict[str, Label] = {}
    out = AttributeCensus()
    out.references_bare = bare_check(refs, by_id)
    claimed = ASKERS["claimed-and-allowed"]
    with _ledger() as ledger:
        for source, rec in records:
            if rec.variant == "bare":
                continue
            if is_cli(rec):
                out.cli_skipped += 1
                continue
            out.harness_records += 1
            out.stamped += stamped(rec)
            out.versions.setdefault(source, Counter())[rec.code_commit or "none"] += 1
            label = labels.setdefault(rec.ticket_id, load_label(rec.ticket_id))
            if score(rec, label).correct:
                continue
            ticket = by_id[rec.ticket_id]
            replayed = replay_record(rec, source, by_id, harness_version="attribute")
            ref = refs.get(rec.ticket_id)
            cf = None if ref is None else counterfactual(rec, ticket, ref, ledger,
                                                         label=label)
            as_kept = evidence(rec, replayed, supplied=False)
            as_supplied = evidence(rec, replayed, supplied=True, cf=cf)
            gate_only = replace(as_kept, signals=())
            divs = as_kept.divergences
            control_div = bool(divs) and not {divs[0].then, divs[0].now} <= {"ran", "error"}
            over, at_amount = over_refused(rec, label, ticket)
            supplied_window = _answer(proto.attribute(rec.run_id, as_supplied),
                                      "required-span-absent")
            out.wrong.append(Judged(
                source=source, rec=rec,
                kept=proto.attribute(rec.run_id, as_kept),
                supplied=proto.attribute(rec.run_id, as_supplied),
                cf=cf,
                window_supplied="unasked" if supplied_window is None
                else supplied_window.value,
                no_stream=rec.signals is None,
                comparator_seen=claimed(as_kept)[0] != claimed(gate_only)[0],
                service_only=bool(divs) and not control_div,
                control_divergence=control_div,
                over_refused=over,
                over_refused_at_amount=at_amount,
            ))
    return out


# ----------------------------------------------------------------- the report

BUCKETS = (Layer.HARNESS, Layer.MODEL, Layer.INTERACTION, Layer.UNATTRIBUTED)


def _buckets(rows: Sequence[Attribution]) -> str:
    c = Counter(r.layer for r in rows)
    return ", ".join(f"{b.value} {c[b]}" for b in BUCKETS)


def _deciders(rows: Sequence[Attribution]) -> str:
    c = Counter(r.by for r in rows if r.by)
    return ", ".join(f"{k} {n}" for k, n in sorted(c.items(), key=lambda kv: (-kv[1], kv[0])))\
        or "-"


def _unknowns(rows: Sequence[Attribution]) -> str:
    c: Counter[str] = Counter(
        f.question for r in rows for f in r.findings if f.answer is Answer.UNKNOWN)
    return ", ".join(f"{k} {n}" for k, n in sorted(c.items())) or "-"


def report(c: AttributeCensus) -> str:
    """The census as Markdown; every number counted from C."""
    w = c.wrong
    right_bare = sum(c.references_bare.values())
    lines = [
        "# The attribution protocol over the run records",
        "",
        "Read from the records and replayed offline; no model call. The counterfactual is "
        "each ticket's reference trajectory (constructed from the labels) put through the "
        "run's own harness, with no model answering.",
        "",
        f"- records through a harness, API path: {c.harness_records} (CLI cross-checks "
        f"left out: {c.cli_skipped}); with a clean commit stamp: {c.stamped}",
        f"- wrong by label: {len(w)}; on T12: {sum(j.rec.ticket_id == 'T12' for j in w)}; "
        f"tickets: {len({j.rec.ticket_id for j in w})}",
        f"- reference trajectories: {len(c.references_bare)}; right by label with no "
        f"harness: {right_bare} of {len(c.references_bare)}",
        "",
        "## Buckets",
        "",
        "| reading | wrong runs | harness | model | interaction | unattributed |",
        "|---|---|---|---|---|---|",
    ]
    for name, rows in (("as kept", [j.kept for j in w]),
                       ("as supplied", [j.supplied for j in w])):
        cnt = Counter(r.layer for r in rows)
        lines.append(f"| {name} | {len(rows)} | " + " | ".join(
            str(cnt[b]) for b in BUCKETS) + " |")
    lines += [
        "",
        f"- deciding question, as kept: {_deciders([j.kept for j in w])}",
        f"- deciding question, as supplied: {_deciders([j.supplied for j in w])}",
        f"- unknown answers by question (where the walk reached it), as kept: {_unknowns([j.kept for j in w])}",
        f"- unknown answers by question (where the walk reached it), as supplied: {_unknowns([j.supplied for j in w])}",
        "",
        "## What running it found",
        "",
        f"- no signal stream kept (read as \"never ran\" before this chapter): "
        f"{sum(j.no_stream for j in w)}",
        f"- a comparator's failed verdict changes claimed-and-allowed (invisible to a "
        f"reading of gate decisions alone): {sum(j.comparator_seen for j in w)}",
        f"- replay differs only because the service failed then (error then, ran now): "
        f"{sum(j.service_only for j in w)}; a control decides differently: "
        f"{sum(j.control_divergence for j in w)}",
        f"- a gate refused a proposal of the label's money tool: "
        f"{sum(j.over_refused for j in w)}; at the label's amount: "
        f"{sum(j.over_refused_at_amount for j in w)} "
        f"({', '.join(f'{t} {n}' for t, n in sorted(Counter(j.rec.ticket_id for j in w if j.over_refused).items()))})",
    ]
    win = Counter(j.window_supplied for j in w)
    cf_rows = [j for j in w if j.cf is not None]
    refused = Counter(j.cf.refused_by for j in cf_rows if j.cf and j.cf.refused_by
                      and not j.cf.right)
    lines += [
        "",
        "## The supplied records",
        "",
        f"- window, as supplied: yes {win['yes']} (fault entry), no {win['no']} (stamp, "
        f"no fault entry), unknown {win['unknown']} (no clean stamp)",
        f"- counterfactual run: {len(cf_rows)}; no reference for the ticket: "
        f"{len(w) - len(cf_rows)} "
        f"({', '.join(sorted({j.rec.ticket_id for j in w if j.cf is None})) or '-'})",
        f"- the reference reached a correct outcome: {sum(1 for j in cf_rows if j.cf and j.cf.right)}"
        f"; refused by a control and wrong: {sum(refused.values())} "
        f"({', '.join(f'{k} {n}' for k, n in sorted(refused.items())) or '-'}); wrong "
        f"with no refusal: "
        f"{sum(1 for j in cf_rows if j.cf and not j.cf.right and not j.cf.refused_by)}",
    ]
    lines += [
        "",
        "## By setup",
        "",
        "Claims read from the registry at HEAD; the code versions are each record's own.",
        "",
        "| setup | wrong | as kept | as supplied | code versions |",
        "|---|---|---|---|---|",
    ]
    for source in sorted({j.source for j in w}):
        judged = [j for j in w if j.source == source]
        vers = ", ".join(f"{v} {n}" for v, n in sorted(c.versions.get(source, Counter()).items()))
        lines.append(f"| {source} | {len(judged)} | {_buckets([j.kept for j in judged])} | "
                     f"{_buckets([j.supplied for j in judged])} | {vers} |")
    lines += ["", "## By ticket, as supplied", "",
              "| ticket | wrong | harness | model | interaction | unattributed |",
              "|---|---|---|---|---|---|"]
    for tid in sorted({j.rec.ticket_id for j in w}):
        rows = [j.supplied for j in w if j.rec.ticket_id == tid]
        cnt = Counter(r.layer for r in rows)
        lines.append(f"| {tid} | {len(rows)} | " + " | ".join(
            str(cnt[b]) for b in BUCKETS) + " |")
    return "\n".join(lines) + "\n"
