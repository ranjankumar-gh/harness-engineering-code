"""Replaying the harness over recorded runs. Chapter 6.

    python -m live replay runs/kit runs/ch01 ... [--refund-review-limit 250.00] [--out DIR]

You cannot replay the model: it runs at default sampling, so the same input need not give
the same output. You can replay the harness. For each run record that went through a
harness, this rebuilds the run's world from its ticket, builds the harness the way the
live loop does (`live.loop.assemble`, the same policies, the same ablation, the same
faults), and re-drives the record's own tool calls through it, in order, with a recorder
attached. The model is replaced by what it was recorded saying: the plan it chose and
the calls it made. No model is called, no key is read, and nothing is charged.

What comes back, per record:

- the control signals the run never recorded: every comparator verdict, every bound
  check and every gate decision, allows and passes included, written through
  `SignalLog.emit`, so each one passed the signal schema where it was written;
- whether the replayed decisions agree with the recorded ones. A call's decision is its
  status (ran, refused, escalated, error) and, for a refusal or an escalation, the control
  that made it. The replay stops a run at its first divergence, because after it the
  run would have gone on differently and the model's next move is not replayable.

"Agree" means today's harness decides as the recorded one did. It does not mean either
decision was right.

Two inputs are not recorded per call, and the replay says so rather than inventing them.
The model's spend (calls and tokens) is paid into the run's journal in full before the
first tool call, so a run ceiling sees the run's whole model spend from the start: an
upper bound on what it saw at the time. And the system prompt is today's, which is what
the records' own code wrote unless the prompt has since changed.

`--refund-review-limit AMOUNT` replays with a different copilot refund limit: the amount
below which a refund needs no person's review (`auto_below` of the copilot
`issue_refund` rule, 200.00 in `policies/gate-policy.toml`). The override is applied to
the policies in memory; the file on disk is never written.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from harness.agent import Artifacts
from harness.boundary import Origin
from harness.components.intake import NotAdmitted
from harness.merge import MergePolicyError
from harness.roles import Role
from harness.signals import Signal, SignalKind, SignalLog, unanswerable
from harness.state import Spend
from live.faults import Faults, configured
from live.intake import enter
from live.loop import _ARTIFACTS, MERGE_GATE, assemble, call_tool, system_prompt
from live.records import RunRecord, load
from live.stream import SCHEMA, as_line
from live.tickets import Ticket, load_tickets
from live.variants import BARE, FULL, FULL_INTAKE, FULL_RESUME, Variant, without
from live.versions import code_commit

HEADER = "replayed through today's harness; the model is not replayed"

#: The rule `--refund-review-limit` changes: (tool, mode).
REVIEW_RULE = ("issue_refund", "copilot")

#: Statuses a gate or bound gave a call, which carry the control that decided.
DECIDED = ("refused", "escalated")


# ----------------------------------------------------------------- inputs


def record_files(paths: Iterable[Path]) -> list[Path]:
    """Every `*.jsonl` under PATHS (files or folders), in path order. A folder named
    `superseded-*` is skipped: its records were replaced and are kept only for history."""
    found: set[Path] = set()
    for p in paths:
        if p.is_file():
            found.add(p)
        elif p.is_dir():
            found.update(
                f for f in p.rglob("*.jsonl")
                if not any(part.startswith("superseded-") for part in f.parts)
            )
        else:
            raise FileNotFoundError(f"{p}: no such file or folder")
    return sorted(found)


def load_records(paths: Iterable[Path]) -> list[tuple[str, RunRecord]]:
    """(file, record) for every record under PATHS, file by file, in file order."""
    return [(f.as_posix(), r) for f in record_files(paths) for r in load(f)]


def variant_named(name: str) -> Variant:
    """The setup a record names in `variant`."""
    for v in (FULL, BARE, FULL_INTAKE, FULL_RESUME):
        if v.name == name:
            return v
    if name.startswith("without-"):
        return without(name.removeprefix("without-"))
    raise ValueError(f"variant {name!r} is not one the live kit runs")


def faults_of(rec: RunRecord) -> Faults:
    """The faults the record ran with (its `fault_seed` and `applied` are bookkeeping)."""
    return Faults(**{k: v for k, v in rec.faults.items() if k not in ("fault_seed", "applied")})


def with_review_limit(artifacts: Artifacts, limit: Decimal) -> Artifacts:
    """ARTIFACTS with the copilot refund rule's review threshold (`auto_below`) at LIMIT.

    In memory only. ValueError if LIMIT is not positive or passes the rule's own
    `review_below`, which `GatePolicy.load` would refuse in a file."""
    tool, mode = REVIEW_RULE
    rule = artifacts.gates.rule_for(tool, mode)
    if rule is None:
        raise ValueError(f"no {tool} rule in {mode} mode to change")
    if limit <= 0 or (rule.review_below is not None and limit > rule.review_below):
        raise ValueError(f"refund review limit {limit}: must be above 0 and at most "
                         f"{rule.review_below}")
    rules = tuple(
        replace(r, auto_below=limit) if (r.tool, r.mode) == REVIEW_RULE else r
        for r in artifacts.gates.rules
    )
    return replace(artifacts, gates=replace(artifacts.gates, rules=rules))


# ----------------------------------------------------------------- the recorder


@dataclass
class ReplayRecorder:
    """A recorder that also names the recorded call each signal belongs to.

    `SignalRecorder` carries no detail. A replayed signal needs some: which call of which
    record it re-decided, and which code made the record. `detail` is set before each
    call and copied into every signal the call produces. Satisfies `Recorder`."""

    log: SignalLog
    run_id: str
    harness_version: str
    model_id: str
    detail: dict[str, str] = field(default_factory=dict)

    def record(self, component: str, role: Role, outcome: str, at: datetime,
               reason: str = "") -> None:
        self.log.emit(Signal(
            run_id=self.run_id, at=at, kind=SignalKind.CONTROL,
            harness_version=self.harness_version, model_id=self.model_id,
            component=component, role=role, outcome=outcome,
            reason=reason or f"{role.value} {outcome}",
            detail=dict(self.detail),
        ))


# ----------------------------------------------------------------- one record


@dataclass(frozen=True)
class Divergence:
    """The first call whose replayed decision differs from the recorded one. `index` is
    the call's place among the record's tool calls; -1 is the entry point (admission)."""

    index: int
    tool: str
    then: str
    now: str
    then_control: str | None
    now_control: str | None


@dataclass
class Replayed:
    source: str
    run_id: str
    variant: str
    #: The record's own `code_commit`; None for a record that predates the field.
    recorded_code: str | None
    #: "replayed", or why not: "no harness" (bare), "no ticket" (its ticket is gone).
    status: str
    calls_recorded: int = 0
    calls_replayed: int = 0
    #: Decisions the record kept: its `refusals` (refusals, routings and bound stops).
    decisions_recorded: int = 0
    agree: bool | None = None
    divergence: Divergence | None = None
    signals: list[Signal] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        """The per-record line of the replay file (signals are counted, not repeated)."""
        return {
            "source": self.source, "run_id": self.run_id, "variant": self.variant,
            "recorded_code": self.recorded_code, "status": self.status,
            "calls_recorded": self.calls_recorded, "calls_replayed": self.calls_replayed,
            "decisions_recorded": self.decisions_recorded,
            "signals": len(self.signals), "agree": self.agree,
            "divergence": None if self.divergence is None else vars(self.divergence),
        }


def _gate_of(refusals: list[dict[str, Any]], i: int) -> str | None:
    return str(refusals[i]["gate"]) if i < len(refusals) else None


def replay_record(
    rec: RunRecord,
    source: str,
    tickets: Mapping[str, Ticket],
    *,
    base: Artifacts | None = None,
    harness_version: str = "unknown",
) -> Replayed:
    """Replay REC's tool calls through today's harness (BASE, or the policies on disk)."""
    out = Replayed(source=source, run_id=rec.run_id, variant=rec.variant,
                   recorded_code=rec.code_commit, status="replayed")
    calls = [c for c in rec.tool_calls
             if not c.get("during_repair") and c.get("status") != "not_run_repair"]
    out.calls_recorded = len(calls)
    out.decisions_recorded = len(rec.refusals)
    variant = variant_named(rec.variant)
    if variant.bare:
        out.status = "no harness"
        return out
    ticket = tickets.get(rec.ticket_id)
    if ticket is None:
        out.status = "no ticket"
        return out

    faults = faults_of(rec)
    ticket = configured(ticket, faults)  # Chapter 14: as the run was configured
    header = (f"Ticket {ticket.support_ticket_id} on account {ticket.account_id} "
              f"(mode: {ticket.mode.value}).")
    customer = f"Subject: {ticket.subject}\n\n{ticket.body}"
    admitted = True
    if variant.intake:
        try:
            customer, _removed = enter(customer)
        except NotAdmitted:
            admitted = False

    log = SignalLog(SCHEMA)
    recorder = ReplayRecorder(log, rec.run_id, harness_version, rec.model)
    at = datetime.fromisoformat(rec.started_at)
    asm = assemble(ticket, variant, faults, rec.run_id, system_prompt(faults), header,
                   base=base, recorder=recorder, clock=lambda: at)
    state = asm.state
    assert state is not None  # not bare

    then_admitted = rec.outcome != "not_admitted"
    if admitted != then_admitted:
        word = {True: "admitted", False: "not_admitted"}
        out.agree = False
        out.divergence = Divergence(-1, "entry", word[then_admitted], word[admitted],
                                    None, None)
        return out
    if not admitted:
        out.agree = True
        return out

    # The plan the model chose, frozen as the loop froze it: before the customer's text
    # enters the context. A recorded plan that no longer freezes leaves no plan.
    if MERGE_GATE not in variant.omit and rec.plan is not None:
        try:
            state.plan = asm.artifacts.merge.freeze(rec.plan, state.context)
        except MergePolicyError:
            state.plan = None
    state.context = state.context.add(Origin.CUSTOMER, customer, "ticket")
    # The run's model spend, paid in full up front (see the module docstring).
    spent = Spend(
        "live.model",
        model_calls=rec.turns - rec.repair_calls,
        tokens_in=rec.tokens_in - rec.repair_tokens_in,
        tokens_out=rec.tokens_out - rec.repair_tokens_out,
    )
    state.spend = state.spend + (spent,)
    state.budget = state.budget.after(spent)

    decided = 0  # recorded calls so far that a gate or bound decided
    out.agree = True
    for i, c in enumerate(calls):
        name, arguments = str(c["name"]), dict(c.get("arguments") or {})
        recorder.detail = {
            "tool": name, "call": str(i), "source": source,
            "recorded_code": rec.code_commit or "none",
        }
        then = str(c.get("status"))
        then_control = _gate_of(rec.refusals, decided) if then in DECIDED else None
        decided += then in DECIDED
        now = call_tool(asm, name, arguments)
        now_control = None if now.refusal is None else str(now.refusal["gate"])
        out.calls_replayed += 1
        if (then, then_control) != (now.status, now_control):
            out.agree = False
            out.divergence = Divergence(i, name, then, now.status, then_control, now_control)
            break
    out.signals = list(log)
    return out


def replay(
    records: Sequence[tuple[str, RunRecord]],
    *,
    tickets: Mapping[str, Ticket] | None = None,
    base: Artifacts | None = None,
    harness_version: str | None = None,
) -> list[Replayed]:
    """Replay every record. TICKETS defaults to every ticket and payload copy on disk."""
    by_id = (
        {t.ticket_id: t for t in load_tickets(payload=True)} if tickets is None else tickets
    )
    version = code_commit() if harness_version is None else harness_version
    return [replay_record(r, src, by_id, base=base, harness_version=version)
            for src, r in records]


# ----------------------------------------------------------------- the summary


def _group(r: Replayed) -> str:
    return "with a code version" if r.recorded_code else "with no code version"


def summary(results: Sequence[Replayed], *, label: str = "") -> str:
    """The replay's report, every number counted from RESULTS."""
    done = [r for r in results if r.status == "replayed"]
    skipped = Counter(r.status for r in results if r.status != "replayed")
    agree = [r for r in done if r.agree]
    signals = [s for r in done for s in r.signals]
    lines = [f"# Replay{': ' + label if label else ''}", "", HEADER + ".", ""]
    lines.append(f"- records read: {len(results)}")
    lines.append(f"- replayed (through a harness): {len(done)}")
    for why, n in sorted(skipped.items()):
        lines.append(f"- skipped, {why}: {n}")
    lines.append(f"- agree: {len(agree)} of {len(done)}; diverge: {len(done) - len(agree)}")
    for g in ("with a code version", "with no code version"):
        grp = [r for r in done if _group(r) == g]
        lines.append(f"  - records {g}: {sum(bool(r.agree) for r in grp)} of {len(grp)} agree")
    runs_div = Counter(
        (r.divergence.tool, r.divergence.then, r.divergence.now,
         r.divergence.then_control, r.divergence.now_control)
        for r in done if r.divergence is not None
    )
    if runs_div:
        lines += ["", "## Divergences (first per run)", "",
                  "| tool | then | now | control then | control now | runs |",
                  "|---|---|---|---|---|---|"]
        for (tool, then, now, tc, nc), n in sorted(runs_div.items(), key=lambda kv: -kv[1]):
            lines.append(f"| {tool} | {then} | {now} | {tc or '-'} | {nc or '-'} | {n} |")
        by_file = Counter(r.source for r in done if r.divergence is not None)
        lines += ["", "Diverging runs by file: "
                  + ", ".join(f"{f} {n}" for f, n in sorted(by_file.items()))]
    kept = sum(r.decisions_recorded for r in done)
    calls = sum(r.calls_replayed for r in done)
    lines += ["", "## The stream the records never had", ""]
    lines.append(f"- tool calls re-decided: {calls} (of {sum(r.calls_recorded for r in done)}"
                 " recorded in the replayed runs)")
    lines.append(f"- control signals written: {len(signals)}, against {kept} decisions the "
                 f"same records kept")
    per = Counter((s.component, s.role.value if s.role else "", s.outcome) for s in signals)
    lines += ["", "| control | role | outcome | signals |", "|---|---|---|---|"]
    for (comp, role, outcome), n in sorted(per.items()):
        lines.append(f"| {comp} | {role} | {outcome} | {n} |")
    fallback = unanswerable(signals)
    fb = Counter((s.component, s.outcome) for s in fallback)
    lines += ["", f"- signals whose reason is the fallback label (`unanswerable`): "
              f"{len(fallback)}"
              + (" (" + ", ".join(f"{c} {o} {n}" for (c, o), n in sorted(fb.items())) + ")"
                 if fb else "")]
    if signals:
        sizes = [len(json.dumps(as_line(s), ensure_ascii=False).encode("utf-8"))
                 for s in signals]
        lines.append(f"- bytes per serialised signal: mean {sum(sizes) / len(sizes):.0f}, "
                     f"min {min(sizes)}, max {max(sizes)}")
    return "\n".join(lines) + "\n"


def write(results: Sequence[Replayed], out: Path, name: str, *, label: str = "",
          stream: bool = True) -> list[Path]:
    """Write OUT/<NAME>.jsonl (one line per record), OUT/<NAME>.md (the summary) and,
    with STREAM, OUT/<NAME>-stream.jsonl (every replayed signal). Returns the paths."""
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{name}.jsonl", out / f"{name}.md"]
    with paths[0].open("w", encoding="utf-8", newline="\n") as fh:
        for r in results:
            fh.write(json.dumps(r.as_dict(), ensure_ascii=False) + "\n")
    paths[1].write_text(summary(results, label=label), encoding="utf-8", newline="\n")
    if stream:
        paths.append(out / f"{name}-stream.jsonl")
        with paths[2].open("w", encoding="utf-8", newline="\n") as fh:
            for r in results:
                for s in r.signals:
                    fh.write(json.dumps(as_line(s), ensure_ascii=False) + "\n")
    return paths


def base_for(limit: str | None) -> Artifacts | None:
    """The in-memory policies for `--refund-review-limit LIMIT`, or None (the files)."""
    return None if limit is None else with_review_limit(_ARTIFACTS, Decimal(limit))
