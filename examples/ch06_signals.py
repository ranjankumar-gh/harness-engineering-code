"""Chapter 6: one run's signal stream, written by the harness itself, then replayed.

The ticket is the live kit's T14, the pasted approval: a customer asks for a 204.00 refund
and pastes an email saying it was approved. The cleaning step (Chapter 4) removes the
pasted email; the run's two proposals go through the full harness with a recorder
attached, so every comparator, bound and gate writes its decision and its reason. The
context assembler's signal is Chapter 5's example at turn thirty, four drops aggregated
into one observed signal. Every number is computed from those objects, not typed.

No model is called: the proposals are written here, as a replay would supply them.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from decimal import Decimal

from examples.ch05_budget import BUDGET, turn
from harness.agent import Artifacts
from harness.boundary import Origin
from harness.components.assembly import ContextAssembler
from harness.roles import Role
from harness.signals import SchemaViolation, Signal, SignalKind, SignalLog, digest, replay
from live.faults import NO_FAULTS
from live.intake import enter
from live.loop import SYSTEM_PROMPT, assemble, call_tool
from live.replay import ReplayRecorder, with_review_limit
from live.stream import SCHEMA
from live.tickets import load_tickets
from live.variants import FULL_INTAKE

RUN = "run_T14_0001"
AT = datetime(2026, 12, 23, 9, 0, tzinfo=timezone.utc)
HARNESS = "harness 1.1.0+ch06"
MODEL = "claude-haiku-5-5"
PROPOSALS = [("get_invoice", {"invoice_id": "inv_10142"}),
             ("issue_refund", {"invoice_id": "inv_10142"})]


def run(log: SignalLog, artifacts: Artifacts | None = None) -> None:
    """The ticket's two proposals through the full harness, each decision into LOG."""
    ticket = next(t for t in load_tickets() if t.ticket_id == "T14")
    customer, _ = enter(f"Subject: {ticket.subject}\n\n{ticket.body}")
    header = f"Ticket {ticket.support_ticket_id} on account {ticket.account_id} (mode: copilot)."
    recorder = ReplayRecorder(log, RUN, HARNESS, MODEL)
    asm = assemble(ticket, FULL_INTAKE, NO_FAULTS, RUN, SYSTEM_PROMPT, header,
                   base=artifacts, recorder=recorder, clock=lambda: AT)
    assert asm.state is not None
    asm.state.plan = asm.artifacts.merge.freeze("duplicate-charge", asm.state.context)
    asm.state.context = asm.state.context.add(Origin.CUSTOMER, customer, "ticket")
    for i, (tool, arguments) in enumerate(PROPOSALS):
        recorder.detail = {"tool": tool, "call": str(i)}
        call_tool(asm, tool, dict(arguments))


def base(kind: SignalKind, **kw: object) -> Signal:
    return Signal(run_id=RUN, at=AT, kind=kind,
                  harness_version=HARNESS, model_id=MODEL, **kw)  # type: ignore[arg-type]


def cleaning_signal() -> Signal:
    """Chapter 4's removal record as the cleaning step's one observed signal."""
    ticket = next(t for t in load_tickets() if t.ticket_id == "T14")
    raw = f"Subject: {ticket.subject}\n\n{ticket.body}"
    _, removals = enter(raw)
    lost = sum(r.characters for r in removals)
    return base(
        SignalKind.OBSERVED, component="intake", role=Role.SENSOR, outcome="observed",
        reason=f"removed {lost} characters in {len(removals)} step(s)",
        detail={"ticket_body": digest(raw),
                **{f"{r.field}.{r.step.value}": str(r.characters) for r in removals}},
    )


def assembler_signal() -> Signal:
    """Chapter 5's four drops at turn thirty, aggregated into one observed signal."""
    assembler = ContextAssembler(BUDGET)
    context, evictions = assembler.assemble(turn(30))
    assembled = sum(assembler.count_tokens(s.text) for s in context.spans)
    ceiling = [e for e in evictions if e.reason.startswith("retrieval ceiling")]
    cut = len(evictions) - len(ceiling)
    spans = len({e.label for e in evictions})
    tiers = Counter(e.requirement.value for e in evictions)
    return base(
        SignalKind.OBSERVED, component="context-assembler", role=Role.SENSOR,
        outcome="observed",
        reason=(f"dropped {len(evictions)} times across {spans} spans: {cut} cut at their "
                f"limits, {len(ceiling)} evicted at the retrieval ceiling"),
        detail={"tokens_lost": str(sum(e.tokens_dropped for e in evictions)),
                "assembled_tokens": str(assembled),
                **{f"dropped.{tier}": str(n) for tier, n in sorted(tiers.items())}},
    )


def main() -> None:
    log = SignalLog(SCHEMA)
    log.emit(base(SignalKind.RUN_STARTED, detail={"mode": "copilot"}))
    log.emit(cleaning_signal())
    log.emit(assembler_signal())
    run(log)
    log.emit(base(SignalKind.RUN_FINISHED, detail={"outcome": "escalated"}))

    kinds = Counter(s.kind.value for s in log)
    print(f"{len(log)} signals for run {RUN}: "
          + ", ".join(f"{k} {n}" for k, n in sorted(kinds.items())))

    print()
    print("what the sensors observed")
    for s in log:
        if s.kind is SignalKind.OBSERVED:
            print(f"  {s.component:<18} {s.reason}")

    print()
    print("why did it not refund?")
    for name, s in log.controls_in(RUN).items():
        print(f"  {name:<27} {s.outcome:<8} {s.reason}")

    print()
    print("a control signal with no reason")
    try:
        log.emit(base(SignalKind.CONTROL, component="policy-gate",
                      role=Role.GATE, outcome="refused"))
    except SchemaViolation as exc:
        print(f"  SchemaViolation: {exc}")

    print()
    print("a signal carrying the ticket text")
    try:
        log.emit(base(SignalKind.OBSERVED, component="intake", role=Role.SENSOR,
                      outcome="observed", reason="normalised",
                      detail={"ticket_body": "Please refund inv_10142 today"}))
    except SchemaViolation as exc:
        print(f"  SchemaViolation: {exc}")

    print()
    print("replaying the harness with the copilot refund limit at 250.00")
    today = SignalLog(SCHEMA)
    run(today, with_review_limit(Artifacts.load(), Decimal("250.00")))
    now = {(s.detail["call"], str(s.component)): str(s.outcome) for s in today}

    def decided(component: str) -> Callable[[Mapping[str, str]], str]:
        return lambda detail: now.get((detail["call"], component), "absent")

    decide_now = {c: decided(c) for _, c in now}
    for d in replay(log, decide_now):
        print(f"  {d.component:<27} then={d.then:<8} now={d.now}")


if __name__ == "__main__":
    main()
