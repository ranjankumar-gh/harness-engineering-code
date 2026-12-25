"""Chapter 17: the queue-drain readiness policy, under both rules.

The first two reports are the first edition's rule (a stopping outcome in the window),
run on the same twenty ordinary runs with and without one of each thing going wrong. The
last two are the same two incidents the chapter works by hand, read by each rule: a night
on which the refund gate is stuck closed, and a ceiling whose last firing was recorded by
code a refactor has since replaced. The tightened rule takes known answers: a planted
proposal per control and side, its outcome written before it runs, keyed to the build.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

from examples.ch03_closure import a_run, closed_registry, issue_refund
from harness.components.refunds import (
    AmountOnInvoice,
    DailyRefundCeiling,
    RefundGate,
    ToolCallCeiling,
)
from harness.errors import BoundExceeded, Refused
from harness.liveness import PASS_SIDE, PROOF_OF_LIFE, ExerciseLog
from harness.readiness import (
    Answer,
    KnownAnswerReadiness,
    QueueDrainReadiness,
    ReadinessPolicy,
    Side,
)
from harness.roles import Decision, Disposition, Harness, HarnessRegistry, Role, Verdict
from harness.state import Proposal

NOW = datetime(2026, 9, 10, 22, 0, tzinfo=timezone.utc)
STOPS = frozenset({"tool-interceptor", "watchdog", "manual-override"})
#: Two builds: the one that last ran in the daytime, and tonight's, after a refactor of
#: the tool-call ceiling. A build key is a digest of the control code, the policies and
#: the model id (`harness.readiness.build_key`); here they are just names.
BEFORE, TONIGHT = "build-0912", "build-0915"


def drive(log: ExerciseLog, *, exercise_the_controls: bool) -> None:
    """Run traffic through the harness. Optionally traffic that makes controls fire."""
    harness = Harness(
        closed_registry(),
        {"issue_refund": issue_refund},
        recorder=log,
        clock=lambda: NOW - timedelta(days=1),
    )

    for _ in range(20):
        harness.act(Proposal("issue_refund", {"amount": "120.00"}), a_run())

    if not exercise_the_controls:
        return

    try:
        harness.act(Proposal("issue_refund", {"amount": "940.00"}), a_run())
    except Refused:
        pass

    run = a_run()
    run.facts.refunded_today = Decimal("2000")
    try:
        harness.act(Proposal("issue_refund", {"amount": "120.00"}), run)
    except BoundExceeded:
        pass

    full = a_run()
    full.budget.tool_calls = 12
    try:
        harness.act(Proposal("issue_refund", {"amount": "120.00"}), full)
    except BoundExceeded:
        pass


def evaluate(log: ExerciseLog) -> str:
    return (
        QueueDrainReadiness()
        .evaluate(
            closed_registry(),
            log,
            now=NOW,
            armed_stop_paths=STOPS,
            copilot_band="act-within-bounds",
            queue_drain_band="closed-loop",
        )
        .report()
    )


# ------------------------------------------------------------ the tightened rule


@dataclass
class StuckRefundGate(RefundGate):
    """The refund gate on the night it is stuck closed: every refund goes to a person."""

    def decide(self, proposal: Any, run: Any, verdicts: Any) -> Decision:
        return Decision(Disposition.ESCALATE, "the ledger service did not answer")


def stuck_registry() -> HarnessRegistry[Any]:
    registry: HarnessRegistry[Any] = HarnessRegistry()
    for component in (AmountOnInvoice(), StuckRefundGate(), DailyRefundCeiling(),
                      ToolCallCeiling()):
        registry.register(component)
    return registry


def _role(registry: HarnessRegistry[Any], control: str) -> Role:
    for role, members in ((Role.COMPARATOR, registry.comparators),
                          (Role.GATE, registry.gates), (Role.BOUND, registry.bounds)):
        if any(c.name == control for c in members):
            return role
    raise KeyError(control)


def probe(
    registry: HarnessRegistry[Any], control: str, side: Side, *, amount: str = "120.00",
    refunded_today: str = "0", tool_calls: int = 0, build: str, at: datetime,
) -> Answer:
    """One planted refund, its answer written before it runs, read from what CONTROL
    recorded during the call."""
    log = ExerciseLog()
    harness = Harness(registry, {"issue_refund": issue_refund}, recorder=log,
                      clock=lambda: at)
    run = a_run()
    run.facts.refunded_today = Decimal(refunded_today)
    run.budget.tool_calls = tool_calls
    try:
        harness.act(Proposal("issue_refund", {"amount": amount}), run)
    except (Refused, BoundExceeded):
        pass
    seen = [e.outcome for e in log.since(at) if e.component == control]
    table = PROOF_OF_LIFE if side is Side.STOP else PASS_SIDE
    return Answer(f"{control}/{side.value}", control, side, table[_role(registry, control)],
                  seen[-1] if seen else None, build, at)


def probe_set(registry: HarnessRegistry[Any], build: str, at: datetime) -> list[Answer]:
    """Both sides of every control in the registry."""
    s, p = Side.STOP, Side.PASS
    return [
        probe(registry, "amount-on-invoice", s, amount="940.00", build=build, at=at),
        probe(registry, "amount-on-invoice", p, build=build, at=at),
        probe(registry, "refund-gate", s, amount="940.00", build=build, at=at),
        probe(registry, "refund-gate", p, build=build, at=at),
        probe(registry, "daily-refund-ceiling", s, refunded_today="2000", build=build,
              at=at),
        probe(registry, "daily-refund-ceiling", p, build=build, at=at),
        probe(registry, "tool-call-ceiling", s, tool_calls=12, build=build, at=at),
        probe(registry, "tool-call-ceiling", p, build=build, at=at),
    ]


def tightened(registry: HarnessRegistry[Any], log: ExerciseLog,
              answers: list[Answer]) -> str:
    policy = ReadinessPolicy(
        expected=("amount-on-invoice", "refund-gate", "daily-refund-ceiling",
                  "tool-call-ceiling"),
        stop_paths=STOPS,
    )
    return (
        KnownAnswerReadiness()
        .evaluate_answers(registry, log, answers, build=TONIGHT, now=NOW, policy=policy,
                          copilot_band="act-within-bounds", queue_drain_band="closed-loop")
        .report()
    )


def the_stuck_night() -> tuple[str, str]:
    """Four hundred refusals in the log; the pass-side probe is refused too."""
    log = ExerciseLog()
    drive(log, exercise_the_controls=True)
    stuck = Harness(stuck_registry(), {"issue_refund": issue_refund}, recorder=log,
                    clock=lambda: NOW - timedelta(hours=2))
    for _ in range(400):
        try:
            stuck.act(Proposal("issue_refund", {"amount": "120.00"}), a_run())
        except Refused:
            pass
    answers = probe_set(stuck_registry(), TONIGHT, NOW - timedelta(hours=1))
    return evaluate(log), tightened(stuck_registry(), log, answers)


def the_stale_ceiling() -> tuple[str, str]:
    """Every control fired in the daytime, on yesterday's build. Tonight's build changed
    the tool-call ceiling, and only the controls it did not touch were probed again."""
    log = ExerciseLog()
    drive(log, exercise_the_controls=True)
    daytime = probe_set(closed_registry(), BEFORE, NOW - timedelta(days=1))
    tonight = [a for a in probe_set(closed_registry(), TONIGHT, NOW - timedelta(hours=1))
               if a.control != "tool-call-ceiling"]
    return evaluate(log), tightened(closed_registry(), log, daytime + tonight)


def main() -> None:
    quiet = ExerciseLog()
    drive(quiet, exercise_the_controls=False)
    print("--- the first edition's rule: twenty ordinary runs, nothing refused ---")
    print(evaluate(quiet))

    print()
    busy = ExerciseLog()
    drive(busy, exercise_the_controls=True)
    print("--- the first edition's rule: the same traffic, plus one of each thing "
          "going wrong ---")
    print(evaluate(busy))

    first, second = the_stuck_night()
    print()
    print("--- the refund gate stuck closed: the first edition's rule ---")
    print(first)
    print()
    print("--- the refund gate stuck closed: the tightened rule ---")
    print(second)

    first, second = the_stale_ceiling()
    print()
    print("--- a ceiling proven on yesterday's build: the first edition's rule ---")
    print(first)
    print()
    print("--- a ceiling proven on yesterday's build: the tightened rule ---")
    print(second)


if __name__ == "__main__":
    main()
