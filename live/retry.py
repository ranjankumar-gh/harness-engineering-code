"""Chapter 8 in the live loop: the harness retries a failed read, and never a write.

`ReadRetry.around` wraps the tool the harness executes, inside `Harness.act`, after every
bound and gate has allowed the call. So the controls decide once per proposal, a failure
the retry absorbs never reaches the model, and with no failure nothing changes: the tool
is called once with the same arguments and returns the same value.

Which calls may be tried again is answered in two steps:

1. The tool must be a read (`Direction.READ` in `policies/tool-safety.toml`). A write is
   never retried here, whatever its declared idempotency key. Since Chapter 10 the live
   billing service honours those keys (`live.world`), so a repeated keyed write would be
   applied once; the retry still covers reads only, and a write that failed goes back to
   the model, which decides.
2. Then `may_retry` asks Chapter 8's two questions, with the key left out because only
   reads reach it: is this kind of failure worth retrying, and is this tool safe to
   repeat.

Attempts, backoff and jitter come from `policies/resilience.toml`. The jitter is drawn
from a generator seeded by the run's `fault_seed`, so a rerun waits the same. Sleeping is
injected; the live run sleeps for real, tests do not.

Every failed attempt writes one control signal through the run's recorder (Chapter 6):
component `retry`, role bound, outcome `within` when it will try again and `exceeded` when
it gives up, the reason from `may_retry` (or the write rule, or the attempt limit), and in
`detail` the tool, the attempt, the failure kind and the wait.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from harness.resilience import (
    FailureKind,
    ResiliencePolicy,
    RetryPolicy,
    ToolRetrySafety,
    may_retry,
)
from harness.roles import Role
from harness.signals import Signal, SignalKind, SignalRecorder
from harness.tools import Direction, ToolRegistry

POLICIES = Path(__file__).resolve().parents[1] / "policies"
POLICY: RetryPolicy = ResiliencePolicy.load(POLICIES / "resilience.toml").retry

#: The control's name in the signal stream.
COMPONENT = "retry"


def failure_kind(exc: BaseException) -> FailureKind | None:
    """Why a tool call failed, when the failure says; None for an exception that carries
    no kind (a bug, a bad argument), which is never retried."""
    kind = getattr(exc, "kind", None)
    if isinstance(kind, FailureKind):
        return kind
    if isinstance(exc, TimeoutError):
        return FailureKind.TIMEOUT
    return None


def decide(policy: RetryPolicy, tools: ToolRegistry, name: str,
           kind: FailureKind) -> tuple[bool, str]:
    """May a failed call to NAME, failed with KIND, be tried again in the live loop?"""
    spec = tools.spec(name)
    if spec is None or spec.direction is not Direction.READ:
        return False, f"{name} is a write; the live loop never retries a write"
    return may_retry(policy, kind, ToolRetrySafety(name, spec.idempotent, False))


@dataclass
class ReadRetry:
    """The harness's retry of failed reads, for one run."""

    tools: ToolRegistry
    seed: str
    recorder: SignalRecorder | None = None
    policy: RetryPolicy = POLICY
    sleep: Callable[[float], None] = lambda _s: None
    clock: Callable[[], datetime] = field(default=lambda: datetime.now(timezone.utc))
    #: Attempts after the first, summed over the run.
    retries: int = 0
    #: Milliseconds asleep between attempts, summed over the run.
    slept_ms: int = 0

    def __post_init__(self) -> None:
        self._rng = random.Random(f"{self.seed}|retry")

    def wait_ms(self, attempt: int) -> int:
        """The pause after failed ATTEMPT (1-based): the policy's backoff, and with jitter
        a draw between half of it and all of it."""
        base = self.policy.backoff_ms(attempt)
        if not self.policy.jitter:
            return base
        return int(base * self._rng.uniform(0.5, 1.0))

    def _signal(self, name: str, attempt: int, kind: FailureKind, outcome: str,
                reason: str, wait_ms: int) -> None:
        if self.recorder is None:
            return
        self.recorder.log.emit(Signal(
            run_id=self.recorder.run_id, at=self.clock(), kind=SignalKind.CONTROL,
            harness_version=self.recorder.harness_version,
            model_id=self.recorder.model_id, component=COMPONENT, role=Role.BOUND,
            outcome=outcome, reason=reason,
            detail={"tool": name, "attempt": str(attempt), "failure": kind.value,
                    "wait_ms": str(wait_ms)},
        ))

    def around(self, name: str, tool: Callable[..., object]) -> Callable[..., object]:
        """TOOL, retried per the policy when it is a read and fails with a retryable kind."""

        def call(**arguments: object) -> object:
            attempt = 1
            while True:
                try:
                    return tool(**arguments)
                except Exception as exc:
                    kind = failure_kind(exc)
                    if kind is None:
                        raise
                    allowed, reason = decide(self.policy, self.tools, name, kind)
                    if allowed and attempt >= self.policy.max_attempts:
                        allowed = False
                        reason = (f"{attempt} attempts, limit {self.policy.max_attempts}; "
                                  f"{reason}")
                    if not allowed:
                        self._signal(name, attempt, kind, "exceeded", reason, 0)
                        raise
                    wait = self.wait_ms(attempt)
                    self._signal(name, attempt, kind, "within", reason, wait)
                    self.retries += 1
                    self.slept_ms += wait
                    self.sleep(wait / 1000)
                    attempt += 1

        return call

    def wrap_all(
        self, tools: dict[str, Callable[..., object]]
    ) -> dict[str, Callable[..., object]]:
        """Every tool in TOOLS behind the retry. A write is wrapped too, so a failed write's
        refusal to retry is recorded; it is still called exactly once."""
        return {name: self.around(name, fn) for name, fn in tools.items()}
