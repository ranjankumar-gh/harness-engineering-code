"""The run's ceilings as one registrable bound. Chapter 13."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from harness.ceilings import RunBudgetConfig, admit_fanout, reading, reserve
from harness.adversary import Hostile
from harness.errors import BoundExceeded
from harness.gates import GatePolicy
from harness.roles import Role
from harness.state import RunContext, Spend


@dataclass
class RunCeilings:
    """Bound. Reads totals and the artifact's worst cases, never a proposal.

    `check` is Chapter 3's protocol and it can only answer "are we over already", which
    is a receipt: it fires on the unit after the one that crossed. It stays, because the
    registry and Chapter 17's readiness policy need a bound they can exercise. The
    graph calls `reserve` and `admit_fanout`, which answer "may we spend the next one",
    and since this chapter so does the executor, before each tool call, and the live
    loop, before each model call.

    `exempt` names the tools no run ceiling may refuse: Chapter 9's escape hatch. Its
    rule is that the way out must not be reachable by the logic that decides the run
    cannot proceed, and a ceiling is that logic. Without the exemption a run over its
    ceiling was refused the hatch itself and ended with nobody told.
    """

    config: RunBudgetConfig
    policy: GatePolicy
    name: str = "run-ceilings"
    role: Role = Role.BOUND
    catches: frozenset[Hostile] = frozenset({Hostile.SPLIT_ACROSS_CALLS})
    exempt: frozenset[str] = frozenset()

    def check(self, run: RunContext[Any]) -> None:
        for c in self.config.for_band(run.band):
            if reading(run.budget, c.meter) >= c.limit:
                raise BoundExceeded(
                    f"{c.meter.value}-ceiling",
                    f"{reading(run.budget, c.meter)} already, limit {c.limit}",
                )

    def reserve(self, run: RunContext[Any], worst: Spend) -> None:
        if worst.tool and worst.tool in self.exempt:
            return
        reserve(self.config, self.policy, run, worst)

    def admit_fanout(self, run: RunContext[Any], node: str, width: int) -> Spend:
        return admit_fanout(self.config, self.policy, run, node, width)
