"""What a live run is measured with: the full harness, no harness, the harness less one
control, or the full harness with Chapter 4's entry point (`full+intake`).

Chapter 8's retry of failed reads (`live.retry`) is part of the full harness. It is not a
registered control: it decides around a call, not on a proposal, so it is switched by the
`retry` field, and `without("retry")` is the full harness with it removed. On a call that
succeeds it changes nothing (tested), so FULL records from before Chapter 8 stay
comparable with FULL records after it.

Removing a comparator is not only a matter of leaving it out of the registry. The gate
policy names the verdicts its rules require, so a registry without the comparator that
emits one is an open loop, and `Harness` refuses to build it (Chapter 3's closure check).
Ablating a comparator therefore removes it and the requirement on its verdict, which is
what deleting the control from a real deployment means: the check and every rule that
waited on it. The gates keep their bands.

Two consequences for `without("structured-output")`. It also turns off the final-answer
repair ladder: the loop then parses the model's final text directly, as `bare` does. And
it changes nothing on tool calls in practice: the provider delivers each call already
parsed, so the structured-output verdict the loop computes for one passes by
construction, and a rule requiring it never fails on that ground.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from decimal import Decimal
from functools import cache
from typing import Any

from harness.agent import Artifacts, build_registry
from harness.billing import BillingFacts
from harness.checkpoint import InMemoryEffectLog
from harness.roles import HarnessRegistry


@dataclass(frozen=True)
class Variant:
    name: str
    omit: frozenset[str] = field(default_factory=frozenset)
    bare: bool = False
    #: Chapter 4's entry point: admit the ticket, then clean it, before the plan is
    #: picked. Wired in the loop, not registered (the registry holds no sensor).
    intake: bool = False
    #: Chapter 8: the harness retries a read that failed with a retryable kind. Never a
    #: write. Bare has no harness, so it has no retry.
    retry: bool = True


FULL = Variant("full")
BARE = Variant("bare", bare=True, retry=False)
#: The full harness with Chapter 4's entry point. FULL keeps its meaning, so the records
#: of earlier chapters stay comparable with it; this setup is FULL plus the entry point.
FULL_INTAKE = Variant("full+intake", intake=True)
#: Chapter 8's setup without its control: the full harness, no retry of failed reads.
RETRY = "retry"
WITHOUT_RETRY = Variant(f"without-{RETRY}", retry=False)


def _no_invoice(_id: str) -> Decimal | None:
    return None


@cache
def _reference() -> HarnessRegistry[BillingFacts]:
    return build_registry(Artifacts.load(), _no_invoice, InMemoryEffectLog())


def component_names() -> tuple[str, ...]:
    """Every registered control, by the `.name` build_registry registers it under."""
    held = _reference()
    members: list[Any] = [*held.comparators, *held.gates, *held.bounds, *held.sensors]
    return tuple(str(c.name) for c in members)


def ablate(artifacts: Artifacts, omit: frozenset[str]) -> Artifacts:
    """ARTIFACTS with every rule's requirement on an omitted comparator's verdict removed."""
    dropped = frozenset(c.emits for c in _reference().comparators if c.name in omit)
    if not dropped:
        return artifacts
    rules = tuple(
        replace(r, requires=tuple(v for v in r.requires if v not in dropped))
        for r in artifacts.gates.rules
    )
    return replace(artifacts, gates=replace(artifacts.gates, rules=rules))


def without(control: str) -> Variant:
    """The full harness less CONTROL, a registered component name.

    Raises ValueError for a name nothing registers, and for a control whose removal
    leaves a loop that cannot be closed (a gate other controls' verdicts depend on).
    `retry` is accepted though it is not registered (see the module docstring).
    """
    if control == RETRY:
        return WITHOUT_RETRY
    names = component_names()
    if control not in names:
        raise ValueError(f"{control!r} is not a registered control; they are {', '.join(names)}")
    omit = frozenset({control})
    registry = build_registry(
        ablate(Artifacts.load(), omit), _no_invoice, InMemoryEffectLog(), omit=omit
    )
    defects = registry.check_closure()
    if defects:
        detail = "; ".join(f"{d.component}: {d.detail}" for d in defects)
        raise ValueError(f"without {control} the loop is open: {detail}")
    return Variant(f"without-{control}", omit=omit)
