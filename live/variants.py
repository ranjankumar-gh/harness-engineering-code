"""What a live run is measured with: the full harness, no harness, the harness less one
control, the full harness with Chapter 4's entry point (`full+intake`), or the full
harness that resumes after a crash (`full+resume`, Chapter 12).

Chapter 12's resume is not a registered control either: it is what the loop does when the
process dies, so it is switched by the `resume` field. On a run that never crashes,
`full+resume` and FULL do the same thing (tested); it only saves a checkpoint per turn.

Chapter 8's retry of failed reads (`live.retry`) is part of the full harness. It is not a
registered control: it decides around a call, not on a proposal, so it is switched by the
`retry` field, and `without("retry")` is the full harness with it removed. On a call that
succeeds it changes nothing (tested), so FULL records from before Chapter 8 stay
comparable with FULL records after it.

Chapter 9's control is the policy gate's tiers (Consequence Gating), not the gate itself.
`without("policy-gate")` is refused, because the comparators' verdicts would feed no gate
(Chapter 3's closure check). `without-tiers` keeps the policy gate, every rule and every
required check, so closure and fail-closed hold and a failed check still sends to a
person; it removes every amount band (`auto_below` and `review_below`) from every rule the
policy gate reads, so whatever passes the checks is decided by code at any amount. Only
the policy gate's copy changes. The band gate and the run ceilings read the same file for
other questions (whether a band reaches a tool at all, the worst case a run reserves), and
they keep the file as shipped, so the one control removed is the tiers. The tiers are part
of a registered control, not one, so they are switched by the `tiers` field, and
`without("tiers")` is the full harness with them removed. The model's instructions are
untouched: the system prompt is rendered once from the policy file as shipped.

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
from typing import Any, Callable

from harness.agent import Artifacts, build_registry, observed_evidence
from harness.authority import Evidence
from harness.billing import BillingFacts
from harness.checkpoint import EffectLog, InMemoryEffectLog
from harness.components.gating import PolicyGate
from harness.roles import HarnessRegistry
from harness.state import RunContext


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
    #: Chapter 9: the policy gate applies its amount bands. Off, the policy gate's rules
    #: keep their required checks and lose their bands (`untier`); nothing else changes.
    tiers: bool = True
    #: Chapter 12: the loop saves a checkpoint after every completed turn and, when the
    #: process crashes, resumes from the last one under the checkpoint spec
    #: (`live.resume`). Off, a crash ends the run as an error, as it always has.
    resume: bool = False


FULL = Variant("full")
BARE = Variant("bare", bare=True, retry=False)
#: The full harness with Chapter 4's entry point. FULL keeps its meaning, so the records
#: of earlier chapters stay comparable with it; this setup is FULL plus the entry point.
FULL_INTAKE = Variant("full+intake", intake=True)
#: Chapter 8's setup without its control: the full harness, no retry of failed reads.
RETRY = "retry"
WITHOUT_RETRY = Variant(f"without-{RETRY}", retry=False)
#: Chapter 9's setup without its control: the full harness, its policy gate without tiers.
TIERS = "tiers"
POLICY_GATE = PolicyGate.name
WITHOUT_TIERS = Variant(f"without-{TIERS}", tiers=False)
#: Chapter 12's setup: the full harness, resumed after a crash from its last saved turn.
#: FULL keeps its meaning; on a run that never crashes the two do the same thing.
FULL_RESUME = Variant("full+resume", resume=True)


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


def untier(artifacts: Artifacts) -> Artifacts:
    """ARTIFACTS with every gate rule's amount bands removed and its required checks kept."""
    rules = tuple(
        replace(r, auto_below=None, review_below=None) for r in artifacts.gates.rules
    )
    return replace(artifacts, gates=replace(artifacts.gates, rules=rules))


def registry_for(
    artifacts: Artifacts,
    variant: Variant,
    invoice_amount: Callable[[str], Decimal | None],
    effects: EffectLog,
    evidence_of: Callable[[RunContext[Any]], Evidence] = observed_evidence,
) -> HarnessRegistry[BillingFacts]:
    """The registry VARIANT's harness is built on, from ARTIFACTS already ablated.

    Without tiers, the policy gate is registered last, as `build_registry` registers it
    (the last gate, since it reads the verdicts), over the untiered rules; every other
    control is built from ARTIFACTS unchanged. EVIDENCE_OF is the band's probe
    (Chapter 14); only the derived setting-read row (`live.bands`) passes another.
    """
    if variant.tiers:
        return build_registry(artifacts, invoice_amount, effects, evidence_of,
                              omit=variant.omit)
    registry = build_registry(
        artifacts, invoice_amount, effects, evidence_of, omit=variant.omit | {POLICY_GATE}
    )
    registry.register(PolicyGate(untier(artifacts).gates))
    return registry


def without(control: str) -> Variant:
    """The full harness less CONTROL, a registered component name.

    Raises ValueError for a name nothing registers, and for a control whose removal
    leaves a loop that cannot be closed (a gate other controls' verdicts depend on).
    `retry` and `tiers` are accepted though they are not registered (see the module
    docstring).
    """
    if control == RETRY:
        return WITHOUT_RETRY
    if control == TIERS:
        return WITHOUT_TIERS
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
