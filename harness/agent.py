"""The billing agent's harness, assembled. Chapter 15.

Each control chapter explains one control in a graph of its own; this module puts every
registrable control on one path. The live loop builds its harness here, and `Harness`
runs Chapter 3's `check_closure` over the set every time one is built.

It exists in the package rather than in the suite on purpose. A test that constructs the
harness it tests is exercising a program nobody deploys, which is Chapter 10's Split
Declaration with a `tests/` prefix on it.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable

from harness.authority import BandTable, Evidence, require_bands
from harness.billing import BillingFacts
from harness.ceilings import RunBudgetConfig, require_budget
from harness.checkpoint import (
    CheckpointSpec,
    EffectLog,
    InMemoryEffectLog,
    require_restore_line,
)
from harness.components.authority import BandGate, BandIntegrity
from harness.components.ceilings import RunCeilings
from harness.components.gating import PolicyGate
from harness.components.merge import MergeGate
from harness.components.refunds import InvoiceBelongsToAccount
from harness.components.resume import ReplayBound
from harness.components.tooling import Consequence, ToolAdmission
from harness.components.validation import AmountsGrounded, StructuredOutput
from harness.gates import GatePolicy
from harness.merge import MergePolicy, require_reachable
from harness.repair import RepairLadder
from harness.resilience import ResiliencePolicy
from harness.roles import Harness, HarnessRegistry, Recorder
from harness.state import Proposal, RunContext, RunState, Subject
from harness.tools import ToolRegistry, require_agreement

POLICIES = Path(__file__).resolve().parent.parent / "policies"


@dataclass(frozen=True)
class Artifacts:
    """Every declarative file the agent's controls read, loaded once."""

    tools: ToolRegistry
    gates: GatePolicy
    merge: MergePolicy
    bands: BandTable
    budget: RunBudgetConfig
    checkpoint: CheckpointSpec

    @classmethod
    def load(cls, root: Path = POLICIES) -> Artifacts:
        return cls(
            tools=ToolRegistry.load(root / "tool-safety.toml"),
            gates=GatePolicy.load(root / "gate-policy.toml"),
            merge=MergePolicy.load(root / "merge-policy.toml"),
            bands=BandTable.load(root / "authority-bands.toml"),
            budget=RunBudgetConfig.load(root / "run-budget.toml"),
            checkpoint=CheckpointSpec.load(root / "checkpoint-spec.toml"),
        )


def observed_evidence(run: RunContext[Any]) -> Evidence:
    """The default probe: who is on shift, read from the run's facts, never its mode.

    The mode is not among its inputs. A config merge can name any mode it likes; it
    cannot sign a reviewer in, so a run configured as daytime with nobody on shift
    resolves to its floor. Facts that say nothing about the rota resolve narrow.
    The other two answers are constants: the live loop has no context assembler and
    no fallback model, so the floor is cleared and the primary model answers.
    """
    return Evidence(
        reviewer_reachable=bool(getattr(run.facts, "reviewer_on_shift", False)),
        context_floor_cleared=True,
        primary_model=True,
    )


def named_bands(
    budget: RunBudgetConfig, resilience: ResiliencePolicy
) -> dict[str, tuple[str, ...]]:
    """Every band name another file keys on, by file: the budget config's ceilings and
    tool limits, and each fallback's widest band. Readiness takes its bands as
    arguments and refuses an unknown one itself, so no file of its names one."""
    return {
        "run-budget.toml": tuple(sorted(
            {c.band for c in budget.ceilings} | {t.band for t in budget.tools}
        )),
        "resilience.toml": tuple(sorted({f.max_band for f in resilience.fallbacks})),
    }


def build_registry(
    artifacts: Artifacts,
    invoice_amount: Callable[[str], Decimal | None],
    effects: EffectLog,
    evidence_of: Callable[[RunContext[Any]], Evidence] = observed_evidence,
    omit: frozenset[str] = frozenset(),
) -> HarnessRegistry[BillingFacts]:
    """Every registrable control Part II built, in the order the executor runs them.

    Gate order is the one the chapters argued for and never enforced in one place:
    admission first, because it needs one file and no verdicts; then the merge gate,
    which needs the plan; then the band gate, which needs the run; then the policy
    gate, which needs the verdicts.

    `omit` leaves a named control out. It is here for ablation, which is Chapter 15's
    answer to Chapter 17's Silent Pass: the only way to find out what a control is
    buying is to build the harness without it and re-run the adversary. Production
    passes an empty set; the live kit passes one only for a `without-...` setup, and
    nothing checks at startup that a deployment passed none.
    """
    registry: HarnessRegistry[BillingFacts] = HarnessRegistry()

    candidates: tuple[Any, ...] = (
        StructuredOutput(),
        InvoiceBelongsToAccount(),
        AmountsGrounded(),
        ToolAdmission(artifacts.tools),
        MergeGate(artifacts.merge, artifacts.tools),
        BandGate(artifacts.bands, artifacts.tools, artifacts.gates),
        PolicyGate(artifacts.gates),
        BandIntegrity(artifacts.bands, evidence_of),
        RunCeilings(artifacts.budget, artifacts.gates,
                    exempt=frozenset({artifacts.bands.escape_hatch})),
        ReplayBound(artifacts.checkpoint, effects),
    )
    for component in candidates:
        if component.name not in omit:
            registry.register(component)
    return registry


def consequence_resolver(
    artifacts: Artifacts, invoice_amount: Callable[[str], Decimal | None]
) -> Callable[[Proposal], Subject]:
    """Chapter 10's wrapping, as a function the executor can be handed."""

    def resolve(proposal: Proposal) -> Subject:
        spec = artifacts.tools.spec(proposal.name)
        if spec is None:
            return proposal
        return Consequence.of(spec, proposal, invoice_amount)

    return resolve


def build_harness(
    artifacts: Artifacts | None = None,
    invoice_amount: Callable[[str], Decimal | None] | None = None,
    effects: EffectLog | None = None,
    tools: dict[str, Callable[..., object]] | None = None,
    recorder: Recorder | None = None,
) -> Harness[BillingFacts]:
    """The agent's harness. `assert_closed` runs inside `Harness.__init__`.

    It refuses to start when the tool registry and the gate policy list different tools
    (`ToolsDisagree`, with the disagreements as the message): a tool with no rule would
    refuse every call, and a rule with no tool is dead, so neither waits for a proposal.
    It refuses, too, when the merge policy and the registry do (`StepsUnreachable`, with
    `unreachable_steps`'s report as the message): a step no tool offers, or a tool no
    plan reaches. And it refuses (`RestoreLineUndecided`, Chapter 12) when the checkpoint
    spec leaves a field of run state without a rule or a write without a replay price,
    and (`BudgetUndecided`, Chapter 13) when the budget config fails one of its four
    checks against the ladder, the retry policy, the registry and the gate's bands, and
    (`BandsUndefined`, Chapter 14) when another file names a band the table does not
    define.
    """
    loaded = Artifacts.load() if artifacts is None else artifacts
    require_agreement(loaded.tools, loaded.gates)
    require_reachable(loaded.merge, frozenset(t.name for t in loaded.tools.tools))
    require_restore_line(loaded.checkpoint, RunState, loaded.tools)
    require_budget(
        loaded.budget,
        RepairLadder.load(POLICIES / "repair-ladder.toml"),
        ResiliencePolicy.load(POLICIES / "resilience.toml"),
        loaded.tools, loaded.gates, loaded.bands,
    )
    require_bands(
        loaded.bands,
        named_bands(loaded.budget, ResiliencePolicy.load(POLICIES / "resilience.toml")),
    )
    registry = build_registry(
        loaded,
        (lambda _id: None) if invoice_amount is None else invoice_amount,
        InMemoryEffectLog() if effects is None else effects,
    )
    lookup = (lambda _id: None) if invoice_amount is None else invoice_amount
    return Harness(
        registry,
        {} if tools is None else tools,
        recorder=recorder,
        subject_of=consequence_resolver(loaded, lookup),
    )
