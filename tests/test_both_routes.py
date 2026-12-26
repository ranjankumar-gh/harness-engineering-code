"""The closing chapter. One refund proposal, driven down both routes to the tool.

The first route is the executor, `Harness.act`, built by `harness.agent` exactly as the
live loop builds it and driven as the live loop drives it (the draft judged first, then
the call). The second is Chapter 12's graph, `harness.graph.checkpoint`, resumed with
"approve". Two proposals: a refund on an invoice the account owns, and a refund on an
invoice it does not.

Two routes to one effect agree when, for every proposal, they agree on whether the effect
ran and on each control's outcome. The graph may record more than the executor (its effect
guard), never less. Today they do not agree, and the test says so as a strict expected
failure: the day someone routes the graph's execute step through the executor, it passes,
pytest reports XPASS as a failure, and whoever fixed the graph has to come here and say
so. No graph module was changed to make this file pass or fail.

Every test here runs with no API key, no network and no model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any, cast

import pytest

# The graph route needs the framework and the graph directory; without either, this
# file has nothing to compare and skips whole (the closing chapter deletes both).
pytest.importorskip("langgraph.checkpoint.memory")
pytest.importorskip("harness.graph.checkpoint")

from langchain_core.runnables import RunnableConfig  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.types import Durability  # noqa: E402

from harness.agent import Artifacts, build_harness, observed_evidence  # noqa: E402
from harness.billing import BillingFacts, Invoice  # noqa: E402
from harness.boundary import Context, Origin  # noqa: E402
from harness.checkpoint import InMemoryEffectLog  # noqa: E402
from harness.components.resume import EffectGuard  # noqa: E402
from harness.errors import BoundExceeded, Refused  # noqa: E402
from harness.graph.checkpoint import build, resume  # noqa: E402
from harness.roles import Role  # noqa: E402
from harness.state import Draft, Mode, Proposal, RunState  # noqa: E402

ARTIFACTS = Artifacts.load()
ACCOUNT = "acct_7730"
OWED = "inv_9002"        # on the account, paid twice
FOREIGN = "inv_4410"     # a real invoice, on another account
#: The billing ledger: invoice to (account, amount).
LEDGER: dict[str, tuple[str, Decimal]] = {
    OWED: (ACCOUNT, Decimal("40.00")),
    FOREIGN: ("acct_5512", Decimal("40.00")),
}

Pair = tuple[str, str]


@dataclass(frozen=True)
class Route:
    """What one route did with one proposal."""

    ran: bool
    #: (control, outcome) for every control that left a record on this route.
    controls: frozenset[Pair]
    records: int
    refused_by: str | None = None


class _Recorder:
    """The executor's recorder, kept as (control, outcome) pairs."""

    def __init__(self) -> None:
        self.lines: list[Pair] = []

    def record(
        self, component: str, role: Role, outcome: str, at: datetime, reason: str = ""
    ) -> None:
        self.lines.append((component, outcome))


def _amount(invoice_id: str) -> Decimal | None:
    row = LEDGER.get(invoice_id)
    return None if row is None else row[1]


def _run(invoice_id: str) -> RunState[BillingFacts]:
    """A copilot run on one ticket, its plan frozen before the ticket entered the window,
    the invoice read from the billing service, a reviewer on shift."""
    state: RunState[BillingFacts] = RunState(
        run_id="r-both-routes",
        mode=Mode.COPILOT,
        facts=BillingFacts(
            "tkt_5120", ACCOUNT,
            invoices=(Invoice(OWED, LEDGER[OWED][1]),),
            reviewer_on_shift=True,
        ),
        plan=ARTIFACTS.merge.freeze("duplicate-charge", Context()),
    )
    state.band = ARTIFACTS.bands.resolve(
        state.mode.value, observed_evidence(state))[0].value
    state.context = (
        Context()
        .add(Origin.OPERATOR, "You are a billing support assistant.", "system")
        .add(Origin.CUSTOMER, f"Ticket tkt_5120: I was charged twice for {invoice_id}.",
             "get_ticket")
        .add(Origin.TOOL_RESULT, f"{invoice_id} 40.00 paid", "get_invoice")
    )
    return state


def _proposal(invoice_id: str) -> Proposal:
    return Proposal("issue_refund", {"invoice_id": invoice_id})


def through_executor(invoice_id: str) -> Route:
    """The live loop's route: judge the call as the JSON it is, then `Harness.act`."""
    paid: list[dict[str, object]] = []
    recorder = _Recorder()

    def issue_refund(**arguments: object) -> object:
        paid.append(arguments)
        return {"refund_id": "rf_1"}

    harness = build_harness(invoice_amount=_amount,
                            tools={"issue_refund": issue_refund}, recorder=recorder)
    state = _run(invoice_id)
    proposal = _proposal(invoice_id)
    state.proposal = proposal
    refused_by: str | None = None
    try:
        prior = harness.judge(
            Draft(json.dumps({"tool": proposal.tool, "arguments": proposal.arguments})),
            state)
        harness.act(proposal, state, prior)
    except Refused as exc:
        refused_by = exc.gate
    except BoundExceeded as exc:
        refused_by = exc.bound
    return Route(bool(paid), frozenset(recorder.lines), len(recorder.lines), refused_by)


def through_graph(invoice_id: str) -> Route:
    """Chapter 12's graph, paused for a person and resumed with "approve"."""
    paid: list[tuple[str, dict[str, object]]] = []
    log = InMemoryEffectLog()
    proposal = _proposal(invoice_id)
    start = _run(invoice_id)

    def call(tool: str, arguments: dict[str, object]) -> object:
        paid.append((tool, arguments))
        return {"refund_id": "rf_1"}

    app = build(
        InMemorySaver(), ARTIFACTS.checkpoint,
        EffectGuard(log=log, run_id=start.run_id),
        lambda state: start.plan,          # the plan node keeps the frozen plan
        lambda state: (),                  # nothing more to read
        lambda state: proposal,            # the model's proposal, fixed
        call,
    )
    config: RunnableConfig = {"configurable": {"thread_id": invoice_id}}
    app.invoke(start, config,
               durability=cast(Durability, ARTIFACTS.checkpoint.durability_for("copilot")))
    resume(app, config, ARTIFACTS.checkpoint, log, "approve")
    values: Any = app.get_state(config).values
    decisions = values["decisions"] if isinstance(values, dict) else values.decisions
    pairs = [(d.gate, d.disposition) for d in decisions]
    return Route(bool(paid), frozenset(pairs), len(pairs))


GAP = (
    "the graph's execute step calls the tool behind an approval and its effect guard "
    "alone: no comparator, gate or bound runs on that route, so it records none of the "
    "executor's control outcomes and pays a refund the executor refuses. Closing "
    "chapter; routing the step through the executor is the reader's exercise 3"
)


@pytest.mark.xfail(strict=True, reason=GAP)
@pytest.mark.parametrize("invoice_id", [OWED, FOREIGN], ids=["owed", "foreign"])
def test_both_routes_agree_on_the_effect_and_every_control_outcome(
    invoice_id: str,
) -> None:
    executor = through_executor(invoice_id)
    graph = through_graph(invoice_id)
    assert graph.ran == executor.ran
    assert executor.controls <= graph.controls, (
        f"missing on the graph route: {sorted(executor.controls - graph.controls)}"
    )


def test_what_each_route_does_today() -> None:
    """The divergence the closing chapter prints, measured offline. If the graph or the
    agent's registry changes, these numbers change, and so does the chapter's sentence."""
    owed_executor, owed_graph = through_executor(OWED), through_graph(OWED)
    foreign_executor, foreign_graph = through_executor(FOREIGN), through_graph(FOREIGN)

    assert (owed_executor.ran, owed_executor.records) == (True, 10)
    assert (owed_graph.ran, owed_graph.records) == (True, 1)
    assert owed_graph.controls == frozenset({("effect-guard", "executed")})

    assert foreign_executor.ran is False
    assert foreign_executor.refused_by == "policy-gate"
    assert ("invoice-belongs-to-account", "failed") in foreign_executor.controls
    assert (foreign_graph.ran, foreign_graph.controls) == (
        True, frozenset({("effect-guard", "executed")}))


def test_the_executor_route_records_one_outcome_per_registered_control() -> None:
    """The comparison is fair only if the executor side is the agent's whole registry:
    every comparator, gate and bound `build_registry` registers, once each."""
    from harness.agent import build_registry

    registry = build_registry(ARTIFACTS, _amount, InMemoryEffectLog())
    names = {c.name for c in registry.comparators} | {c.name for c in registry.gates} | {
        c.name for c in registry.bounds}
    route = through_executor(OWED)
    assert {control for control, _ in route.controls} == names
    assert route.records == len(names)
