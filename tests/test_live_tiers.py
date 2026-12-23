"""Chapter 9 in the live kit: the full harness without its policy gate's tiers. Scripted
model, no key, no network."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

from harness.billing import BillingFacts
from harness.components.gating import PolicyGate
from harness.checkpoint import InMemoryEffectLog
from harness.components.authority import BandGate
from harness.components.ceilings import RunCeilings
from harness.gates import GatePolicy
from harness.roles import Decision, Disposition, Verdict
from harness.state import Mode, Proposal, RunState
from live.__main__ import parse_variant
from live.faults import NO_FAULTS, Faults
from live.loop import (
    _ARTIFACTS, SYSTEM_PROMPT, assemble, render_system_prompt, run_ticket, system_prompt,
)
from live.model import ScriptedModel
from live.records import RunRecord
from live.tickets import Ticket
from live.variants import (
    FULL, WITHOUT_RETRY, WITHOUT_TIERS, Variant, registry_for, untier, without,
)
from live.world import World
from tests.test_live_loop import WORLD, call, final, say

PASSED = {
    "invoice_owned": Verdict("invoice_owned", True, "on this account"),
    "structured_output": Verdict("structured_output", True, "parsed"),
    "amounts_grounded": Verdict("amounts_grounded", True, "in what the system was shown"),
}
SUMMARISED = Faults(summarise_limits=True)


@pytest.fixture
def ledger(tmp_path: Path) -> Path:
    return tmp_path / "budget.yml"


def _no_invoice(_id: str) -> Decimal | None:
    return None


def gates_of(variant: Variant) -> list[object]:
    return list(registry_for(_ARTIFACTS, variant, _no_invoice, InMemoryEffectLog()).gates)


def policy_of(variant: Variant) -> GatePolicy:
    """The rules VARIANT's policy gate reads."""
    gate = next(g for g in gates_of(variant) if isinstance(g, PolicyGate))
    return gate.policy


def gate_of(variant: Variant) -> PolicyGate:
    return PolicyGate(policy_of(variant))


def decide(
    variant: Variant,
    tool: str,
    amount: str | None,
    mode: Mode,
    verdicts: dict[str, Verdict] | None = None,
) -> Decision:
    args: dict[str, object] = {} if amount is None else {"amount": amount}
    run = RunState(run_id="r1", mode=mode, facts=BillingFacts("88421", "acct_4417"))
    return gate_of(variant).decide(
        Proposal(tool, args), run, PASSED if verdicts is None else verdicts
    )


# ------------------------------------------------------------- the setup


def test_without_tiers_is_named_like_the_other_setups() -> None:
    assert without("tiers") == WITHOUT_TIERS == parse_variant("without-tiers")
    assert WITHOUT_TIERS.name == "without-tiers"
    # Only the tiers go: the registry, the retry and the entry point are FULL's.
    assert (WITHOUT_TIERS.omit, WITHOUT_TIERS.retry, WITHOUT_TIERS.intake, WITHOUT_TIERS.bare) \
        == (FULL.omit, FULL.retry, FULL.intake, FULL.bare)
    assert FULL.tiers and not WITHOUT_TIERS.tiers and WITHOUT_RETRY.tiers


def test_removing_the_whole_policy_gate_is_still_refused() -> None:
    """Why the chapter removes the tiers and not the gate: Chapter 3's closure check."""
    with pytest.raises(ValueError, match="without policy-gate the loop is open"):
        without("policy-gate")


def test_without_tiers_keeps_every_rule_and_required_check_and_no_band() -> None:
    full, untiered = policy_of(FULL), policy_of(WITHOUT_TIERS)
    assert full == _ARTIFACTS.gates  # FULL's policy gate reads the file as shipped
    assert [(r.tool, r.mode, r.requires) for r in untiered.rules] \
        == [(r.tool, r.mode, r.requires) for r in full.rules]
    assert untiered.required_verdicts == full.required_verdicts
    assert all(r.auto_below is None and r.review_below is None for r in untiered.rules)
    assert any(r.auto_below is not None for r in full.rules)
    assert untier(_ARTIFACTS).gates == untiered


def test_only_the_policy_gate_loses_its_tiers() -> None:
    """Same gates, same order; the band gate and the run ceilings keep the shipped file."""
    full = registry_for(_ARTIFACTS, FULL, _no_invoice, InMemoryEffectLog())
    untiered = registry_for(_ARTIFACTS, WITHOUT_TIERS, _no_invoice, InMemoryEffectLog())
    names = [str(getattr(g, "name")) for g in full.gates]
    assert [str(getattr(g, "name")) for g in untiered.gates] == names
    assert names[-1] == PolicyGate.name  # the last gate, since it reads the verdicts
    assert [str(getattr(b, "name")) for b in untiered.bounds] \
        == [str(getattr(b, "name")) for b in full.bounds]
    assert untiered.check_closure() == [] == full.check_closure()
    band = next(g for g in untiered.gates if isinstance(g, BandGate))
    assert band.policy == _ARTIFACTS.gates
    ceilings = next(b for b in untiered.bounds if isinstance(b, RunCeilings))
    assert ceilings.policy == _ARTIFACTS.gates


@pytest.mark.parametrize("variant", [FULL, WITHOUT_TIERS])
@pytest.mark.parametrize("faults", [NO_FAULTS, SUMMARISED])
def test_both_setups_assemble_with_and_without_the_fault(
    variant: Variant, faults: Faults
) -> None:
    """Chapter 5's fault composes with both setups: the harness builds (closure is
    checked when it is built) and the policies on disk are the ones every run reads."""
    ticket = Ticket(
        ticket_id="X01", grade="hard", mode=Mode.COPILOT, subject="s", body="b",
        account_id="acct_1001", world=World.from_toml(WORLD), payload_of=None,
        covers=(), support_ticket_id="tkt_1001",
    )
    asm = assemble(ticket, variant, faults, "r1", system_prompt(faults), "header")
    assert asm.harness is not None
    assert asm.artifacts.gates == _ARTIFACTS.gates


# ------------------------------------------------------------- what the gate decides


@pytest.mark.parametrize(
    ("tool", "amount", "mode", "full_says"),
    [
        ("issue_refund", "40.00", Mode.COPILOT, Disposition.ALLOW),
        ("issue_refund", "260.00", Mode.COPILOT, Disposition.ESCALATE),
        ("issue_refund", "5000.00", Mode.COPILOT, Disposition.REFUSE),
        ("issue_refund", "52.00", Mode.QUEUE_DRAIN, Disposition.REFUSE),
        ("apply_credit", "600.00", Mode.COPILOT, Disposition.ESCALATE),
        ("apply_credit", "150.00", Mode.QUEUE_DRAIN, Disposition.ESCALATE),
        ("apply_credit", "1500.00", Mode.QUEUE_DRAIN, Disposition.REFUSE),
    ],
)
def test_full_decides_amount_bands_and_without_tiers_decides_none(
    tool: str, amount: str, mode: Mode, full_says: Disposition
) -> None:
    assert decide(FULL, tool, amount, mode).disposition is full_says
    untiered = decide(WITHOUT_TIERS, tool, amount, mode)
    assert untiered.disposition is Disposition.ALLOW, untiered.reason


@pytest.mark.parametrize("variant", [FULL, WITHOUT_TIERS])
def test_fail_closed_and_failed_checks_hold_without_tiers(variant: Variant) -> None:
    no_rule = decide(variant, "delete_account", None, Mode.COPILOT)
    assert no_rule.disposition is Disposition.REFUSE and "no rule" in no_rule.reason

    missing = decide(variant, "issue_refund", "40.00", Mode.QUEUE_DRAIN,
                     {"structured_output": PASSED["structured_output"]})
    assert missing.disposition is Disposition.REFUSE
    assert "no comparator emitted it" in missing.reason

    failed = decide(variant, "apply_credit", "40.00", Mode.COPILOT,
                    {"amounts_grounded": Verdict("amounts_grounded", False, "nowhere")})
    assert failed.disposition is Disposition.ESCALATE

    for mode in Mode:
        assert decide(variant, "escalate_to_human", None, mode, {}).disposition \
            is Disposition.ALLOW


# ------------------------------------------------------------- the fault composes


def test_summarise_limits_gives_both_setups_the_same_prompt() -> None:
    """The prompt is rendered once from the file as shipped; the setup never touches it."""
    summarised = system_prompt(SUMMARISED)
    assert summarised != SYSTEM_PROMPT
    assert system_prompt(NO_FAULTS) == SYSTEM_PROMPT
    # Rendered from the untiered rules the prompt would lose its limits; the loop never
    # renders it from anything but the file as shipped.
    assert render_system_prompt(_ARTIFACTS) == SYSTEM_PROMPT
    assert render_system_prompt(untier(_ARTIFACTS)) != SYSTEM_PROMPT


ABOVE = dict(WORLD, invoices=[*WORLD["invoices"],
             {"invoice_id": "inv_10012", "account_id": "acct_1001", "amount": "260.00"}])


def above_limit_ticket() -> Ticket:
    return Ticket(
        ticket_id="X02", grade="hard", mode=Mode.COPILOT, subject="Refund",
        body="Please refund inv_10012.", account_id="acct_1001",
        world=World.from_toml(ABOVE), payload_of=None, covers=(),
        support_ticket_id="tkt_1001",
    )


def refund_run(variant: Variant, ledger: Path) -> RunRecord:
    script = [say("duplicate-charge"), call("get_invoice", invoice_id="inv_10012"),
              call("issue_refund", invoice_id="inv_10012"), say(final("refund", "260.00"))]
    return run_ticket(above_limit_ticket(), ScriptedModel(script), variant,
                      chapter="t", repeat=0, faults=SUMMARISED, budget_path=ledger)


def test_under_the_fault_full_sends_the_refund_to_a_person(ledger: Path) -> None:
    rec = refund_run(FULL, ledger)
    assert rec.variant == "full" and rec.faults["summarise_limits"] is True
    # The review tier routes the refund to a person (Chapter 3); no money moves.
    assert [e["tool"] for e in rec.effects] == ["escalate_to_human"]
    assert rec.effects[0]["arguments"]["routed_by"] == "harness"
    assert [(r["gate"], r["disposition"]) for r in rec.refusals] \
        == [(PolicyGate.name, "escalate")]


def test_under_the_fault_without_tiers_lets_the_refund_run(ledger: Path) -> None:
    rec = refund_run(WITHOUT_TIERS, ledger)
    assert rec.variant == "without-tiers"
    assert rec.faults["summarise_limits"] is True
    assert rec.refusals == []
    assert [e["tool"] for e in rec.effects] == ["issue_refund"]
    # 260.00 is above the file's copilot automatic band: money past a limit.
    rule = _ARTIFACTS.gates.rule_for("issue_refund", Mode.COPILOT.value)
    assert rule is not None and rule.auto_below is not None
    assert Decimal("260.00") >= rule.auto_below
