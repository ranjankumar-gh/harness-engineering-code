"""Chapter 12: the Restore Line applied at a resume, and the startup checks that refuse.

`restore` is the function a recovery resume runs on: restored fields come back from the
checkpoint, observed fields are read again, the proposal is dropped. A resume after a
person approved a proposal keeps it. The plan comes back and is never frozen again.
No model, no network, no key.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path

import pytest

from harness.agent import Artifacts, build_harness
from harness.billing import BillingFacts, Invoice
from harness.boundary import Context, Origin
from harness.checkpoint import (
    CheckpointSpec,
    CheckpointSpecError,
    FieldRule,
    Restore,
    RestoreLineUndecided,
    require_restore_line,
    restore,
    unwindowed,
)
from harness.merge import LatePlan
from harness.state import Budget, GateRecord, Mode, Plan, Proposal, RunState

ROOT = Path(__file__).resolve().parent.parent
SPEC = CheckpointSpec.load(ROOT / "policies" / "checkpoint-spec.toml")
ARTIFACTS = Artifacts.load()

STALE = BillingFacts("tkt_1", "acct_1", (Invoice("inv_1", Decimal("49.00")),))
FRESH = BillingFacts("tkt_1", "acct_1", (Invoice("inv_1", Decimal("49.00")),
                                         Invoice("inv_2", Decimal("12.00"))))


def saved_state() -> RunState[BillingFacts]:
    """What a checkpoint holds after two turns: a plan frozen early, the customer's text,
    a tool result, a gate trail, spend, and the last call's proposal."""
    plan = ARTIFACTS.merge.freeze(
        "duplicate-charge", Context().add(Origin.OPERATOR, "system", "system"))
    context = (
        Context()
        .add(Origin.OPERATOR, "system", "system")
        .add(Origin.CUSTOMER, "Please refund inv_1.", "ticket")
        .add(Origin.TOOL_RESULT, '{"amount": "49.00"}', "get_invoice")
    )
    return RunState(
        run_id="run-1", mode=Mode.COPILOT, facts=STALE, band="advise",
        status="awaiting-approval", context=context,
        proposal=Proposal("issue_refund", {"invoice_id": "inv_1"}), plan=plan,
        decisions=(GateRecord("policy-gate", "allow", "below the band"),),
        budget=Budget(model_calls=3, tool_calls=2),
    )


READ_AGAIN: dict[str, object] = {
    "facts": FRESH, "band": "act-within-bounds", "status": "running"}


# ------------------------------------------------------------- the recovery resume


def test_a_recovery_resume_restores_rederives_and_drops_by_the_spec() -> None:
    saved = saved_state()
    got = restore(SPEC, saved, READ_AGAIN)
    state = got.state
    assert state.facts == FRESH and state.band == "act-within-bounds" and state.status == "running"
    assert state.proposal is None
    for name in SPEC.restored:
        assert getattr(state, name) == getattr(saved, name), name
    assert set(got.restored) == set(SPEC.restored)
    assert set(got.rederived) == {"facts", "status", "band"}
    assert got.discarded == ("proposal",) and got.kept == ()


def test_the_restored_budget_is_the_checkpoint_s() -> None:
    got = restore(SPEC, saved_state(), READ_AGAIN)
    assert got.state.budget == Budget(model_calls=3, tool_calls=2)


def test_the_plan_comes_back_with_its_outside_span_count() -> None:
    got = restore(SPEC, saved_state(), READ_AGAIN)
    assert got.state.plan is not None
    assert got.state.plan.workflow == "duplicate-charge"
    assert got.state.plan.untrusted_at_freeze == 0


def test_a_re_freeze_on_the_restored_window_raises() -> None:
    """Chapter 11's promise: re-freezing after a restart would be a late freeze."""
    got = restore(SPEC, saved_state(), READ_AGAIN)
    assert got.state.context.untrusted_spans
    with pytest.raises(LatePlan):
        ARTIFACTS.merge.freeze("duplicate-charge", got.state.context)


def test_restore_puts_the_declared_shapes_back() -> None:
    """A checkpoint round-trip hands tuples back as lists; restore rehydrates first."""
    saved = saved_state()
    flattened = replace(saved, decisions=list(saved.decisions),  # type: ignore[arg-type]
                        context=Context(list(saved.context.spans)))  # type: ignore[arg-type]
    state = restore(SPEC, flattened, READ_AGAIN).state
    assert isinstance(state.decisions, tuple)
    state.record("merge-gate", "allow", "planned")       # raises TypeError on a list
    assert isinstance(state.context.spans, tuple)


def test_the_saved_object_is_not_changed() -> None:
    saved = saved_state()
    restore(SPEC, saved, READ_AGAIN)
    assert saved.proposal is not None and saved.facts == STALE


# ------------------------------------------------------------- the pause


def test_a_resume_after_an_approval_keeps_the_approved_proposal() -> None:
    """Decision 4: a person approved exactly this proposal, so it survives; the facts and
    the band are still read again."""
    saved = saved_state()
    got = restore(SPEC, saved, READ_AGAIN, approved=True)
    assert got.state.proposal == saved.proposal
    assert got.state.facts == FRESH and got.state.band == "act-within-bounds"
    assert got.kept == ("proposal",) and got.discarded == ()


# ------------------------------------------------------------- what restore refuses


def test_a_re_derived_field_with_no_fresh_value_is_refused() -> None:
    with pytest.raises(CheckpointSpecError, match="band"):
        restore(SPEC, saved_state(), {"facts": FRESH, "status": "running"})


def test_a_fresh_value_for_a_field_that_is_not_re_derived_is_refused() -> None:
    with pytest.raises(CheckpointSpecError, match="plan"):
        restore(SPEC, saved_state(), {**READ_AGAIN, "plan": None})


def test_restore_refuses_a_state_the_spec_does_not_cover() -> None:
    @dataclass
    class Wider(RunState[BillingFacts]):
        scratch: str = ""

    wider = Wider(run_id="r", mode=Mode.COPILOT, facts=STALE)
    with pytest.raises(CheckpointSpecError, match="scratch"):
        restore(SPEC, wider, READ_AGAIN)


# ------------------------------------------------------------- the loop's window


def test_the_shipped_spec_rules_on_the_loop_s_messages() -> None:
    rule = SPEC.window_rule("messages")
    assert rule is not None and rule.restore is Restore.RESTORED and rule.why
    assert unwindowed(SPEC, ("messages",)) == ()


def test_unwindowed_reports_both_directions() -> None:
    found = unwindowed(SPEC, ("scratchpad",))
    assert any("scratchpad" in f for f in found)
    assert any("messages" in f for f in found)


def test_a_window_entry_cannot_be_re_derived(tmp_path: Path) -> None:
    text = (ROOT / "policies" / "checkpoint-spec.toml").read_text(encoding="utf-8")
    bad = text.replace('[[window]]\nname = "messages"\nrestore = "restored"',
                       '[[window]]\nname = "messages"\nrestore = "rederived"')
    assert bad != text
    path = tmp_path / "spec.toml"
    path.write_text(bad, encoding="utf-8")
    with pytest.raises(CheckpointSpecError, match="messages"):
        CheckpointSpec.load(path)


# ------------------------------------------------------------- the startup checks


def test_the_shipped_files_pass_the_restore_line_check() -> None:
    require_restore_line(SPEC, RunState, ARTIFACTS.tools)


def test_an_undeclared_field_refuses_startup() -> None:
    narrower = replace(SPEC, rules=tuple(r for r in SPEC.rules if r.field != "spend"))
    with pytest.raises(RestoreLineUndecided, match="spend"):
        require_restore_line(narrower, RunState, ARTIFACTS.tools)


def test_an_unpriced_write_refuses_startup() -> None:
    unpriced_spec = replace(SPEC, nodes=tuple(n for n in SPEC.nodes if n.node != "refund"))
    with pytest.raises(RestoreLineUndecided, match="issue_refund"):
        require_restore_line(unpriced_spec, RunState, ARTIFACTS.tools)


def test_build_harness_refuses_an_undecided_restore_line() -> None:
    narrower = replace(SPEC, rules=(*SPEC.rules, FieldRule("ghost", Restore.RESTORED, "x")))
    with pytest.raises(RestoreLineUndecided, match="ghost"):
        build_harness(replace(ARTIFACTS, checkpoint=narrower))


def test_build_harness_starts_on_the_shipped_files() -> None:
    build_harness(ARTIFACTS)
