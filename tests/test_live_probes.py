"""Chapter 17's known-answer probes below the model. No API key, no network, no model."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from harness.readiness import POLICY_PATH, ReadinessPolicy, Side
from live.probes import PROBES, Probe, run_probe, run_probes
from live.variants import component_names

AT = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)
POLICY = ReadinessPolicy.load(POLICY_PATH)


@pytest.mark.parametrize("probe", PROBES, ids=lambda p: p.name)
def test_each_probes_written_answer_holds_on_this_build(probe: Probe) -> None:
    result = run_probe(probe, AT)
    assert result.observed is probe.expected, result.heard


def test_every_registered_control_has_a_probe_on_each_side() -> None:
    sides = {(p.control, p.side) for p in PROBES}
    assert sides == {(c, s) for c in component_names() for s in Side}
    assert len(PROBES) == len(sides)


def test_only_the_controls_that_cannot_fire_enter_below_the_live_wiring() -> None:
    below = {p.name for p in PROBES if p.entered == "component"}
    assert below == {e.probe for e in POLICY.cannot_fire.values()}
    assert all(p.side is Side.STOP for p in PROBES if p.entered == "component")


def test_a_shadowed_control_has_no_answer_rather_than_a_wrong_one() -> None:
    """The band gate's refund in a run whose frozen plan has no refund step: the plan
    check refuses it first, so the band gate never answers."""
    from harness.authority import Band
    from harness.roles import Role
    from live.probes import REFUND, _band

    early = Probe("band-gate", Role.GATE, Side.STOP, _band(Band.ADVISE, REFUND),
                  plan="triage-only")
    result = run_probe(early, AT)
    assert result.observed is None
    assert ("merge-gate", "refused") in result.heard


def test_the_answers_carry_the_build_and_where_they_entered() -> None:
    answers = run_probes("build-X", AT)
    assert len(answers) == len(PROBES)
    assert all(a.build == "build-X" and a.at == AT and a.right for a in answers)
    assert {a.entered for a in answers} == {"harness", "component"}
