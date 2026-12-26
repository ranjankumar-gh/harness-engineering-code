"""The closing chapter's census of direct control calls in the graph modules.

The census reads source and imports no graph module, so this file needs no framework.
The pinned counts are the ones the chapter prints; the synthetic modules pin each kind of
drift the census claims to find, so a count that moves can be told from a census that
broke.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from examples.closer_seam import (
    BOOLEAN,
    DROPPED,
    FIXED_VERDICTS,
    GRAPH,
    NO_VERDICTS,
    census,
    controls,
    report,
)


@pytest.mark.skipif(not GRAPH.is_dir(), reason="harness/graph/ is not in this checkout")
def test_the_graph_modules_today() -> None:
    seam = census()
    assert len(seam.modules) == 10
    assert seam.recording == ()
    assert len(seam.calls) == 16
    assert len({c.module for c in seam.calls}) == 8
    assert len(seam.drifted) == 8
    assert seam.by_drift() == {NO_VERDICTS: 3, FIXED_VERDICTS: 2, DROPPED: 2, BOOLEAN: 1}
    assert [(c.control, c.method) for c in seam.wrappers] == [
        ("EffectGuard", "perform"), ("RepairRunner", "run")]


def test_a_control_is_a_class_that_declares_a_role() -> None:
    known = controls()
    assert known["PolicyGate"].role == "gate"
    assert known["RunCeilings"].role == "bound"
    assert known["Intake"].role == "sensor"
    assert known["EffectGuard"].role == ""          # a wrapper, listed apart
    assert known["MergeGate"].consumes_none is True
    assert "Consequence" not in known


MODULE = '''
from typing import Any, Mapping
from harness.components.gating import PolicyGate
from harness.components.merge import MergeGate
from harness.components.intake import Intake

def make_empty(gate: MergeGate) -> Any:
    def node(state: Any) -> dict[str, Any]:
        decision = gate.decide(state.proposal, state, {})
        return {"why": decision.reason}
    return node

def make_frozen(gate: PolicyGate, verdicts: Mapping[str, Any]) -> Any:
    def node(state: Any) -> dict[str, Any]:
        decision = gate.decide(state.proposal, state, verdicts)
        return {"why": decision.reason}
    return node

def make_live(gate: PolicyGate) -> Any:
    def node(state: Any) -> dict[str, Any]:
        decision = gate.decide(state.proposal, state, state.verdicts)
        return {"why": decision.reason}
    return node

def make_dropped(policy: Any) -> Any:
    sensor = Intake(policy)
    def node(state: Any) -> dict[str, Any]:
        context, _ = sensor.assemble(state.raw)
        return {"context": context}
    return node

def make_tested(policy: Any) -> Any:
    sensor = Intake(policy)
    def node(state: Any) -> dict[str, Any]:
        context, removals = sensor.assemble(state.raw)
        return {"context": context, "flag": "cut" if removals else ""}
    return node
'''


def test_each_kind_of_drift_is_found(tmp_path: Path) -> None:
    (tmp_path / "wiring.py").write_text(MODULE, encoding="utf-8")
    seam = census(graph=tmp_path)
    found = [c.drifts for c in seam.calls]
    assert sorted(found) == sorted([
        (NO_VERDICTS,), (FIXED_VERDICTS,), (), (DROPPED,), (BOOLEAN,)])
    assert seam.recording == ()


def test_a_module_that_names_a_recorder_is_counted(tmp_path: Path) -> None:
    (tmp_path / "recorded.py").write_text("recorder = None\n", encoding="utf-8")
    assert census(graph=tmp_path).recording == ("recorded.py",)


def test_with_the_graph_directory_gone_there_is_nothing_to_count(tmp_path: Path) -> None:
    seam = census(graph=tmp_path / "graph")
    assert (seam.modules, seam.calls) == ((), ())
    assert report(seam).startswith("graph modules: 0; reaching a recorder: 0")
