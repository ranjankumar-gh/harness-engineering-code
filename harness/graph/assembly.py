"""Wiring context assembly into a graph. Chapter 5, pass three."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from harness.authority import Band, narrower
from harness.budget import ContextBudget
from harness.components.assembly import Candidate, ContextAssembler, FloorGate
from harness.state import RunState


def make_assembly_node(budget: ContextBudget) -> Any:
    """Stop the run below the floor, or assemble. Everything changed leaves through the
    return value. The gate runs first and refuses by raising; the assembler never does."""
    gate = FloorGate(budget)
    assembler = ContextAssembler(budget)

    def assemble(state: RunState[Any]) -> dict[str, Any]:
        candidates = [
            Candidate(label, text) for label, text in state.facts.raw.items()
        ]
        gate.admit(candidates)                                    # FloorBreached propagates
        context, evictions = assembler.assemble(candidates)
        return {
            "context": context,                                   # <- through the channel
            # Chapter 14: a lost span narrows the run to advise at most, never widens it.
            "band": (narrower(Band(state.band), Band.ADVISE).value
                     if evictions else state.band),
        }

    return assemble


def build(budget: ContextBudget) -> Any:
    graph: StateGraph[Any, Any, Any, Any] = StateGraph(RunState)
    graph.add_node("assemble", make_assembly_node(budget))
    graph.add_edge(START, "assemble")
    graph.add_edge("assemble", END)
    return graph.compile()
