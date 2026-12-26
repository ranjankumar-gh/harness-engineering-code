"""The closing chapter. Chapter 12's resume meets Chapter 13's spend journal.

`RunState.spend` is the one field with a reducer (`operator.add` on a tuple), so parallel
branches can all write it in one step. A checkpoint saver serializes state, and the
serializer gives tuples back as lists. After a resume the channel holds a list, the next
node returns a tuple, and the reducer is asked to add the two: TypeError, on the first
spend after any pause.

Neither chapter tests the composition: Chapter 12's graph writes no journal and Chapter
13's graphs never pause. Recorded here as a strict expected failure and not fixed: the
reducer line is the one Chapter 1 prints, and the fix (a reducer that accepts either
sequence) is the reader's to make. When it is made, this test passes, strict XPASS fails
the suite, and the mark has to come off.

No API key, no network, no model.
"""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("langgraph.checkpoint.memory")

from langchain_core.runnables import RunnableConfig  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.graph import END, START, StateGraph  # noqa: E402
from langgraph.types import Command, interrupt  # noqa: E402

from harness.state import Mode, RunState, Spend  # noqa: E402


def _spend(component: str) -> Any:
    def node(state: RunState[Any]) -> dict[str, Any]:
        return {"spend": (Spend(component, tool_calls=1),)}

    return node


def _pause(state: RunState[Any]) -> dict[str, Any]:
    interrupt({"run_id": state.run_id})
    return {}


def _graph(*, pausing: bool) -> Any:
    """before, then (optionally) a pause for a person, then after. Each spends one call."""
    graph: StateGraph[Any, Any, Any, Any] = StateGraph(RunState)
    graph.add_node("before", _spend("before"))
    graph.add_node("after", _spend("after"))
    graph.add_edge(START, "before")
    if pausing:
        graph.add_node("pause", _pause)
        graph.add_edge("before", "pause")
        graph.add_edge("pause", "after")
    else:
        graph.add_edge("before", "after")
    graph.add_edge("after", END)
    return graph.compile(checkpointer=InMemorySaver())


def _journal(values: Any) -> list[str]:
    spend = values["spend"] if isinstance(values, dict) else values.spend
    return [s.component for s in spend]


CONFIG: RunnableConfig = {"configurable": {"thread_id": "journal"}}


def test_without_a_pause_the_journal_holds_both_entries() -> None:
    """The control: the same graph with no pause, so nothing is restored mid-run."""
    app = _graph(pausing=False)
    app.invoke(RunState(run_id="j-1", mode=Mode.COPILOT, facts={}), CONFIG)
    assert _journal(app.get_state(CONFIG).values) == ["before", "after"]


def test_the_journal_comes_back_from_the_pause_as_a_list() -> None:
    """The cause, pinned: what the saver hands back for a declared tuple."""
    app = _graph(pausing=True)
    app.invoke(RunState(run_id="j-2", mode=Mode.COPILOT, facts={}), CONFIG)
    values = app.get_state(CONFIG).values
    spend = values["spend"] if isinstance(values, dict) else values.spend
    assert isinstance(spend, list)


@pytest.mark.xfail(
    strict=True,
    raises=TypeError,
    reason=(
        "after a resume the checkpointed journal is a list and the reducer "
        "(operator.add) cannot add the next node's tuple to it; closing chapter, "
        "source: the author's 'LangGraph Guardrails: A Node That Skips the Executor'"
    ),
)
def test_a_spend_after_a_resume_is_added_to_the_journal() -> None:
    app = _graph(pausing=True)
    app.invoke(RunState(run_id="j-3", mode=Mode.COPILOT, facts={}), CONFIG)
    app.invoke(Command(resume="approve"), CONFIG)
    assert _journal(app.get_state(CONFIG).values) == ["before", "after"]
