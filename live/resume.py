"""Chapter 12 in the live loop: a checkpoint after every turn, and a resume after a crash.

The `full+resume` setup saves a checkpoint after each completed turn: the run state, and
the model's message list, which the loop keeps outside `RunState` and the spec rules on in
its own `[[window]]` section. Both go through LangGraph's own serializer
(`JsonPlusSerializer`), so a resume meets what a graph's resume meets: every tuple comes
back as a list, and `restore` puts the shapes back (`rehydrate`).

When the process crashes (`crash_after_write`), the loop builds a new harness and a new
run state against the same billing service (the service survives the crash; the process
does not), and the spec decides what the resumed run holds (`harness.checkpoint.restore`):

- restored from the checkpoint: the run id (so the idempotency keys match), the mode, the
  context, the plan (never frozen again: the window already holds the customer's text, so
  a re-freeze would be a late freeze, and raises), the gate trail, the budget and its
  journal; and the message list, per the window section;
- read again: the facts, the band, the status;
- dropped: the proposal.

Chapter 13: every unit the run reserves after a checkpoint (each model call, each tool
call) is saved with that checkpoint as a hold before it is spent, and a hold whose unit
was refused is let go. A resume adds the holds to the restored budget and journal, so the
crashed turn's model call and tool call come back counted: before this, every resume came
back one of each short (`uncounted_model_calls`, `uncounted_tool_calls`).

The replay bound is asked about the step the run stopped on before anything continues,
and the run goes on from the last saved turn. The turn that crashed was never saved, so
the model is asked it again, from a window that does not hold the write it made then.

This module imports LangGraph's checkpoint serializer and nothing else of LangGraph. The
live loop imports it only for `full+resume`, so every other setup runs without it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from harness.checkpoint import (
    CheckpointSpec,
    InMemoryEffectLog,
    Restore,
    Restored,
    restore,
)
from harness.components.resume import ReplayBound
from harness.state import RunState, Spend

#: What the live loop holds outside `RunState`, which the spec's window section must rule on.
WINDOW: tuple[str, ...] = ("messages",)

#: The classes a checkpoint of a live run holds, allowed by name so the serializer
#: neither warns about them nor, in a later release, refuses them.
ALLOWED: tuple[tuple[str, str], ...] = (
    ("harness.state", "RunState"), ("harness.state", "Mode"), ("harness.state", "Plan"),
    ("harness.state", "Proposal"), ("harness.state", "GateRecord"),
    ("harness.state", "Budget"), ("harness.state", "Spend"),
    ("harness.boundary", "Context"), ("harness.boundary", "Span"),
    ("harness.boundary", "Origin"),
    ("harness.billing", "BillingFacts"), ("harness.billing", "Invoice"),
)


@dataclass(frozen=True)
class Saved:
    """One checkpoint: the turn it was taken after, the serialized state and messages, and
    where the run's record and the service stood at that moment."""

    turn: int
    state: tuple[str, bytes]
    messages: tuple[str, bytes]
    tool_calls: int
    effects: int
    deduplicated: int
    #: Chapter 13: the units reserved since this checkpoint, serialized. A unit is held
    #: here before it is spent, so a crash in the middle of a turn leaves it counted.
    held: tuple[str, bytes] | None = None


class TurnCheckpointer:
    """Saves the run after every completed turn; hands the last save back on a resume.

    Only the last checkpoint is kept: a resume goes back one turn at most, and the store
    a graph keeps (every superstep, `keep_checkpoints`) is the graph's question.
    """

    def __init__(self) -> None:
        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

        self._serde = JsonPlusSerializer(allowed_msgpack_modules=list(ALLOWED))
        self.last: Saved | None = None
        self.saves = 0
        self._held: list[Spend] = []

    def save(
        self,
        turn: int,
        state: RunState[Any],
        messages: list[dict[str, object]],
        *,
        tool_calls: int,
        effects: int,
        deduplicated: int,
    ) -> None:
        self._held = []   # a new checkpoint holds everything spent so far
        self.last = Saved(
            turn=turn,
            state=self._serde.dumps_typed(state),
            messages=self._serde.dumps_typed(messages),
            tool_calls=tool_calls,
            effects=effects,
            deduplicated=deduplicated,
        )
        self.saves += 1

    def hold(self, spent: Spend) -> None:
        """Save SPENT with the last checkpoint before it is spent. Nothing to save it with
        before the first checkpoint: a crash then has no checkpoint to resume from."""
        if self.last is None:
            return
        self._held.append(spent)
        self._write_holds()

    def release(self, spent: Spend) -> None:
        """Let go of SPENT's hold: the unit was refused, so nothing was spent."""
        if spent in self._held:
            self._held.remove(spent)
            self._write_holds()

    def _write_holds(self) -> None:
        assert self.last is not None
        self.last = replace(self.last, held=self._serde.dumps_typed(tuple(self._held)))

    def held(self) -> tuple[Spend, ...]:
        """The holds saved with the last checkpoint, deserialized."""
        if self.last is None or self.last.held is None:
            return ()
        return tuple(rehydrate_spend(s) for s in self._serde.loads_typed(self.last.held))

    def take_held(self) -> tuple[Spend, ...]:
        """The holds, handed to a resume that pays them into its state, and let go: from
        here they are in the run's journal, and holding them too would count them twice."""
        held = self.held()
        if self.last is not None:
            self._held = []
            self._write_holds()
        return held

    def load(self) -> tuple[Saved, RunState[Any], list[dict[str, object]]]:
        """The last checkpoint, deserialized: its record, the state as the store hands it
        back (lists where the code declares tuples), and the messages."""
        if self.last is None:
            raise RuntimeError("no checkpoint was saved, so there is nothing to resume")
        state = self._serde.loads_typed(self.last.state)
        messages = self._serde.loads_typed(self.last.messages)
        return self.last, state, list(messages)


def pending_node(spec: CheckpointSpec, tool: str) -> str:
    """The step the run stopped on: the node whose rule names TOOL as its effect, or the
    tool's own name when no node does (which the replay bound then refuses)."""
    for node in spec.nodes:
        if node.effect == tool:
            return node.node
    return tool


@dataclass(frozen=True)
class _RunView:
    """The one field the replay bound reads."""

    run_id: str


def check_bound(spec: CheckpointSpec, run_id: str, pending: str) -> None:
    """Ask the replay bound about the step the run stopped on. BoundExceeded refuses.

    The live loop keeps no effect log of its own (the service's key record is its log),
    so the log handed over is empty and the question is the step's replay price."""
    ReplayBound(spec=spec, log=InMemoryEffectLog(), pending=(pending,)).check(
        _RunView(run_id))


def restored_state(
    spec: CheckpointSpec, saved: RunState[Any], fresh: RunState[Any]
) -> Restored[RunState[Any]]:
    """SAVED under the Restore Line, with every re-derived field read from FRESH: the run
    state the loop has just built against the world as it is now."""
    return restore(spec, saved, {name: getattr(fresh, name) for name in spec.rederived})


def rehydrate_spend(value: Any) -> Spend:
    """A Spend as the serializer hands one back: the object itself, or its fields."""
    if isinstance(value, Spend):
        return value
    if isinstance(value, dict):
        return Spend(**value)
    raise TypeError(f"not a saved hold: {value!r}")


def with_holds(state: RunState[Any], held: tuple[Spend, ...]) -> RunState[Any]:
    """STATE with HELD paid into its journal and budget: the units the crashed turn had
    reserved, which the checkpoint taken before that turn does not hold."""
    state.spend = tuple(state.spend) + held
    state.budget = state.budget.after(*held)
    return state


def restored_window(
    spec: CheckpointSpec,
    saved: list[dict[str, object]],
    initial: list[dict[str, object]],
) -> tuple[list[dict[str, object]], bool]:
    """The message list a resume continues from, and whether it was restored: the saved
    list when the window section restores `messages`, else the run's first two messages
    (the system prompt and the ticket) again."""
    rule = spec.window_rule("messages")
    if rule is not None and rule.restore is Restore.RESTORED:
        return list(saved), True
    return list(initial), False
