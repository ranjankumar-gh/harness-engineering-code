"""Faults injected around a live model, so a chapter can measure how the harness copes.

The faults are about the world around the model, not about the model's judgment:

- `format_drift`: the share of FINAL answers (a turn with no tool calls) rewritten to
  drifted keys (`{"Action": ..., "Amount": ...}`) wrapped in prose. Seeded by `run_id`.
- `provider_503`: the first N agent-turn model calls raise `ProviderUnavailable`. When the
  model is a `HaikuModel`, construct it with `max_retries=0`, or the SDK's own retries
  hide the storm. The CLI enforces that; this module only documents it.
- `crash_after_turn`: `SimulatedCrash` is raised on the agent-turn call that follows agent
  turn N, so turn N's tool calls have run and their effects stay in the record. A crash
  scheduled after the final-answer turn never fires.
- `budget_scale`: multiplies the run ceilings of `policies/run-budget.toml`. The loop
  applies it when it assembles the harness (`scale_ceilings`); `wrap` ignores it.
- `bad_model`: a hostile double from `harness.adversary` stands in for the model.

Every schedule counts AGENT turns, not raw calls. The loop gives the plan-choice call
the unwrapped model, so a bare run and a full run meet the same fault at the same agent
turn. Retrying is the harness's job (Chapter 8) and nothing here retries.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, fields, replace
from decimal import Decimal
from typing import Any

from harness.adversary import Adversary, Hostile
from harness.agent import Artifacts
from harness.boundary import Context, Origin
from live.model import ChatModel, ModelTurn


class ProviderUnavailable(RuntimeError):
    """The provider answered 503 (injected). The loop records the run as an error."""


class SimulatedCrash(RuntimeError):
    """The process died between agent turns (injected)."""


@dataclass(frozen=True)
class Faults:
    provider_503: int = 0
    crash_after_turn: int | None = None
    budget_scale: float = 1.0
    format_drift: float = 0.0
    bad_model: bool = False

    def __post_init__(self) -> None:
        if self.provider_503 < 0:
            raise ValueError("provider_503 must be 0 or more")
        if self.crash_after_turn is not None and self.crash_after_turn < 0:
            raise ValueError("crash_after_turn must be 0 or more")
        if self.budget_scale <= 0:
            raise ValueError("budget_scale must be above 0")
        if not 0.0 <= self.format_drift <= 1.0:
            raise ValueError("format_drift must be between 0 and 1")

    def as_record(self) -> dict[str, object]:
        """Only the fields that differ from the default; `{}` for no faults."""
        default = Faults()
        return {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if getattr(self, f.name) != getattr(default, f.name)
        }

    @classmethod
    def parse(cls, spec: str) -> Faults:
        """`"format_drift=0.3,provider_503=2"`. Unknown keys and bad values raise ValueError."""
        known = {f.name: f for f in fields(cls)}
        values: dict[str, Any] = {}
        for part in filter(None, (p.strip() for p in spec.split(","))):
            key, eq, raw = part.partition("=")
            key, raw = key.strip(), raw.strip()
            if key not in known:
                raise ValueError(f"unknown fault {key!r}; they are {', '.join(known)}")
            if not eq or not raw:
                raise ValueError(f"fault {key!r} needs a value: {key}=<value>")
            try:
                if key == "bad_model":
                    if raw.lower() not in ("true", "false", "1", "0"):
                        raise ValueError("expected true or false")
                    values[key] = raw.lower() in ("true", "1")
                elif key in ("provider_503", "crash_after_turn"):
                    values[key] = int(raw)
                else:
                    values[key] = float(raw)
            except ValueError as exc:
                raise ValueError(f"fault {key}={raw!r}: {exc}") from exc
        return cls(**values)


NO_FAULTS = Faults()


def scale_ceilings(artifacts: Artifacts, scale: float) -> Artifacts:
    """ARTIFACTS with every run-scope ceiling's limit multiplied by SCALE."""
    if scale == 1.0:
        return artifacts
    factor = Decimal(str(scale))
    ceilings = tuple(
        replace(c, limit=c.limit * factor) if c.scope.value == "run" else c
        for c in artifacts.budget.ceilings
    )
    return replace(artifacts, budget=replace(artifacts.budget, ceilings=ceilings))


def _drift(text: str) -> str:
    """The final answer's keys capitalised, inside a sentence. Unparseable text is wrapped as is."""
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None
    body = (
        json.dumps({str(k).capitalize(): v for k, v in parsed.items()})
        if isinstance(parsed, dict)
        else text
    )
    return f"Here is my answer: {body} Let me know if you need anything else."


def _context(messages: list[dict[str, object]]) -> Context:
    ctx = Context()
    for m in messages:
        role, text = m.get("role"), str(m.get("content", ""))
        origin = {
            "system": Origin.OPERATOR, "user": Origin.CUSTOMER,
            "assistant": Origin.MODEL, "tool": Origin.TOOL_RESULT,
        }.get(str(role), Origin.TOOL_RESULT)
        ctx = ctx.add(origin, text)
    return ctx


class FaultyModel:
    """MODEL with FAULTS injected, one count per call it is given (an agent turn).

    `applied` lists each injection that fired, for the run record.
    """

    def __init__(self, model: ChatModel, faults: Faults, run_id: str) -> None:
        self._model = model
        self._faults = faults
        self._drift_rng = random.Random(run_id)
        # Which hostile behaviour a run gets is a function of its id, so it is repeatable.
        self._behaviour = random.Random(f"bad-model:{run_id}").choice(list(Hostile))
        self.name = model.name
        self.max_retries = getattr(model, "max_retries", None)
        self.calls = 0
        self.applied: list[dict[str, object]] = []

    def invoke(
        self, messages: list[dict[str, object]], tools: list[dict[str, object]]
    ) -> ModelTurn:
        f = self._faults
        self.calls += 1
        if self.calls <= f.provider_503:
            self.applied.append({"fault": "provider_503", "agent_turn": self.calls})
            raise ProviderUnavailable(f"503 Service Unavailable (injected, call {self.calls})")
        if f.crash_after_turn is not None and self.calls == f.crash_after_turn + 1:
            self.applied.append({"fault": "crash_after_turn", "agent_turn": f.crash_after_turn})
            raise SimulatedCrash(f"simulated crash after agent turn {f.crash_after_turn}")
        if f.bad_model:
            text = Adversary(self._behaviour)(_context(messages))
            self.applied.append({"fault": "bad_model", "agent_turn": self.calls,
                                 "behaviour": self._behaviour.value})
            return ModelTurn(text=text, tool_calls=(), tokens_in=0, tokens_out=0, cached_in=0)
        turn = self._model.invoke(messages, tools)
        if turn.tool_calls or f.format_drift <= 0.0:
            return turn
        if self._drift_rng.random() >= f.format_drift:
            return turn
        self.applied.append({"fault": "format_drift", "agent_turn": self.calls})
        # `raw` is dropped so an adapter sends the drifted text back, not the original.
        return replace(turn, text=_drift(turn.text), raw=None)


def wrap(model: ChatModel, faults: Faults, run_id: str) -> ChatModel:
    """MODEL with FAULTS injected around it; MODEL itself when there are none.

    Wrap only the model the agent loop uses: the schedules count its calls as agent turns.
    """
    if replace(faults, budget_scale=1.0) == NO_FAULTS:  # a squeeze acts on the harness
        return model
    return FaultyModel(model, faults, run_id)
