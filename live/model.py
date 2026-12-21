"""The model seam: one protocol any provider adapter satisfies, and a scripted stand-in.

Messages are provider-neutral dicts:

- `{"role": "system", "content": str}`
- `{"role": "user", "content": str}`
- `{"role": "assistant", "content": str, "tool_calls": [{"id", "name", "arguments"}],
  "raw": <the adapter's own message, or None>}`
- `{"role": "tool", "tool_call_id": str, "content": str}`

`raw` lets an adapter hand back its own message unchanged on the next call (thinking
blocks must be returned as they came). The loop never reads it and never records it.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, object]


@dataclass(frozen=True)
class ModelTurn:
    """One model call's answer.

    `tokens_in` is every input token the call was billed for, cached reads included;
    `cached_in` is the part of it read from the prompt cache.
    """

    text: str
    tool_calls: tuple[ToolCall, ...]
    tokens_in: int
    tokens_out: int
    cached_in: int
    raw: object = field(default=None, compare=False, repr=False)


class ChatModel(Protocol):
    name: str

    def invoke(
        self, messages: list[dict[str, object]], tools: list[dict[str, object]]
    ) -> ModelTurn: ...


class ScriptExhausted(RuntimeError):
    """The scripted model was called more times than it has turns."""


class ScriptedModel:
    """Replays TURNS in order, raising any that is an exception. For tests.

    `calls` keeps a deep copy of what each call was given, so a test can check what the
    model saw.
    """

    name = "scripted"

    def __init__(self, turns: Sequence[ModelTurn | Exception]) -> None:
        self._turns = list(turns)
        self.calls: list[tuple[list[dict[str, object]], list[dict[str, object]]]] = []

    def invoke(
        self, messages: list[dict[str, object]], tools: list[dict[str, object]]
    ) -> ModelTurn:
        self.calls.append((copy.deepcopy(messages), copy.deepcopy(tools)))
        if not self._turns:
            raise ScriptExhausted(f"no scripted turn left for call {len(self.calls)}")
        turn = self._turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return turn
