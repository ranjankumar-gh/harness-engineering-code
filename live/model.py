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
from decimal import Decimal
from typing import Protocol


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, object]


@dataclass(frozen=True)
class ModelTurn:
    """One model call's answer.

    `tokens_in` is every input token the call was billed for: uncached input, cache
    reads and cache writes together. `cached_in` is the part read from the prompt cache
    and `cache_write_in` the part written to it, so the uncached remainder is
    `tokens_in - cached_in - cache_write_in`. Each part has its own price.

    `cost_usd` is what the provider itself reported the call cost, when it reports one
    (the Claude CLI does); None otherwise, and the run is then priced from the token
    counts (`live.pricing`).

    `protocol_miss` marks a reply that held a text tool-call marker (`TOOL_CALLS:`) that
    did not parse, so it came back as text (the CLI adapter's protocol); `duration_api_ms`
    is the provider-reported API time, 0 when not reported.
    """

    text: str
    tool_calls: tuple[ToolCall, ...]
    tokens_in: int
    tokens_out: int
    cached_in: int
    cache_write_in: int = 0
    cost_usd: Decimal | None = None
    protocol_miss: bool = False
    duration_api_ms: int = 0
    raw: object = field(default=None, compare=False, repr=False)


class ProviderFailed(Exception):
    """A model call raised. Carries the provider's error as text and, when the provider
    billed the failed call and said so, its tokens and cost, so the run still counts them."""

    def __init__(
        self, detail: str, *, cost_usd: Decimal | None = None, tokens_in: int = 0,
        tokens_out: int = 0, cached_in: int = 0, cache_write_in: int = 0,
        duration_api_ms: int = 0,
    ) -> None:
        super().__init__(detail)
        self.detail = detail
        self.cost_usd = cost_usd
        self.tokens_in = tokens_in
        self.tokens_out = tokens_out
        self.cached_in = cached_in
        self.cache_write_in = cache_write_in
        self.duration_api_ms = duration_api_ms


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
