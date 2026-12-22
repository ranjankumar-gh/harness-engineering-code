"""The Claude Haiku 5.5 adapter. The only module in the repository that imports a provider.

It reads its key from HARNESS_ANT_API_KEY (the book's own key) and nothing else: never the
SDK's default variable, so a key set for another purpose is never spent here by accident.
It accepts only claude-haiku-5-5. The key is
held as a SecretStr inside the client, never stored on this object, never logged, and
scrubbed from any provider error before that error leaves this module.

No `temperature` is passed. The system prompt and the tool list carry cache breakpoints,
so a run's later calls read them from the prompt cache (a prefix shorter than the
model's minimum cacheable length is simply not cached; `cached_in` then reads 0).
"""

from __future__ import annotations

import os
from typing import Any

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from pydantic import SecretStr

from live.model import ModelTurn, ToolCall

KEY_ENV = "HARNESS_ANT_API_KEY"
ONLY_MODEL = "claude-haiku-5-5"
EPHEMERAL = {"type": "ephemeral"}


class ProviderError(RuntimeError):
    """A provider call failed. The message never carries the key."""


def _messages(messages: list[dict[str, object]]) -> list[BaseMessage]:
    out: list[BaseMessage] = []
    for m in messages:
        role, content = m["role"], str(m.get("content", ""))
        if role == "system":
            if out:
                raise ValueError("a system message may only come first")
            out.append(SystemMessage(
                content=[{"type": "text", "text": content, "cache_control": EPHEMERAL}]
            ))
        elif role == "user":
            out.append(HumanMessage(content=content))
        elif role == "assistant":
            raw = m.get("raw")
            if isinstance(raw, AIMessage):
                out.append(raw)            # unchanged: thinking blocks go back as they came
            else:
                calls: Any = m.get("tool_calls") or []
                out.append(AIMessage(
                    content=content,
                    tool_calls=[
                        {"id": c["id"], "name": c["name"], "args": c["arguments"]}
                        for c in calls
                    ],
                ))
        elif role == "tool":
            out.append(ToolMessage(content=content, tool_call_id=str(m["tool_call_id"])))
        else:
            raise ValueError(f"unknown role {role!r}")
    return out


class HaikuModel:
    def __init__(
        self, model: str = "claude-haiku-5-5", max_tokens: int = 4096, max_retries: int = 2
    ) -> None:
        if model != ONLY_MODEL:
            raise ValueError(f"only {ONLY_MODEL} is accepted, not {model!r}")
        key = os.environ.get(KEY_ENV, "")
        if not key:
            raise RuntimeError(f"{KEY_ENV} not set")
        self.name = model
        #: The SDK's own retries on a failed call. Recorded on every run; Chapter 8's
        #: measurement sets it to 0 so every provider failure is visible.
        self.max_retries = max_retries
        settings: dict[str, Any] = {
            "model": model,
            "api_key": SecretStr(key),
            "max_tokens": max_tokens,
            "max_retries": max_retries,
        }
        self._client = ChatAnthropic(**settings)

    def _scrub(self, text: str) -> str:
        secret = self._client.anthropic_api_key.get_secret_value()
        return text.replace(secret, "[redacted]") if secret else text

    def invoke(
        self, messages: list[dict[str, object]], tools: list[dict[str, object]]
    ) -> ModelTurn:
        cached_tools = [dict(t) for t in tools]
        if cached_tools:
            cached_tools[-1]["cache_control"] = EPHEMERAL
        runnable: Any = self._client.bind_tools(cached_tools) if cached_tools else self._client
        try:
            reply = runnable.invoke(_messages(messages))
        except Exception as exc:
            raise ProviderError(self._scrub(f"{type(exc).__name__}: {exc}")) from None
        if not isinstance(reply, AIMessage):
            raise ProviderError(f"expected an AIMessage, got {type(reply).__name__}")
        usage: Any = reply.usage_metadata or {}
        details: Any = usage.get("input_token_details") or {}
        return ModelTurn(
            text=reply.text,
            tool_calls=tuple(
                ToolCall(id=str(c["id"]), name=c["name"], arguments=dict(c["args"]))
                for c in reply.tool_calls
            ),
            tokens_in=int(usage.get("input_tokens", 0)),
            tokens_out=int(usage.get("output_tokens", 0)),
            cached_in=int(details.get("cache_read", 0) or 0),
            cache_write_in=int(details.get("cache_creation", 0) or 0),
            raw=reply,
        )
