"""Claude Haiku 5.5 through the Claude Code CLI (`claude -p`), with tools as text.

Every live model call in the kit goes through this adapter: the CLI's own login pays
for it, and no API key is read here. It runs Claude Haiku 5.5 and nothing else. The
constructor refuses any other model, and a call whose `modelUsage` names any other
model fails with `ProviderFailed`, so the run ends `error` rather than being measured
on the wrong model.

The CLI offers no client-defined tools, and its built-in tools are switched off
(`--tools ""`). Tools therefore travel as text, through one fixed protocol that is the
same for every variant (nothing in this module knows the variant):

- The system prompt the CLI gets is the loop's system prompt, followed, when the call
  offers tools, by a TOOL PROTOCOL block. The block lists each tool (name, description,
  parameter schema as sorted JSON, tools sorted by name) and the rule: to call tools,
  reply with only `TOOL_CALLS:` followed by a JSON array of
  `{"name": ..., "arguments": {...}}`; otherwise reply with the final answer.
- Each call is stateless (`--no-session-persistence`). The whole history after the
  system prompt is rendered into the prompt on stdin as a transcript: `[user]`,
  `[assistant]` (its text, then its calls as one `TOOL_CALLS:` line with their ids) and
  `[tool result <id>]` blocks, in order.
- A reply that starts with `TOOL_CALLS:` (a ```json fence around the array is allowed)
  whose array parses into one or more `{"name": str, "arguments": object}` becomes
  `ToolCall`s with ids `call_<call number>_<index>`. A `TOOL_CALLS:` reply that does not
  parse that way comes back as plain text with no tool calls, and the loop treats it as
  the final answer (it then fails to parse, or goes to the repair ladder, as any
  malformed final answer does). The rule is the same for every variant.

Usage maps onto `ModelTurn` as the loop's invariant requires: `tokens_in` is uncached
input + cache reads + cache writes, `cached_in` the reads, `cache_write_in` the writes.
`cost_usd` is the CLI's own `total_cost_usd`. It is authoritative: the CLI writes its
cache with a 1-hour lifetime, which `live.pricing`'s 5-minute write rate would under-price.

The CLI retries a failed request internally, and that is not visible as turns. This is
acceptable for the kit's `provider_503` fault, which is injected by the fault wrapper
around the model (`live.faults`), not by the provider, so the CLI never sees it.
`max_retries` is None: the adapter has no retry setting of its own.

Isolation: the subprocess runs in an empty directory of its own under
`runs/.cli-cwd/` (git-ignored), with `--setting-sources ""` (no user, project or local
settings, so no hooks), `--strict-mcp-config` (no MCP servers), and
`CLAUDE_CODE_DISABLE_CLAUDE_MDS=1` and `CLAUDE_CODE_DISABLE_AUTO_MEMORY=1` in its
environment, because CLAUDE.md discovery walks up the parent directories. The prompt
goes on stdin as UTF-8, never through a shell. A failure (exit status, `is_error`,
unparseable output, timeout) raises `ProviderFailed` with a short message that never
holds the prompt or the environment.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import uuid
from decimal import Decimal
from pathlib import Path
from typing import Any

from live.model import ModelTurn, ProviderFailed, ToolCall

HAIKU = "claude-haiku-5-5"
ROOT = Path(__file__).resolve().parents[1]
#: Parent of the per-call empty working directories. Git-ignored.
CWD_ROOT = ROOT / "runs" / ".cli-cwd"
TOOL_CALLS = "TOOL_CALLS:"
#: The longest stretch of the CLI's own error text a failure message carries.
DETAIL_CHARS = 200

_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


def _dump(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def render_protocol(tools: list[dict[str, object]]) -> str:
    """The TOOL PROTOCOL block: every tool, sorted by name, and the reply rule."""
    lines = [
        "TOOL PROTOCOL",
        "",
        "You can call these tools:",
    ]
    for t in sorted(tools, key=lambda t: str(t["name"])):
        lines += [
            "",
            f"Tool: {t['name']}",
            f"Description: {t.get('description', '')}",
            f"Parameters (JSON Schema): {_dump(t.get('input_schema', {}))}",
        ]
    lines += [
        "",
        "To call one or more tools, reply with ONLY this, and no other text before or "
        "after it:",
        'TOOL_CALLS: [{"name": "<tool name>", "arguments": {<the arguments>}}]',
        "The array may hold several calls. Their results come back in the next message, "
        "as [tool result <id>] blocks.",
        "When you are not calling a tool, reply with your final answer only, as the "
        "instructions above describe.",
    ]
    return "\n".join(lines)


def render_system(messages: list[dict[str, object]], tools: list[dict[str, object]]) -> str:
    """The system prompt the CLI gets: the loop's own, then the protocol if tools exist."""
    system = "\n\n".join(str(m.get("content", "")) for m in messages if m["role"] == "system")
    if not tools:
        return system
    return f"{system}\n\n{render_protocol(tools)}" if system else render_protocol(tools)


def render_transcript(messages: list[dict[str, object]]) -> str:
    """The history after the system prompt, as one readable, deterministic transcript."""
    blocks: list[str] = []
    for m in messages:
        role = m["role"]
        content = str(m.get("content", "") or "")
        if role == "system":
            continue
        if role == "user":
            blocks.append(f"[user]\n{content}")
        elif role == "assistant":
            calls: Any = m.get("tool_calls") or []
            body = [content] if content else []
            if calls:
                body.append(TOOL_CALLS + " " + _dump([
                    {"id": c["id"], "name": c["name"], "arguments": c["arguments"]}
                    for c in calls
                ]))
            blocks.append("[assistant]\n" + "\n".join(body))
        elif role == "tool":
            blocks.append(f"[tool result {m['tool_call_id']}]\n{content}")
        else:
            raise ValueError(f"unknown role {role!r}")
    return "\n\n".join(blocks) + "\n"


def parse_reply(text: str, call: int, tools_offered: bool) -> tuple[str, tuple[ToolCall, ...]]:
    """(text, calls) for one reply. A malformed TOOL_CALLS reply is text, unchanged."""
    stripped = text.strip()
    if not tools_offered or not stripped.startswith(TOOL_CALLS):
        return text, ()
    payload = stripped[len(TOOL_CALLS):].strip()
    fenced = _FENCE.match(payload)
    if fenced:
        payload = fenced.group(1)
    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError:
        return text, ()
    if not isinstance(parsed, list) or not parsed:
        return text, ()
    calls: list[ToolCall] = []
    for i, c in enumerate(parsed):
        if not (isinstance(c, dict) and isinstance(c.get("name"), str)
                and isinstance(c.get("arguments", {}), dict)):
            return text, ()
        calls.append(ToolCall(f"call_{call}_{i}", c["name"], dict(c.get("arguments", {}))))
    return "", tuple(calls)


def _short(text: object) -> str:
    one = " ".join(str(text).split())
    return one[:DETAIL_CHARS] + ("..." if len(one) > DETAIL_CHARS else "")


class ClaudeCliModel:
    """`ChatModel` over `claude -p`, Claude Haiku 5.5 only. See the module docstring."""

    #: The adapter has no retry setting; the CLI's internal retries are not counted.
    max_retries: int | None = None

    def __init__(self, model: str = HAIKU, claude_bin: str = "claude",
                 timeout_s: float = 180) -> None:
        if model != HAIKU:
            raise ValueError(f"model {model!r}: the CLI adapter runs only {HAIKU}")
        self.name = model
        self.claude_bin = claude_bin
        self.timeout_s = timeout_s
        self.calls = 0

    def _argv(self, system: str) -> list[str]:
        exe = shutil.which(self.claude_bin) or self.claude_bin
        return [
            exe, "-p",
            "--model", self.name,
            "--tools", "",
            "--strict-mcp-config",
            "--setting-sources", "",
            "--no-session-persistence",
            "--system-prompt", system,
            "--output-format", "json",
        ]

    def invoke(
        self, messages: list[dict[str, object]], tools: list[dict[str, object]]
    ) -> ModelTurn:
        self.calls += 1
        cwd = CWD_ROOT / uuid.uuid4().hex[:12]
        cwd.mkdir(parents=True, exist_ok=False)
        env = dict(os.environ)
        env["CLAUDE_CODE_DISABLE_CLAUDE_MDS"] = "1"
        env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] = "1"
        try:
            done = subprocess.run(
                self._argv(render_system(messages, tools)),
                input=render_transcript(messages),
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                cwd=cwd,
                env=env,
                timeout=self.timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise ProviderFailed(f"claude CLI timed out after {self.timeout_s:g}s") from None
        except FileNotFoundError:
            raise ProviderFailed(f"claude CLI not found ({self.claude_bin})") from None
        finally:
            shutil.rmtree(cwd, ignore_errors=True)
        try:
            data: Any = json.loads(done.stdout)
        except json.JSONDecodeError:
            data = None
        if not isinstance(data, dict):
            if done.returncode != 0:
                raise ProviderFailed(f"claude CLI exited {done.returncode}")
            raise ProviderFailed("claude CLI output unparseable")
        if done.returncode != 0:
            raise ProviderFailed(
                f"claude CLI exited {done.returncode}: {_short(data.get('result', ''))}"
            )
        if data.get("is_error"):
            raise ProviderFailed(f"claude CLI is_error: {_short(data.get('result', ''))}")
        used = sorted(data.get("modelUsage") or {})
        if used != [HAIKU]:
            others = [m for m in used if m != HAIKU] or ["none reported"]
            raise ProviderFailed(f"non-Haiku model used: {', '.join(others)}")
        try:
            usage = data["usage"]
            uncached = int(usage.get("input_tokens", 0) or 0)
            read = int(usage.get("cache_read_input_tokens", 0) or 0)
            write = int(usage.get("cache_creation_input_tokens", 0) or 0)
            out = int(usage.get("output_tokens", 0) or 0)
            cost = data.get("total_cost_usd")
            cost_usd = None if cost is None else Decimal(str(cost))
            text = str(data["result"])
        except (KeyError, TypeError, ValueError, ArithmeticError, AttributeError):
            raise ProviderFailed("claude CLI output unparseable") from None
        reply, calls = parse_reply(text, self.calls, bool(tools))
        return ModelTurn(
            text=reply,
            tool_calls=calls,
            tokens_in=uncached + read + write,
            tokens_out=out,
            cached_in=read,
            cache_write_in=write,
            cost_usd=cost_usd,
        )
