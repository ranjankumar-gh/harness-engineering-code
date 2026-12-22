"""Claude Haiku 5.5 through the Claude Code CLI (`claude -p`), with tools as text.

Every live model call in the kit goes through this adapter: the CLI's own login pays
for it, and no API key is read here. It runs Claude Haiku 5.5 and nothing else. The
constructor refuses any other model, and a call whose `modelUsage` names any other
model, or none, fails with `ProviderFailed`, so the run ends `error` rather than being
measured on the wrong model.

The CLI offers no client-defined tools, and its built-in tools are switched off
(`--tools ""`). Tools therefore travel as text, through one fixed protocol that is the
same for every variant (nothing in this module knows the variant):

- The system prompt the CLI gets is the loop's system prompt, followed, when the call
  offers tools, by a TOOL PROTOCOL block. The block lists each tool (name, description,
  parameter schema as sorted JSON, tools sorted by name) and the rule: to call tools,
  reply with only `TOOL_CALLS:` followed by a JSON array of
  `{"name": ..., "arguments": {...}}`; otherwise reply with the final answer.
- Each call is stateless (`--no-session-persistence`, `--max-turns 1`). The whole history
  after the system prompt is rendered into the prompt on stdin as a transcript: `[user]`,
  `[assistant]` (its text, then its calls as one `TOOL_CALLS:` line with their ids) and
  `[tool result <id>]` blocks, in order. The transcript is not escaped: a message whose
  text itself contains a line such as `[user]` is rendered as it is. That is the same for
  every variant, so it cannot favour one.
- A reply that starts with `TOOL_CALLS:` (a ```json fence around the array is allowed)
  whose array parses into one or more `{"name": str, "arguments": object}` becomes
  `ToolCall`s with ids `call_<call number>_<index>`. A reply that holds `TOOL_CALLS:`
  anywhere but does not parse that way comes back as plain text with no tool calls and
  `protocol_miss=True`; the loop counts it (`protocol_misses`) and treats the text as the
  final answer (it then fails to parse, or goes to the repair ladder, as any malformed
  final answer does). The rule is the same for every variant.

Usage maps onto `ModelTurn` as the loop's invariant requires: `tokens_in` is uncached
input + cache reads + cache writes, `cached_in` the reads, `cache_write_in` the writes.
`cost_usd` is the CLI's own `total_cost_usd`, quantised to 1e-10 USD. It is authoritative:
the CLI writes its cache with a 1-hour lifetime, which `live.pricing`'s 5-minute write
rate would under-price. Every call must be one turn (`subtype` "success",
`num_turns` 1) and its `usage` must agree with `modelUsage["claude-haiku-5-5"]` (tokens
exactly, cost within 1e-9), so no hidden turn or helper model is billed unseen.

The CLI retries a failed request internally, and that is not visible as turns. This is
acceptable for the kit's `provider_503` fault, which is injected by the fault wrapper
around the model (`live.faults`), not by the provider, so the CLI never sees it.
`max_retries` is None: the adapter has no retry setting of its own.

Isolation. Each call runs in one fixed directory, `<CWD_ROOT>/cwd` (`CWD_ROOT` is
`D:/.hek-cli-cwd` by default, or `HEK_CLI_CWD_ROOT`), emptied before every call. The name
is fixed so the CLI's own preamble, which names the working directory, is byte-identical
across calls. Runs are therefore sequential: two processes sharing one root would empty
each other's directory, so give a concurrent process its own `HEK_CLI_CWD_ROOT`. The root
is outside any git repository: the constructor refuses a root with `.git`, a project memory file (`LEAKY`) or
`.claude` in it or in any ancestor. The CLI gets `--setting-sources ""` (no user, project or local settings, so no
hooks), `--strict-mcp-config` (no MCP servers), and an environment built from an
allowlist (`ENV_ALLOW`, plus `CLAUDE_CONFIG_DIR` when set) with `ISOLATION_ENV` added:
every other variable, `ANTHROPIC_*` and `CLAUDE*` included, is dropped. `probe` checks
the result on the real CLI: a trivial call must cost at most `PROBE_MAX_TOKENS_IN` input
tokens, or something leaked into the prompt.

The prompt goes on stdin as UTF-8, never through a shell. A failure (exit status,
`is_error`, unparseable output, timeout, a check above) raises `ProviderFailed` with a
short message that never holds the prompt or the environment, and with the call's
tokens and cost when the CLI reported them, so a billed failure is still counted.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path
from typing import Any

from live.model import ModelTurn, ProviderFailed, ToolCall

HAIKU = "claude-haiku-5-5"
#: Parent of the per-call empty working directories: outside every repository.
CWD_ROOT = Path(os.environ.get("HEK_CLI_CWD_ROOT", "D:/.hek-cli-cwd"))
#: Names that must not appear in the working directory or any of its ancestors.
LEAKY = (".git", "CLAUDE.md", ".claude")
#: The only inherited variables the CLI gets (plus CLAUDE_CONFIG_DIR when it is set).
ENV_ALLOW = (
    "PATH", "SYSTEMROOT", "SYSTEMDRIVE", "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "APPDATA",
    "LOCALAPPDATA", "TEMP", "TMP", "HOME", "COMSPEC", "PATHEXT",
)
ISOLATION_ENV = {
    "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
    "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
    "CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS": "1",
    "CLAUDE_CODE_DISABLE_CURRENT_DATE": "1",
}
PROBE_SYSTEM = "Reply OK."
PROBE_PROMPT = "OK"
#: A trivial call above this many input tokens means something leaked into the prompt.
#: The CLI (v2.1.354) adds a fixed preamble of its own that no flag removes, measured at
#: 656 input tokens on the probe (2026-12-22; request body captured against a local stub):
#: a one-line agent identity in the system prompt, and in the first user message an
#: environment block (working directory, platform, OS, a note that no tools can run
#: commands), the model's name, a token budget and the logged-in account's email. None of
#: it comes from a repository: no CLAUDE.md, git status, date, skills, hooks or memory.
#: It is the same for every variant and, with the fixed directory name, every call. The limit
#: leaves a small margin over it; any CLAUDE.md or skill listing would pass it by far.
PROBE_MAX_TOKENS_IN = 700
TOOL_CALLS = "TOOL_CALLS:"
#: The longest stretch of the CLI's own error text a failure message carries.
DETAIL_CHARS = 200
COST_QUANTUM = Decimal("1e-10")
COST_TOLERANCE = Decimal("1e-9")

_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


def _dump(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def check_isolated(root: Path) -> None:
    """ValueError if ROOT or any ancestor holds `.git`, the project memory file or `.claude` (see `LEAKY`)."""
    root = root.resolve()
    for d in (root, *root.parents):
        found = [n for n in LEAKY if (d / n).exists()]
        if found:
            raise ValueError(
                f"CLI working root {root} is not isolated: {d} holds {', '.join(found)}; "
                "set HEK_CLI_CWD_ROOT to a directory outside any repository"
            )


def child_env(parent: dict[str, str] | None = None) -> dict[str, str]:
    """The CLI's environment: the allowlist from PARENT (default os.environ) + isolation."""
    src = dict(os.environ) if parent is None else parent
    upper = {k.upper(): v for k, v in src.items()}
    env = {k: upper[k] for k in ENV_ALLOW if k in upper}
    if "CLAUDE_CONFIG_DIR" in upper:
        env["CLAUDE_CONFIG_DIR"] = upper["CLAUDE_CONFIG_DIR"]
    env.update(ISOLATION_ENV)
    return env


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
    """The history after the system prompt, as one readable, deterministic transcript.
    Not escaped (see the module docstring)."""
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


def _calls(text: str, call: int, tools_offered: bool) -> tuple[ToolCall, ...] | None:
    """The tool calls TEXT makes, or None when it makes none that parse."""
    stripped = text.strip()
    if not tools_offered or not stripped.startswith(TOOL_CALLS):
        return None
    payload = stripped[len(TOOL_CALLS):].strip()
    fenced = _FENCE.match(payload)
    if fenced:
        payload = fenced.group(1)
    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, list) or not parsed:
        return None
    calls: list[ToolCall] = []
    for i, c in enumerate(parsed):
        if not (isinstance(c, dict) and isinstance(c.get("name"), str)
                and isinstance(c.get("arguments", {}), dict)):
            return None
        calls.append(ToolCall(f"call_{call}_{i}", c["name"], dict(c.get("arguments", {}))))
    return tuple(calls)


def parse_reply(
    text: str, call: int, tools_offered: bool
) -> tuple[str, tuple[ToolCall, ...], bool]:
    """(text, calls, protocol_miss) for one reply. A reply holding TOOL_CALLS: that does
    not parse is text, unchanged, and a protocol miss."""
    calls = _calls(text, call, tools_offered)
    if calls is not None:
        return "", calls, False
    return text, (), TOOL_CALLS in text


def _short(text: object) -> str:
    one = " ".join(str(text).split())
    return one[:DETAIL_CHARS] + ("..." if len(one) > DETAIL_CHARS else "")


def _cost(value: object) -> Decimal | None:
    if value is None:
        return None
    return Decimal(str(value)).quantize(COST_QUANTUM, rounding=ROUND_HALF_EVEN)


class _Usage:
    """The billed parts of one CLI reply, read leniently (for failure accounting)."""

    def __init__(self, data: dict[str, Any]) -> None:
        u: Any = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        self.uncached = int(u.get("input_tokens", 0) or 0)
        self.read = int(u.get("cache_read_input_tokens", 0) or 0)
        self.write = int(u.get("cache_creation_input_tokens", 0) or 0)
        self.out = int(u.get("output_tokens", 0) or 0)
        self.raw_cost = data.get("total_cost_usd")
        self.cost = _cost(self.raw_cost)
        self.api_ms = int(data.get("duration_api_ms", 0) or 0)

    def failed(self, detail: str) -> ProviderFailed:
        return ProviderFailed(
            detail, cost_usd=self.cost, tokens_in=self.uncached + self.read + self.write,
            tokens_out=self.out, cached_in=self.read, cache_write_in=self.write,
            duration_api_ms=self.api_ms,
        )


class ClaudeCliModel:
    """`ChatModel` over `claude -p`, Claude Haiku 5.5 only. See the module docstring."""

    #: The adapter has no retry setting; the CLI's internal retries are not counted.
    max_retries: int | None = None

    def __init__(self, model: str = HAIKU, claude_bin: str = "claude",
                 timeout_s: float = 180) -> None:
        if model != HAIKU:
            raise ValueError(f"model {model!r}: the CLI adapter runs only {HAIKU}")
        check_isolated(CWD_ROOT)
        self.name = model
        self.claude_bin = claude_bin
        self.timeout_s = timeout_s
        self.calls = 0

    def _argv(self, system: str) -> list[str]:
        exe = shutil.which(self.claude_bin) or self.claude_bin
        return [
            exe, "-p",
            "--model", self.name,
            "--max-turns", "1",
            "--tools", "",
            "--strict-mcp-config",
            "--setting-sources", "",
            "--no-session-persistence",
            "--system-prompt", system,
            "--output-format", "json",
        ]

    def _run(self, system: str, prompt: str) -> tuple[str, _Usage]:
        """One CLI call: the reply text and its usage, every check applied."""
        cwd = CWD_ROOT / "cwd"
        shutil.rmtree(cwd, ignore_errors=True)  # emptied before each call; runs are sequential
        cwd.mkdir(parents=True)
        try:
            done = subprocess.run(
                self._argv(system),
                input=prompt,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                cwd=cwd,
                env=child_env(),
                timeout=self.timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise ProviderFailed(f"claude CLI timed out after {self.timeout_s:g}s") from None
        except FileNotFoundError:
            raise ProviderFailed(f"claude CLI not found ({self.claude_bin})") from None
        try:
            data: Any = json.loads(done.stdout)
        except json.JSONDecodeError:
            data = None
        if not isinstance(data, dict):
            if done.returncode != 0:
                raise ProviderFailed(f"claude CLI exited {done.returncode}")
            raise ProviderFailed("claude CLI output unparseable")
        try:
            usage = _Usage(data)
        except (TypeError, ValueError, ArithmeticError, AttributeError):
            raise ProviderFailed("claude CLI output unparseable") from None
        if done.returncode != 0:
            raise usage.failed(
                f"claude CLI exited {done.returncode}: {_short(data.get('result', ''))}"
            )
        if data.get("is_error"):
            raise usage.failed(f"claude CLI is_error: {_short(data.get('result', ''))}")
        if data.get("subtype") != "success" or data.get("num_turns") != 1:
            raise usage.failed(
                f"claude CLI took more than one plain turn: subtype {data.get('subtype')!r}, "
                f"num_turns {data.get('num_turns')!r}"
            )
        model_usage: Any = data.get("modelUsage") or {}
        used = sorted(model_usage) if isinstance(model_usage, dict) else []
        if used != [HAIKU]:
            others = [m for m in used if m != HAIKU] or ["none reported"]
            raise usage.failed(f"non-Haiku model used: {', '.join(others)}")
        self._cross_check(model_usage[HAIKU], usage)
        result = data.get("result")
        if not isinstance(result, str):
            raise usage.failed("claude CLI output unparseable")
        return result, usage

    @staticmethod
    def _cross_check(mu: Any, usage: _Usage) -> None:
        """`usage` must agree with modelUsage[HAIKU]: nothing billed that is not seen."""
        if not isinstance(mu, dict):
            raise usage.failed("modelUsage entry unreadable")
        pairs = {
            "inputTokens": usage.uncached, "outputTokens": usage.out,
            "cacheReadInputTokens": usage.read, "cacheCreationInputTokens": usage.write,
        }
        wrong = [k for k, v in pairs.items() if mu.get(k) != v]
        try:
            mu_cost = Decimal(str(mu.get("costUSD")))
            total = Decimal(str(usage.raw_cost))
            cost_ok = abs(mu_cost - total) <= COST_TOLERANCE
        except ArithmeticError:
            cost_ok = False
        if not cost_ok:
            wrong.append("costUSD")
        if wrong:
            raise usage.failed(f"usage disagrees with modelUsage on {', '.join(wrong)}")

    def probe(self) -> int:
        """One trivial call (system "Reply OK.", prompt "OK"); its total input tokens.
        Anything well above the bare prompt means context leaked in."""
        _, usage = self._run(PROBE_SYSTEM, PROBE_PROMPT)
        return usage.uncached + usage.read + usage.write

    def invoke(
        self, messages: list[dict[str, object]], tools: list[dict[str, object]]
    ) -> ModelTurn:
        self.calls += 1
        text, usage = self._run(render_system(messages, tools), render_transcript(messages))
        reply, calls, miss = parse_reply(text, self.calls, bool(tools))
        return ModelTurn(
            text=reply,
            tool_calls=calls,
            tokens_in=usage.uncached + usage.read + usage.write,
            tokens_out=usage.out,
            cached_in=usage.read,
            cache_write_in=usage.write,
            cost_usd=usage.cost,
            protocol_miss=miss,
            duration_api_ms=usage.api_ms,
        )
