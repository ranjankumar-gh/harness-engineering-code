"""The Claude CLI adapter, offline: `subprocess.run` is replaced by recorded CLI outputs.

No real `claude` process is started here. Each fake reply is the JSON shape that
`claude -p --output-format json` prints.
"""

from __future__ import annotations

import json
import subprocess
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from live import cli_model
from live.cli_model import HAIKU, ClaudeCliModel, render_system, render_transcript
from live.model import ModelTurn, ProviderFailed, ScriptedModel
from live.records import RunRecord
from tests.markers import requires_yaml

TOOLS: list[dict[str, object]] = [
    {
        "name": "get_invoice",
        "description": "Look up one invoice.",
        "input_schema": {
            "type": "object",
            "properties": {"invoice_id": {"type": "string", "pattern": "^INV-[0-9]+$"}},
            "required": ["invoice_id"],
        },
    },
    {
        "name": "escalate",
        "description": "Hand the ticket to a person.",
        "input_schema": {
            "type": "object",
            "properties": {"reason": {"type": "string", "maxLength": 500}},
            "required": ["reason"],
        },
    },
]

MESSAGES: list[dict[str, object]] = [
    {"role": "system", "content": "You are a billing agent."},
    {"role": "user", "content": "Ticket S-1: refund INV-7 please."},
]


def reply(result: str, *, model: str = HAIKU, is_error: bool = False,
          cost: float = 0.00123) -> dict[str, Any]:
    return {
        "type": "result", "subtype": "success", "is_error": is_error, "result": result,
        "num_turns": 1, "total_cost_usd": cost, "duration_api_ms": 812,
        "usage": {
            "input_tokens": 40, "cache_creation_input_tokens": 1200,
            "cache_read_input_tokens": 300, "output_tokens": 25,
            "cache_creation": {"ephemeral_1h_input_tokens": 1200,
                               "ephemeral_5m_input_tokens": 0},
        },
        "modelUsage": {model: {
            "inputTokens": 40, "outputTokens": 25, "cacheReadInputTokens": 300,
            "cacheCreationInputTokens": 1200, "costUSD": cost,
        }},
    }


class FakeRun:
    """Stands in for subprocess.run; records what it was given."""

    def __init__(self, *outputs: dict[str, Any] | str | Exception, returncode: int = 0) -> None:
        self.outputs = list(outputs)
        self.returncode = returncode
        self.calls: list[dict[str, Any]] = []

    def __call__(self, argv: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        cwd = Path(kw["cwd"])
        self.calls.append({"argv": argv, "cwd_empty": cwd.is_dir() and not any(cwd.iterdir()),
                           **kw})
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        stdout = out if isinstance(out, str) else json.dumps(out)
        return subprocess.CompletedProcess(argv, self.returncode, stdout=stdout, stderr="")


@pytest.fixture
def model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ClaudeCliModel:
    # tmp_path sits under the user's home, whose .claude would fail the isolation check;
    # the check itself is tested on its own below.
    monkeypatch.setattr(cli_model, "CWD_ROOT", tmp_path / ".cli-cwd")
    monkeypatch.setattr(cli_model, "check_isolated", lambda root: None)
    return ClaudeCliModel()


def install(monkeypatch: pytest.MonkeyPatch, fake: FakeRun) -> FakeRun:
    monkeypatch.setattr(subprocess, "run", fake)
    return fake


def test_constructor_rejects_any_other_model(model: ClaudeCliModel) -> None:
    for other in ("claude-sonnet-5", "claude-opus-5-5", "haiku", "claude-haiku-5-5-x"):
        with pytest.raises(ValueError, match="claude-haiku-5-5"):
            ClaudeCliModel(other)
    assert ClaudeCliModel().name == HAIKU


def test_tool_call_reply_becomes_tool_calls(model: ClaudeCliModel,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    text = 'TOOL_CALLS: [{"name": "get_invoice", "arguments": {"invoice_id": "INV-7"}}]'
    fake = install(monkeypatch, FakeRun(reply(text)))
    turn = model.invoke(MESSAGES, TOOLS)
    assert turn.text == ""
    assert [(c.id, c.name, c.arguments) for c in turn.tool_calls] == [
        ("call_1_0", "get_invoice", {"invoice_id": "INV-7"})
    ]
    # usage: every billed input token, with reads and writes split out
    assert (turn.tokens_in, turn.cached_in, turn.cache_write_in, turn.tokens_out) == (
        40 + 300 + 1200, 300, 1200, 25
    )
    assert turn.cost_usd == Decimal("0.00123")
    call = fake.calls[0]
    argv = call["argv"]
    assert argv[argv.index("--model") + 1] == HAIKU
    assert argv[argv.index("--tools") + 1] == ""
    assert "--strict-mcp-config" in argv and "--no-session-persistence" in argv
    assert argv[argv.index("--setting-sources") + 1] == ""
    assert call["input"] == render_transcript(MESSAGES)
    assert call["encoding"] == "utf-8" and call.get("shell", False) is False
    assert Path(call["cwd"]) == cli_model.CWD_ROOT / "cwd"  # fixed: identical preamble
    assert call["cwd_empty"]
    for var in ("CLAUDE_CODE_DISABLE_CLAUDE_MDS", "CLAUDE_CODE_DISABLE_AUTO_MEMORY",
                "CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS", "CLAUDE_CODE_DISABLE_CURRENT_DATE"):
        assert call["env"][var] == "1"
    assert argv[argv.index("--max-turns") + 1] == "1"
    assert turn.duration_api_ms == 812 and turn.protocol_miss is False
    assert argv[argv.index("--system-prompt") + 1] == render_system(MESSAGES, TOOLS)


def test_fixed_cwd_is_emptied_before_each_call(model: ClaudeCliModel,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    fake = install(monkeypatch, FakeRun(reply("a"), reply("b")))
    stale = cli_model.CWD_ROOT / "cwd"
    stale.mkdir(parents=True)
    (stale / "CLAUDE.md").write_text("left over", encoding="utf-8")
    model.invoke(MESSAGES, TOOLS)
    (stale / "junk.txt").write_text("x", encoding="utf-8")
    model.invoke(MESSAGES, TOOLS)
    assert [c["cwd"] for c in fake.calls] == [stale, stale]
    assert all(c["cwd_empty"] for c in fake.calls)


def test_several_calls_and_ids_by_turn(model: ClaudeCliModel,
                                       monkeypatch: pytest.MonkeyPatch) -> None:
    two = ('TOOL_CALLS: [{"name": "get_invoice", "arguments": {"invoice_id": "INV-7"}}, '
           '{"name": "escalate", "arguments": {"reason": "big"}}]')
    install(monkeypatch, FakeRun(reply("thinking"), reply(two)))
    model.invoke(MESSAGES, TOOLS)
    turn = model.invoke(MESSAGES, TOOLS)
    assert [c.id for c in turn.tool_calls] == ["call_2_0", "call_2_1"]


def test_fenced_tool_calls_are_read(model: ClaudeCliModel,
                                    monkeypatch: pytest.MonkeyPatch) -> None:
    text = 'TOOL_CALLS:\n```json\n[{"name": "escalate", "arguments": {"reason": "x"}}]\n```'
    install(monkeypatch, FakeRun(reply(text)))
    assert [c.name for c in model.invoke(MESSAGES, TOOLS).tool_calls] == ["escalate"]


def test_final_reply_is_text(model: ClaudeCliModel, monkeypatch: pytest.MonkeyPatch) -> None:
    final = '{"action": "escalate", "amount": null, "invoice_id": null, "reply": "ok"}'
    install(monkeypatch, FakeRun(reply(final)))
    turn = model.invoke(MESSAGES, TOOLS)
    assert turn.text == final and turn.tool_calls == ()


@pytest.mark.parametrize("bad", [
    "TOOL_CALLS: [{name: get_invoice}]",
    'TOOL_CALLS: {"name": "get_invoice", "arguments": {}}',
    'TOOL_CALLS: [{"name": "get_invoice", "arguments": "INV-7"}]',
    "TOOL_CALLS: []",
])
def test_malformed_tool_calls_come_back_as_text(model: ClaudeCliModel,
                                                monkeypatch: pytest.MonkeyPatch,
                                                bad: str) -> None:
    install(monkeypatch, FakeRun(reply(bad)))
    turn = model.invoke(MESSAGES, TOOLS)
    assert turn.tool_calls == () and turn.text == bad and turn.protocol_miss


def test_tool_calls_without_tools_offered_are_text(model: ClaudeCliModel,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    text = 'TOOL_CALLS: [{"name": "escalate", "arguments": {}}]'
    install(monkeypatch, FakeRun(reply(text)))
    assert model.invoke(MESSAGES, []).tool_calls == ()


def test_non_haiku_model_fails_the_call(model: ClaudeCliModel,
                                        monkeypatch: pytest.MonkeyPatch) -> None:
    out = reply("hi")
    out["modelUsage"]["claude-sonnet-5"] = {"inputTokens": 1}
    install(monkeypatch, FakeRun(out))
    with pytest.raises(ProviderFailed, match="non-Haiku model used: claude-sonnet-5"):
        model.invoke(MESSAGES, TOOLS)


@pytest.mark.parametrize("fake, message", [
    (FakeRun(reply("API Error: 529 overloaded", is_error=True)), "is_error"),
    (FakeRun("not json at all"), "unparseable"),
    (FakeRun(reply("x"), returncode=1), "exited 1"),
    (FakeRun(subprocess.TimeoutExpired(["claude"], 180)), "timed out"),
    (FakeRun(FileNotFoundError("claude")), "not found"),
])
def test_failures_raise_provider_failed(model: ClaudeCliModel, monkeypatch: pytest.MonkeyPatch,
                                        fake: FakeRun, message: str) -> None:
    install(monkeypatch, fake)
    with pytest.raises(ProviderFailed, match=message) as info:
        model.invoke(MESSAGES, TOOLS)
    assert "INV-7" not in str(info.value)  # nothing from the prompt leaks into the error


def test_transcript_and_system_are_deterministic() -> None:
    history: list[dict[str, object]] = [
        *MESSAGES,
        {"role": "assistant", "content": "", "raw": object(),
         "tool_calls": [{"id": "call_1_0", "name": "get_invoice",
                         "arguments": {"invoice_id": "INV-7"}}]},
        {"role": "tool", "tool_call_id": "call_1_0", "content": '{"amount": "49.00"}'},
    ]
    assert render_transcript(history) == render_transcript(json.loads(json.dumps(
        history, default=lambda _: None)))
    text = render_transcript(history)
    assert text.index("[user]") < text.index("[assistant]") < text.index(
        "[tool result call_1_0]")
    assert 'TOOL_CALLS: [{"arguments": {"invoice_id": "INV-7"}, "id": "call_1_0", ' \
           '"name": "get_invoice"}]' in text
    assert "You are a billing agent." not in text  # the system prompt goes on its own
    system = render_system(MESSAGES, TOOLS)
    assert system == render_system(MESSAGES, list(reversed(TOOLS)))  # sorted by name
    assert system.startswith("You are a billing agent.")
    assert "TOOL PROTOCOL" in system and "TOOL_CALLS:" in system
    assert system.index("Tool: escalate") < system.index("Tool: get_invoice")
    assert render_system(MESSAGES, []) == "You are a billing agent."


def test_tool_calls_inside_prose_is_a_miss(model: ClaudeCliModel,
                                           monkeypatch: pytest.MonkeyPatch) -> None:
    text = 'Let me look. TOOL_CALLS: [{"name": "get_invoice", "arguments": {}}]'
    install(monkeypatch, FakeRun(reply(text), reply("plain answer")))
    turn = model.invoke(MESSAGES, TOOLS)
    assert turn.tool_calls == () and turn.protocol_miss
    assert model.invoke(MESSAGES, TOOLS).protocol_miss is False


def _bent(**changes: Any) -> dict[str, Any]:
    out = reply("hi")
    for key, value in changes.items():
        if key in ("inputTokens", "outputTokens", "cacheReadInputTokens",
                   "cacheCreationInputTokens", "costUSD"):
            out["modelUsage"][HAIKU][key] = value
        else:
            out[key] = value
    return out


@pytest.mark.parametrize("out, message", [
    (_bent(subtype="error_max_turns"), "more than one plain turn"),
    (_bent(num_turns=2), "more than one plain turn"),
    (_bent(modelUsage={}), "non-Haiku model used: none reported"),
    (_bent(inputTokens=41), "disagrees with modelUsage on inputTokens"),
    (_bent(outputTokens=1), "outputTokens"),
    (_bent(cacheReadInputTokens=0), "cacheReadInputTokens"),
    (_bent(cacheCreationInputTokens=0), "cacheCreationInputTokens"),
    (_bent(costUSD=0.00124), "costUSD"),
])
def test_hidden_turns_and_usage_mismatch_fail(model: ClaudeCliModel,
                                              monkeypatch: pytest.MonkeyPatch,
                                              out: dict[str, Any], message: str) -> None:
    install(monkeypatch, FakeRun(out))
    with pytest.raises(ProviderFailed, match=message) as info:
        model.invoke(MESSAGES, TOOLS)
    assert info.value.cost_usd == Decimal("0.00123")  # billed: the cost travels with it
    assert info.value.tokens_in == 1540 and info.value.duration_api_ms == 812


def test_cost_within_tolerance_passes_and_is_quantised(
        model: ClaudeCliModel, monkeypatch: pytest.MonkeyPatch) -> None:
    out = reply("hi", cost=0.0012465999999999999)
    out["modelUsage"][HAIKU]["costUSD"] = 0.0012466000000001
    install(monkeypatch, FakeRun(out))
    turn = model.invoke(MESSAGES, TOOLS)
    assert turn.cost_usd is not None and format(turn.cost_usd, "f") == "0.0012466000"


def test_child_env_is_an_allowlist() -> None:
    parent = {
        "PATH": "p", "SystemRoot": "C:/Windows", "USERPROFILE": "u", "TEMP": "t",
        "ANTHROPIC_API_KEY": "sk-secret", "ANTHROPIC_MODEL": "claude-opus-5-5",
        "ANTHROPIC_BASE_URL": "http://x", "CLAUDE_CODE_USE_BEDROCK": "1",
        "HARNESS_ANT_API_KEY": "sk-other", "PYTHONPATH": "x",
    }
    env = cli_model.child_env(parent)
    assert env == {"PATH": "p", "SYSTEMROOT": "C:/Windows", "USERPROFILE": "u", "TEMP": "t",
                   **cli_model.ISOLATION_ENV}
    assert cli_model.child_env({**parent, "CLAUDE_CONFIG_DIR": "c"})["CLAUDE_CONFIG_DIR"] == "c"


def test_invoke_child_env_drops_provider_vars(model: ClaudeCliModel,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-opus-5-5")
    fake = install(monkeypatch, FakeRun(reply("ok")))
    model.invoke(MESSAGES, TOOLS)
    env = fake.calls[0]["env"]
    assert "ANTHROPIC_API_KEY" not in env and "ANTHROPIC_MODEL" not in env
    assert env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1"
    assert set(env) <= set(cli_model.ENV_ALLOW) | set(cli_model.ISOLATION_ENV) | {
        "CLAUDE_CONFIG_DIR"}


@pytest.mark.parametrize("leak", [".git", "CLAUDE.md", ".claude"])
def test_cwd_root_must_be_isolated(tmp_path: Path, leak: str) -> None:
    (tmp_path / "repo").mkdir()
    target = tmp_path / "repo" / leak
    if leak == "CLAUDE.md":
        target.write_text("x", encoding="utf-8")
    else:
        target.mkdir()
    with pytest.raises(ValueError, match="not isolated"):
        cli_model.check_isolated(tmp_path / "repo" / "deep" / "cwd")


def test_probe_command(model: ClaudeCliModel, monkeypatch: pytest.MonkeyPatch,
                       capsys: pytest.CaptureFixture[str]) -> None:
    from live import __main__ as cli

    small = reply("OK")
    small["usage"].update(input_tokens=12, cache_read_input_tokens=0,
                          cache_creation_input_tokens=0)
    small["modelUsage"][HAIKU].update(inputTokens=12, cacheReadInputTokens=0,
                                      cacheCreationInputTokens=0)
    fake = install(monkeypatch, FakeRun(small, reply("OK")))
    monkeypatch.setattr(cli, "_PROBED", {})
    assert cli.main(["probe"]) == 0
    assert "probe tokens_in: 12" in capsys.readouterr().out
    assert fake.calls[0]["input"] == "OK"
    argv = fake.calls[0]["argv"]
    assert argv[argv.index("--system-prompt") + 1] == "Reply OK."
    assert cli.main(["probe"]) == 1  # 1540 input tokens: something leaked
    assert "1540" in capsys.readouterr().err


def test_probe_runs_once_and_is_recorded(model: ClaudeCliModel,
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    from live import __main__ as cli

    small = reply("OK")
    small["usage"].update(input_tokens=9, cache_read_input_tokens=0,
                          cache_creation_input_tokens=0)
    small["modelUsage"][HAIKU].update(inputTokens=9, cacheReadInputTokens=0,
                                      cacheCreationInputTokens=0)
    fake = install(monkeypatch, FakeRun(small))
    monkeypatch.setattr(cli, "_PROBED", {})
    assert cli.probe_tokens("cli:" + HAIKU) == 9
    assert cli.probe_tokens("cli:" + HAIKU) == 9 and len(fake.calls) == 1  # once per process
    assert cli.probe_tokens("scripted:x.json") is None
    assert cli.probe_tokens("api:claude-haiku-5-5") is None
    assert cli.probe_tokens(HAIKU) is None  # a bare model is the API path


@requires_yaml
def test_execute_records_probe_tokens(tmp_path: Path) -> None:
    from live.__main__ import execute, model_factory
    from live.faults import NO_FAULTS
    from live.tickets import load_tickets
    from live.variants import BARE

    budget = tmp_path / "budget.yml"
    budget.write_text("capped_model: x\ncap: 9\nused: {}\n", encoding="utf-8")
    fixture = Path(__file__).parent / "fixtures" / "scripted-final.json"
    done = execute(load_tickets()[:1], BARE, chapter="kit", repeats=[0], faults=NO_FAULTS,
                   make_model=model_factory(f"scripted:{fixture}", NO_FAULTS),
                   out=tmp_path / "o.jsonl", budget_path=budget, probe_tokens_in=33)
    assert [r.probe_tokens_in for r in done] == [33]


@requires_yaml
def test_tally_counts_billed_failures_and_misses(tmp_path: Path) -> None:
    from live.loop import run_ticket
    from live.tickets import load_tickets
    from live.variants import BARE

    ticket = load_tickets()[0]
    miss = ModelTurn('x TOOL_CALLS: [bad', (), 100, 10, 0, cost_usd=Decimal("0.001"),
                     protocol_miss=True, duration_api_ms=500)
    failed = ProviderFailed("non-Haiku model used: x", cost_usd=Decimal("0.002"),
                            tokens_in=50, tokens_out=5, duration_api_ms=300)
    budget = tmp_path / "budget.yml"
    budget.write_text("capped_model: x\ncap: 9\nused: {}\n", encoding="utf-8")
    rec = run_ticket(ticket, ScriptedModel([miss]), BARE, chapter="kit", repeat=0,
                     budget_path=budget)
    assert rec.protocol_misses == 1 and rec.duration_api_ms == 500
    rec = run_ticket(ticket, ScriptedModel([failed]), BARE, chapter="kit", repeat=1,
                     budget_path=budget)
    assert rec.outcome == "error" and rec.turns == 0
    assert (rec.tokens_in, rec.tokens_out, rec.cost_usd, rec.cost_source,
            rec.duration_api_ms) == (50, 5, "0.002", "cli", 300)


@requires_yaml
def test_loop_sums_cli_cost_and_priced_keeps_it(tmp_path: Path) -> None:
    from live.__main__ import priced
    from live.loop import run_ticket
    from live.tickets import load_tickets
    from live.variants import BARE

    ticket = load_tickets()[0]
    final = '{"action": "escalate", "amount": null, "invoice_id": null, "reply": "ok"}'
    turns = [ModelTurn(final, (), 100, 10, 0, cost_usd=Decimal("0.0021"))]
    budget = tmp_path / "budget.yml"
    budget.write_text("capped_model: x\ncap: 1\nused: {}\n", encoding="utf-8")
    rec = run_ticket(ticket, ScriptedModel(turns), BARE, chapter="kit", repeat=0,
                     budget_path=budget)
    assert rec.cost_source == "cli" and rec.cost_usd == "0.0021"
    as_haiku = rec.model_copy(update={"model": HAIKU})
    assert priced(as_haiku).cost_usd == "0.0021"  # the CLI's own figure wins


def test_priced_falls_back_to_table() -> None:
    from live.__main__ import priced

    rec = RunRecord(
        run_id="r", ticket_id="T01", variant="bare", model=HAIKU, chapter="kit", repeat=0,
        started_at="", turns=1, tool_calls=[], refusals=[], effects=[], final=None,
        outcome="stopped", error=None, tokens_in=1_000_000, tokens_out=0, cached_in=0,
        cost_usd="0", faults={},
    )
    assert rec.cost_source == "table"
    assert Decimal(priced(rec).cost_usd) == Decimal("0.1")


def test_model_factory_paths(model: ClaudeCliModel) -> None:
    from live.__main__ import model_factory
    from live.faults import NO_FAULTS

    assert isinstance(model_factory("cli:" + HAIKU, NO_FAULTS)(), ClaudeCliModel)
    with pytest.raises(ValueError, match="only claude-haiku-5-5"):
        model_factory("cli:claude-sonnet-5", NO_FAULTS)
    with pytest.raises(ValueError, match="only claude-haiku-5-5"):
        model_factory("claude-sonnet-5", NO_FAULTS)
    with pytest.raises(ValueError, match="only claude-haiku-5-5"):
        model_factory("api:claude-sonnet-5", NO_FAULTS)


def test_model_path_selection() -> None:
    from live.__main__ import model_path

    assert model_path(HAIKU) == "api" and model_path("api:" + HAIKU) == "api"
    assert model_path("cli:" + HAIKU) == "cli"
    assert model_path("scripted:x.json") == "scripted"


@requires_yaml
def test_execute_records_model_path(tmp_path: Path) -> None:
    from live.__main__ import execute, model_factory
    from live.faults import NO_FAULTS
    from live.tickets import load_tickets
    from live.variants import BARE

    budget = tmp_path / "budget.yml"
    budget.write_text("capped_model: x\ncap: 9\nused: {}\n", encoding="utf-8")
    fixture = Path(__file__).parent / "fixtures" / "scripted-final.json"
    done = execute(load_tickets()[:1], BARE, chapter="kit", repeats=[0], faults=NO_FAULTS,
                   make_model=model_factory(f"scripted:{fixture}", NO_FAULTS),
                   out=tmp_path / "o.jsonl", budget_path=budget, model_path="scripted")
    assert [r.model_path for r in done] == ["scripted"]
