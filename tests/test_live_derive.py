"""The validate-and-reject arm derived from full-harness records."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest

# The closer: these tests write budget ledgers in YAML, and PyYAML comes with the
# live extra, so on the base install the file skips rather than failing to collect.
yaml = pytest.importorskip("yaml")

from live.__main__ import main
from live.derive import as_reject
from live.loop import run_ticket
from live.model import ModelTurn, ScriptedModel
from live.pricing import cost
from live.records import RunRecord, append, load
from live.variants import BARE, FULL, without
from tests.test_live_loop import a_ticket, final


def say(text: str, tin: int = 10, tout: int = 5, cached: int = 0, write: int = 0) -> ModelTurn:
    return ModelTurn(text=text, tool_calls=(), tokens_in=tin, tokens_out=tout,
                     cached_in=cached, cache_write_in=write)


def full_run(tmp_path: Path, *turns: ModelTurn) -> RunRecord:
    return run_ticket(a_ticket(), ScriptedModel(list(turns)), FULL, chapter="t", repeat=0,
                      budget_path=tmp_path / "budget.yml")


def test_accept_is_unchanged(tmp_path: Path) -> None:
    rec = full_run(tmp_path, say("billing-question"), say(final()))
    assert rec.first_final_passed is True
    out = as_reject(rec)
    assert out.variant == "reject (derived from full)"
    assert out.run_id == rec.run_id + "-reject"
    assert out.model_dump(exclude={"variant", "run_id"}) == rec.model_dump(
        exclude={"variant", "run_id"})


def test_deterministic_fix_is_rejected(tmp_path: Path) -> None:
    fenced = "```json\n" + final() + "\n```"
    rec = full_run(tmp_path, say("billing-question"), say(fenced))
    assert (rec.outcome, rec.repair_rung, rec.repair_calls) == ("resolved", "deterministic", 0)
    assert rec.first_final_passed is False
    out = as_reject(rec)
    assert (out.outcome, out.final, out.repair_rung, out.repair_calls) == (
        "no_resolution", None, None, 0)
    assert out.tokens_in == rec.tokens_in and out.turns == rec.turns


def test_reask_fixed_is_rejected_and_tokens_drop_exactly(tmp_path: Path) -> None:
    rec = full_run(
        tmp_path,
        say("billing-question", 10, 5),
        say("sorry, here:", 20, 6, cached=4, write=2),
        say(final(), 300, 70, cached=100, write=30),
    )
    assert rec.outcome == "resolved" and rec.repair_calls == 1
    assert (rec.repair_tokens_in, rec.repair_tokens_out) == (300, 70)
    assert (rec.repair_cached_in, rec.repair_cache_write_in) == (100, 30)
    out = as_reject(rec)
    assert out.outcome == "no_resolution" and out.final is None
    assert (out.tokens_in, out.tokens_out) == (30, 11)
    assert (out.cached_in, out.cache_write_in) == (4, 2)
    assert out.turns == rec.turns - 1
    assert out.repair_calls == 0 and out.repair_tokens_in == 0
    assert out.effects == rec.effects


def test_cost_drops_by_the_repair_share(tmp_path: Path) -> None:
    rec = full_run(tmp_path, say("billing-question"), say("oops", 20, 6), say(final(), 300, 70))
    rec = rec.model_copy(update={
        "model": "claude-haiku-5-5",
        "cost_usd": str(cost("claude-haiku-5-5", rec.tokens_in, rec.tokens_out, 0, 0)),
    })
    out = as_reject(rec)
    assert Decimal(out.cost_usd) == cost("claude-haiku-5-5", out.tokens_in, out.tokens_out, 0, 0)
    assert Decimal(out.cost_usd) < Decimal(rec.cost_usd)


def test_defer_stays_no_resolution_without_repair_tokens(tmp_path: Path) -> None:
    chatty = "I refunded it. Anything else?"
    rec = full_run(tmp_path, say("billing-question"), *[say(chatty) for _ in range(4)])
    assert (rec.outcome, rec.repair_rung) == ("no_resolution", "defer")
    out = as_reject(rec)
    assert out.outcome == "no_resolution"
    assert out.repair_calls == 0 and out.turns == 2
    assert out.tokens_in == 20


def test_provider_failure_mid_repair_keeps_completed_reasks(tmp_path: Path) -> None:
    rec = run_ticket(
        a_ticket(),
        ScriptedModel([say("billing-question", 10, 5), say("oops", 20, 6),
                       say("still oops", 300, 70), RuntimeError("provider down")]),
        FULL, chapter="t", repeat=0, budget_path=tmp_path / "budget.yml",
    )
    assert rec.outcome == "error" and rec.first_final_passed is False
    assert rec.repair_calls == 1 and rec.repair_tokens_in == 300
    out = as_reject(rec)
    assert out.outcome == "no_resolution" and out.repair_calls == 0
    assert out.turns == rec.turns - 1 == 2
    assert (out.tokens_in, out.tokens_out) == (30, 11)


def test_already_derived_raises(tmp_path: Path) -> None:
    rec = full_run(tmp_path, say("billing-question"), say(final()))
    with pytest.raises(ValueError, match="already derived"):
        as_reject(as_reject(rec))


def test_never_reached_final_answer_is_unchanged(tmp_path: Path) -> None:
    rec = run_ticket(a_ticket(), ScriptedModel([say("billing-question")]), FULL, chapter="t",
                     repeat=0, max_turns=0, budget_path=tmp_path / "budget.yml")
    assert rec.outcome == "stopped" and rec.first_final_passed is None
    assert as_reject(rec).outcome == "stopped"


@pytest.mark.parametrize("variant", [BARE, without("structured-output")])
def test_unvalidated_records_raise(tmp_path: Path, variant: object) -> None:
    rec = run_ticket(a_ticket(), ScriptedModel([say("billing-question"), say(final())]),
                     variant, chapter="t", repeat=0, budget_path=tmp_path / "budget.yml")  # type: ignore[arg-type]
    assert rec.first_final_passed is None
    with pytest.raises(ValueError, match="validated nothing"):
        as_reject(rec)


def test_record_predating_the_field_raises(tmp_path: Path) -> None:
    rec = full_run(tmp_path, say("billing-question"), say(final()))
    stale = rec.model_copy(update={"first_final_passed": None})
    with pytest.raises(ValueError, match="predates"):
        as_reject(stale)


def test_cli_as_reject_prints_header_and_counts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fixture = tmp_path / "drift.json"
    fixture.write_text(json.dumps({"turns": [
        {"text": "billing-question"}, {"text": "oops, not json"}, {"text": final()},
    ]}), encoding="utf-8")
    (tmp_path / "budget.yml").write_text(
        yaml.safe_dump({"capped_model": "scripted", "cap": 50, "used": {}}), encoding="utf-8")
    common = ["--model", f"scripted:{fixture}", "--budget", str(tmp_path / "budget.yml"),
              "--runs-dir", str(tmp_path / "runs")]
    assert main(["run", "--chapter", "ch07", "--variant", "full", "--repeats", "2",
                 "--tickets", "T01", *common]) == 0
    out = tmp_path / "runs" / "ch07" / "full.jsonl"
    before = out.read_text(encoding="utf-8")
    assert all(r.first_final_passed is False for r in load(out))
    capsys.readouterr()

    assert main(["score", "--as", "reject", str(out)]) == 0
    text = capsys.readouterr().out
    assert text.splitlines()[0] == f"derived: validate-and-reject from {out}"
    assert "runs: 2" in text
    assert "total: 0/2 correct" in text
    assert "outcomes: no_resolution=2" in text
    assert out.read_text(encoding="utf-8") == before  # never written
    assert not list(out.parent.glob("*reject*"))


def test_cli_as_reject_on_bare_file_exits_2(tmp_path: Path) -> None:
    rec = run_ticket(a_ticket(), ScriptedModel([say(final())]), BARE, chapter="t", repeat=0,
                     budget_path=tmp_path / "budget.yml")
    f = tmp_path / "bare.jsonl"
    append(f, rec)
    assert main(["score", "--as", "reject", str(f)]) == 2
