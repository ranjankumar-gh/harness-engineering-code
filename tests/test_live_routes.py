"""The closing chapter's route census: on a hand-built fixture, then on one committed set."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from live.records import RunRecord
from live.replay import load_records
from live.routes import DIRECT, EXECUTOR, graph_importers, report, route_of, routes

ROOT = Path(__file__).resolve().parent.parent


def rec(run_id: str, variant: str = "full", *, path: str | None = "api",
        signals: list[dict[str, Any]] | None = None) -> RunRecord:
    return RunRecord(
        run_id=run_id, ticket_id="T01", variant=variant, model="claude-haiku-5-5",
        chapter="t", repeat=0, started_at="2026-12-26T00:00:00+00:00", turns=1,
        tool_calls=[], refusals=[], effects=[], final=None, outcome="resolved",
        error=None, tokens_in=0, tokens_out=0, cached_in=0, cost_usd="0", faults={},
        model_path=path,  # type: ignore[arg-type]
        signals=signals,
    )


SIGNAL: dict[str, Any] = {"component": "policy-gate", "outcome": "allowed"}

FIXTURE = [
    ("a.jsonl", rec("r1", signals=[SIGNAL] * 3)),
    ("a.jsonl", rec("r2", signals=[SIGNAL] * 5)),
    ("a.jsonl", rec("r3")),                                   # before the recorder
    ("b.jsonl", rec("r4", "bare")),
    ("c.jsonl", rec("r5", path="cli", signals=[SIGNAL])),     # not the API path
]


def test_the_route_is_read_from_the_setup() -> None:
    assert route_of(rec("x", "bare")) == DIRECT
    for setup in ("full", "full+resume", "without-merge-gate"):
        assert route_of(rec("x", setup)) == EXECUTOR


def test_the_census_counts_records_harnessed_runs_and_signals() -> None:
    r = routes(FIXTURE)
    assert (r.records, r.files) == (5, 3)
    assert r.by_route == {DIRECT: 1, EXECUTOR: 4}
    assert (r.harnessed, r.harnessed_through_executor) == (3, 3)
    assert (r.streamed, r.signals) == (2, 8)
    full = next(row for row in r.rows if row.setup == "full")
    assert (full.records, full.api, full.harnessed) == (4, 3, 3)
    assert (full.signals_min, full.signals_median, full.signals_max) == (3, 4.0, 5)


def test_no_module_of_the_live_kit_imports_a_graph() -> None:
    assert graph_importers() == []
    assert routes(FIXTURE).graph_route_records == 0


def test_a_module_that_imports_a_graph_is_found(tmp_path: Path) -> None:
    (tmp_path / "plain.py").write_text("import harness.roles\n", encoding="utf-8")
    (tmp_path / "wired.py").write_text(
        "from harness.graph.checkpoint import build\n", encoding="utf-8")
    (tmp_path / "package.py").write_text("from harness import graph\n", encoding="utf-8")
    assert graph_importers(tmp_path) == ["package.py", "wired.py"]
    assert routes(FIXTURE, root=tmp_path).graph_route_records == 5


def test_the_report_states_the_graph_count_from_the_code() -> None:
    text = report(routes(FIXTURE))
    assert "live-kit modules importing harness.graph: 0" in text
    assert "records through a graph: 0" in text
    assert "| full | executor | 4 | 3 | 3 | 2 | 8 | 3 / 4 / 5 |" in text


def test_the_resume_set_went_through_the_executor_with_a_stream_each() -> None:
    """Chapter 12's committed set: 120 records, every one through `Harness.act`."""
    r = routes(load_records([ROOT / "runs" / "ch12"]))
    assert (r.records, r.harnessed, r.harnessed_through_executor) == (120, 120, 120)
    assert r.streamed == 120


def test_the_command_prints_the_census(capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("yaml")   # the command line reads the budget file with it
    from live.__main__ import main

    assert main(["routes", str(ROOT / "runs" / "ch12")]) == 0
    assert "records through a graph: 0" in capsys.readouterr().out
