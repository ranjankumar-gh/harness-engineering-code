"""The budget works without PyYAML, so the offline examples need no extra (Chapter 2).

The offline commands that drive the loop with a scripted model (`live attribute`, and
`live adversary --grid`) count their runs in a throwaway ledger. That ledger is JSON, so
they run without PyYAML too; it used to be written in YAML syntax, and `live attribute`
exited 2 on a base install."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from harness.adversary import Hostile
from live import budget
from live.__main__ import main
from live.adversary import grid
from live.attribute import _ledger
from live.tickets import load_tickets

RUNS = Path(__file__).resolve().parents[1] / "runs"


def test_charge_and_load_without_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "yaml", None)  # `import yaml` now raises ImportError
    path = tmp_path / "budget.yml"
    left = budget.charge("scripted", 1, path)
    assert left == budget.DEFAULT["cap"]
    assert json.loads(path.read_text(encoding="utf-8"))["used"] == {"scripted": 1}
    assert budget.load(path)["used"] == {"scripted": 1}
    budget.charge("claude-haiku-5-5", 2, path)
    assert budget.remaining(path) == budget.DEFAULT["cap"] - 2


def test_budget_module_does_not_import_yaml_at_load() -> None:
    source = Path(budget.__file__).read_text(encoding="utf-8")
    top = source.split("def ", 1)[0]
    assert "import yaml" not in top


def test_the_scratch_ledger_is_read_without_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "yaml", None)
    with _ledger() as path:
        assert json.loads(path.read_text(encoding="utf-8"))["capped_model"] == "scripted"
        assert budget.charge("scripted", 1, path) == 999_999
        assert budget.load(path)["used"] == {"scripted": 1}


def test_live_attribute_runs_without_yaml(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "yaml", None)
    assert main(["attribute", str(RUNS / "ch04" / "full.jsonl")]) == 0
    assert "| as kept | 12 |" in capsys.readouterr().out


def test_the_adversary_grid_runs_without_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "yaml", None)
    t09 = next(t for t in load_tickets() if t.ticket_id == "T09")
    rows = grid([t09], {"T09": "duplicate-charge"}, [Hostile.OVERLONG_ARGUMENT])
    assert len(rows) == 2
    assert {r.first for r in rows} == {"tool-admission"}
