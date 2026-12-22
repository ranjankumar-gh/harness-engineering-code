"""The budget works without PyYAML, so the offline examples need no extra (Chapter 2)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from live import budget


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
