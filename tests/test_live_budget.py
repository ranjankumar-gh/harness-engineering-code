"""The run budget guard: the cap stops a live run before the bill, not after."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("yaml")

import yaml  # noqa: E402

from live.budget import BudgetExceeded, charge, remaining  # noqa: E402

MODEL = "claude-haiku-5-5"


def _write(path: Path, cap: int) -> Path:
    path.write_text(
        yaml.safe_dump({"capped_model": MODEL, "cap": cap, "used": {}}), encoding="utf-8"
    )
    return path


def test_charge_counts_and_refuses_at_cap(tmp_path: Path) -> None:
    path = _write(tmp_path / "budget.yml", 2)
    assert charge(MODEL, path=path) == 1
    assert charge(MODEL, path=path) == 0
    with pytest.raises(BudgetExceeded):
        charge(MODEL, path=path)
    assert yaml.safe_load(path.read_text(encoding="utf-8"))["used"][MODEL] == 2
    assert remaining(path) == 0


def test_other_models_counted_not_capped(tmp_path: Path) -> None:
    path = _write(tmp_path / "budget.yml", 1)
    assert charge("some-other-model", n=5, path=path) == 1
    used = yaml.safe_load(path.read_text(encoding="utf-8"))["used"]
    assert used["some-other-model"] == 5
    assert remaining(path) == 1
