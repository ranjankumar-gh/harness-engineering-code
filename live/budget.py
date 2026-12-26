"""The run budget: the capped model (the book's default, claude-haiku-5-5) gets a
fixed number of live runs.

`runs/budget.yml` holds the cap and the count. Every live run of the capped model calls
`charge` before it starts, and `charge` refuses once the count reaches the cap, so a
loop that would overspend stops before the run, not after the bill. Raising the cap is
an edit to the file, made on purpose. Runs of other models are counted too, for the
record, but not capped.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

BUDGET = Path(__file__).resolve().parents[1] / "runs" / "budget.yml"
DEFAULT = {"capped_model": "claude-haiku-5-5", "cap": 200, "used": {}}


def _parse(text: str) -> Any:
    """Read the budget file. PyYAML comes with the `live` extra; without it the file can
    only be the JSON this module writes then, which is YAML too, so the offline examples
    that replay the loop through a temporary budget need no extra."""
    try:
        import yaml
    except ImportError:
        return json.loads(text) if text.strip() else None
    return yaml.safe_load(text)


def _dump(data: dict[str, Any]) -> str:
    try:
        import yaml
    except ImportError:
        return json.dumps(data, indent=2) + "\n"
    return yaml.safe_dump(data, sort_keys=False)


def scratch(path: Path) -> Path:
    """Write a throwaway ledger at PATH for scripted runs, and return PATH.

    A scripted run is counted, never against the real cap. The ledger is JSON, which
    `_parse` reads with or without PyYAML, so the offline commands that replay the loop
    (`live attribute`, `live adversary --grid`) need no `live` extra for it."""
    data = {"capped_model": "scripted", "cap": 1_000_000, "used": {"scripted": 0}}
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    return path


class BudgetExceeded(RuntimeError):
    """The capped model has used every run in its budget."""


def load(path: Path = BUDGET) -> dict[str, Any]:
    if not path.exists():
        return {**DEFAULT, "used": {}}
    data: dict[str, Any] = _parse(path.read_text(encoding="utf-8")) or {}
    data.setdefault("used", {})
    return data


def remaining(path: Path = BUDGET) -> int:
    b = load(path)
    return int(b["cap"]) - int(b["used"].get(b["capped_model"], 0))


def charge(model: str, n: int = 1, path: Path = BUDGET) -> int:
    """Count N runs of MODEL. Raises BudgetExceeded, and counts nothing, if it would
    pass the cap. Returns the runs left for the capped model."""
    b = load(path)
    used = int(b["used"].get(model, 0))
    if model == b["capped_model"] and used + n > int(b["cap"]):
        raise BudgetExceeded(
            f"{model}: {used} of {b['cap']} runs used; {n} more would pass the cap "
            f"(raise 'cap' in {path.name} to allow them)"
        )
    b["used"][model] = used + n
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_dump(b), encoding="utf-8", newline="\n")
    return int(b["cap"]) - int(b["used"].get(b["capped_model"], 0))
