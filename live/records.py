"""One record per live run, appended to a JSONL file.

A record holds what the run did, never what it was sent with: no API key, no request
headers, no label.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

Outcome = Literal["resolved", "no_resolution", "error", "stopped"]


class RunRecord(BaseModel):
    run_id: str
    ticket_id: str
    variant: str
    model: str
    chapter: str
    repeat: int
    started_at: str
    #: The workflow the plan was frozen on; None when no plan was chosen (bare).
    plan: str | None = None
    #: Every model call, plan choice and repairs included.
    turns: int
    tool_calls: list[dict[str, Any]]
    refusals: list[dict[str, Any]]
    effects: list[dict[str, Any]]
    final: dict[str, Any] | None
    outcome: Outcome
    error: str | None
    tokens_in: int
    tokens_out: int
    cached_in: int
    cost_usd: str
    faults: dict[str, Any]


def append(path: Path, rec: RunRecord) -> None:
    """Add REC as one line of PATH, LF-terminated."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(rec.model_dump_json() + "\n")


def load(path: Path) -> list[RunRecord]:
    return [
        RunRecord.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
