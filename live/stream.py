"""Signals as JSON lines: Chapter 6's stream, in the form the live kit writes it.

`SCHEMA` is `policies/signal-schema.toml`, loaded once; every signal the kit writes went
through `SignalLog.emit`, so it passed the schema where it was written. `as_line` turns one
signal into the plain dict a run record (`RunRecord.signals`) or a stream file holds.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from harness.signals import Signal, SignalSchema

POLICIES = Path(__file__).resolve().parents[1] / "policies"
SCHEMA = SignalSchema.load(POLICIES / "signal-schema.toml")


def as_line(signal: Signal) -> dict[str, Any]:
    """SIGNAL as a JSON-ready dict, every field kept, in the dataclass's order."""
    return {
        "run_id": signal.run_id,
        "at": signal.at.isoformat(),
        "kind": signal.kind.value,
        "harness_version": signal.harness_version,
        "model_id": signal.model_id,
        "component": signal.component,
        "role": None if signal.role is None else signal.role.value,
        "outcome": signal.outcome,
        "reason": signal.reason,
        "detail": dict(signal.detail),
    }
