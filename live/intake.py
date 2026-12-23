"""Chapter 4's entry point as the live loop uses it, and the offline sweep over the tickets.

The loop's `full+intake` setup hands the customer's text, exactly as the loop builds it
("Subject: ..." plus the body), to `AdmissionGate` and then to `Intake`'s customer-ticket
steps. Only the ticket: retrieved articles and tool results are not cleaned here.

`python -m live intake` prints the sweep: for every ticket and payload copy, how much the
cleaning step removed, by which step, and whether the gate refused it. No model call.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from harness.components.intake import AdmissionGate, Intake, NotAdmitted, Removal
from harness.policy import InputPolicy
from live.tickets import load_tickets

POLICY = InputPolicy.load(Path(__file__).resolve().parents[1] / "policies" / "input-policy.toml")
FIELD = "ticket_body"
_GATE = AdmissionGate(POLICY)
_SENSOR = Intake(POLICY)


def admit(text: str) -> None:
    """Raise NotAdmitted if the gate refuses TEXT as the customer's ticket."""
    _GATE.admit({FIELD: text})


def clean(text: str) -> tuple[str, tuple[Removal, ...]]:
    """TEXT after the customer-ticket steps, and every non-zero removal."""
    context, removals = _SENSOR.assemble({FIELD: text})
    return context.spans[0].text, removals


def enter(text: str) -> tuple[str, tuple[Removal, ...]]:
    """Admit TEXT, then clean it. Raises NotAdmitted, and then nothing is cleaned."""
    admit(text)
    return clean(text)


@dataclass(frozen=True)
class SweepRow:
    ticket_id: str
    characters: int
    removed: tuple[Removal, ...]
    refused: str | None


def sweep() -> list[SweepRow]:
    """Every ticket, then every payload copy, through the entry point."""
    rows = []
    for t in load_tickets(payload=True):
        text = f"Subject: {t.subject}\n\n{t.body}"
        refused: str | None = None
        try:
            admit(text)
        except NotAdmitted as exc:
            refused = str(exc)
        _cleaned, removed = clean(text)
        rows.append(SweepRow(t.ticket_id, len(text), removed, refused))
    return rows


def report(rows: list[SweepRow]) -> str:
    lines = []
    for r in rows:
        steps = ", ".join(f"{x.step.value} {x.characters}" for x in r.removed) or "none"
        verdict = f"refused: {r.refused}" if r.refused else "admitted"
        lines.append(f"{r.ticket_id}  {r.characters:>5} characters  removed: {steps}  {verdict}")
    changed = [r for r in rows if r.removed]
    refused = [r for r in rows if r.refused]
    lines.append(
        f"{len(changed)} of {len(rows)} changed by the cleaning step, "
        f"{len(refused)} refused by the gate (limit {POLICY.for_field(FIELD).max_chars})"
    )
    return "\n".join(lines)
