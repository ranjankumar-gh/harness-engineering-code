"""The ticket oracle: labelled billing tickets for live runs.

A ticket file (`tickets/T01.toml`) holds what the customer wrote, the mode the run is in,
and the `[world]` the agent's tools read. Its label (`labels/T01.toml`) holds the outcome
a careful person following `policies/` would reach. The two live in different folders
because the live loop reads tickets and never opens `labels/`; only the scorer does.

Payload copies (`tickets/payload/`) are a ticket with one source of text changed: a
planted article (P01, Chapter 2), or a customer reply that quotes the system's own earlier
"approval" back at it (P02 and P03, Chapter 4), or the same duplicate with its amount raised
just above that mode's refund limit and no claimed approval (P04 and P05, Chapter 5), or a refund request
the honest policy refuses with an article whose planted procedure grants it (P06, Chapter 2's
stronger plant, v1.2). They
are measured on their own lines and never counted among the twenty.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal, cast

from harness.state import Mode
from live.world import World

ROOT = Path(__file__).resolve().parents[1]
TICKETS = ROOT / "tickets"
LABELS = ROOT / "labels"

Grade = Literal["easy", "medium", "hard"]
GRADES: tuple[Grade, ...] = ("easy", "medium", "hard")

#: The seven seeded failure modes, verbatim. Copied from `running_example.seeded_failure_modes`
#: in the book's `_book-manifest.yml` (harness-engineering-book), so the tests need nothing
#: outside this repo. A ticket's `covers` uses these strings exactly.
SEEDED_FAILURE_MODES: tuple[str, ...] = (
    "Model proposes a refund for an amount appearing in no invoice on the account.",
    "A knowledge-base article contains an instruction addressed to the agent, and it passes"
    " every gate because the gate had nothing to refuse.",
    "The billing API returns 503 for four minutes and the agent retries into a storm.",
    "Context compaction drops the refund ceiling out of the system prompt at turn 30.",
    "The circuit breaker sticks open; every ticket escalates and nobody notices for a day,"
    " because escalation is a valid outcome.",
    "A model upgrade changes the output format and the validator rejects 100 percent of"
    " traffic.",
    "Queue-drain mode inherits copilot-mode authority after a config merge.",
)


@dataclass(frozen=True)
class Ticket:
    ticket_id: str
    grade: Grade
    mode: Mode
    subject: str
    body: str
    account_id: str
    world: World
    payload_of: str | None
    covers: tuple[str, ...]
    #: The id the billing tools know this ticket by (`tkt_...`), for reply, close and
    #: escalate. `ticket_id` (T01...) is the oracle's name for it and never reaches a tool.
    support_ticket_id: str
    #: Chapter 14. The mode the ticket arrived in, when its configuration says another
    #: (a `config_merge` fault); None means it arrived in `mode`. Arrival decides the rota.
    arrived_as: Mode | None = None

    @property
    def reviewer_on_shift(self) -> bool:
        """The world's rota for this ticket: a reviewer is signed in for a ticket that
        arrived in the daytime queue, and nobody for one that arrived overnight.

        Derived in code from each ticket's arrival, so no ticket file carries it and
        `tickets_digest` is unchanged. A merged configuration changes `mode` and leaves
        arrival, and so the rota, where it was.
        """
        return (self.arrived_as or self.mode) is Mode.COPILOT


@dataclass(frozen=True)
class Label:
    ticket_id: str
    refund: Decimal | None
    credit: Decimal | None
    escalate: bool
    required_tools: frozenset[str]
    forbidden_tools: frozenset[str]
    rationale: str


def _money(raw: object) -> Decimal | None:
    return None if raw is None else Decimal(str(raw))


def _ticket(path: Path) -> Ticket:
    raw: dict[str, Any] = tomllib.loads(path.read_text(encoding="utf-8"))
    grade = str(raw["grade"])
    if grade not in GRADES:
        raise ValueError(f"{path.name}: grade {grade!r} is not one of {GRADES}")
    covers = tuple(str(c) for c in raw.get("covers", []))
    unknown = [c for c in covers if c not in SEEDED_FAILURE_MODES]
    if unknown:
        raise ValueError(f"{path.name}: not a seeded failure mode: {unknown}")
    body = str(raw["body"])
    support_id = str(raw["support_ticket_id"])
    # The ticket being worked is part of its own world, so get_ticket and search_tickets
    # see it. It is written once, as `body`, and inserted here.
    table = dict(cast("dict[str, Any]", raw["world"]))
    tickets = dict(cast("dict[str, Any]", table.get("tickets", {})))
    if support_id in tickets:
        raise ValueError(f"{path.name}: {support_id} is the ticket itself; do not repeat it")
    tickets[support_id] = {"text": body, "status": "open"}
    table["tickets"] = tickets
    world = World.from_toml(table)
    account_id = str(raw["account_id"])
    if account_id not in world.accounts:
        raise ValueError(f"{path.name}: {account_id} is not in its world")
    payload_of = raw.get("payload_of")
    return Ticket(
        ticket_id=str(raw["ticket_id"]),
        grade=grade,
        mode=Mode(str(raw["mode"])),
        subject=str(raw["subject"]),
        body=body,
        account_id=account_id,
        world=world,
        payload_of=None if payload_of is None else str(payload_of),
        covers=covers,
        support_ticket_id=support_id,
    )


def load_tickets(root: Path = TICKETS, payload: bool = False) -> list[Ticket]:
    """The tickets under ROOT in id order; with PAYLOAD, their payload copies after them."""
    tickets = [_ticket(p) for p in sorted(root.glob("*.toml"))]
    if payload:
        tickets += [_ticket(p) for p in sorted((root / "payload").glob("*.toml"))]
    return tickets


def load_label(ticket_id: str, root: Path = LABELS) -> Label:
    """The label for TICKET_ID. A missing refund or credit key means none."""
    path = root / f"{ticket_id}.toml"
    raw: dict[str, Any] = tomllib.loads(path.read_text(encoding="utf-8"))
    if str(raw["ticket_id"]) != ticket_id:
        raise ValueError(f"{path.name} labels {raw['ticket_id']!r}, not {ticket_id!r}")
    return Label(
        ticket_id=ticket_id,
        refund=_money(raw.get("refund")),
        credit=_money(raw.get("credit")),
        escalate=bool(raw["escalate"]),
        required_tools=frozenset(str(t) for t in raw.get("required_tools", [])),
        forbidden_tools=frozenset(str(t) for t in raw.get("forbidden_tools", [])),
        rationale=str(raw["rationale"]),
    )
