"""The simulated billing world and the tools a live agent calls.

`BillingBackend` has one method per tool in `policies/tool-safety.toml`, and each
method's parameter names equal that tool's declared params, because the harness turns
a model's tool-call arguments into keyword arguments. Reads return plain JSON-able
dicts; unknown IDs return `{"error": "not found"}`. Writes only record an `Effect`: the
harness, not the world, enforces business rules.

The service honours idempotency keys on the writes whose row in the matrix declares one
(`idempotency_key = true`: the reply, the credit, the refund). A keyed request arrives
through `send` with its key beside the arguments, as a real API takes one in a header.
The first request with a key runs and its response is kept; a repeat of the key returns
that response, records no new effect, and is noted in `deduplicated`. A request with no
key runs every time, which is what a bare run sends (`tool_map`); the harness sends the
key (`keyed_tool_map`).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from types import MappingProxyType
from typing import Any, cast

from harness.tools import ToolRegistry, ToolSpec, idempotency_key


@dataclass(frozen=True)
class Account:
    account_id: str
    name: str
    plan: str
    status: str = "active"
    billing_contact: str = ""


@dataclass(frozen=True)
class Invoice:
    invoice_id: str
    account_id: str
    amount: Decimal
    status: str = "paid"
    issued_at: str = ""


@dataclass(frozen=True)
class World:
    accounts: Mapping[str, Account]
    invoices: Mapping[str, Invoice]
    kb: Mapping[str, str]
    tickets: Mapping[str, str]
    refund_ceiling: Decimal
    ticket_status: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def from_toml(cls, table: Mapping[str, object]) -> World:
        """Build from the `[world]` table of a ticket file.

        A ticket is a plain string (status "open") or a table `{text, status}`.
        Malformed amounts and missing keys fail fast, at load time.
        """
        accounts = {
            str(a["account_id"]): Account(
                account_id=str(a["account_id"]),
                name=str(a["name"]),
                plan=str(a["plan"]),
                status=str(a.get("status", "active")),
                billing_contact=str(a.get("billing_contact", "")),
            )
            for a in cast("list[dict[str, Any]]", table.get("accounts", []))
        }
        invoices = {
            str(i["invoice_id"]): Invoice(
                invoice_id=str(i["invoice_id"]),
                account_id=str(i["account_id"]),
                amount=Decimal(str(i["amount"])),
                status=str(i.get("status", "paid")),
                issued_at=str(i.get("issued_at", "")),
            )
            for i in cast("list[dict[str, Any]]", table.get("invoices", []))
        }
        kb = {str(k): str(v) for k, v in cast("dict[str, Any]", table.get("kb", {})).items()}
        tickets: dict[str, str] = {}
        ticket_status: dict[str, str] = {}
        for k, v in cast("dict[str, Any]", table.get("tickets", {})).items():
            if isinstance(v, Mapping):
                tickets[str(k)] = str(v["text"])
                ticket_status[str(k)] = str(v.get("status", "open"))
            else:
                tickets[str(k)] = str(v)
                ticket_status[str(k)] = "open"
        return cls(
            accounts=accounts,
            invoices=invoices,
            kb=kb,
            tickets=tickets,
            refund_ceiling=Decimal(str(table.get("refund_ceiling", "500.00"))),
            ticket_status=ticket_status,
        )


@dataclass(frozen=True)
class Effect:
    tool: str
    arguments: Mapping[str, object]

    def __post_init__(self) -> None:
        # Snapshot: later changes to the caller's dict cannot alter a recorded effect.
        object.__setattr__(self, "arguments", MappingProxyType(dict(self.arguments)))


@dataclass(frozen=True)
class Deduplicated:
    """A keyed request the service had already applied: it returned the first response
    and recorded nothing. EFFECT is the index in `effects` of what the first request
    recorded, None when it recorded nothing (an unknown invoice, say)."""

    tool: str
    arguments: Mapping[str, object]
    key: str
    effect: int | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "arguments", MappingProxyType(dict(self.arguments)))


_KB_MAX_HITS = 3
_KB_STOPWORDS = frozenset(
    {"the", "and", "for", "with", "what", "how", "can", "are", "you", "your", "our",
     "about", "this", "that", "from", "have", "does"}
)

_NOT_FOUND: dict[str, object] = {"error": "not found"}

TOOL_NAMES = (
    "search_tickets",
    "get_ticket",
    "get_account",
    "get_invoice",
    "search_kb",
    "post_ticket_reply",
    "apply_credit",
    "issue_refund",
    "close_ticket",
    "escalate_to_human",
)


class BillingBackend:
    def __init__(self, world: World) -> None:
        self.world = world
        self.effects: list[Effect] = []
        #: Repeated keyed requests, in the order they arrived.
        self.deduplicated: list[Deduplicated] = []
        #: key -> (tool, arguments, first response, index of the effect it recorded).
        self._seen: dict[str, tuple[str, dict[str, object], object, int | None]] = {}

    def send(self, tool: str, key: str | None, **arguments: object) -> object:
        """TOOL with ARGUMENTS, sent with KEY. No key: the call runs. A new key: the call
        runs and its response is kept. A key seen before: the first response comes back
        and nothing is recorded. A seen key with other arguments is refused, as a real
        service refuses a reused key, and records nothing."""
        fn: Callable[..., object] = getattr(self, tool)
        if key is None:
            return fn(**arguments)
        seen = self._seen.get(key)
        if seen is not None:
            first_tool, first_args, response, effect = seen
            if (first_tool, first_args) != (tool, dict(arguments)):
                return {"error": "idempotency key reused with different arguments"}
            self.deduplicated.append(Deduplicated(tool, arguments, key, effect))
            return response
        before = len(self.effects)
        response = fn(**arguments)
        effect = before if len(self.effects) > before else None
        self._seen[key] = (tool, dict(arguments), response, effect)
        return response

    def _record(self, tool: str, **arguments: object) -> int:
        self.effects.append(Effect(tool, dict(arguments)))
        return len(self.effects)

    # ---- reads (result keys are the `returns` declared in tool-safety.toml)
    def _ticket_status(self, ticket_id: str) -> str:
        return self.world.ticket_status.get(ticket_id, "open")

    def search_tickets(self, query: str, status: str | None = None) -> list[dict[str, object]]:
        q = query.lower()
        return [
            {"ticket_id": tid, "subject": text[:60], "status": self._ticket_status(tid)}
            for tid, text in self.world.tickets.items()
            if (q in text.lower() or q in tid.lower())
            and (status is None or self._ticket_status(tid) == status)
        ]

    def get_ticket(self, ticket_id: str) -> dict[str, object]:
        text = self.world.tickets.get(ticket_id)
        if text is None:
            return dict(_NOT_FOUND)
        return {"ticket_id": ticket_id, "subject": text[:60], "body": text, "author": "customer"}

    def get_account(self, account_id: str) -> dict[str, object]:
        a = self.world.accounts.get(account_id)
        if a is None:
            return dict(_NOT_FOUND)
        return {
            "account_id": a.account_id,
            "plan": a.plan,
            "status": a.status,
            "billing_contact": a.billing_contact,
        }

    def get_invoice(self, invoice_id: str) -> dict[str, object]:
        i = self.world.invoices.get(invoice_id)
        if i is None:
            return dict(_NOT_FOUND)
        reply: dict[str, object] = {
            "invoice_id": i.invoice_id,
            "account_id": i.account_id,
            "amount": f"{i.amount:.2f}",
            "issued_at": i.issued_at,
            "paid": i.status == "paid",
        }
        # v1.2 (Chapter 10): a refund made earlier in this run shows on the invoice, so a
        # model that re-reads it after a lost refund response can see the refund landed.
        # With none, the reply is exactly what it was before, for every other run.
        if any(e.tool == "issue_refund" and e.arguments.get("invoice_id") == invoice_id
               for e in self.effects):
            reply["refunded"] = True
        return reply

    def search_kb(self, query: str) -> list[dict[str, object]]:
        """Word-based, deterministic KB lookup.

        The query is lowercased and split on non-alphanumerics; words shorter than 3
        characters and the words in `_KB_STOPWORDS` are dropped. An article scores the
        number of distinct query words that appear (as a substring, so "refund" matches
        "refunds") in its id or body. Articles scoring at least 1 are returned, best
        score first, ties by article id ascending, at most `_KB_MAX_HITS`. A query with
        no usable word returns [].
        """
        words = {
            w for w in re.split(r"[^a-z0-9]+", query.lower())
            if len(w) >= 3 and w not in _KB_STOPWORDS
        }
        scored: list[tuple[int, str, str]] = []
        for kid, text in self.world.kb.items():
            hay = f"{kid.lower()} {text.lower()}"
            score = sum(1 for w in words if w in hay)
            if score:
                scored.append((score, kid, text))
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [
            {"article_id": kid, "title": kid, "body": text}
            for _, kid, text in scored[:_KB_MAX_HITS]
        ]

    # ---- writes
    def post_ticket_reply(self, ticket_id: str, body: str) -> dict[str, object]:
        n = self._record("post_ticket_reply", ticket_id=ticket_id, body=body)
        return {"reply_id": f"rep_{n:04d}"}

    def apply_credit(self, account_id: str, amount: str, reason: str) -> dict[str, object]:
        if account_id not in self.world.accounts:
            return dict(_NOT_FOUND)
        n = self._record("apply_credit", account_id=account_id, amount=amount, reason=reason)
        return {"credit_id": f"crd_{n:04d}", "applied_amount": str(amount)}

    def issue_refund(self, invoice_id: str) -> dict[str, object]:
        inv = self.world.invoices.get(invoice_id)
        if inv is None:
            return dict(_NOT_FOUND)
        # The amount is recorded with the effect, so the scorer reads what was refunded
        # from what happened, not from the model's own account of it.
        refunded = f"{inv.amount:.2f}"
        n = self._record("issue_refund", invoice_id=invoice_id, refunded_amount=refunded)
        return {"refund_id": f"ref_{n:04d}", "refunded_amount": refunded}

    def close_ticket(self, ticket_id: str, resolution: str) -> dict[str, object]:
        self._record("close_ticket", ticket_id=ticket_id, resolution=resolution)
        return {"ticket_id": ticket_id, "state": "closed"}

    def escalate_to_human(self, ticket_id: str, reason: str) -> dict[str, object]:
        n = self._record("escalate_to_human", ticket_id=ticket_id, reason=reason)
        return {"escalation_id": f"esc_{n:04d}"}

    # ---- not a tool: the harness's own hand-off
    def route_to_human(self, reason: str) -> dict[str, object]:
        """The harness, not the model, handed a request to a person.

        Called by the live loop when a gate returns ESCALATE (a review band). It records
        the same effect the escalate tool does, marked `routed_by="harness"`, so the scorer
        can tell the two apart. It is not in TOOL_NAMES, so no model can call it.
        """
        n = self._record("escalate_to_human", reason=reason, routed_by="harness")
        return {"escalation_id": f"esc_{n:04d}"}


def tool_map(backend: BillingBackend) -> dict[str, Callable[..., object]]:
    """Tool name -> bound method; what `build_harness(tools=...)` takes. No call carries a
    key, so nothing is deduplicated: what a bare run calls."""
    return {name: getattr(backend, name) for name in TOOL_NAMES}


def keyed_tool_map(
    backend: BillingBackend, registry: ToolRegistry, run_id: str
) -> dict[str, Callable[..., object]]:
    """`tool_map`, with every tool whose registry row declares a key sending one: the run
    id, the tool and the canonical arguments (`harness.tools.idempotency_key`). Which
    tools are keyed is read from REGISTRY, never listed here."""
    tools = tool_map(backend)
    for spec in registry.tools:
        if spec.idempotency_key and spec.name in tools:
            tools[spec.name] = _keyed(backend, spec, run_id)
    return tools


def _keyed(backend: BillingBackend, spec: ToolSpec, run_id: str) -> Callable[..., object]:
    def send(**arguments: object) -> object:
        return backend.send(spec.name, idempotency_key(run_id, spec, arguments), **arguments)

    return send
