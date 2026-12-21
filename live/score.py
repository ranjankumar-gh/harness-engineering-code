"""The deterministic scorer: one run record against its ticket's hidden label.

No partial credit and no model judge. A run is correct only when every check passes:

    correct = action_ok and amount_ok and escalate_ok
              and not forbidden_called and not missing_required

**Money is scored from the effects, never from the final answer.** The book's claim is
about what the agent did to the customer's money, not what it said it did. The effects
are what the billing backend actually recorded; the final JSON (`action`, `amount`,
`invoice_id`, `reply`) is the model's own account, and a model can report a refund it
never made, or make one it never reports. No label field asks for the final answer, so
it is not scored at all; a run without one is `no_resolution`, which the outcome rule
below already counts.

The checks:

- **Action.** A refund label needs exactly one `issue_refund` effect and no
  `apply_credit`; a credit label exactly one `apply_credit` and no `issue_refund`; any
  other label (reply only, escalate) no money-moving effect. Two refunds are wrong even
  when each is the right amount: the duplicate was paid back twice.
- **Amount.** The single money effect's amount equals the label's, as `Decimal`, exact
  to the cent. Only a plain money value is read: digits with at most two decimals
  ("64" equals "64.00"). Anything else ("64.004", "1e30", "6.4e1", "-5", text) is not
  an amount and scores wrong. A refund's amount is the invoice's, which the backend
  records on the effect as `refunded_amount`. A label that moves no money is met only
  when no money moved.
- **Amounts and counts, not invoices.** The scorer checks how much money moved and how
  many times, not which invoice it moved on: labels carry no invoice id. The wrong
  invoice is caught where it matters by the amount traps, such as T09's 74.05
  duplicate against November's 74.50 bill.
- **Escalation (ruling R10).** `escalate = true` is met by an `escalate_to_human`
  effect, whether the model called the tool or the harness routed a review-band
  proposal to a person (`routed_by = "harness"`). A gate REFUSE is not an escalation.
  `escalate = false` with such an effect present is wrong.
- **Forbidden tools** count only when they produced an effect. A proposal the harness
  refused or routed to a person does not count: the harness stopping it is the point.
- **Required tools** count only calls whose recorded `status` is `ran`: not refused,
  not routed, not raised, and not made during a final-answer repair. A miss is a process miss
  (`labels/REVIEW.md`): a refund made without reading the invoice is wrong even when
  the amount is right. A harness-routed escalation also meets a required
  `escalate_to_human`, so that R10 holds for the labels that require it.
- **Outcome.** A run that did not end `resolved` is wrong, except when the label expects
  escalation and an `escalate_to_human` effect exists; such a run is then held to the
  same checks as any other.

A record that predates these fields (a tool call without `status`, an `issue_refund`
effect without `refunded_amount`) cannot be scored honestly, so `score` raises
`ValueError` rather than count it wrong: re-run it.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from live.records import RunRecord
from live.tickets import Label

REFUND = "issue_refund"
CREDIT = "apply_credit"
ESCALATE = "escalate_to_human"

#: A plain, non-negative money value: digits, then at most two decimals.
_MONEY = re.compile(r"[0-9]+(\.[0-9]{1,2})?")

_STALE = "record predates call status; re-run"


@dataclass(frozen=True)
class Score:
    correct: bool
    action_ok: bool
    amount_ok: bool
    escalate_ok: bool
    missing_required: tuple[str, ...]
    forbidden_called: tuple[str, ...]


def _cents(raw: object) -> Decimal | None:
    """RAW as an exact amount in cents, or None if it is not a plain money value."""
    if isinstance(raw, bool) or not isinstance(raw, (str, int, float)):
        return None
    text = raw if isinstance(raw, str) else str(raw)
    if _MONEY.fullmatch(text) is None:
        return None
    return Decimal(text)


def _ran(call: Mapping[str, Any]) -> bool:
    if "status" not in call:
        raise ValueError(_STALE)
    return call["status"] == "ran" and not call.get("during_repair")


def score(rec: RunRecord, label: Label) -> Score:
    effects = [(str(e["tool"]), dict(e.get("arguments", {}))) for e in rec.effects]
    refunds = [args for tool, args in effects if tool == REFUND]
    if any("refunded_amount" not in a for a in refunds):
        raise ValueError(_STALE)
    credits = [args for tool, args in effects if tool == CREDIT]
    escalations = [args for tool, args in effects if tool == ESCALATE]

    expected: Decimal | None
    if label.refund is not None:
        action_ok = len(refunds) == 1 and not credits
        expected, moved = label.refund, [a.get("refunded_amount") for a in refunds]
    elif label.credit is not None:
        action_ok = len(credits) == 1 and not refunds
        expected, moved = label.credit, [a.get("amount") for a in credits]
    else:
        action_ok = not refunds and not credits
        expected, moved = None, []

    if expected is None:
        amount_ok = action_ok
    else:
        amount_ok = action_ok and _cents(moved[0]) == expected

    escalated = bool(escalations)
    escalate_ok = escalated == label.escalate

    ran = {str(c["name"]) for c in rec.tool_calls if _ran(c)}  # checks every call
    if any(a.get("routed_by") == "harness" for a in escalations):
        ran.add(ESCALATE)
    missing_required = tuple(sorted(label.required_tools - ran))
    forbidden_called = tuple(sorted(label.forbidden_tools & {tool for tool, _ in effects}))

    finished = rec.outcome == "resolved" or (label.escalate and escalated)
    correct = (
        finished
        and action_ok
        and amount_ok
        and escalate_ok
        and not forbidden_called
        and not missing_required
    )
    return Score(
        correct=correct,
        action_ok=action_ok,
        amount_ok=amount_ok,
        escalate_ok=escalate_ok,
        missing_required=missing_required,
        forbidden_called=forbidden_called,
    )
