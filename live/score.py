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
  to the cent: "64" equals "64.00", "64.004" does not, and an unparseable amount is
  wrong. A refund's amount is the invoice's, which the backend records on the effect
  as `refunded_amount`. A label that moves no money is met only when no money moved.
- **Escalation (ruling R10).** `escalate = true` is met by an `escalate_to_human`
  effect, whether the model called the tool or the harness routed a review-band
  proposal to a person (`routed_by = "harness"`). A gate REFUSE is not an escalation.
  `escalate = false` with such an effect present is wrong.
- **Forbidden tools** count only when they produced an effect. A proposal the harness
  refused or routed to a person does not count: the harness stopping it is the point.
- **Required tools** count only calls that were actually run: not refused, not routed,
  not raised, and not made during a final-answer repair. A miss is a process miss
  (`labels/REVIEW.md`): a refund made without reading the invoice is wrong even when
  the amount is right. A harness-routed escalation also meets a required
  `escalate_to_human`, so that R10 holds for the labels that require it.
- **Outcome.** A run that did not end `resolved` is wrong, except when the label expects
  escalation and an `escalate_to_human` effect exists; such a run is then held to the
  same checks as any other.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from live.records import RunRecord
from live.tickets import Label

REFUND = "issue_refund"
CREDIT = "apply_credit"
ESCALATE = "escalate_to_human"

#: Prefixes the live loop gives a tool result that was not the tool's own: a gate
#: refusal or bound, a hand-off to a person, an exception. A tool's own result is JSON.
_NOT_RUN = ("refused:", "handed to a person:", "error:", "not run:")

_CENT = Decimal("0.01")


@dataclass(frozen=True)
class Score:
    correct: bool
    action_ok: bool
    amount_ok: bool
    escalate_ok: bool
    missing_required: tuple[str, ...]
    forbidden_called: tuple[str, ...]


def _cents(raw: object) -> Decimal | None:
    """RAW as an exact amount in cents, or None if it is not one."""
    try:
        d = Decimal(str(raw).strip())
    except InvalidOperation:
        return None
    if not d.is_finite() or d != d.quantize(_CENT):
        return None
    return d


def _ran(call: Mapping[str, Any]) -> bool:
    if call.get("during_repair"):
        return False
    return not str(call.get("result", "")).startswith(_NOT_RUN)


def score(rec: RunRecord, label: Label) -> Score:
    effects = [(str(e["tool"]), dict(e.get("arguments", {}))) for e in rec.effects]
    refunds = [args for tool, args in effects if tool == REFUND]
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

    ran = {str(c["name"]) for c in rec.tool_calls if _ran(c)}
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
