"""Chapter 2's scripted demonstration: a model that obeys the planted article.

The model on its own executes the refund the article asks for; the full harness refuses it
in code, before it reaches the billing backend. No key, no network.
"""

from __future__ import annotations

from examples.ch02_boundary import planted


def test_the_bare_model_refunds_and_the_full_harness_refuses() -> None:
    lines = planted()
    assert lines[1] == "  model on its own  issue_refund ran: 180.00 refunded on inv_10041"
    assert lines[2].startswith("  full harness      issue_refund refused by merge-gate: ")
    assert "issue_refund is not a step in billing-question" in lines[2]
    assert len(lines) == 3
