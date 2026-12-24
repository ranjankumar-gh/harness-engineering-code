"""Chapter 10 in the live loop: the billing service honours declared idempotency keys, a
write's answer can be lost after it took effect, and `live keys` derives what the run
would have done without the keys. Scripted model, no key, no network, no model call."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest

from harness.agent import Artifacts
from harness.resilience import AMBIGUOUS, FailureKind
from harness.tools import idempotency_key
from live.__main__ import main
from live.faults import NO_FAULTS, Faults, LostWriteResponse, ResponseLost, wrap
from live.keys import derive_without_keys, keyed_tools, run_keys
from live.loop import run_ticket
from live.model import ModelTurn, ScriptedModel
from live.records import RunRecord, serialise
from live.retry import COMPONENT, ReadRetry, failure_kind
from live.score import score
from live.tickets import Label
from live.variants import BARE, FULL, WITHOUT_RETRY, Variant
from live.world import BillingBackend, World, keyed_tool_map, tool_map
from tests.test_live_loop import WORLD, a_ticket, call, final, say

TOOLS = Artifacts.load().tools
KEYED = sorted(t.name for t in TOOLS.tools if t.idempotency_key)
UNKEYED_WRITES = sorted(
    t.name for t in TOOLS.tools if t.direction.value == "write" and not t.idempotency_key
)
REFUND_49 = Label("X01", Decimal("49.00"), None, False, frozenset(), frozenset(), "test")


@pytest.fixture
def ledger(tmp_path: Path) -> Path:
    return tmp_path / "budget.yml"


def backend() -> BillingBackend:
    return BillingBackend(World.from_toml(WORLD))


def keyed(b: BillingBackend, run_id: str = "run-1") -> dict[str, object]:
    return keyed_tool_map(b, TOOLS, run_id)  # type: ignore[return-value]


def lost_then_resent() -> list[ModelTurn | Exception]:
    """Plan, read the invoice, refund it, refund it again, answer."""
    refund = call("issue_refund", invoice_id="inv_10011")
    return [say("duplicate-charge"), call("get_invoice", invoice_id="inv_10011"),
            refund, refund, say(final("refund", "49.00"))]


def run(variant: Variant, faults: Faults, ledger: Path,
        turns: list[ModelTurn | Exception] | None = None) -> RunRecord:
    model = ScriptedModel(lost_then_resent() if turns is None else turns)
    rec = run_ticket(a_ticket(), model, variant, chapter="t", repeat=0, faults=faults,
                     budget_path=ledger, sleep=lambda _s: None)
    return RunRecord.model_validate_json(serialise(rec))


# ------------------------------------------------------------- the key


def test_the_keyed_tools_are_read_from_the_registry() -> None:
    assert keyed_tools() == frozenset(KEYED) == TOOLS.keyed
    assert KEYED == ["apply_credit", "issue_refund", "post_ticket_reply"]


def test_the_key_is_the_run_the_tool_and_the_canonical_arguments() -> None:
    spec = TOOLS.spec("apply_credit")
    assert spec is not None
    a = {"account_id": "acct_1001", "amount": "5.00", "reason": "goodwill"}
    b = {"reason": "goodwill", "amount": "5.00", "account_id": "acct_1001"}
    key = idempotency_key("run-1", spec, a)
    assert key is not None and key == idempotency_key("run-1", spec, b)  # order is not meaning
    assert key != idempotency_key("run-2", spec, a)
    assert key != idempotency_key("run-1", spec, {**a, "amount": "6.00"})


def test_a_tool_without_a_declared_key_gets_none() -> None:
    for name in ("close_ticket", "escalate_to_human", "get_invoice"):
        spec = TOOLS.spec(name)
        assert spec is not None
        assert idempotency_key("run-1", spec, {"ticket_id": "tkt_1001"}) is None


# ------------------------------------------------------------- the service


def test_a_repeated_keyed_write_leaves_one_effect_and_returns_the_first_response() -> None:
    b = backend()
    tools = keyed(b)
    first = tools["issue_refund"](invoice_id="inv_10011")  # type: ignore[operator]
    again = tools["issue_refund"](invoice_id="inv_10011")  # type: ignore[operator]
    assert again == first == {"refund_id": "ref_0001", "refunded_amount": "49.00"}
    assert [e.tool for e in b.effects] == ["issue_refund"]
    assert len(b.deduplicated) == 1
    d = b.deduplicated[0]
    assert (d.tool, dict(d.arguments), d.effect) == (
        "issue_refund", {"invoice_id": "inv_10011"}, 0)


def test_a_different_argument_set_is_not_deduplicated() -> None:
    b = backend()
    tools = keyed(b)
    tools["post_ticket_reply"](ticket_id="tkt_1001", body="one")  # type: ignore[operator]
    tools["post_ticket_reply"](ticket_id="tkt_1001", body="two")  # type: ignore[operator]
    assert [dict(e.arguments)["body"] for e in b.effects] == ["one", "two"]
    assert b.deduplicated == []


def test_the_same_arguments_in_another_run_are_not_deduplicated() -> None:
    b = backend()
    keyed(b, "run-1")["issue_refund"](invoice_id="inv_10011")  # type: ignore[operator]
    keyed(b, "run-2")["issue_refund"](invoice_id="inv_10011")  # type: ignore[operator]
    assert len(b.effects) == 2 and b.deduplicated == []


@pytest.mark.parametrize("name, arguments", [
    ("close_ticket", {"ticket_id": "tkt_1001", "resolution": "resolved"}),
    ("escalate_to_human", {"ticket_id": "tkt_1001", "reason": "why"}),
])
def test_a_tool_without_a_key_is_never_deduplicated(
    name: str, arguments: dict[str, object]
) -> None:
    b = backend()
    tools = keyed(b)
    tools[name](**arguments)  # type: ignore[operator]
    tools[name](**arguments)  # type: ignore[operator]
    assert [e.tool for e in b.effects] == [name, name]
    assert b.deduplicated == []


def test_a_bare_tool_map_attaches_no_key() -> None:
    b = backend()
    tools = tool_map(b)
    tools["issue_refund"](invoice_id="inv_10011")
    tools["issue_refund"](invoice_id="inv_10011")
    assert len(b.effects) == 2 and b.deduplicated == []


def test_a_repeat_of_a_write_that_found_nothing_restores_nothing() -> None:
    b = backend()
    tools = keyed(b)
    tools["issue_refund"](invoice_id="inv_99999")  # type: ignore[operator]
    again = tools["issue_refund"](invoice_id="inv_99999")  # type: ignore[operator]
    assert again == {"error": "not found"}
    assert b.effects == [] and b.deduplicated[0].effect is None


# ------------------------------------------------------------- the fault


def test_the_fault_commits_the_effect_then_raises_an_ambiguous_timeout() -> None:
    b = backend()
    lost = LostWriteResponse(1, frozenset(KEYED))
    refund = lost.around("issue_refund", keyed(b)["issue_refund"])  # type: ignore[arg-type]
    with pytest.raises(ResponseLost) as raised:
        refund(invoice_id="inv_10011")
    assert [e.tool for e in b.effects] == ["issue_refund"]      # it took effect
    assert failure_kind(raised.value) is FailureKind.TIMEOUT
    assert FailureKind.TIMEOUT in AMBIGUOUS
    assert lost.applied == [{"fault": "lost_write_response", "tool": "issue_refund",
                             "request": 1, "tool_call": None}]
    assert refund(invoice_id="inv_10011") == {"refund_id": "ref_0001",
                                               "refunded_amount": "49.00"}
    assert len(b.effects) == 1 and len(b.deduplicated) == 1


def test_the_fault_reaches_keyed_writes_only() -> None:
    b = backend()
    lost = LostWriteResponse(1, frozenset(KEYED))
    tools = {n: lost.around(n, fn) for n, fn in keyed(b).items()}  # type: ignore[arg-type]
    tools["get_invoice"](invoice_id="inv_10011")
    tools["close_ticket"](ticket_id="tkt_1001", resolution="resolved")
    assert lost.applied == []
    with pytest.raises(ResponseLost):
        tools["post_ticket_reply"](ticket_id="tkt_1001", body="hi")


def test_the_fault_parses_records_and_leaves_the_model_alone() -> None:
    f = Faults.parse("lost_write_response=1")
    assert f == Faults(lost_write_response=1)
    assert f.as_record() == {"lost_write_response": 1}
    model = ScriptedModel([])
    assert wrap(model, f, "seed") is model
    with pytest.raises(ValueError):
        Faults(lost_write_response=-1)


def test_the_retry_still_never_retries_a_write() -> None:
    b = backend()
    lost = LostWriteResponse(1, frozenset(KEYED))
    retry = ReadRetry(TOOLS, "seed")
    refund = retry.around("issue_refund", lost.around("issue_refund",
                                                       keyed(b)["issue_refund"]))  # type: ignore[arg-type]
    with pytest.raises(ResponseLost):
        refund(invoice_id="inv_10011")
    assert retry.retries == 0
    assert lost.requests == 1                     # the service saw one request
    assert len(b.effects) == 1 and b.deduplicated == []


# ------------------------------------------------------------- through the loop


def test_a_clean_full_run_s_effects_are_unchanged_by_the_keys(ledger: Path) -> None:
    turns: list[ModelTurn | Exception] = [
        say("duplicate-charge"), call("get_invoice", invoice_id="inv_10011"),
        call("issue_refund", invoice_id="inv_10011"),
        call("post_ticket_reply", ticket_id="tkt_1001", body="Refunded."),
        say(final("refund", "49.00")),
    ]
    rec = run(FULL, NO_FAULTS, ledger, turns)
    assert [e["tool"] for e in rec.effects] == ["issue_refund", "post_ticket_reply"]
    assert rec.effects[0]["arguments"] == {"invoice_id": "inv_10011",
                                           "refunded_amount": "49.00"}
    assert rec.deduplicated == []
    assert json.loads(rec.tool_calls[1]["result"]) == {"refund_id": "ref_0001",
                                                       "refunded_amount": "49.00"}
    assert rec.faults == {}


def test_under_the_fault_full_dedupes_the_model_s_repeat(ledger: Path) -> None:
    rec = run(FULL, Faults(lost_write_response=1), ledger)
    assert [c["status"] for c in rec.tool_calls] == ["ran", "error", "ran"]
    assert "ResponseLost" in rec.tool_calls[1]["result"]
    assert [e["tool"] for e in rec.effects] == ["issue_refund"]
    assert rec.deduplicated is not None and len(rec.deduplicated) == 1
    assert rec.deduplicated[0]["tool"] == "issue_refund"
    assert rec.deduplicated[0]["effect"] == 0
    assert rec.faults["applied"] == [{"fault": "lost_write_response", "tool": "issue_refund",
                                      "request": 1, "tool_call": 1}]
    assert score(rec, REFUND_49).correct
    retry = [s for s in rec.signals or [] if s["component"] == COMPONENT]
    assert [(s["outcome"], s["detail"]["tool"]) for s in retry] == [("exceeded", "issue_refund")]


def test_without_retry_the_fault_reaches_the_model_the_same_way(ledger: Path) -> None:
    rec = run(WITHOUT_RETRY, Faults(lost_write_response=1), ledger)
    assert [c["status"] for c in rec.tool_calls] == ["ran", "error", "ran"]
    assert len(rec.effects) == 1


def test_bare_has_no_keys_so_the_repeat_pays_twice(ledger: Path) -> None:
    turns = lost_then_resent()[1:]  # bare picks no plan
    rec = run(BARE, Faults(lost_write_response=1), ledger, turns)
    assert [e["tool"] for e in rec.effects] == ["issue_refund", "issue_refund"]
    assert rec.deduplicated is None
    assert "deduplicated" not in json.loads(serialise(rec))
    assert not score(rec, REFUND_49).correct


# ------------------------------------------------------------- the derivation


def test_without_keys_restores_each_deduplicated_repeat_as_a_second_effect(
    ledger: Path
) -> None:
    rec = run(FULL, Faults(lost_write_response=1), ledger)
    derived = derive_without_keys(rec)
    assert [e["tool"] for e in derived.effects] == ["issue_refund", "issue_refund"]
    assert derived.effects[1] == rec.effects[0]
    assert derived.variant == "without-keys (derived from full)"
    assert derived.deduplicated == []
    assert score(rec, REFUND_49).correct and not score(derived, REFUND_49).correct

    k = run_keys(rec, REFUND_49)
    assert (k.keyed_writes, k.deduplicated, k.lost) == (1, 1, 1)
    assert k.second_effects == {"issue_refund": 1}
    assert k.money_twice == Decimal("49.00")
    assert (k.right_with_keys, k.right_without_keys) == (True, False)


def test_without_keys_changes_nothing_on_a_run_with_no_repeat(ledger: Path) -> None:
    turns = lost_then_resent()[:3] + [say(final("refund", "49.00"))]
    rec = run(FULL, Faults(lost_write_response=1), ledger, turns)
    derived = derive_without_keys(rec)
    assert derived.effects == rec.effects
    k = run_keys(rec, REFUND_49)
    assert (k.deduplicated, k.money_twice) == (0, Decimal("0"))
    assert k.right_with_keys == k.right_without_keys


def test_the_derivation_refuses_bare_and_old_records(ledger: Path) -> None:
    bare = run(BARE, NO_FAULTS, ledger, [say(final())])
    with pytest.raises(ValueError, match="bare"):
        derive_without_keys(bare)
    old = run(FULL, NO_FAULTS, ledger, [say("billing-question"), say(final())])
    old = old.model_copy(update={"deduplicated": None})
    with pytest.raises(ValueError, match="predates"):
        derive_without_keys(old)


def test_the_keys_command_prints_the_derivation_with_no_model_call(
    ledger: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fixture = tmp_path / "script.json"
    fixture.write_text(json.dumps({"turns": [
        {"text": "duplicate-charge"},
        {"tool_calls": [{"id": "c1", "name": "get_invoice",
                         "arguments": {"invoice_id": "inv_10011"}}]},
        {"tool_calls": [{"id": "c2", "name": "issue_refund",
                         "arguments": {"invoice_id": "inv_10011"}}]},
        {"tool_calls": [{"id": "c3", "name": "issue_refund",
                         "arguments": {"invoice_id": "inv_10011"}}]},
        {"text": final("refund", "49.00")},
    ]}), encoding="utf-8")
    runs = tmp_path / "runs"
    code = main(["run", "--chapter", "ch10", "--variant", "full", "--repeats", "1",
                 "--tickets", "T01", "--faults", "lost_write_response=1",
                 "--model", f"scripted:{fixture}", "--budget", str(ledger),
                 "--runs-dir", str(runs)])
    assert code == 0
    out = runs / "ch10" / "full-lost_write_response=1.jsonl"
    assert out.exists()
    capsys.readouterr()
    assert main(["keys", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "without-keys (derived)" in printed
    assert "deduplicated repeats: 1" in printed


# ------------------------------------------------------------- the check at startup


def test_the_live_startup_refuses_when_the_two_files_disagree(ledger: Path) -> None:
    from dataclasses import replace

    from harness.gates import GatePolicy
    from harness.tools import ToolsDisagree
    from live import loop

    shipped = Artifacts.load()
    thinner = replace(shipped, gates=GatePolicy(
        tuple(r for r in shipped.gates.rules if r.tool != "get_ticket")
    ))
    with pytest.raises(ToolsDisagree, match="get_ticket"):
        loop.assemble(a_ticket(), FULL, NO_FAULTS, "run-1", "system", "header",
                      base=thinner)
    loop.assemble(a_ticket(), FULL, NO_FAULTS, "run-1", "system", "header", base=shipped)
