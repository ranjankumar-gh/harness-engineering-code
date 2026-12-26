"""Chapter 8 in the live loop: the billing fault and the retry of reads. Scripted model,
no key, no network, no real waiting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

# The closer: these tests write budget ledgers in YAML, and PyYAML comes with the
# live extra, so on the base install the file skips rather than failing to collect.
yaml = pytest.importorskip("yaml")

from harness.agent import Artifacts
from harness.resilience import FailureKind
from harness.signals import SignalLog
from harness.tools import Direction
from live.__main__ import main, parse_variant
from live.faults import NO_FAULTS, BillingOutage, Faults, ServiceUnavailable, wrap
from live.loop import run_ticket
from live.model import ModelTurn, ScriptedModel
from live.records import RunRecord, load
from live.retries import counts
from live.retry import COMPONENT, POLICY, ReadRetry, decide
from live.stream import SCHEMA
from live.variants import FULL, WITHOUT_RETRY, Variant, without
from tests.test_live_loop import a_ticket, call, final, say

TOOLS = Artifacts.load().tools
WRITES = [t.name for t in TOOLS.tools if t.direction is Direction.WRITE]
READS = [t.name for t in TOOLS.tools if t.direction is Direction.READ]


@pytest.fixture
def ledger(tmp_path: Path) -> Path:
    return tmp_path / "budget.yml"


def script() -> list[ModelTurn | Exception]:
    """Plan, one invoice read, a final answer: the same script for every setup."""
    return [say("billing-question"), call("get_invoice", invoice_id="inv_10011"),
            say(final())]


def run(variant: Variant, faults: Faults, ledger: Path,
        sleeps: list[float] | None = None) -> tuple[RunRecord, ScriptedModel]:
    model = ScriptedModel(script())
    waits: list[float] = [] if sleeps is None else sleeps
    rec = run_ticket(a_ticket(), model, variant, chapter="t", repeat=0, faults=faults,
                     budget_path=ledger, sleep=waits.append)
    return rec, model


def comparable(signals: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    return [{k: v for k, v in s.items() if k not in ("at", "run_id")} for s in signals or []]


def retry_signals(rec: RunRecord) -> list[dict[str, Any]]:
    return [s for s in rec.signals or [] if s["component"] == COMPONENT]


# ------------------------------------------------------------- the fault


def test_billing_503_parses_and_is_recorded_as_set() -> None:
    f = Faults.parse("billing_503=2")
    assert f.billing_503 == 2
    assert f.as_record() == {"billing_503": 2}
    with pytest.raises(ValueError):
        Faults.parse("billing_503=-1")


def test_wrap_leaves_the_model_alone_for_a_billing_fault() -> None:
    model = ScriptedModel([])
    assert wrap(model, Faults(billing_503=2), "seed") is model


def test_outage_fails_the_first_n_requests_then_reads() -> None:
    outage = BillingOutage(2)
    read = outage.around(lambda **kw: {"read": kw})
    for n in (1, 2):
        with pytest.raises(ServiceUnavailable) as exc:
            read(invoice_id="inv_1")
        assert exc.value.kind is FailureKind.SERVER_ERROR
        assert f"request {n}" in str(exc.value)
    assert read(invoice_id="inv_1") == {"read": {"invoice_id": "inv_1"}}
    assert [a["request"] for a in outage.applied] == [1, 2]


# ------------------------------------------------------------- which calls


@pytest.mark.parametrize("tool", WRITES)
@pytest.mark.parametrize("kind", [FailureKind.TIMEOUT, FailureKind.RATE_LIMITED,
                                  FailureKind.SERVER_ERROR])
def test_a_write_is_never_retried_whatever_its_declared_key(
    tool: str, kind: FailureKind
) -> None:
    allowed, reason = decide(POLICY, TOOLS, tool, kind)
    assert not allowed and "never retries a write" in reason


def test_the_refund_credit_and_reply_are_writes_that_declare_a_key() -> None:
    # The case the rule exists for: `may_retry` alone would say yes to these.
    for name in ("issue_refund", "apply_credit", "post_ticket_reply"):
        spec = TOOLS.spec(name)
        assert spec is not None and spec.idempotency_key and name in WRITES


def test_a_failing_write_is_called_once_and_the_refusal_recorded() -> None:
    log = SignalLog(SCHEMA)
    from harness.signals import SignalRecorder

    retry = ReadRetry(TOOLS, "seed", SignalRecorder(log, "r1", "v", "m"))
    calls: list[int] = []

    def refund(**_kw: object) -> object:
        calls.append(1)
        raise ServiceUnavailable("503")

    with pytest.raises(ServiceUnavailable):
        retry.around("issue_refund", refund)(invoice_id="inv_1")
    assert calls == [1]
    [sig] = list(log)
    assert (sig.component, sig.outcome) == (COMPONENT, "exceeded")
    assert retry.retries == 0


@pytest.mark.parametrize("tool", READS)
def test_every_read_may_be_retried_on_a_server_error(tool: str) -> None:
    assert decide(POLICY, TOOLS, tool, FailureKind.SERVER_ERROR)[0]


def test_a_read_absorbs_two_failures_with_seeded_jittered_waits() -> None:
    sleeps: list[float] = []
    retry = ReadRetry(TOOLS, "seed", sleep=sleeps.append)
    outage = BillingOutage(2)
    read = retry.around("get_invoice", outage.around(lambda **kw: "ok"))
    assert read(invoice_id="inv_1") == "ok"
    assert retry.retries == 2 and len(sleeps) == 2
    for attempt, s in enumerate(sleeps, 1):
        base = POLICY.backoff_ms(attempt) / 1000
        assert base / 2 <= s <= base
    again: list[float] = []
    ReadRetry(TOOLS, "seed", sleep=again.append).around(
        "get_invoice", BillingOutage(2).around(lambda **kw: "ok"))(invoice_id="inv_1")
    assert again == sleeps                                  # a rerun waits the same


def test_a_read_gives_up_after_the_policy_s_attempts() -> None:
    log = SignalLog(SCHEMA)
    from harness.signals import SignalRecorder

    retry = ReadRetry(TOOLS, "seed", SignalRecorder(log, "r1", "v", "m"))
    read = retry.around("get_invoice", BillingOutage(99).around(lambda **kw: "ok"))
    with pytest.raises(ServiceUnavailable):
        read(invoice_id="inv_1")
    outcomes = [s.outcome for s in log]
    assert outcomes == ["within"] * (POLICY.max_attempts - 1) + ["exceeded"]


def test_an_exception_with_no_kind_is_not_retried() -> None:
    retry = ReadRetry(TOOLS, "seed")
    calls: list[int] = []

    def broken(**_kw: object) -> object:
        calls.append(1)
        raise KeyError("bug")

    with pytest.raises(KeyError):
        retry.around("get_invoice", broken)()
    assert calls == [1]


# ------------------------------------------------------------- the setups


def test_without_retry_is_the_full_harness_less_its_retry() -> None:
    assert without("retry") == WITHOUT_RETRY == parse_variant("without-retry")
    assert WITHOUT_RETRY.omit == FULL.omit and not WITHOUT_RETRY.retry and FULL.retry


def test_with_no_fault_full_is_identical_with_and_without_the_retry(ledger: Path) -> None:
    with_retry, m1 = run(FULL, NO_FAULTS, ledger)
    without_it, m2 = run(WITHOUT_RETRY, NO_FAULTS, ledger)
    assert m1.calls == m2.calls                       # every model input, tools included
    assert with_retry.tool_calls == without_it.tool_calls
    assert with_retry.effects == without_it.effects
    assert with_retry.final == without_it.final
    assert comparable(with_retry.signals) == comparable(without_it.signals)
    assert retry_signals(with_retry) == []


def test_under_billing_503_the_retry_hides_the_outage_from_the_model(ledger: Path) -> None:
    clean, m_clean = run(FULL, NO_FAULTS, ledger)
    sleeps: list[float] = []
    faulted, m_faulted = run(FULL, Faults(billing_503=2), ledger, sleeps)
    assert m_faulted.calls == m_clean.calls          # byte-identical model inputs
    assert faulted.tool_calls == clean.tool_calls
    assert faulted.errors == []
    assert [a["request"] for a in faulted.faults["applied"]] == [1, 2]
    assert all(a["fault"] == "billing_503" and a["tool_call"] == 0
               for a in faulted.faults["applied"])
    sigs = retry_signals(faulted)
    assert [s["outcome"] for s in sigs] == ["within", "within"]
    assert all(s["role"] == "bound" and s["detail"]["tool"] == "get_invoice" for s in sigs)
    assert len(sleeps) == 2
    c = counts(faulted)
    assert (c.requests, c.failed, c.retries, c.seen_errors) == (3, 2, 2, 0)


def test_without_retry_the_model_sees_the_503(ledger: Path) -> None:
    rec, model = run(WITHOUT_RETRY, Faults(billing_503=2), ledger)
    assert rec.tool_calls[0]["status"] == "error"
    assert "503 Service Unavailable" in rec.tool_calls[0]["result"]
    shown = model.calls[-1][0][-1]
    assert shown["role"] == "tool" and "ServiceUnavailable: 503" in str(shown["content"])
    assert retry_signals(rec) == []
    c = counts(rec)
    assert (c.requests, c.failed, c.retries, c.seen_errors, c.unread) == (1, 1, 0, 1, 1)


def test_the_model_s_own_repeat_read_is_counted(ledger: Path) -> None:
    read = call("get_invoice", invoice_id="inv_10011")
    model = ScriptedModel([say("billing-question"), read, read, read, say(final())])
    rec = run_ticket(a_ticket(), model, WITHOUT_RETRY, chapter="t", repeat=0,
                     faults=Faults(billing_503=2), budget_path=ledger, sleep=lambda s: None)
    assert [c["status"] for c in rec.tool_calls] == ["error", "error", "ran"]
    c = counts(rec)
    assert (c.requests, c.failed, c.repeats, c.unread) == (3, 2, 2, 0)


def test_retry_signals_pass_the_schema(ledger: Path) -> None:
    rec, _ = run(FULL, Faults(billing_503=2), ledger)
    for s in retry_signals(rec):
        assert s["reason"] and s["component"] and s["outcome"] in ("within", "exceeded")


# ------------------------------------------------------------- the command line


def test_cli_runs_both_setups_under_the_fault_into_their_own_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("time.sleep", lambda _s: None)
    fixture = tmp_path / "read.json"
    fixture.write_text(json.dumps({"turns": [
        {"text": "billing-question"},
        {"text": "", "tool_calls": [{"id": "c1", "name": "get_invoice",
                                      "arguments": {"invoice_id": "inv_10011"}}]},
        {"text": final()},
    ]}), encoding="utf-8")
    (tmp_path / "budget.yml").write_text(
        yaml.safe_dump({"capped_model": "scripted", "cap": 50, "used": {}}), encoding="utf-8")
    common = ["--model", f"scripted:{fixture}", "--budget", str(tmp_path / "budget.yml"),
              "--runs-dir", str(tmp_path / "runs"), "--tickets", "T01",
              "--faults", "billing_503=2", "--repeats", "1"]
    for variant in ("full", "without-retry"):
        assert main(["run", "--chapter", "ch08", "--variant", variant, *common]) == 0
        assert main(["run", "--chapter", "ch08", "--variant", variant, *common,
                     "--start-repeat", "3"]) == 0
    full = load(tmp_path / "runs" / "ch08" / "full-billing_503=2.jsonl")
    bare = load(tmp_path / "runs" / "ch08" / "without-retry-billing_503=2.jsonl")
    assert [r.repeat for r in full] == [0, 3] and [r.variant for r in bare] == ["without-retry"] * 2
    assert all(r.faults["billing_503"] == 2 for r in full + bare)
    assert main(["retries", str(tmp_path / "runs" / "ch08" / "full-billing_503=2.jsonl")]) == 0
