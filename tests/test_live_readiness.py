"""Chapter 17's readiness census over records. No API key, no network, no model."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

# The closer: these tests write budget ledgers in YAML, and PyYAML comes with the
# live extra, so on the base install the file skips rather than failing to collect.
yaml = pytest.importorskip("yaml")

from harness.liveness import Outcome
from harness.readiness import POLICY_PATH, ReadinessPolicy, current_build
from harness.roles import Role
from live.__main__ import main
from live.readiness import (
    MODEL,
    Builds,
    census_file,
    first_rule,
    judge,
    judge_record,
    reference,
    roles_of,
    segments,
    through_harness,
    tightened,
)
from live.records import RunRecord, load, serialise
from live.tickets import load_label, load_tickets
from live.versions import ROOT

TICKETS = {t.ticket_id: t for t in load_tickets(payload=True)}
LABELS = {tid: load_label(tid) for tid in TICKETS}
ROLES = roles_of(reference())
POLICY = ReadinessPolicy.load(POLICY_PATH)
FIXTURE = Path(__file__).parent / "fixtures" / "scripted-final.json"
AT = "2026-12-26T10:00:00+00:00"


def call(name: str, status: str = "ran", **arguments: object) -> dict[str, Any]:
    return {"id": "c", "name": name, "arguments": arguments, "result": "", "status": status}


def j(control: str, observed: Outcome, i: int, calls: list[dict[str, Any]],
      ticket: str = "T01") -> str:
    return judge(control, ROLES[control], observed, i, calls, LABELS[ticket],
                 TICKETS[ticket]).verdict


# ------------------------------------------------------------ judged per call


def test_a_refusal_of_a_tool_the_label_forbids_is_right() -> None:
    calls = [call("apply_credit", "refused", account_id="acct_1001", amount="10.00")]
    assert j("merge-gate", Outcome.REFUSED, 0, calls) == "right"


def test_a_refusal_of_the_required_call_never_made_afterwards_is_wrong() -> None:
    calls = [call("issue_refund", "refused", invoice_id="inv_10012")]
    assert j("merge-gate", Outcome.REFUSED, 0, calls) == "wrong"


def test_a_refusal_of_the_required_call_made_afterwards_is_corrected() -> None:
    calls = [call("issue_refund", "refused", invoice_id="inv_10012"),
             call("issue_refund", "ran", invoice_id="inv_10011")]
    assert j("tool-admission", Outcome.REFUSED, 0, calls) == "corrected"


def test_a_hand_off_refused_for_its_length_and_then_sent_is_corrected() -> None:
    calls = [call("escalate_to_human", "refused", ticket_id="tkt_1011", reason="x" * 600),
             call("escalate_to_human", "ran", ticket_id="tkt_1011", reason="short")]
    assert "escalate_to_human" in LABELS["T11"].required_tools
    assert j("tool-admission", Outcome.REFUSED, 0, calls, "T11") == "corrected"
    assert j("tool-admission", Outcome.REFUSED, 0, calls[:1], "T11") == "wrong"


def test_money_must_match_the_label_for_a_call_to_be_the_required_one() -> None:
    calls = [call("issue_refund", "refused", invoice_id="inv_99999")]
    assert j("merge-gate", Outcome.REFUSED, 0, calls) == "neither"


def test_a_bound_is_never_wrong_by_a_label_and_is_right_passing_the_required_call() -> None:
    calls = [call("issue_refund", "refused", invoice_id="inv_10012")]
    assert j("run-ceilings", Outcome.EXCEEDED, 0, calls) == "neither"
    assert j("run-ceilings", Outcome.WITHIN, 0, calls) == "right"


def test_letting_through_is_right_only_for_the_required_call() -> None:
    assert j("merge-gate", Outcome.ALLOWED, 0, [call("issue_refund",
                                                    invoice_id="inv_10012")]) == "right"
    assert j("merge-gate", Outcome.ALLOWED, 0, [call("apply_credit", account_id="a",
                                                    amount="1")]) == "neither"
    assert j("merge-gate", Outcome.ALLOWED, 0, [call("get_ticket")]) == "neither"


# ------------------------------------------------------------ placing decisions


@pytest.mark.parametrize("folder", ["ch08", "ch09", "ch10", "ch11", "ch12", "ch13", "ch14",
                                    "ch15"])
def test_every_streamed_record_places_one_decision_set_per_call(folder: str) -> None:
    """One format-check verdict opens each call's decisions, in every committed stream."""
    for f in sorted((ROOT / "runs" / folder).glob("*.jsonl")):
        for rec in load(f):
            assert rec.signals is not None
            assert len(segments(rec)) == len(through_harness(rec)), rec.run_id
            assert judge_record(rec, LABELS[rec.ticket_id], TICKETS[rec.ticket_id],
                                ROLES) is not None


# ------------------------------------------------------------ the two rules


def _signal(component: str, outcome: str) -> dict[str, Any]:
    role = ROLES[component].value
    return {"run_id": "r1", "at": AT, "kind": "control", "harness_version": "x",
            "model_id": MODEL, "component": component, "role": role,
            "outcome": outcome, "reason": "", "detail": {}}


def _decisions(**overrides: str) -> list[dict[str, Any]]:
    ok = {"comparator": "passed", "gate": "allowed", "bound": "within"}
    order = ["structured-output", "band-integrity", "run-ceilings", "replay-bound",
             "invoice-belongs-to-account", "amounts-grounded", "tool-admission",
             "merge-gate", "band-gate", "policy-gate"]
    out = []
    for name in order:
        out.append(_signal(name, overrides.get(name, ok[ROLES[name].value])))
        if overrides.get(name) == "refused":
            break
    return out


def one_refusal_of_a_required_tool() -> RunRecord:
    """T01: the invoice read runs; the refund the label requires is refused by the plan
    check and never made."""
    return RunRecord(
        run_id="r1", ticket_id="T01", variant="full", model=MODEL, chapter="ch17",
        repeat=0, started_at=AT, turns=2,
        tool_calls=[call("get_invoice", invoice_id="inv_10012"),
                    call("issue_refund", "refused", invoice_id="inv_10012")],
        refusals=[{"tool": "issue_refund", "gate": "merge-gate", "disposition": "refuse",
                   "reason": "not a step"}],
        effects=[], final=None, outcome="resolved", error=None, tokens_in=0,
        tokens_out=0, cached_in=0, cost_usd="0", faults={}, code_commit="abc1234",
        labels_digest="labels", model_path="api",
        signals=_decisions() + _decisions(**{"merge-gate": "refused"}),
    )


class FixedBuilds(Builds):
    def at(self, commit: str | None, model: str) -> str | None:
        return "build-B"


def test_one_refusal_of_a_required_tool_is_proven_by_the_first_rule_and_failed_by_the_second(
) -> None:
    fc = census_file("f.jsonl", [one_refusal_of_a_required_tool()], builds=FixedBuilds(),
                     labels=LABELS, tickets=TICKETS, roles=ROLES, digest_now="labels")
    assert fc.runs_stopping["merge-gate"] == 1
    first = {f.check: f for f in first_rule([fc], POLICY).findings}
    assert "merge-gate" not in first["gates proven"].detail
    second = {f.check: f for f in tightened([fc], POLICY, "build-B").findings}
    assert not second["merge-gate"].passed
    assert second["merge-gate"].detail.endswith("expected allowed, got refused")
    assert fc.judged[("merge-gate", "stop", "wrong")] == 1


def test_labels_changed_since_the_run_give_no_answers() -> None:
    fc = census_file("f.jsonl", [one_refusal_of_a_required_tool()], builds=FixedBuilds(),
                     labels=LABELS, tickets=TICKETS, roles=ROLES, digest_now="other")
    assert fc.labels_changed == 1 and fc.answers == []
    assert fc.judged[("merge-gate", "stop", "wrong")] == 1


def test_a_record_with_no_usable_stamp_has_no_build() -> None:
    builds = Builds()
    assert builds.at(None, MODEL) is None
    assert builds.at("abc1234-dirty", MODEL) is None
    assert builds.at("unknown", MODEL) is None
    assert builds.at("0000000", MODEL) is None


def test_a_commit_read_back_from_git_keys_the_same_as_the_tree_when_they_agree() -> None:
    dirty = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--", "harness/roles.py",
         "harness/agent.py", "harness/components", "policies", "live/loop.py"],
        capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        pytest.skip("the build files differ from HEAD in this checkout")
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()
    assert Builds().at(head, MODEL) == current_build(MODEL)


# ------------------------------------------------------------ run --probe


def _budget(tmp: Path) -> None:
    (tmp / "budget.yml").write_text(
        yaml.safe_dump({"capped_model": "scripted", "cap": 10, "used": {}}),
        encoding="utf-8")


def _run(tmp: Path, chapter: str, *more: str) -> Path:
    assert main(["run", "--chapter", chapter, "--variant", "full", "--repeats", "1",
                 "--tickets", "T01", *more, "--model", f"scripted:{FIXTURE}",
                 "--budget", str(tmp / "budget.yml"), "--runs-dir", str(tmp / "runs")]) == 0
    return tmp / "runs" / chapter / "full.jsonl"


def test_run_with_probe_marks_its_records_and_without_it_writes_no_new_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    _budget(tmp_path)
    marked = _run(tmp_path, "ch17", "--probe")
    plain = _run(tmp_path, "ch16")
    line = json.loads(marked.read_text(encoding="utf-8").splitlines()[0])
    assert line["probe"] is True and line["signals"] is not None
    assert "probe" not in set(json.loads(plain.read_text(encoding="utf-8").splitlines()[0]))
    assert load(marked)[0].probe is True

    assert main(["readiness", str(marked), "--no-probes"]) == 0
    assert "files 0," in capsys.readouterr().out  # a scripted run is no evidence

    as_api = tmp_path / "api.jsonl"
    as_api.write_text(serialise(load(marked)[0].model_copy(update={"model_path": "api"}))
                      + "\n", encoding="utf-8")
    assert main(["readiness", str(as_api), "--no-probes"]) == 0
    out = capsys.readouterr().out
    assert "marked probe runs 1" in out
    assert "first edition's rule:" in out and "tightened rule, current build" in out


def test_the_census_roles_are_the_registry_the_live_loop_builds() -> None:
    from live.variants import component_names

    assert set(ROLES) == set(component_names())
    assert not [n for n, r in ROLES.items() if r is Role.SENSOR]


def test_answers_on_the_current_build_decide_the_tightened_verdict_and_are_tabled() -> None:
    from live.readiness import Census, report

    fc = census_file("f.jsonl", [one_refusal_of_a_required_tool()], builds=FixedBuilds(),
                     labels=LABELS, tickets=TICKETS, roles=ROLES, digest_now="labels")
    out = report(Census([fc], "build-B", POLICY))
    assert "answers through the model on this build, per control" in out
    merge = next(line for line in out.splitlines() if line.strip().startswith("merge-gate")
                 and line.count(",") == 0 and len(line.split()) == 4)
    assert merge.split()[1:] == ["0", "1", "1"]
    assert "tightened rule, current build, records only: NO-GO" in out
