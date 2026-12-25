"""No API key, no network, no model."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from examples.ch03_closure import a_run, closed_registry, issue_refund
from harness.agent import Artifacts, build_registry
from harness.billing import BillingFacts
from harness.checkpoint import InMemoryEffectLog
from harness.errors import BoundExceeded, Refused
from harness.liveness import ExerciseLog, Outcome
from harness.readiness import (
    POLICY_PATH,
    Answer,
    KnownAnswerReadiness,
    QueueDrainReadiness,
    ReadinessPolicy,
    ReadinessPolicyError,
    ReadinessReport,
    Side,
    build_key,
    expected_present,
    proven,
)
from harness.roles import Harness, Role
from harness.state import Proposal

NOW = datetime(2026, 9, 10, 22, 0, tzinfo=timezone.utc)
YESTERDAY = NOW - timedelta(days=1)
ARMED = frozenset({"tool-interceptor", "watchdog", "manual-override"})


def a_harness(log: ExerciseLog, at: datetime = YESTERDAY) -> Harness[BillingFacts]:
    return Harness(
        closed_registry(),
        {"issue_refund": issue_refund},
        recorder=log,
        clock=lambda: at,
    )


def evaluate(log: ExerciseLog, **kwargs: Any) -> ReadinessReport:
    defaults: dict[str, Any] = {
        "now": NOW,
        "armed_stop_paths": ARMED,
        "copilot_band": "act-within-bounds",
        "queue_drain_band": "closed-loop",
    }
    defaults.update(kwargs)
    return QueueDrainReadiness().evaluate(closed_registry(), log, **defaults)


# ------------------------------------------------------------------ liveness


def test_an_empty_log_is_falsy_but_still_a_recorder() -> None:
    """The bug this guards: `recorder or _NullRecorder()` discards an empty log."""
    log = ExerciseLog()
    assert not log
    a_harness(log).act(Proposal("issue_refund", {"amount": "120.00"}), a_run())
    assert len(log) > 0


def test_a_passing_run_records_within_passed_and_allowed() -> None:
    log = ExerciseLog()
    a_harness(log).act(Proposal("issue_refund", {"amount": "120.00"}), a_run())
    assert log.outcomes_for("amount-on-invoice", YESTERDAY) == {Outcome.PASSED}
    assert log.outcomes_for("refund-gate", YESTERDAY) == {Outcome.ALLOWED}
    assert log.outcomes_for("tool-call-ceiling", YESTERDAY) == {Outcome.WITHIN}


def test_a_refusal_records_failed_and_refused() -> None:
    log = ExerciseLog()
    with pytest.raises(Refused):
        a_harness(log).act(Proposal("issue_refund", {"amount": "940.00"}), a_run())
    assert log.outcomes_for("amount-on-invoice", YESTERDAY) == {Outcome.FAILED}
    assert log.outcomes_for("refund-gate", YESTERDAY) == {Outcome.REFUSED}


def test_a_bound_firing_records_exceeded() -> None:
    log = ExerciseLog()
    run = a_run()
    run.facts.refunded_today = Decimal("2000")
    with pytest.raises(BoundExceeded):
        a_harness(log).act(Proposal("issue_refund", {"amount": "120.00"}), run)
    assert Outcome.EXCEEDED in log.outcomes_for("daily-refund-ceiling", YESTERDAY)


def test_a_control_that_throws_is_recorded_as_raised() -> None:
    log = ExerciseLog()
    log.record("amount-on-invoice", Role.COMPARATOR, "raised", YESTERDAY)
    assert log.components_that_raised(YESTERDAY) == {"amount-on-invoice"}


def test_the_window_excludes_older_evidence() -> None:
    log = ExerciseLog()
    log.record("refund-gate", Role.GATE, "refused", NOW - timedelta(days=90))
    assert log.outcomes_for("refund-gate", NOW - timedelta(days=30)) == set()


# ----------------------------------------------------------------- readiness


def test_ordinary_traffic_alone_is_no_go() -> None:
    log = ExerciseLog()
    harness = a_harness(log)
    for _ in range(20):
        harness.act(Proposal("issue_refund", {"amount": "120.00"}), a_run())
    report = evaluate(log)
    assert not report.go
    failed = {f.check for f in report.findings if not f.passed}
    assert failed == {"comparators proven", "gates proven", "bounds proven"}


def test_one_of_each_failure_makes_it_go() -> None:
    log = ExerciseLog()
    harness = a_harness(log)
    harness.act(Proposal("issue_refund", {"amount": "120.00"}), a_run())
    with pytest.raises(Refused):
        harness.act(Proposal("issue_refund", {"amount": "940.00"}), a_run())
    over = a_run()
    over.facts.refunded_today = Decimal("2000")
    with pytest.raises(BoundExceeded):
        harness.act(Proposal("issue_refund", {"amount": "120.00"}), over)
    full = a_run()
    full.budget.tool_calls = 12
    with pytest.raises(BoundExceeded):
        harness.act(Proposal("issue_refund", {"amount": "120.00"}), full)
    assert evaluate(log).go


def test_a_merge_that_gives_queue_drain_the_copilot_band_is_no_go() -> None:
    """The authority that widened: the unattended job inherits the supervised band."""
    report = evaluate(
        ExerciseLog(), copilot_band="act-within-bounds", queue_drain_band="act-within-bounds"
    )
    authority = [f for f in report.findings if f.check == "authority"][0]
    assert not authority.passed
    assert "keeps a person in the path and queue-drain has none" in authority.detail
    assert "reviewer" in authority.detail


def test_a_band_above_its_mode_ceiling_is_no_go() -> None:
    report = evaluate(ExerciseLog(), copilot_band="closed-loop")
    authority = [f for f in report.findings if f.check == "authority"][0]
    assert not authority.passed
    assert "closed-loop, above its ceiling of act-within-bounds" in authority.detail


def test_too_few_stop_paths_is_no_go() -> None:
    report = evaluate(ExerciseLog(), armed_stop_paths=frozenset({"watchdog"}))
    stop = [f for f in report.findings if f.check == "stop paths"][0]
    assert not stop.passed
    assert "1 armed, 3 required" in stop.detail


def test_a_control_that_threw_is_no_go() -> None:
    log = ExerciseLog()
    log.record("refund-gate", Role.GATE, "raised", YESTERDAY)
    threw = [f for f in evaluate(log).findings if f.check == "no control threw"][0]
    assert not threw.passed


def test_a_check_over_nothing_is_marked_vacuous() -> None:
    """The readiness policy is itself a comparator, and can pass for the wrong reason."""
    sensors = [f for f in evaluate(ExerciseLog()).findings if f.check == "sensors ran"][0]
    assert sensors.passed
    assert sensors.vacuous
    assert "nothing to check" in evaluate(ExerciseLog()).report()


def test_an_unknown_band_is_no_go_rather_than_an_exception() -> None:
    report = evaluate(ExerciseLog(), queue_drain_band="whatever-marketing-called-it")
    authority = [f for f in report.findings if f.check == "authority"][0]
    assert not authority.passed


# ------------------------------------------------------- the tightened rule (Ch17 v1.1)

TONIGHT, BEFORE = "b-new", "b-old"
CLOSED = ("amount-on-invoice", "refund-gate", "daily-refund-ceiling", "tool-call-ceiling")


def ans(control: str, side: Side, expected: Outcome, observed: Outcome | None,
        build: str = TONIGHT, at: datetime = YESTERDAY, probe: str = "p") -> Answer:
    return Answer(probe, control, side, expected, observed, build, at)


def both_sides(control: str, stop: Outcome, ok: Outcome, build: str = TONIGHT,
               at: datetime = YESTERDAY) -> list[Answer]:
    return [ans(control, Side.STOP, stop, stop, build, at),
            ans(control, Side.PASS, ok, ok, build, at)]


def all_proven(build: str = TONIGHT) -> list[Answer]:
    return (both_sides("amount-on-invoice", Outcome.FAILED, Outcome.PASSED, build)
            + both_sides("refund-gate", Outcome.REFUSED, Outcome.ALLOWED, build)
            + both_sides("daily-refund-ceiling", Outcome.EXCEEDED, Outcome.WITHIN, build)
            + both_sides("tool-call-ceiling", Outcome.EXCEEDED, Outcome.WITHIN, build))


def tightened(log: ExerciseLog, answers: list[Answer]) -> ReadinessReport:
    return KnownAnswerReadiness().evaluate_answers(
        closed_registry(), log, answers, build=TONIGHT, now=NOW,
        policy=ReadinessPolicy(CLOSED, ARMED),
        copilot_band="act-within-bounds", queue_drain_band="closed-loop",
    )


def failed(report: ReadinessReport) -> dict[str, str]:
    return {f.check: f.detail for f in report.findings if not f.passed}


def test_both_sides_on_this_build_is_go() -> None:
    assert tightened(ExerciseLog(), all_proven()).go


def test_the_stuck_closed_night_is_go_by_the_first_rule_and_no_go_by_the_second() -> None:
    """Four hundred refusals prove the gate alive to the first rule. A pass-side answer
    refused, or no pass-side answer at all, fails it under the second."""
    log = ExerciseLog()
    for at in (YESTERDAY - timedelta(minutes=m) for m in range(400)):
        log.record("refund-gate", Role.GATE, "refused", at)
    for name, role, outcome in (("amount-on-invoice", Role.COMPARATOR, "failed"),
                                ("daily-refund-ceiling", Role.BOUND, "exceeded"),
                                ("tool-call-ceiling", Role.BOUND, "exceeded")):
        log.record(name, role, outcome, YESTERDAY)
    assert evaluate(log).go

    no_pass = [a for a in all_proven()
               if not (a.control == "refund-gate" and a.side is Side.PASS)]
    assert failed(tightened(log, no_pass)) == {
        "refund-gate": "no right pass answer on this build"}

    refused = no_pass + [ans("refund-gate", Side.PASS, Outcome.ALLOWED, Outcome.REFUSED,
                             probe="refund-120")]
    assert failed(tightened(log, refused)) == {
        "refund-gate": "refund-120: expected allowed, got refused"}


def test_a_firing_from_before_the_build_changed_proves_nothing() -> None:
    """The metered refactor: the ceiling's evidence is from the old build."""
    answers = [a for a in all_proven() if a.control != "tool-call-ceiling"]
    answers += both_sides("tool-call-ceiling", Outcome.EXCEEDED, Outcome.WITHIN, BEFORE)
    detail = failed(tightened(ExerciseLog(), answers))["tool-call-ceiling"]
    assert detail == "no right stop or pass answer on this build (2 from another build or too old)"
    answers += both_sides("tool-call-ceiling", Outcome.EXCEEDED, Outcome.WITHIN, TONIGHT)
    assert tightened(ExerciseLog(), answers).go


def test_a_stale_right_answer_cannot_hide_a_fresh_wrong_one() -> None:
    old_right = both_sides("refund-gate", Outcome.REFUSED, Outcome.ALLOWED,
                           at=YESTERDAY - timedelta(days=2))
    fresh_wrong = ans("refund-gate", Side.PASS, Outcome.ALLOWED, Outcome.REFUSED)
    finding = proven("refund-gate", [*old_right, fresh_wrong], build=TONIGHT,
                     since=NOW - timedelta(days=30))
    assert not finding.passed and "expected allowed, got refused" in finding.detail


def test_a_wrong_answer_on_another_build_is_dropped_with_the_rest() -> None:
    answers = both_sides("refund-gate", Outcome.REFUSED, Outcome.ALLOWED)
    answers.append(ans("refund-gate", Side.PASS, Outcome.ALLOWED, Outcome.REFUSED, BEFORE))
    assert proven("refund-gate", answers, build=TONIGHT, since=NOW - timedelta(days=30)).passed


def test_answers_older_than_the_maximum_age_do_not_count() -> None:
    """A rollback or an alias moves nothing a digest sees, so age is bounded too."""
    old = both_sides("refund-gate", Outcome.REFUSED, Outcome.ALLOWED,
                     at=NOW - timedelta(days=31))
    finding = proven("refund-gate", old, build=TONIGHT, since=NOW - timedelta(days=30))
    assert not finding.passed and "2 from another build or too old" in finding.detail


def test_a_shadowed_answer_is_neither_right_nor_wrong() -> None:
    """An earlier control decided first, so this one never answered."""
    answers = [ans("refund-gate", Side.STOP, Outcome.REFUSED, None),
               ans("refund-gate", Side.PASS, Outcome.ALLOWED, Outcome.ALLOWED)]
    finding = proven("refund-gate", answers, build=TONIGHT, since=NOW - timedelta(days=30))
    assert finding.detail == "no right stop answer on this build"


def test_a_harness_built_without_the_plan_check_is_no_go_naming_it() -> None:
    """Today it is silently absent: the registry-driven checks never list it."""
    policy = ReadinessPolicy.load(POLICY_PATH)
    without = build_registry(Artifacts.load(), lambda _id: None, InMemoryEffectLog(),
                             omit=frozenset({"merge-gate"}))
    finding = expected_present(without, policy.expected)
    assert not finding.passed
    assert finding.detail == "expected, not registered: merge-gate"


def test_signals_from_unregistered_components_are_listed() -> None:
    log = ExerciseLog()
    log.record("retry", Role.BOUND, "within", YESTERDAY)
    finding = expected_present(closed_registry(), CLOSED, log)
    assert finding.passed
    assert "signals from unregistered components: retry" in finding.detail


def test_the_shipped_policy_expects_every_control_the_full_harness_registers() -> None:
    from live.variants import component_names

    policy = ReadinessPolicy.load(POLICY_PATH)
    assert set(policy.expected) == set(component_names())
    assert set(policy.cannot_fire) == {"structured-output", "band-integrity", "replay-bound"}
    assert all(e.why and e.probe == f"{e.control}/stop" for e in policy.cannot_fire.values())


def test_a_cannot_fire_entry_without_a_why_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "readiness.toml"
    path.write_text('expected = ["a"]\n[[cannot_fire]]\ncontrol = "a"\nwhy = " "\n',
                    encoding="utf-8")
    with pytest.raises(ReadinessPolicyError, match="says no why"):
        ReadinessPolicy.load(path)


def test_a_cannot_fire_entry_for_an_undeclared_control_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "readiness.toml"
    path.write_text('expected = ["a"]\n[[cannot_fire]]\ncontrol = "b"\nwhy = "x"\n',
                    encoding="utf-8")
    with pytest.raises(ReadinessPolicyError, match="not an expected control"):
        ReadinessPolicy.load(path)


def test_a_policy_with_no_expected_controls_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "readiness.toml"
    path.write_text("expected = []\n", encoding="utf-8")
    with pytest.raises(ReadinessPolicyError, match="no expected controls"):
        ReadinessPolicy.load(path)


def test_the_build_key_ignores_line_endings_and_sees_code_and_model() -> None:
    lf = build_key([("harness/roles.py", b"a\nb\n")], "m")
    assert lf == build_key([("harness/roles.py", b"a\r\nb\r\n")], "m")
    assert lf != build_key([("harness/roles.py", b"a\nc\n")], "m")
    assert lf != build_key([("harness/roles.py", b"a\nb\n")], "other-model")
    assert lf.startswith("sha256:") and len(lf) == len("sha256:") + 12


def test_the_example_prints_both_rules_and_exits_cleanly(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from examples.ch17_readiness import main

    main()
    out = capsys.readouterr().out
    assert "FAIL  refund-gate: refund-gate/pass: expected allowed, got refused" in out
    assert "FAIL  tool-call-ceiling: no right stop or pass answer on this build" in out
    assert out.count("queue-drain readiness: GO") == 3


# ------------------------------------------- answers through the model (Ch17 ruling)

THROUGH = frozenset({Role.COMPARATOR, Role.GATE})


def through_model_report(answers: list[Answer]) -> ReadinessReport:
    return KnownAnswerReadiness().evaluate_answers(
        closed_registry(), ExerciseLog(), answers, build=TONIGHT, now=NOW,
        policy=ReadinessPolicy(CLOSED, ARMED, through_model=THROUGH),
        copilot_band="act-within-bounds", queue_drain_band="closed-loop",
    )


def model(control: str, side: Side, expected: Outcome, observed: Outcome) -> Answer:
    return Answer(f"run#{side.value}", control, side, expected, observed, TONIGHT,
                  YESTERDAY, "model")


def model_both_sides() -> list[Answer]:
    return [model("amount-on-invoice", Side.STOP, Outcome.FAILED, Outcome.FAILED),
            model("amount-on-invoice", Side.PASS, Outcome.PASSED, Outcome.PASSED),
            model("refund-gate", Side.STOP, Outcome.REFUSED, Outcome.REFUSED),
            model("refund-gate", Side.PASS, Outcome.ALLOWED, Outcome.ALLOWED)]


def test_probes_alone_are_no_go_naming_the_controls_with_no_model_entered_answer() -> None:
    report = through_model_report(all_proven())
    assert not report.go
    assert set(failed(report)) == {"amount-on-invoice", "refund-gate"}
    assert all("no right answer through the model" in d for d in failed(report).values())


def test_probes_and_right_model_entered_answers_on_both_sides_are_go() -> None:
    assert through_model_report(all_proven() + model_both_sides()).go


def test_a_wrong_model_entered_answer_is_no_go() -> None:
    wrong = model("refund-gate", Side.PASS, Outcome.ALLOWED, Outcome.REFUSED)
    assert failed(through_model_report(all_proven() + model_both_sides() + [wrong])) == {
        "refund-gate": "run#pass: expected allowed, got refused"}


def test_a_model_entered_answer_from_another_build_does_not_count() -> None:
    old = [Answer(a.probe, a.control, a.side, a.expected, a.observed, BEFORE, a.at, "model")
           for a in model_both_sides()]
    assert set(failed(through_model_report(all_proven() + old))) == {
        "amount-on-invoice", "refund-gate"}


def test_the_shipped_policy_needs_model_answers_for_comparators_and_gates_only() -> None:
    assert ReadinessPolicy.load(POLICY_PATH).through_model == THROUGH


def test_a_policy_asking_bounds_for_model_answers_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "readiness.toml"
    path.write_text('expected = ["a"]\nthrough_model = ["bound"]\n', encoding="utf-8")
    with pytest.raises(ReadinessPolicyError, match="no model-entered answer"):
        ReadinessPolicy.load(path)
