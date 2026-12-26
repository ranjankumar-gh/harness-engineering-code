"""The queue-drain readiness policy. Chapter 17.

Answers one question, before the unattended job starts rather than after it fails: may this
system run tonight with nobody watching?

Two rules live here. `QueueDrainReadiness` is the first edition's: each comparator, gate and
bound produced its stopping outcome (`PROOF_OF_LIFE`) at least once in the window. It
cannot tell a firing that was right from one that was wrong, so the night a gate refuses
everything proves the gate alive; and a firing recorded by code that has since been
replaced still counts. `KnownAnswerReadiness` is the rule this edition adopts: a control
counts as alive only on a right answer fixed before it ran, seen on both sides (stopping
and passing), on the build that is about to run. Below-the-model probes prove a control can still stop
and pass; a comparator or gate also needs at least one right answer entered through the
model on the build (a probe run, or any stamped live run, judged by its label), because
only that path shows what the model now sends it. Bounds, and controls written down as
unable to fire on the live path, are proven by probes alone.
"""

from __future__ import annotations

import hashlib
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any

from harness.authority import BAND_ORDER as _BANDS
from harness.authority import Band, BandTable, width
from harness.liveness import PROOF_OF_LIFE, ExerciseLog, Outcome
from harness.roles import HarnessRegistry, Role

#: Chapter 14 replaced the provisional tuple that used to live here. The ordering is the
#: authority band table's, and it is the only one in the package.
BAND_ORDER: tuple[str, ...] = tuple(b.value for b in _BANDS)

#: Chapter 14's band table: each mode's ceiling, and whether a band keeps a person in the
#: path. The authority check reads both from here and declares neither again.
_TABLE = BandTable.load(
    Path(__file__).resolve().parents[1] / "policies" / "authority-bands.toml"
)


@dataclass(frozen=True)
class Finding:
    check: str
    passed: bool
    detail: str
    vacuous: bool = False   # it passed because there was nothing to check


@dataclass(frozen=True)
class ReadinessReport:
    findings: tuple[Finding, ...]

    @property
    def go(self) -> bool:
        return all(f.passed for f in self.findings)

    def report(self) -> str:
        head = "GO" if self.go else "NO-GO"
        lines = [f"queue-drain readiness: {head}", ""]
        for f in self.findings:
            mark = "FAIL" if not f.passed else ("ok? " if f.vacuous else "ok  ")
            lines.append(f"  {mark}  {f.check}: {f.detail}")
        if any(f.vacuous for f in self.findings):
            lines += ["", "  ok? means the check passed because it had nothing to check."]
        return "\n".join(lines)


@dataclass(frozen=True)
class QueueDrainReadiness:
    window: timedelta = timedelta(days=30)
    stop_paths_required: int = 3

    def evaluate(
        self,
        registry: HarnessRegistry[Any],
        log: ExerciseLog,
        *,
        now: datetime,
        armed_stop_paths: frozenset[str],
        copilot_band: str,
        queue_drain_band: str,
    ) -> ReadinessReport:
        cutoff = now - self.window
        findings: list[Finding] = [
            self._closure(registry),
            self._authority(copilot_band, queue_drain_band),
            self._stop_paths(armed_stop_paths),
            self._nothing_raised(log, cutoff),
        ]
        findings.extend(self._proven(registry, log, cutoff))
        findings.append(self._sensors_ran(registry, log, cutoff))
        return ReadinessReport(tuple(findings))

    # ----------------------------------------------------------------- checks

    def _closure(self, registry: HarnessRegistry[Any]) -> Finding:
        defects = registry.check_closure()
        return Finding(
            "closure",
            not defects,
            "every verdict reaches a gate"
            if not defects
            else f"{len(defects)} defect(s): {defects[0].component} {defects[0].kind}",
        )

    def _authority(self, copilot: str, queue_drain: str) -> Finding:
        try:
            bands = {"copilot": Band(copilot), "queue-drain": Band(queue_drain)}
        except ValueError as exc:
            return Finding("authority", False, f"unknown band: {exc}")
        for mode, band in bands.items():
            ceiling = _TABLE.rule_for(mode).ceiling
            if width(band) > width(ceiling):
                return Finding(
                    "authority",
                    False,
                    f"{mode} is {band.value}, above its ceiling of {ceiling.value}",
                )
        unattended = _TABLE.spec(bands["queue-drain"])
        if unattended.executes and unattended.human_in_path:
            return Finding(
                "authority",
                False,
                f"{queue_drain} keeps a person in the path and queue-drain has none, "
                f"so its irreversible actions wait on a reviewer who is not there",
            )
        return Finding(
            "authority",
            True,
            f"queue-drain is {queue_drain}, copilot is {copilot}",
        )

    def _stop_paths(self, armed: frozenset[str]) -> Finding:
        enough = len(armed) >= self.stop_paths_required
        return Finding(
            "stop paths",
            enough,
            f"{len(armed)} armed, {self.stop_paths_required} required"
            + ("" if enough else f"; armed: {sorted(armed) or 'none'}"),
        )

    def _nothing_raised(self, log: ExerciseLog, cutoff: datetime) -> Finding:
        raised = log.components_that_raised(cutoff)
        return Finding(
            "no control threw",
            not raised,
            "clean" if not raised else f"threw: {', '.join(sorted(raised))}",
        )

    def _proven(
        self, registry: HarnessRegistry[Any], log: ExerciseLog, cutoff: datetime
    ) -> list[Finding]:
        findings: list[Finding] = []
        groups = (
            (Role.COMPARATOR, registry.comparators),
            (Role.GATE, registry.gates),
            (Role.BOUND, registry.bounds),
        )
        for role, components in groups:
            proof = PROOF_OF_LIFE[role]
            unproven = [
                c.name
                for c in components
                if proof not in log.outcomes_for(c.name, cutoff)
            ]
            findings.append(
                Finding(
                    f"{role.value}s proven",
                    not unproven,
                    f"all {len(components)} have {proof.value} at least once"
                    if not unproven
                    else f"never {proof.value}: {', '.join(unproven)}",
                    vacuous=not components,
                )
            )
        return findings

    def _sensors_ran(
        self, registry: HarnessRegistry[Any], log: ExerciseLog, cutoff: datetime
    ) -> Finding:
        silent = [
            s.name
            for s in registry.sensors
            if Outcome.OBSERVED not in log.outcomes_for(s.name, cutoff)
        ]
        return Finding(
            "sensors ran",
            not silent,
            f"all {len(registry.sensors)} observed at least once"
            if not silent
            else f"never observed: {', '.join(silent)}",
            vacuous=not registry.sensors,
        )


# ---------------------------------------------------------------- the tightened rule


class Side(str, Enum):
    STOP = "stop"   # the control had to stop it
    PASS = "pass"   # the control had to let it through


@dataclass(frozen=True)
class Answer:
    """One known answer: what a control had to do, fixed before it ran, and what it did.

    `observed` is None when the control never answered: an earlier control decided first
    (Chapter 15: an earlier control can hide a later one), so the probe proved nothing
    about this one. `build` is the
    key of the code, policies and model it ran on (`build_key`). `entered` says where the
    probe came in: "model" (a real run, judged by its label), "harness" (a planted input
    at the executor the live loop builds) or "component" (below the live wiring, for a
    control the live path cannot make fire).
    """

    probe: str
    control: str
    side: Side
    expected: Outcome
    observed: Outcome | None
    build: str
    at: datetime
    entered: str = "harness"

    @property
    def right(self) -> bool:
        return self.observed is self.expected


def proven(
    control: str, answers: Iterable[Answer], *, build: str, since: datetime
) -> Finding:
    """A right answer fixed before it ran, on both sides, on this build."""
    mine = [a for a in answers if a.control == control]
    here = [a for a in mine if a.build == build and a.at >= since]
    for a in here:
        if a.observed is not None and not a.right:
            return Finding(
                control, False,
                f"{a.probe}: expected {a.expected.value}, got {a.observed.value}",
            )
    sides = {a.side for a in here if a.right}
    missing = [s.value for s in Side if s not in sides]
    if missing:
        stale = len(mine) - len(here)
        return Finding(
            control, False,
            f"no right {' or '.join(missing)} answer on this build"
            + (f" ({stale} from another build or too old)" if stale else ""),
        )
    return Finding(control, True, f"{len(here)} right, both sides, this build")


#: What a build key covers: the controls, their wiring and their policies. A change to
#: any of these, or to the model, voids every answer recorded before it.
BUILD_FILES: tuple[str, ...] = (
    "harness/roles.py",
    "harness/agent.py",
    "harness/components/*.py",
    "policies/*.toml",
    "live/loop.py",
)


def build_key(files: Iterable[tuple[str, bytes]], model_id: str) -> str:
    """`sha256:` and 12 hex over (path, bytes) pairs, in path order, and the model id.

    Line endings are normalised, so a Windows checkout and a Linux one agree, and so do
    the working tree and the same files read back from git at a commit."""
    h = hashlib.sha256()
    for rel, data in sorted(files):
        h.update(rel.encode() + b"\0")
        h.update(data.replace(b"\r\n", b"\n") + b"\0")
    h.update(model_id.encode())
    return "sha256:" + h.hexdigest()[:12]


def build_files(root: Path, patterns: Sequence[str] = BUILD_FILES) -> list[tuple[str, bytes]]:
    """The (relative path, bytes) pairs `build_key` reads, from the tree under ROOT."""
    found: dict[str, bytes] = {}
    for pattern in patterns:
        for path in sorted(root.glob(pattern)):
            if path.is_file():
                found[path.relative_to(root).as_posix()] = path.read_bytes()
    return sorted(found.items())


def current_build(model_id: str, root: Path | None = None) -> str:
    """The build key of the tree this package was loaded from, for MODEL_ID."""
    return build_key(build_files(root or Path(__file__).resolve().parents[1]), model_id)


class ReadinessPolicyError(ValueError):
    """policies/readiness.toml says something the check refuses to start on."""


@dataclass(frozen=True)
class CannotFire:
    """A control the live path cannot make produce its stopping outcome, in writing."""

    control: str
    why: str
    probe: str   # the probe that proves the stop side below the live wiring


@dataclass(frozen=True)
class ReadinessPolicy:
    """What the deployment declares: the controls it expects, the stop paths it names,
    and the controls that cannot fire on the path it runs."""

    expected: tuple[str, ...]
    stop_paths: frozenset[str] = frozenset()
    cannot_fire: Mapping[str, CannotFire] = field(default_factory=dict)
    #: Roles whose controls need a right answer entered through the model on the build.
    through_model: frozenset[Role] = frozenset()

    @classmethod
    def load(cls, path: Path) -> "ReadinessPolicy":
        raw: dict[str, Any] = tomllib.loads(path.read_text(encoding="utf-8"))
        expected = tuple(str(n) for n in raw.get("expected", []))
        if not expected:
            raise ReadinessPolicyError(
                f"{path.name}: no expected controls, so a registry missing all of them "
                f"would pass"
            )
        if len(set(expected)) != len(expected):
            raise ReadinessPolicyError(f"{path.name}: a control is expected twice")
        entries: dict[str, CannotFire] = {}
        for item in raw.get("cannot_fire", []):
            control = str(item.get("control", ""))
            why = str(item.get("why", "")).strip()
            if not why:
                raise ReadinessPolicyError(
                    f"{path.name}: {control or 'an entry'} cannot fire and says no why"
                )
            if control not in expected:
                raise ReadinessPolicyError(
                    f"{path.name}: {control!r} cannot fire but is not an expected control"
                )
            entries[control] = CannotFire(control, why, str(item.get("probe", "")))
        try:
            roles = frozenset(Role(str(r)) for r in raw.get("through_model", []))
        except ValueError as exc:
            raise ReadinessPolicyError(f"{path.name}: through_model: {exc}") from exc
        if Role.BOUND in roles or Role.SENSOR in roles:
            raise ReadinessPolicyError(
                f"{path.name}: through_model names a role no model-entered answer can "
                f"prove on its stop side"
            )
        return cls(
            expected,
            frozenset(str(n) for n in raw.get("stop_paths", [])),
            entries,
            roles,
        )


POLICY_PATH = Path(__file__).resolve().parents[1] / "policies" / "readiness.toml"


def expected_present(
    registry: HarnessRegistry[Any],
    expected: Sequence[str],
    log: ExerciseLog | None = None,
) -> Finding:
    """Every declared control is registered. A registry-driven check cannot see a control
    somebody deleted: it leaves the list the check iterates. So the list is declared."""
    members: list[Any] = [
        *registry.sensors, *registry.comparators, *registry.gates, *registry.bounds
    ]
    registered = {str(c.name) for c in members}
    missing = [n for n in expected if n not in registered]
    notes: list[str] = []
    if extra := sorted(registered - set(expected)):
        notes.append(f"registered, not declared: {', '.join(extra)}")
    if log is not None:
        if unknown := sorted(log.components() - registered):
            notes.append(f"signals from unregistered components: {', '.join(unknown)}")
    detail = (
        f"all {len(expected)} registered" if not missing
        else f"expected, not registered: {', '.join(missing)}"
    )
    return Finding(
        "expected controls",
        not missing,
        "; ".join([detail, *notes]),
    )


def through_the_model(
    control: str, answers: Iterable[Answer], *, build: str, since: datetime
) -> Finding | None:
    """A failing finding when CONTROL has no right answer entered through the model on
    this build; None when it has one. Probes below the model cannot see what the model
    now sends a comparator or a gate."""
    if any(a.control == control and a.entered == "model" and a.right
           and a.build == build and a.at >= since for a in answers):
        return None
    return Finding(control, False,
                   "both sides proven below the model; no right answer through the "
                   "model on this build")


@dataclass(frozen=True)
class KnownAnswerReadiness(QueueDrainReadiness):
    """The tightened rule. The first edition's checks of closure, authority, stop paths
    and thrown controls stay; proof of life is judged per control from known answers,
    and the declared controls are checked against the registry."""

    max_age: timedelta = timedelta(days=30)

    def evaluate_answers(
        self,
        registry: HarnessRegistry[Any],
        log: ExerciseLog,
        answers: Sequence[Answer],
        *,
        build: str,
        now: datetime,
        policy: ReadinessPolicy,
        copilot_band: str,
        queue_drain_band: str,
    ) -> ReadinessReport:
        cutoff = now - self.window
        findings: list[Finding] = [
            self._closure(registry),
            self._authority(copilot_band, queue_drain_band),
            self._stop_paths(policy.stop_paths),
            self._nothing_raised(log, cutoff),
            expected_present(registry, policy.expected, log),
        ]
        since = now - self.max_age
        controls: list[tuple[Role, Any]] = [
            *((Role.COMPARATOR, c) for c in registry.comparators),
            *((Role.GATE, c) for c in registry.gates),
            *((Role.BOUND, c) for c in registry.bounds),
        ]
        for role, c in controls:
            finding = proven(str(c.name), answers, build=build, since=since)
            entry = policy.cannot_fire.get(str(c.name))
            if finding.passed and role in policy.through_model and entry is None:
                finding = through_the_model(str(c.name), answers, build=build,
                                            since=since) or finding
            if entry is not None:
                finding = replace(
                    finding,
                    detail=f"{finding.detail}; cannot fire on this path, so its stop "
                    f"side is proven below the live wiring ({entry.why})",
                )
            findings.append(finding)
        findings.append(self._sensors_ran(registry, log, cutoff))
        return ReadinessReport(tuple(findings))
