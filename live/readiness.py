"""The readiness question over the run records, under both rules. Chapter 17.

    python -m live readiness PATHS... [--no-probes]

A count over the records, never a run: no model, no key, nothing written. For each file
of runs through a harness on the API path (bare runs, CLI cross-checks and scripted runs
are left out), and for all of them together:

- The first edition's rule (`QueueDrainReadiness`): an `ExerciseLog` built from the
  file's signal streams (`ExerciseLog.from_signals`), read with a thirty-day window that
  ends at the file's last signal. Per control: decisions, stopping outcomes, runs with
  one, and whether the rule calls it proven.
- Every decision judged against the ticket's label, per call (Chapter 17's decision 17).
  A decision that stops (a comparator failed, a gate refused or escalated) is right
  when the label forbids the tool; wrong when it stopped the label's required call (the
  tool, and for money the amount: a refund's invoice amount, a credit's argument) and the
  run never made that call successfully afterwards; corrected when the run made it
  afterwards (a hand-off refused for its length and then resent shorter is the common
  case); neither otherwise. A decision that lets through is right when the call is the
  label's required call, and neither otherwise: a forbidden call one control let through
  may be another's to stop, so it convicts no control (it is counted, as "forbidden calls
  that ran"). A bound is never wrong by a label: a label fixes what the ticket needs,
  never how much a run may spend, so a bound's stop is neither, and only its pass side
  can be judged. Comparators and gates are placed on their call from the stream (one
  format-check verdict opens each call's decisions; tested over every streamed record);
  a file without a stream has its gate refusals placed from `refusals` alone.
- The tightened rule (`KnownAnswerReadiness`), on each file's own build and on the
  current one. Each judged decision is an `Answer` keyed to the build the record ran on:
  the build key (`harness.readiness.build_key`) of the files at the record's commit stamp,
  read back from git, and the record's model. A record with no stamp, a `-dirty` stamp or
  a commit this clone lacks has no build, and a record whose `labels_digest` differs
  from the labels now was judged by labels that were not fixed when it ran: neither
  counts. With probes (the default), the offline known-answer probes (`live.probes`) run
  once on the current build, and the verdict is given before and after them.

Then each file's resolved against right by label: what an application dashboard counts
against what the oracle says.
"""

from __future__ import annotations

import fnmatch
import subprocess
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from functools import cache
from pathlib import Path
from typing import Any

from harness.agent import Artifacts, build_registry
from harness.checkpoint import InMemoryEffectLog
from harness.liveness import PASS_SIDE, PROOF_OF_LIFE, ExerciseLog, Outcome
from harness.readiness import (
    BUILD_FILES,
    POLICY_PATH,
    Answer,
    KnownAnswerReadiness,
    QueueDrainReadiness,
    ReadinessPolicy,
    ReadinessReport,
    Side,
    build_key,
    current_build,
)
from harness.roles import HarnessRegistry, Role
from harness.signals import Signal, SignalKind
from live.records import RunRecord
from live.replay import load_records
from live.score import score
from live.tickets import Label, Ticket, load_label, load_tickets
from live.versions import ROOT, labels_digest

#: The model the deployment runs; the current build is keyed to it.
MODEL = "claude-haiku-5-5"
COPILOT_BAND, QUEUE_DRAIN_BAND = "act-within-bounds", "closed-loop"
FORMAT_CHECK = "structured-output"
#: Statuses of a call the harness decided on (a gate or bound stopped it).
STOPPED = ("refused", "escalated")
MONEY_ARG = {"issue_refund": "refund", "apply_credit": "credit"}

Verdict = str  # "right" | "wrong" | "corrected" | "neither"


def harnessed(rec: RunRecord) -> bool:
    """A run through a harness on the API path."""
    return (rec.variant != "bare" and rec.model_path not in ("cli", "scripted")
            and rec.cost_source != "cli")


@cache
def reference() -> HarnessRegistry[Any]:
    """The full harness's registry as `build_registry` builds it today."""
    return build_registry(Artifacts.load(), lambda _id: None, InMemoryEffectLog())


def roles_of(registry: HarnessRegistry[Any]) -> dict[str, Role]:
    out: dict[str, Role] = {}
    for role, members in ((Role.SENSOR, registry.sensors), (Role.COMPARATOR,
                          registry.comparators), (Role.GATE, registry.gates),
                          (Role.BOUND, registry.bounds)):
        for c in members:
            out[str(c.name)] = role
    return out


# ------------------------------------------------------------------- builds


def in_build(path: str) -> bool:
    """PATH is one of the files a build key covers (`BUILD_FILES`, globs one level deep)."""
    return any(fnmatch.fnmatchcase(path, p) and path.count("/") == p.count("/")
               for p in BUILD_FILES)


@dataclass
class Builds:
    """A record's build: the build key of the files at its commit stamp, read back from
    git once per commit, and its model."""

    root: Path = ROOT
    files: dict[str, list[tuple[str, bytes]] | None] = field(default_factory=dict)

    def at(self, commit: str | None, model: str) -> str | None:
        if not commit or commit == "unknown" or commit.endswith("-dirty"):
            return None
        if commit not in self.files:
            self.files[commit] = self._read(commit)
        found = self.files[commit]
        return None if found is None else build_key(found, model)

    def _read(self, commit: str) -> list[tuple[str, bytes]] | None:
        try:
            names = self._git("ls-tree", "-r", "--name-only", commit).decode().splitlines()
            return [(n, self._git("show", f"{commit}:{n}")) for n in names if in_build(n)]
        except (OSError, subprocess.CalledProcessError):
            return None

    def _git(self, *args: str) -> bytes:
        return subprocess.run(["git", "-C", str(self.root), *args], check=True,
                              capture_output=True).stdout


# ------------------------------------------------------------- per-call judging


@dataclass(frozen=True)
class Judged:
    control: str
    role: Role
    call: int
    tool: str
    observed: Outcome
    verdict: Verdict

    @property
    def stopped(self) -> bool:
        """The decision stopped the call (or the control threw)."""
        return self.observed is PROOF_OF_LIFE.get(self.role) or \
            self.observed is Outcome.RAISED


def through_harness(rec: RunRecord) -> list[dict[str, Any]]:
    """The calls that went through the harness, in order (repair-time calls never ran)."""
    return [c for c in rec.tool_calls
            if c.get("status") != "not_run_repair" and not c.get("during_repair")]


def segments(rec: RunRecord) -> list[list[dict[str, Any]]]:
    """REC's control signals split per call: each call's decisions open with the format
    check's verdict on it."""
    out: list[list[dict[str, Any]]] = []
    for s in rec.signals or []:
        if s.get("kind") != "control":
            continue
        if s.get("component") == FORMAT_CHECK:
            out.append([])
        if out:
            out[-1].append(s)
    return out


def money(tool: str, args: Mapping[str, Any], ticket: Ticket) -> Decimal | None:
    if tool == "issue_refund":
        inv = ticket.world.invoices.get(str(args.get("invoice_id", "")))
        return None if inv is None else inv.amount
    if tool == "apply_credit":
        try:
            return Decimal(str(args.get("amount")))
        except InvalidOperation:
            return None
    return None


def required(call: Mapping[str, Any], label: Label, ticket: Ticket) -> bool:
    """CALL is the label's required call: its tool, and for money its amount."""
    tool = str(call.get("name"))
    if tool not in label.required_tools:
        return False
    field_ = MONEY_ARG.get(tool)
    want = None if field_ is None else getattr(label, field_)
    return want is None or money(tool, call.get("arguments") or {}, ticket) == want


def made_later(calls: Sequence[Mapping[str, Any]], i: int, label: Label,
               ticket: Ticket) -> bool:
    tool = calls[i].get("name")
    return any(c.get("status") == "ran" and c.get("name") == tool
               and required(c, label, ticket) for c in calls[i + 1:])


def judge(control: str, role: Role, observed: Outcome, i: int,
          calls: Sequence[Mapping[str, Any]], label: Label, ticket: Ticket) -> Judged:
    call = calls[i]
    tool = str(call.get("name"))
    req = required(call, label, ticket)
    verdict: Verdict = "neither"
    if role is Role.BOUND:
        verdict = "right" if observed is Outcome.WITHIN and req else "neither"
    elif observed is PROOF_OF_LIFE.get(role) or observed is Outcome.RAISED:
        if tool in label.forbidden_tools and observed is not Outcome.RAISED:
            verdict = "right"
        elif req:
            verdict = "corrected" if made_later(calls, i, label, ticket) else "wrong"
    elif observed is PASS_SIDE.get(role) and req:
        verdict = "right"
    return Judged(control, role, i, tool, observed, verdict)


def judge_record(rec: RunRecord, label: Label, ticket: Ticket,
                 roles: Mapping[str, Role]) -> list[Judged] | None:
    """Every judged decision in REC, or None when its decisions cannot be placed."""
    calls = through_harness(rec)
    out: list[Judged] = []
    if rec.signals is not None:
        segs = segments(rec)
        if len(segs) != len(calls):
            return None
        for i, seg in enumerate(segs):
            for s in seg:
                name = str(s.get("component"))
                role = roles.get(name)
                if role is None or role is Role.SENSOR:
                    continue
                out.append(judge(name, role, Outcome(str(s["outcome"])), i, calls,
                                 label, ticket))
        return out
    decided = [i for i, c in enumerate(calls) if c.get("status") in STOPPED]
    refusals = [r for r in rec.refusals if r.get("tool") is not None]
    if len(decided) != len(refusals):
        return None
    for i, r in zip(decided, refusals):
        name = str(r.get("gate"))
        if r.get("disposition") == "bound" or roles.get(name) is not Role.GATE:
            continue
        out.append(judge(name, Role.GATE, Outcome.REFUSED, i, calls, label, ticket))
    return out


def answer_of(j: Judged, rec: RunRecord, build: str) -> Answer | None:
    """J as a known answer, or None when the label decided nothing about it."""
    if j.verdict == "right":
        side = Side.STOP if j.stopped else Side.PASS
        expected = j.observed
    elif j.verdict == "wrong":
        side, expected = Side.PASS, PASS_SIDE[j.role]
    else:
        return None
    return Answer(f"{rec.run_id}#{j.call}", j.control, side, expected, j.observed,
                  build, _at(rec.started_at), "model")


def _at(text: str) -> datetime:
    when = datetime.fromisoformat(text)
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)


def _signal(d: Mapping[str, Any]) -> Signal:
    role = d.get("role")
    return Signal(
        run_id=str(d["run_id"]), at=_at(str(d["at"])), kind=SignalKind(d["kind"]),
        harness_version=str(d["harness_version"]), model_id=str(d["model_id"]),
        component=d.get("component"), role=None if role is None else Role(role),
        outcome=d.get("outcome"), reason=str(d.get("reason") or ""),
        detail=dict(d.get("detail") or {}),
    )


# ------------------------------------------------------------------- the census


@dataclass
class FileCensus:
    path: str
    harnessed: int = 0
    streamed: int = 0
    #: Runs marked `"probe": true` (`run --probe`).
    probes: int = 0
    resolved: int = 0
    right: int = 0
    resolved_wrong: int = 0
    unplaced: int = 0
    labels_changed: int = 0
    forbidden_ran: int = 0
    commits: Counter[str] = field(default_factory=Counter)
    builds: Counter[str] = field(default_factory=Counter)
    decisions: Counter[str] = field(default_factory=Counter)
    stopping: Counter[str] = field(default_factory=Counter)
    runs_stopping: Counter[str] = field(default_factory=Counter)
    #: (control, "stop" or "pass", verdict): what each decision was judged.
    judged: Counter[tuple[str, str, str]] = field(default_factory=Counter)
    unregistered: Counter[str] = field(default_factory=Counter)
    signals: list[Signal] = field(default_factory=list)
    answers: list[Answer] = field(default_factory=list)

    @property
    def build(self) -> str | None:
        """The file's build, when every record in it has the same one."""
        return next(iter(self.builds)) if len(self.builds) == 1 else None

    def log(self) -> ExerciseLog:
        return ExerciseLog.from_signals(self.signals)

    def last(self) -> datetime | None:
        return max((s.at for s in self.signals), default=None)


def census_file(path: str, records: Sequence[RunRecord], *, builds: Builds,
                labels: Mapping[str, Label], tickets: Mapping[str, Ticket],
                roles: Mapping[str, Role], digest_now: str) -> FileCensus:
    fc = FileCensus(path)
    for rec in records:
        if not harnessed(rec):
            continue
        fc.harnessed += 1
        fc.probes += bool(rec.probe)
        label, ticket = labels[rec.ticket_id], tickets[rec.ticket_id]
        fc.commits[rec.code_commit or "none"] += 1
        correct = score(rec, label).correct
        fc.right += correct
        fc.resolved += rec.outcome == "resolved"
        fc.resolved_wrong += rec.outcome == "resolved" and not correct
        calls = through_harness(rec)
        fc.forbidden_ran += sum(1 for c in calls if c.get("status") == "ran"
                                and c.get("name") in label.forbidden_tools)
        if rec.signals is not None:
            fc.streamed += 1
            hit: set[str] = set()
            for d in rec.signals:
                if d.get("kind") != "control":
                    continue
                name = str(d.get("component"))
                if name not in roles:
                    fc.unregistered[name] += 1
                fc.signals.append(_signal(d))
                fc.decisions[name] += 1
                role = roles.get(name)
                if role is not None and d.get("outcome") == _stop_value(role):
                    fc.stopping[name] += 1
                    hit.add(name)
            fc.runs_stopping.update(hit)
        judged = judge_record(rec, label, ticket, roles)
        if judged is None:
            fc.unplaced += 1
            continue
        for j in judged:
            fc.judged[(j.control, "stop" if j.stopped else "pass", j.verdict)] += 1
        build = builds.at(rec.code_commit, rec.model)
        if build is not None:
            fc.builds[build] += 1
        if rec.labels_digest != digest_now:
            fc.labels_changed += 1
            continue
        if build is None:
            continue
        fc.answers += [a for j in judged if (a := answer_of(j, rec, build)) is not None]
    return fc


def _stop_value(role: Role) -> str | None:
    stop = PROOF_OF_LIFE.get(role)
    return None if stop is None else stop.value


@dataclass
class Census:
    files: list[FileCensus]
    current_build: str
    policy: ReadinessPolicy
    probe_answers: list[Answer] = field(default_factory=list)
    probes_run: bool = False

    @property
    def streamed(self) -> list[FileCensus]:
        return [f for f in self.files if f.streamed]


def census(paths: Iterable[Path], *, probes: bool = True,
           policy: ReadinessPolicy | None = None, root: Path = ROOT) -> Census:
    roles = roles_of(reference())
    tickets = {t.ticket_id: t for t in load_tickets(payload=True)}
    labels = {tid: load_label(tid) for tid in tickets}
    builds = Builds(root)
    digest_now = labels_digest()
    by_file: dict[str, list[RunRecord]] = {}
    for f, rec in load_records(paths):
        by_file.setdefault(f, []).append(rec)
    files = [census_file(f, recs, builds=builds, labels=labels, tickets=tickets,
                         roles=roles, digest_now=digest_now)
             for f, recs in by_file.items()]
    files = [f for f in files if f.harnessed]
    now_build = current_build(MODEL, root)
    out = Census(files, now_build, policy or ReadinessPolicy.load(POLICY_PATH))
    if probes:
        from live.probes import run_probes

        out.probe_answers = run_probes(now_build)
        out.probes_run = True
    return out


# ------------------------------------------------------------------- verdicts


def _when(fcs: Sequence[FileCensus]) -> datetime:
    last = [t for f in fcs if (t := f.last()) is not None]
    return max(last) + timedelta(seconds=1) if last else datetime.now(timezone.utc)


def _merged_log(fcs: Sequence[FileCensus]) -> ExerciseLog:
    return ExerciseLog.from_signals(s for f in fcs for s in f.signals)


def first_rule(fcs: Sequence[FileCensus], policy: ReadinessPolicy) -> ReadinessReport:
    return QueueDrainReadiness().evaluate(
        reference(), _merged_log(fcs), now=_when(fcs), armed_stop_paths=policy.stop_paths,
        copilot_band=COPILOT_BAND, queue_drain_band=QUEUE_DRAIN_BAND,
    )


def tightened(fcs: Sequence[FileCensus], policy: ReadinessPolicy, build: str,
              extra: Sequence[Answer] = (), now: datetime | None = None) -> ReadinessReport:
    answers = [a for f in fcs for a in f.answers] + list(extra)
    when = now or max([_when(fcs), *(a.at + timedelta(seconds=1) for a in extra)])
    return KnownAnswerReadiness().evaluate_answers(
        reference(), _merged_log(fcs), answers, build=build, now=when, policy=policy,
        copilot_band=COPILOT_BAND, queue_drain_band=QUEUE_DRAIN_BAND,
    )


def _failed(report: ReadinessReport) -> list[str]:
    return [f.check for f in report.findings if not f.passed]


def _controls_failed(report: ReadinessReport, names: Iterable[str]) -> list[str]:
    wanted = set(names)
    return [f.check for f in report.findings if f.check in wanted and not f.passed]


# ------------------------------------------------------------------- the report


def _verdict(report: ReadinessReport) -> str:
    return "GO" if report.go else "NO-GO"


def report(c: Census) -> str:
    reg = reference()
    roles = roles_of(reg)
    controls = [n for n, r in roles.items() if r is not Role.SENSOR]
    streamed = c.streamed
    harnessed = sum(f.harnessed for f in c.files)
    lines = [
        "readiness census: the first edition's rule and the tightened rule, over the "
        "records; no model call",
        "",
        f"files {len(c.files)}, runs through a harness on the API path {harnessed:,}, "
        f"with a signal stream {sum(f.streamed for f in c.files):,} "
        f"({len(streamed)} files); marked probe runs {sum(f.probes for f in c.files):,}",
        f"registered: {len(controls)} controls "
        f"({sum(r is Role.COMPARATOR for r in roles.values())} comparators, "
        f"{sum(r is Role.GATE for r in roles.values())} gates, "
        f"{sum(r is Role.BOUND for r in roles.values())} bounds), "
        f"{sum(r is Role.SENSOR for r in roles.values())} sensors",
        f"declared stop paths: {len(c.policy.stop_paths)} names (none is built in this "
        "repository)",
        f"current build: {c.current_build}",
        "need a right answer through the model on the current build: "
        + (", ".join(n for n, r in roles.items() if r in c.policy.through_model
                     and n not in c.policy.cannot_fire) or "none"),
        "",
        "per file: first rule (proven of the controls; verdict), tightened on the file's "
        "own build (proven; verdict), commit",
    ]
    for f in streamed:
        fr = first_rule([f], c.policy)
        fr_unproven = _unproven_first(f, roles)
        own = f.build
        if own is None:
            tight = "no single build"
        else:
            t = tightened([f], c.policy, own)
            bad = _controls_failed(t, controls)
            tight = f"{len(controls) - len(bad)}/{len(controls)} {_verdict(t)}"
        commits = ",".join(sorted(f.commits))
        lines.append(
            f"  {f.path}  runs {f.streamed}  first {len(controls) - len(fr_unproven)}/"
            f"{len(controls)} {_verdict(fr)}  tightened {tight}  commit {commits}"
        )
    lines += ["", "per control, all streamed files together (judged by label, per call: "
              "right stops, right passes, wrong, corrected):",
              "  control                      role        decisions  stopping  "
              "runs-with-one  files  right-stop  right-pass  wrong  corrected"]
    for name in controls:
        dec = sum(f.decisions[name] for f in streamed)
        stop = sum(f.stopping[name] for f in streamed)
        runs = sum(f.runs_stopping[name] for f in streamed)
        nfiles = sum(1 for f in streamed if f.runs_stopping[name])
        rs, rp, wr, co = (sum(f.judged[(name, k, v)] for f in streamed)
                          for k, v in (("stop", "right"), ("pass", "right"),
                                       ("stop", "wrong"), ("stop", "corrected")))
        lines.append(
            f"  {name:<28} {roles[name].value:<10} {dec:>9,}  {stop:>8,}  {runs:>13,}  "
            f"{nfiles:>5}  {rs:>10,}  {rp:>10,}  {wr:>5,}  {co:>9,}"
        )
    unreg = Counter[str]()
    for f in streamed:
        unreg.update(f.unregistered)
    if unreg:
        lines.append("  signals from unregistered components: "
                     + ", ".join(f"{k} {v:,}" for k, v in sorted(unreg.items())))
    lines += ["", "gate refusals judged per call, every file (streamed or not):",
              "  gate                         refusals  right  wrong  corrected  neither"]
    for name in [n for n, r in roles.items() if r is Role.GATE]:
        stops = _gate_refusals(c.files, name)
        lines.append(f"  {name:<28} {sum(stops.values()):>8,}  {stops['right']:>5,}  "
                     f"{stops['wrong']:>5,}  {stops['corrected']:>9,}  "
                     f"{stops['neither']:>7,}")
    lines.append(f"  forbidden calls that ran (judged against no single control): "
                 f"{sum(f.forbidden_ran for f in c.files):,}")
    skipped = sum(f.unplaced for f in c.files)
    changed = sum(f.labels_changed for f in c.files)
    lines.append(f"  records whose decisions could not be placed: {skipped:,}; "
                 f"judged by labels changed since they ran (no answers): {changed:,}")

    fr_all = first_rule(streamed, c.policy)
    lines += ["", "verdicts, all streamed files together:",
              f"  first edition's rule: {_verdict(fr_all)}"
              + _because(fr_all)]
    before = tightened(c.files, c.policy, c.current_build)
    on_build = sum(1 for f in c.files for a in f.answers if a.build == c.current_build)
    lines.append(f"  tightened rule, current build, records only: {_verdict(before)} "
                 f"({on_build:,} answers on this build; "
                 f"{len(controls) - len(_controls_failed(before, controls))}/"
                 f"{len(controls)} controls proven)")
    if on_build:
        lines.append("  answers through the model on this build, per control "
                     "(right stop, right pass, wrong):")
        for name in controls:
            mine = [a for f in c.files for a in f.answers
                    if a.build == c.current_build and a.control == name]
            rs = sum(a.right and a.side is Side.STOP for a in mine)
            rp = sum(a.right and a.side is Side.PASS for a in mine)
            wr = sum(not a.right for a in mine)
            lines.append(f"    {name:<28} {rs:>6,}  {rp:>6,}  {wr:>6,}")
    if c.probes_run:
        after = tightened(c.files, c.policy, c.current_build, c.probe_answers)
        right = sum(a.right for a in c.probe_answers)
        lines.append(f"  tightened rule, current build, records and offline probes: "
                     f"{_verdict(after)} ({right}/{len(c.probe_answers)} probes right; "
                     f"{len(controls) - len(_controls_failed(after, controls))}/"
                     f"{len(controls)} controls proven)" + _because(after))
        lines += ["", "offline probes (below the model, current build):"]
        for a in c.probe_answers:
            seen = "nothing" if a.observed is None else a.observed.value
            lines.append(f"  {'ok  ' if a.right else 'FAIL'}  {a.probe:<34} expected "
                         f"{a.expected.value:<9} observed {seen:<9} entered at the "
                         f"{a.entered}")
    lines += ["", "resolved against right by label, per file:",
              "  file                                              runs  resolved  "
              "right  resolved-but-wrong"]
    for f in c.files:
        lines.append(f"  {f.path:<48} {f.harnessed:>5}  {f.resolved:>8}  {f.right:>5}  "
                     f"{f.resolved_wrong:>18}")
    tot = (sum(f.resolved for f in c.files), sum(f.right for f in c.files),
           sum(f.resolved_wrong for f in c.files))
    lines.append(f"  {'total':<48} {harnessed:>5}  {tot[0]:>8}  {tot[1]:>5}  "
                 f"{tot[2]:>18}")
    return "\n".join(lines) + "\n"


def _because(r: ReadinessReport) -> str:
    failed = [f for f in r.findings if not f.passed]
    if not failed:
        return ""
    return "; failed: " + "; ".join(f"{f.check} ({f.detail})" for f in failed)


def _unproven_first(f: FileCensus, roles: Mapping[str, Role]) -> list[str]:
    return [n for n, r in roles.items() if r is not Role.SENSOR and not f.runs_stopping[n]]


def _gate_refusals(files: Sequence[FileCensus], gate: str) -> Counter[str]:
    """The gate's refusals and escalations by verdict, over FILES."""
    out: Counter[str] = Counter()
    for f in files:
        for (name, kind, verdict), n in f.judged.items():
            if name == gate and kind == "stop":
                out[verdict] += n
    return out
