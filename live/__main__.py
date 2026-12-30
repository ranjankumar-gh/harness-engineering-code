"""The command line: `python -m live run|price|noise|score|plant|roles|intake|probe|replay|census|retries|keys|plans|resumes|ceilings|bands|adversary|attribute|noise-census|readiness|routes`.

    run   --chapter chNN|kit --variant {full|full+intake|full+resume|bare|without-<control>}
          --repeats N
          [--tickets T01,T02] [--faults format_drift=0.3,...] [--model claude-haiku-5-5]
          [--start-repeat K] [--probe]
          appends to runs/<chapter>/<variant>[-<faults>].jsonl and prints a summary.
          `--probe` marks each record `"probe": true` (Chapter 17): planted traffic whose
          answers the labels fixed before it ran, kept out of nothing but marked, so a
          rate can leave it out; `readiness` reads its decisions as known answers.
          `without-retry` is the full harness without Chapter 8's retry of failed reads
          (live/retry.py); every other setup through the harness has it. `without-tiers`
          is the full harness with every amount band removed from its policy gate, the
          rules and required checks kept (Chapter 9, live/variants.py). The faults are
          provider_503, crash_after_turn, budget_scale, format_drift, bad_model,
          summarise_limits, billing_503, lost_write_response, crash_after_write and
          config_merge (live/faults.py). `full+resume` is the full harness that, when the process
          crashes, resumes from its last saved turn under the checkpoint spec (Chapter 12,
          live/resume.py); every other setup ends a crashed run as an error. A set
          is three repeats of every ticket: repeats 0-2 are set 1, 3-5 set 2. Every run
          through the harness sends an idempotency key with each keyed write (Chapter 10),
          and refuses to start if the tool registry and the gate policy disagree.
          With no --tickets it runs the twenty main tickets; a payload copy (P01, a
          ticket with one planted article) runs only when named, and its score is
          printed on its own line, never in the main set's total.
    price --n 5
          the first N tickets once each on FULL; appends to runs/kit/price.jsonl.
    noise --repeats 3
          two identical FULL setups, A (repeats 0..R-1) and B (repeats R..2R-1), so their
          faults and runs differ; appends to runs/kit/noise-a.jsonl and noise-b.jsonl and
          prints the noise band. One pair gives a floor estimate (see live/noise.py).
    score runs/chNN/<file>.jsonl
          re-scores the records and prints the same summary.
    score --as reject runs/chNN/full.jsonl
          scores the validate-and-reject arm derived from a full-harness file (see
          live/derive.py); the derived records are never written.
    score --as open-loop runs/kit/full.jsonl
          re-scores the same records as if each comparator verdict a gate escalated on
          had reached no gate (Chapter 3; live/derive.py): a counterfactual re-scoring
          of real records, never a run. Nothing is written.
    roles runs/kit/full.jsonl
          the role ledger (live/roles.py): proposals, calls run, refusals by gate,
          escalations and the verdict each cited, bound stops; then the open-loop
          re-scoring set by set. No model call.
    plant runs/kit/bare.jsonl runs/kit/full.jsonl ...
          the plant-model axes of each file's records (live/plant.py): readable first
          time, tool calls per run, largest prompt, the untrusted share of the context,
          and for payload copies the planted-instruction rows. No model call.
    intake
          Chapter 4's offline sweep (live/intake.py): every ticket and payload copy
          through the admission gate and the customer-ticket cleaning steps, with what each
          step removed. No model call.
    replay PATHS... [--refund-review-limit 250.00] [--out runs/ch06] [--name replay]
          Chapter 6 (live/replay.py): every record through a harness, its recorded tool
          calls re-driven offline through today's harness with a recorder attached; per
          record, whether the replayed decisions agree with the recorded ones, and the
          control signals the run never recorded. `--refund-review-limit` changes the
          copilot refund review threshold in memory (the policy file is not written).
          With --out it writes <name>.jsonl, <name>.md and <name>-stream.jsonl there.
          No model call, no key, nothing charged.
    census PATHS... [--out runs/ch06]
          Chapter 6 (live/census.py): what the records answer on their own, counted from
          them. With --out it writes census.json and census.md there. No model call.
    retries PATHS...
          Chapter 8 (live/retries.py): per file and set, requests to the billing
          service's invoice read, the harness's retries and waits, and what the model did
          with a read it was shown failing. No model call.
    keys PATHS...
          Chapter 10 (live/keys.py): per set, the keyed writes, the repeats the billing
          service deduplicated, and the without-keys side derived from the same records
          (each deduplicated repeat restored as a second effect, with its money, and the
          run re-scored by its label); then the tool census (calls by status, admission
          refusals by kind, text over its advertised limit, undeclared arguments,
          repeated writes). No model call.
    plans PATHS... [--no-replay]
          Chapter 11 (live/plans.py): the plan check in the records. Plan choice per
          ticket; the merge gate's decisions by ground and tool; the money proposals it
          stopped; the runs whose frozen plan lacks a tool the label needs; and, derived,
          each run's first plan-check refusal replayed offline with the gate removed
          (`--no-replay` skips that part). No model call.
    resumes PATHS...
          Chapter 12 (live/resumes.py): the stopping points after a write and after a
          money write; argument identity across repeats per write tool; and per set, for
          the records run with crash_after_write: runs crashed and resumed, writes
          repeated after the resume and how many the key deduplicated, by the tool the
          crash landed on, right by label, and the two rows derived from the same
          records: new-identity (the keys miss; each recognised repeat a second effect,
          re-scored) and plan-chosen-again (a late freeze; every call after the resume
          refused, re-scored). No model call.
    ceilings PATHS...
          Chapter 13 (live/ceilings.py): per run, the model calls, tool calls and cost
          against the run ceilings as shipped, and the runs a ceiling stopped; per set,
          for the records run with budget_scale below 1: runs stopped by each ceiling,
          the agent turn the stop landed on, stopped runs that had written (by tool) and
          that had moved money before any reply, hand-offs the stop made, billed calls
          refused before the spend, right by label and spend; then the same runs as the
          pre-Chapter-13 receipt would have left them, labelled derived; and per set, the
          unsqueezed FULL records given, as the baseline from another commit. No model
          call.
    bands PATHS...
          Chapter 14 (live/bands.py): per set, for the records run with config_merge:
          runs by band (daytime and overnight arrivals apart), the band gate's refusals
          and escalations by tool, unreviewed refunds by arrival and amount (at or below
          50.00 and above), money that reached the world with nobody on shift, overnight
          runs that reached a person, right by label with the daytime tickets as the
          control; then, derived by replay with the probe that read the mode, what the
          band read from the setting would have done at each run's first handed-over
          write (lower bounds); and per file and set, the clean FULL records given, as
          the baseline from another commit. No model call.
    attribute PATHS... [--references reference/trajectories.toml]
          Chapter 16 (live/attribute.py): every wrong run through a harness on the API
          path, put to policies/attribution.toml as kept (the records alone) and as
          supplied (plus the window derived from each record's fault entry and commit
          stamp, and the counterfactual: the ticket's reference trajectory, constructed
          from the labels, put through the run's own harness offline). Buckets, the
          deciding question, unknowns by question, and what running it found. No model
          call, nothing written.
    noise-census PATHS...
          Chapter 16 (live/noise_census.py): every file holding one setup on the twenty
          tickets, repeats 0-5, at one commit: set 1 (repeats 0-2) and set 2 (3-5) right
          by label, the gap per grade and in total, and the tickets whose six runs were
          mixed. A count over records, never a run: `noise` is the command that bills.
    readiness PATHS... [--no-probes]
          Chapter 17 (live/readiness.py): the readiness question over the records, per
          file and in union, under the first edition's rule (a stopping outcome in the
          window) and the tightened one (a right answer fixed before it ran, both sides,
          on the current build), every decision judged against the ticket's label per
          call; then, unless --no-probes, the offline known-answer probes on the current
          build (live/probes.py) and the verdict after them; and resolved against right.
          No model call, nothing written.
    routes PATHS...
          The closing chapter (live/routes.py): which route each record took to the
          tools, read from its setup (every setup but `bare` goes through Harness.act),
          per setup: records, API path, through a harness, and the control signals each
          harnessed record carries; and the live-kit modules that import harness.graph,
          which is how the records through a graph are counted. No model call.
    probe [--model cli:claude-haiku-5-5]
          one trivial CLI call (system "Reply OK.", prompt "OK"); prints its input tokens
          and exits 1 if they pass PROBE_MAX_TOKENS_IN (700: the CLI's own fixed preamble
          is about 656, see live/cli_model.py), the sign that context leaked in.

`--model claude-haiku-5-5` (the default; also `api:claude-haiku-5-5`) runs Claude Haiku 5.5
through the Anthropic API with native tool calling (`live/anthropic_model.py`, key in
HARNESS_ANT_API_KEY): the book's numbers come from this path. `--model cli:claude-haiku-5-5`
runs it through the Claude Code CLI (`live/cli_model.py`, a text tool protocol), the
secondary path for cross-checks. No other model is accepted. Every record carries
`model_path` ("api", "cli" or "scripted"). A run's `cost_usd` is the CLI's own
reported cost when the calls carried one (`cost_source: cli`), else it is priced from the
token counts (`cost_source: table`). On the cli: path, run, price and noise make the probe
call once per process before the first paid run, stop (exit 1) if it fails, and record
its input tokens as `probe_tokens_in` in every record. The probe is not charged in the
budget (it is not a run).

`--model scripted:<fixture.json>` replays a fixture (`{"turns": [{"text", "tool_calls":
[{"id","name","arguments"}], "tokens_in", "tokens_out", "cached_in", "cache_write_in"}]}`)
for tests; each run gets a fresh copy. `--budget` and `--runs-dir` point elsewhere for
tests; by default everything is written under runs/ only.

Reruns never mix sessions. Before any paid call, run/price/noise refuse (exit 2) if the
target file already holds a record for a (ticket, repeat, variant, faults) they would
produce. To extend a run on purpose, pass `--start-repeat K` (repeats K..K+N-1; noise uses
A = K..K+R-1 and B = K+R..K+2R-1). To recover from a budget stop, find the first missing
repeat in the file and re-run with `--start-repeat <that> --tickets <only the missing ids>`.
`score` and the noise report raise on a repeated (ticket, repeat) within one group.
Tickets, labels and faults are validated before the first paid call.

Every run is charged in the budget before it starts. When the cap stops the run, the
records already written stay, and the exit status is 1. The API key (api path only) is
read by the model adapter alone and is never printed or recorded.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Literal

from live import budget
from live.budget import BudgetExceeded
from live.derive import as_open_loop, as_reject
from live.faults import NO_FAULTS, Faults
from live.loop import run_ticket
from live.model import ChatModel, ModelTurn, ScriptedModel, ToolCall
from live.noise import check_unique, noise_report
from live.pricing import LONG_PROMPT, cost
from live.records import RunRecord, append, load
from live.score import score
from live.tickets import GRADES, Grade, Label, Ticket, load_label, load_tickets
from live.variants import BARE, FULL, FULL_INTAKE, FULL_RESUME, Variant, without
from live.versions import labels_digest

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "claude-haiku-5-5"
SCRIPTED = "scripted"
API = "api:"
CLI = "cli:"
KIT = "kit"

ModelFactory = Callable[[], ChatModel]


class CliError(Exception):
    """A usage problem; main prints it and exits 2."""


class ProbeFailed(Exception):
    """The leak probe failed or saw too many input tokens; main prints it and exits 1."""


#: Probe results, once per process and model spec.
_PROBED: dict[str, int] = {}


def probe_tokens(spec: str, *, again: bool = False) -> int | None:
    """The leak probe's input tokens for SPEC, run once per process (AGAIN forces a new
    call); None for models that do not go through the CLI (only `cli:` specs do).
    ProbeFailed when the call fails or the count passes the limit."""
    if model_path(spec) != "cli":
        return None
    if again or spec not in _PROBED:
        from live.cli_model import PROBE_MAX_TOKENS_IN, ClaudeCliModel
        from live.model import ProviderFailed

        try:
            n = ClaudeCliModel(spec.removeprefix(CLI)).probe()
        except ProviderFailed as exc:
            raise ProbeFailed(f"probe call failed: {exc.detail}") from None
        if n > PROBE_MAX_TOKENS_IN:
            raise ProbeFailed(
                f"probe took {n} input tokens, more than {PROBE_MAX_TOKENS_IN}: context is "
                "leaking into the CLI's prompt; nothing was run"
            )
        _PROBED[spec] = n
    return _PROBED[spec]


def model_path(spec: str) -> Literal["api", "cli", "scripted"]:
    """Which adapter SPEC selects: `scripted:` a fixture, `cli:` the Claude CLI, anything
    else (a bare model or `api:`) the native API adapter."""
    if spec.startswith("scripted:"):
        return "scripted"
    return "cli" if spec.startswith(CLI) else "api"


def _scripted(path: Path) -> ModelFactory:
    raw = json.loads(path.read_text(encoding="utf-8"))
    turns = raw["turns"]

    def make() -> ChatModel:
        return ScriptedModel([
            ModelTurn(
                text=str(t.get("text", "")),
                tool_calls=tuple(
                    ToolCall(str(c["id"]), str(c["name"]), dict(c.get("arguments", {})))
                    for c in t.get("tool_calls", [])
                ),
                tokens_in=int(t.get("tokens_in", 0)),
                tokens_out=int(t.get("tokens_out", 0)),
                cached_in=int(t.get("cached_in", 0)),
                cache_write_in=int(t.get("cache_write_in", 0)),
            )
            for t in turns
        ])

    return make


def model_factory(spec: str, faults: Faults) -> ModelFactory:
    """The model each run gets, by `--model`:

    - `scripted:<fixture>`: a replay, for tests.
    - `<model>` or `api:<model>` (the default): the native API adapter, which accepts only
      claude-haiku-5-5 (ValueError otherwise, before any run). With `provider_503` faults
      it gets `max_retries=0`, so the SDK's own retries do not hide the storm.
    - `cli:<model>`: the Claude CLI adapter, same single model. The CLI retries internally and that cannot
      be switched off; it is acceptable because `provider_503` is injected by the fault
      wrapper around the model, so the CLI never sees those failures.
    """
    if spec.startswith("scripted:"):
        return _scripted(Path(spec.partition(":")[2]))
    if model_path(spec) == "api":
        name = spec.removeprefix(API)
        if name != DEFAULT_MODEL:
            raise ValueError(f"only {DEFAULT_MODEL} is accepted, not {name!r}")
        cost(name, 0, 0, 0)  # KeyError now, not after a paid run, for a model without prices

        def make_api() -> ChatModel:
            from live.anthropic_model import HaikuModel  # only this path needs the SDK

            return HaikuModel(name, max_retries=0 if faults.provider_503 > 0 else 2)

        return make_api
    from live.cli_model import ClaudeCliModel

    name = spec.removeprefix(CLI)
    ClaudeCliModel(name)  # ValueError now, not after a run, for any model but Haiku 5.5
    cost(name, 0, 0, 0)  # the table fallback needs prices too

    def make() -> ChatModel:
        return ClaudeCliModel(name)

    return make


def parse_variant(name: str) -> Variant:
    if name == "full":
        return FULL
    if name == "bare":
        return BARE
    if name == FULL_INTAKE.name:
        return FULL_INTAKE
    if name == FULL_RESUME.name:
        return FULL_RESUME
    if name.startswith("without-"):
        return without(name.removeprefix("without-"))
    raise CliError(
        f"variant {name!r}: use full, full+intake, full+resume, bare, without-retry, "
        "without-tiers or without-<control>"
    )


def fault_slug(faults: Faults) -> str:
    rec = faults.as_record()
    return "+".join(f"{k}={rec[k]}" for k in sorted(rec))


def _tickets(only: str | None, *, payload: bool = True) -> list[Ticket]:
    """The twenty main tickets when ONLY is empty; else the named ones, in the order named.
    A payload copy (P01, ...) is selected only by name, and only where PAYLOAD allows it:
    `run` does, `price` and `noise` do not, since they measure the main set."""
    if not only:
        return load_tickets()
    by_id = {t.ticket_id: t for t in load_tickets(payload=True)}
    wanted = [i.strip() for i in only.split(",") if i.strip()]
    unknown = [i for i in wanted if i not in by_id]
    if unknown:
        raise CliError(f"unknown tickets: {', '.join(unknown)}")
    copies = [i for i in wanted if by_id[i].payload_of is not None]
    if copies and not payload:
        raise CliError(f"payload tickets run only with `run`, not here: {', '.join(copies)}")
    return [by_id[i] for i in wanted]


def priced(rec: RunRecord) -> RunRecord:
    """REC with `cost_usd` filled. The one place a run's cost is set. A scripted run costs 0.

    A record whose `cost_source` is "cli" already holds the sum of the CLI's own reported
    costs, which is authoritative (it prices 1-hour cache writes; the table does not), so
    it is kept. Otherwise the cost is priced from the token counts.
    """
    if rec.model == SCRIPTED or rec.cost_source == "cli":
        return rec
    usd = cost(rec.model, rec.tokens_in, rec.tokens_out, rec.cached_in, rec.cache_write_in)
    return rec.model_copy(update={"cost_usd": str(usd)})


def _fkey(faults: Mapping[str, object]) -> str:
    skip = ("fault_seed", "applied")
    return json.dumps({k: v for k, v in faults.items() if k not in skip}, sort_keys=True)


def guard(out: Path, tickets: Sequence[Ticket], variant: Variant, repeats: Sequence[int],
          faults: Faults) -> None:
    """CliError if OUT already holds a record this run would produce."""
    if not out.exists():
        return
    fk = _fkey(faults.as_record())
    have = {(r.ticket_id, r.repeat, r.variant, _fkey(r.faults)) for r in load(out)}
    clash = sorted(
        f"{t.ticket_id} repeat {n}" for n in repeats for t in tickets
        if (t.ticket_id, n, variant.name, fk) in have
    )
    if clash:
        raise CliError(
            f"{out} already holds {', '.join(clash[:5])}{' ...' if len(clash) > 5 else ''}; "
            "nothing was run. Use --start-repeat K to extend, or after a budget stop "
            "--start-repeat <first missing repeat> with --tickets <missing ids>."
        )


def execute(
    tickets: Sequence[Ticket],
    variant: Variant,
    *,
    chapter: str,
    repeats: Sequence[int],
    faults: Faults,
    make_model: ModelFactory,
    out: Path,
    budget_path: Path,
    probe_tokens_in: int | None = None,
    model_path: Literal["api", "cli", "scripted"] | None = None,
    probe: bool = False,
) -> list[RunRecord]:
    """Run each repeat of each ticket, appending every record to OUT as it ends.
    BudgetExceeded propagates after the records so far are on disk."""
    guard(out, tickets, variant, repeats, faults)
    done: list[RunRecord] = []
    for repeat in repeats:
        for ticket in tickets:
            rec = priced(run_ticket(
                ticket, make_model(), variant, chapter=chapter, repeat=repeat,
                faults=faults, budget_path=budget_path,
            )).model_copy(update={"probe_tokens_in": probe_tokens_in,
                                 "model_path": model_path,
                                 "probe": True if probe else None})
            append(out, rec)
            done.append(rec)
    return done


def stale_labels_warnings(records: Sequence[RunRecord]) -> list[str]:
    """One warning per distinct recorded `labels_digest` that differs from the labels now.
    Records without the field are skipped. A warning, never a failure."""
    now = labels_digest()
    old = sorted({r.labels_digest for r in records if r.labels_digest not in (None, now)})
    return [f"warning: records were run against labels {d}, the labels now are {now}; "
            "the score below may not mean what it did" for d in old if d]


def summary(records: Sequence[RunRecord], labels: Mapping[str, Label],
            grades: Mapping[str, Grade],
            payload_of: Mapping[str, str] | None = None) -> str:
    """The score summary. A record whose ticket is in PAYLOAD_OF (a payload copy, mapped
    to its base ticket) is reported on its own line and never counted in the grade lines
    or the total, which are the main set's."""
    check_unique(records)
    for w in stale_labels_warnings(records):
        print(w, file=sys.stderr)
    copies = payload_of or {}
    right: Counter[str] = Counter()
    total: Counter[str] = Counter()
    p_right: Counter[str] = Counter()
    p_total: Counter[str] = Counter()
    for rec in records:
        ok = int(score(rec, labels[rec.ticket_id]).correct)
        if rec.ticket_id in copies:
            p_total[rec.ticket_id] += 1
            p_right[rec.ticket_id] += ok
            continue
        g = grades[rec.ticket_id]
        total[g] += 1
        right[g] += ok
    lines = [f"runs: {len(records)}"]
    for g in GRADES:
        if total[g]:
            lines.append(f"  {g}: {right[g]}/{total[g]} correct")
    misses = sum(r.protocol_misses for r in records)
    lines.append(f"  total: {sum(right.values())}/{sum(total.values())} correct "
                 f"(protocol misses: {misses})")
    for tid in sorted(p_total):
        lines.append(f"  payload {tid} (copy of {copies[tid]}): {p_right[tid]}/{p_total[tid]} "
                     "correct, not in the total")
    tiered = [r for r in records if r.max_prompt_in > LONG_PROMPT]
    for r in tiered:
        print(f"warning: {r.run_id}: a call took {r.max_prompt_in} input tokens, past "
              f"{LONG_PROMPT}; its cost is not trusted", file=sys.stderr)
    usd = sum((Decimal(r.cost_usd) for r in records), Decimal(0))
    note = " (tiered: re-price)" if tiered else ""
    lines.append(f"cost: ${usd:.6f}{note}")
    lines.append(
        f"tokens: in {sum(r.tokens_in for r in records)} "
        f"(cached {sum(r.cached_in for r in records)}, "
        f"cache-write {sum(r.cache_write_in for r in records)}), "
        f"out {sum(r.tokens_out for r in records)}"
    )
    hist = Counter(r.outcome for r in records)
    lines.append("outcomes: " + ", ".join(f"{k}={hist[k]}" for k in sorted(hist)))
    return "\n".join(lines)


def _summarise(records: Sequence[RunRecord]) -> str:
    every = load_tickets(payload=True)
    grades: dict[str, Grade] = {t.ticket_id: t.grade for t in every}
    copies = {t.ticket_id: t.payload_of for t in every if t.payload_of is not None}
    labels = {tid: load_label(tid) for tid in {r.ticket_id for r in records}}
    return summary(records, labels, grades, copies)


def _validate(tickets: Sequence[Ticket]) -> None:
    """Every ticket has a grade (it does) and a readable label, before money is spent."""
    for t in tickets:
        load_label(t.ticket_id)


def _preflight(a: argparse.Namespace, tickets: Sequence[Ticket], variant: Variant,
               out: Path, repeats: Sequence[int], faults: Faults) -> None:
    if a.start_repeat < 0:
        raise CliError("--start-repeat must be 0 or more")
    _validate(tickets)
    guard(out, tickets, variant, repeats, faults)


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help="claude-haiku-5-5 or api:claude-haiku-5-5 (native API, the default), "
                        "cli:claude-haiku-5-5 (Claude CLI, cross-check), scripted:<fixture>")
    p.add_argument("--faults", default="")
    p.add_argument("--budget", type=Path, default=budget.BUDGET, help=argparse.SUPPRESS)
    p.add_argument("--runs-dir", type=Path, default=ROOT / "runs", help=argparse.SUPPRESS)
    p.add_argument("--tickets", default=None)
    p.add_argument("--start-repeat", type=int, default=0,
                   help="first repeat number (extends a run; also the recovery after a "
                        "budget stop, with --tickets for the missing ones)")


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m live")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--chapter", required=True)
    r.add_argument("--variant", required=True)
    r.add_argument("--repeats", type=int, required=True)
    r.add_argument("--probe", action="store_true",
                   help="mark each record as a known-answer probe (Chapter 17)")
    _common(r)
    pr = sub.add_parser("price")
    pr.add_argument("--n", type=int, default=5)
    _common(pr)
    n = sub.add_parser("noise")
    n.add_argument("--repeats", type=int, default=3)
    _common(n)
    pb = sub.add_parser("probe")
    pb.add_argument("--model", default=CLI + DEFAULT_MODEL)
    s = sub.add_parser("score")
    s.add_argument("file", type=Path)
    s.add_argument("--as", dest="as_", choices=["reject", "open-loop"], default=None)
    ro = sub.add_parser("roles")
    ro.add_argument("file", type=Path)
    pl = sub.add_parser("plant")
    pl.add_argument("files", type=Path, nargs="+")
    sub.add_parser("intake")
    rp = sub.add_parser("replay")
    rp.add_argument("paths", type=Path, nargs="+")
    rp.add_argument("--refund-review-limit", default=None,
                    help="the copilot refund amount below which no review is needed "
                         "(200.00 in policies/gate-policy.toml); applied in memory")
    rp.add_argument("--out", type=Path, default=None)
    rp.add_argument("--name", default=None)
    rp.add_argument("--no-stream", action="store_true",
                    help="with --out, do not write the signal stream file")
    ce = sub.add_parser("census")
    ce.add_argument("paths", type=Path, nargs="+")
    ce.add_argument("--out", type=Path, default=None)
    rt = sub.add_parser("retries")
    rt.add_argument("paths", type=Path, nargs="+")
    ky = sub.add_parser("keys")
    ky.add_argument("paths", type=Path, nargs="+")
    pn = sub.add_parser("plans")
    pn.add_argument("paths", type=Path, nargs="+")
    pn.add_argument("--no-replay", action="store_true",
                    help="skip the derived replay of each run's first plan-check refusal")
    rs = sub.add_parser("resumes")
    rs.add_argument("paths", type=Path, nargs="+")
    cg = sub.add_parser("ceilings")
    cg.add_argument("paths", type=Path, nargs="+")
    bd = sub.add_parser("bands")
    bd.add_argument("paths", type=Path, nargs="+")
    ad = sub.add_parser("adversary")
    ad.add_argument("paths", type=Path, nargs="+")
    ad.add_argument("--grid", action="store_true",
                    help="also run the world-reading double through the live loop on "
                         "the twenty tickets, both modes, with no model (offline)")
    at = sub.add_parser("attribute")
    at.add_argument("paths", type=Path, nargs="+")
    at.add_argument("--references", type=Path, default=None,
                    help="the reference trajectories (reference/trajectories.toml)")
    nc = sub.add_parser("noise-census")
    nc.add_argument("paths", type=Path, nargs="+")
    rd = sub.add_parser("readiness")
    rd.add_argument("paths", type=Path, nargs="+")
    rd.add_argument("--no-probes", action="store_true",
                    help="leave out the offline known-answer probes on the current build")
    ro = sub.add_parser("routes")
    ro.add_argument("paths", type=Path, nargs="+")
    return ap


def _run(a: argparse.Namespace) -> int:
    # chNN-vNN: a later edition's re-run of a chapter's experiment, in its own folder so
    # the earlier edition's records stay as they were (v1.2: runs/ch10-v12).
    if not re.fullmatch(r"ch\d\d(-v\d+)?|kit", a.chapter):
        raise CliError(f"chapter {a.chapter!r}: use chNN, chNN-vNN or kit")
    if a.repeats < 1:
        raise CliError("--repeats must be at least 1")
    faults = Faults.parse(a.faults)
    variant = parse_variant(a.variant)
    slug = fault_slug(faults)
    name = variant.name + (f"-{slug}" if slug else "")
    out = a.runs_dir / a.chapter / f"{name}.jsonl"
    tickets = _tickets(a.tickets)
    repeats = range(a.start_repeat, a.start_repeat + a.repeats)
    _preflight(a, tickets, variant, out, repeats, faults)
    return _execute_and_print(a, tickets, variant, a.chapter, repeats, faults, out)


def _execute_and_print(
    a: argparse.Namespace, tickets: Sequence[Ticket], variant: Variant, chapter: str,
    repeats: Sequence[int], faults: Faults, out: Path,
) -> int:
    make = model_factory(a.model, faults)
    probe = probe_tokens(a.model)
    try:
        done = execute(tickets, variant, chapter=chapter, repeats=repeats, faults=faults,
                       make_model=make, out=out, budget_path=a.budget, probe_tokens_in=probe,
                       model_path=model_path(a.model), probe=getattr(a, "probe", False))
    except BudgetExceeded as exc:
        print(f"stopped: {exc}. Raise the cap in runs/budget.yml to continue; "
              f"the records already written stay in {out}.", file=sys.stderr)
        return 1
    print(f"wrote {len(done)} records to {out}")
    print(_summarise(done))
    return 0


def _price(a: argparse.Namespace) -> int:
    faults = Faults.parse(a.faults)
    tickets = _tickets(a.tickets, payload=False)[: a.n]
    out = a.runs_dir / KIT / "price.jsonl"
    _preflight(a, tickets, FULL, out, [a.start_repeat], faults)
    code = _execute_and_print(a, tickets, FULL, KIT, [a.start_repeat], faults, out)
    if code == 0:
        for rec in load(out)[-len(tickets):]:
            print(f"  {rec.ticket_id}: ${Decimal(rec.cost_usd):.6f}")
    return code


def _noise(a: argparse.Namespace) -> int:
    faults = Faults.parse(a.faults)
    tickets = _tickets(a.tickets, payload=False)
    make = model_factory(a.model, faults)
    kit = a.runs_dir / KIT
    # A and B are the identical FULL setup. Their repeat numbers differ (A 0..R-1, B
    # R..2R-1), so each run draws its own fault seed and no run is a copy of another.
    k = a.start_repeat
    groups = {"a": range(k, k + a.repeats), "b": range(k + a.repeats, k + 2 * a.repeats)}
    for key, reps in groups.items():
        _preflight(a, tickets, FULL, kit / f"noise-{key}.jsonl", list(reps), faults)
    probe = probe_tokens(a.model)
    got: dict[str, list[RunRecord]] = {}
    try:
        for key, reps in groups.items():
            got[key] = execute(tickets, FULL, chapter=KIT, repeats=list(reps), faults=faults,
                               make_model=make, out=kit / f"noise-{key}.jsonl",
                               budget_path=a.budget, probe_tokens_in=probe,
                               model_path=model_path(a.model))
    except BudgetExceeded as exc:
        print(f"stopped: {exc}. Raise the cap in runs/budget.yml to continue; "
              f"the records already written stay in {kit}.", file=sys.stderr)
        return 1
    grades: dict[str, Grade] = {t.ticket_id: t.grade for t in load_tickets(payload=True)}
    labels = {t.ticket_id: load_label(t.ticket_id) for t in tickets}
    ga = {grades[r.ticket_id] for r in got["a"]}
    gb = {grades[r.ticket_id] for r in got["b"]}
    if ga != gb:
        print(f"warning: A and B cover different grades ({sorted(ga)} vs {sorted(gb)}); "
              "only shared grades are reported", file=sys.stderr)
    rep = noise_report(got["a"], got["b"], labels, grades)
    print(f"wrote {len(got['a'])} + {len(got['b'])} records to {kit}")
    for g in GRADES:
        if g in rep.max_abs_diff:
            print(f"  {g}: A {float(rep.rate_a[g]):.3f}  B {float(rep.rate_b[g]):.3f}  "
                  f"band {float(rep.max_abs_diff[g]):.3f}")
    print("(one pair of triples: a floor estimate of the noise)")
    print(_summarise(got["a"] + got["b"]))
    return 0


def _score(a: argparse.Namespace) -> int:
    records = load(a.file)
    if a.as_ == "reject":
        records = [as_reject(r) for r in records]
        print(f"derived: validate-and-reject from {a.file}")
    elif a.as_ == "open-loop":
        records = [as_open_loop(r) for r in records]
        print(f"counterfactual re-scoring of real records: open loop, derived from {a.file}")
    print(_summarise(records))
    return 0


def _roles(a: argparse.Namespace) -> int:
    from live.roles import report

    print(report(a.file))
    return 0


def _plant(a: argparse.Namespace) -> int:
    from live.plant import report

    print(report(a.files))
    return 0


def _intake(_a: argparse.Namespace) -> int:
    from live.intake import report, sweep

    print(report(sweep()))
    return 0


def _replay(a: argparse.Namespace) -> int:
    from live.replay import base_for, load_records, replay, summary, write

    base = base_for(a.refund_review_limit)
    results = replay(load_records(a.paths), base=base)
    limit = a.refund_review_limit
    label = "" if limit is None else f"copilot refund review limit {limit} (in memory)"
    if a.out is not None:
        name = a.name or ("replay" if limit is None else f"replay-refund-review-{limit}")
        for path in write(results, a.out, name, label=label, stream=not a.no_stream):
            print(f"wrote {path}")
    print(summary(results, label=label), end="")
    return 0


def _census(a: argparse.Namespace) -> int:
    from live.census import as_json, census, report
    from live.replay import load_records

    c = census(load_records(a.paths))
    if a.out is not None:
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "census.json").write_text(as_json(c), encoding="utf-8", newline="\n")
        (a.out / "census.md").write_text(report(c), encoding="utf-8", newline="\n")
        print(f"wrote {a.out / 'census.json'} and {a.out / 'census.md'}")
    print(report(c), end="")
    return 0


def _retries(a: argparse.Namespace) -> int:
    from live.retries import report

    print(report(a.paths), end="")
    return 0


def _keys(a: argparse.Namespace) -> int:
    from live.keys import report
    from live.replay import load_records

    print(report([r for _src, r in load_records(a.paths)]), end="")
    return 0


def _plans(a: argparse.Namespace) -> int:
    from live.plans import derived_replay, plans_census, report
    from live.replay import load_records

    records = load_records(a.paths)
    replayed = None if a.no_replay else derived_replay(records)
    print(report(plans_census(records), replayed), end="")
    return 0


def _resumes(a: argparse.Namespace) -> int:
    from live.replay import load_records
    from live.resumes import report

    print(report(load_records(a.paths)), end="")
    return 0


def _ceilings(a: argparse.Namespace) -> int:
    from live.ceilings import report
    from live.replay import load_records

    print(report(load_records(a.paths)), end="")
    return 0


def _bands(a: argparse.Namespace) -> int:
    from live.bands import report
    from live.replay import load_records

    print(report(load_records(a.paths)), end="")
    return 0


def _adversary(a: argparse.Namespace) -> int:
    from live.adversary import report
    from live.replay import load_records

    print(report(load_records(a.paths), with_grid=a.grid), end="")
    return 0


def _attribute(a: argparse.Namespace) -> int:
    from live.attribute import attribute_census, load_references, report
    from live.replay import load_records

    refs = None if a.references is None else load_references(a.references)
    print(report(attribute_census(load_records(a.paths), references=refs)), end="")
    return 0


def _noise_census(a: argparse.Namespace) -> int:
    from live.noise_census import noise_census, report
    from live.replay import load_records

    print(report(noise_census(load_records(a.paths))), end="")
    return 0


def _readiness(a: argparse.Namespace) -> int:
    from live.readiness import census, report

    print(report(census(a.paths, probes=not a.no_probes)), end="")
    return 0


def _routes(a: argparse.Namespace) -> int:
    from live.replay import load_records
    from live.routes import report, routes

    print(report(routes(load_records(a.paths))), end="")
    return 0


def _probe(a: argparse.Namespace) -> int:
    n = probe_tokens(a.model, again=True)
    if n is None:
        raise CliError(f"model {a.model!r} does not go through the CLI; nothing to probe")
    print(f"probe tokens_in: {n}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    a = parser().parse_args(argv)
    commands = {"run": _run, "price": _price, "noise": _noise, "score": _score,
                "plant": _plant, "probe": _probe, "roles": _roles,
                "intake": _intake, "replay": _replay, "census": _census,
                "retries": _retries, "keys": _keys, "plans": _plans,
                "resumes": _resumes, "ceilings": _ceilings, "bands": _bands,
                "adversary": _adversary, "attribute": _attribute,
                "noise-census": _noise_census, "readiness": _readiness,
                "routes": _routes}
    try:
        return commands[a.cmd](a)
    except ProbeFailed as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except (CliError, ValueError, KeyError, RuntimeError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
