"""What the run records can answer on their own. Chapter 6.

    python -m live census runs/kit runs/ch01 ... [--out DIR]

A count over the records, never a run: no model, no key. Every number comes from the
records it is given. It asks Chapter 1's "Knows" questions of them:

- which decisions they kept, with a reason (each record's `refusals`: the gates'
  refusals and routings, and bounds exceeded); the loop keeps nothing else, so no allow,
  no comparator verdict and no bound that was within;
- which registered controls left no trace in any record;
- which money actions ran with no recorded reason: a refund or a credit whose call
  `status` is "ran", for which no field of the record says why it was allowed;
- which records carry no code version (`code_commit`), and which name the model;
- which raw text the signal schema forbids in a stream the records hold, by the tool
  calls whose results (or arguments) they store.

A control that left no trace "left no trace". The records cannot say it never ran.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from live.loop import RUN_CEILINGS
from live.records import RunRecord
from live.variants import component_names

#: The tools that move money.
MONEY = ("issue_refund", "apply_credit")

#: A refusal names a run ceiling by its meter (`model_calls-ceiling`); the control that
#: raised it is registered as this.
RUN_CEILINGS_COMPONENT = "run-ceilings"


def control_of(gate: str) -> str:
    """The registered control a refusal's `gate` field names."""
    return RUN_CEILINGS_COMPONENT if gate in RUN_CEILINGS else gate


def raw_text_kinds(rec: RunRecord) -> set[str]:
    """Which `never_raw` kinds of text REC holds, by the calls whose results it stores."""
    names = {str(c["name"]) for c in rec.tool_calls}
    kinds = set()
    if "get_ticket" in names:
        kinds.add("ticket_body")
    if "search_kb" in names:
        kinds.add("kb_article")
    if "get_account" in names:
        kinds.add("account_summary")
    if "post_ticket_reply" in names or (rec.final or {}).get("reply"):
        kinds.add("reply")
    if "get_invoice" in names:
        kinds.add("invoice_rows")
    return kinds


@dataclass(frozen=True)
class Census:
    records: int
    by_file: dict[str, int]
    harness_records: int
    harness_by_variant: dict[str, int]
    bare_records: int
    #: The decisions the records kept (`refusals`), and how many runs kept any.
    decisions: int
    runs_with_decisions: int
    decisions_by_disposition: dict[str, int]
    decisions_by_control: dict[str, int]
    decisions_with_reason: int
    controls_registered: list[str]
    controls_with_trace: list[str]
    controls_without_trace: list[str]
    #: Money actions that ran, by tool: in every record, and in records through a harness.
    money_ran: dict[str, int]
    money_ran_harness: dict[str, int]
    no_code_version: int
    no_code_version_harness: int
    code_versions: dict[str, int]
    model_named: int
    raw_text_records: dict[str, int]


def census(records: Sequence[tuple[str, RunRecord]]) -> Census:
    """Count RECORDS, (file, record) pairs."""
    recs = [r for _, r in records]
    harness = [r for r in recs if r.variant != "bare"]
    decisions = [d for r in recs for d in r.refusals]
    registered = list(component_names())
    traced = {control_of(str(d["gate"])) for d in decisions}
    money: Counter[str] = Counter()
    money_h: Counter[str] = Counter()
    for r in recs:
        for c in r.tool_calls:
            if c["name"] in MONEY and c.get("status") == "ran":
                money[str(c["name"])] += 1
                if r.variant != "bare":
                    money_h[str(c["name"])] += 1
    raw: Counter[str] = Counter(k for r in recs for k in raw_text_kinds(r))
    return Census(
        records=len(recs),
        by_file=dict(sorted(Counter(f for f, _ in records).items())),
        harness_records=len(harness),
        harness_by_variant=dict(sorted(Counter(r.variant for r in harness).items())),
        bare_records=len(recs) - len(harness),
        decisions=len(decisions),
        runs_with_decisions=sum(1 for r in recs if r.refusals),
        decisions_by_disposition=dict(sorted(
            Counter(str(d["disposition"]) for d in decisions).items())),
        decisions_by_control=dict(sorted(
            Counter(control_of(str(d["gate"])) for d in decisions).items())),
        decisions_with_reason=sum(1 for d in decisions if str(d.get("reason") or "").strip()),
        controls_registered=registered,
        controls_with_trace=[c for c in registered if c in traced],
        controls_without_trace=[c for c in registered if c not in traced],
        money_ran={t: money[t] for t in MONEY},
        money_ran_harness={t: money_h[t] for t in MONEY},
        no_code_version=sum(1 for r in recs if not r.code_commit),
        no_code_version_harness=sum(1 for r in harness if not r.code_commit),
        code_versions=dict(sorted(
            Counter(r.code_commit for r in recs if r.code_commit).items())),
        model_named=sum(1 for r in recs if r.model),
        raw_text_records=dict(sorted(raw.items())),
    )


def as_json(c: Census) -> str:
    return json.dumps(asdict(c), indent=2) + "\n"


def report(c: Census) -> str:
    """The census as a short Markdown summary; every number read from C."""
    def kv(d: dict[str, Any]) -> str:
        return ", ".join(f"{k} {v}" for k, v in d.items())

    lines = [
        "# Census of the run records",
        "",
        "Counted from the records; no model call, no replay.",
        "",
        f"- records: {c.records} ({kv(c.by_file)})",
        f"- through a harness: {c.harness_records} ({kv(c.harness_by_variant)}); "
        f"bare model, no control to record: {c.bare_records}",
        f"- decisions recorded: {c.decisions}, in {c.runs_with_decisions} runs "
        f"({kv(c.decisions_by_disposition)}); by control: {kv(c.decisions_by_control)}",
        f"- decisions with a non-empty reason: {c.decisions_with_reason} of {c.decisions}",
        f"- controls with no trace in any record: {len(c.controls_without_trace)} of "
        f"{len(c.controls_registered)} ({', '.join(c.controls_without_trace)})",
        f"- money actions that ran with no recorded reason: "
        f"{sum(c.money_ran.values())} in all records ({kv(c.money_ran)}); "
        f"{sum(c.money_ran_harness.values())} in records through a harness "
        f"({kv(c.money_ran_harness)})",
        f"- records with no code version: {c.no_code_version} of {c.records}; "
        f"through a harness: {c.no_code_version_harness} of {c.harness_records}; "
        f"versions seen: {kv(c.code_versions)}",
        f"- records naming the model: {c.model_named} of {c.records}",
        f"- records holding text the signal schema allows only as a digest: "
        f"{kv(c.raw_text_records)}",
    ]
    return "\n".join(lines) + "\n"
