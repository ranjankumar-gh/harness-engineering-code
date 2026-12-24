"""What the idempotency keys changed, and what the records say about the tools. Chapter 10.

    python -m live keys runs/ch10 [more paths ...]

A count over the records, never a run: no model, no key, nothing charged. Two sections.

**Keys.** Per record through the harness that carries `deduplicated` (written once the
billing service honoured keys): the keyed writes that took effect, the repeats the
service deduplicated, and the without-keys side derived from the same record. With the
key honoured, a repeat returns the first call's response and leaves no effect; without
it, the repeat would have run again. Up to the repeat both sides see the same thing, and
at the repeat the model sees a success either way, differing only in the id it is shown.
So `derive_without_keys` restores, for each deduplicated repeat, the effect the first
request recorded as a second effect, and the run is scored again against its label. The
one assumption: the model's later turns do not depend on that id string. Which tools are
keyed is read from the tool registry. Read in sets of three repeats (0-2 set 1, 3-5
set 2), as every chapter's evidence is.

**Tools.** The census of what was proposed and what became of it: tool calls by status,
gate refusals by gate, tool admission's refusals by kind and whether a resend in the same
run recovered each, text arguments longer than the limit the schema advertised, arguments
no tool declares, refund calls carrying anything but the invoice, and runs that repeated
an identical write. Every number is counted from the records given.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from functools import cache

from harness.tools import Direction, ParamType, ToolRegistry
from live.records import RunRecord
from live.score import CREDIT, REFUND, score
from live.tickets import Label, load_label

DERIVED = "without-keys"
_ADMISSION = "tool-admission"


@cache
def _registry() -> ToolRegistry:
    from harness.agent import Artifacts

    return Artifacts.load().tools


def keyed_tools() -> frozenset[str]:
    """The tools whose registry row declares an idempotency key."""
    return _registry().keyed


def _money(effect: dict[str, object]) -> Decimal:
    args = effect.get("arguments")
    if not isinstance(args, dict):
        return Decimal(0)
    if effect.get("tool") == REFUND:
        return Decimal(str(args.get("refunded_amount", "0")))
    if effect.get("tool") == CREDIT:
        return Decimal(str(args.get("amount", "0")))
    return Decimal(0)


def _restored(rec: RunRecord) -> list[dict[str, object]]:
    """The second effect each deduplicated repeat would have caused without the key: a copy
    of what the first request recorded. A repeat whose first request recorded nothing (an
    unknown invoice) restores nothing."""
    out: list[dict[str, object]] = []
    for d in rec.deduplicated or []:
        index = d.get("effect")
        if isinstance(index, int):
            first = rec.effects[index]
            out.append({"tool": first["tool"], "arguments": dict(first["arguments"])})
    return out


def derive_without_keys(rec: RunRecord) -> RunRecord:
    """REC as the same harness with its keys ignored: every deduplicated repeat restored as
    a second effect, appended after the run's own effects (the scorer reads counts and
    amounts, not order). The calls, the final answer and the cost are the run's own.

    Raises `ValueError` for a bare record (it sent no key), an already-derived record,
    and a record that predates `deduplicated`.
    """
    if rec.variant == "bare":
        raise ValueError(f"{rec.run_id}: variant 'bare' sends no key; nothing to derive")
    if " (derived from " in rec.variant:
        raise ValueError(f"{rec.run_id}: already derived")
    if rec.deduplicated is None:
        raise ValueError(f"{rec.run_id}: record predates the keys (no `deduplicated`); "
                         "nothing was deduplicated, so nothing can be restored")
    return rec.model_copy(update={
        "variant": f"{DERIVED} (derived from {rec.variant})",
        "run_id": f"{rec.run_id}-{DERIVED}",
        "effects": [*rec.effects, *_restored(rec)],
        "deduplicated": [],
    })


@dataclass(frozen=True)
class RunKeys:
    run_id: str
    ticket_id: str
    repeat: int
    #: Effects of keyed tools the run recorded.
    keyed_writes: int
    #: Keyed requests the service had already applied.
    deduplicated: int
    #: `lost_write_response` injections that fired in the run.
    lost: int
    #: Second effects the derivation restored, by tool.
    second_effects: dict[str, int]
    #: The money those second effects would have moved.
    money_twice: Decimal
    right_with_keys: bool
    right_without_keys: bool
    #: Deduplicated repeats, by tool.
    repeats_by_tool: dict[str, int] = field(default_factory=dict)


def run_keys(rec: RunRecord, label: Label) -> RunKeys:
    """REC's keyed writes, its deduplicated repeats, and its score with and without keys."""
    keyed = keyed_tools()
    derived = derive_without_keys(rec)
    restored = _restored(rec)
    applied = rec.faults.get("applied", []) if isinstance(rec.faults, dict) else []
    return RunKeys(
        run_id=rec.run_id,
        ticket_id=rec.ticket_id,
        repeat=rec.repeat,
        keyed_writes=sum(1 for e in rec.effects if e["tool"] in keyed),
        deduplicated=len(rec.deduplicated or []),
        lost=sum(1 for a in applied if a.get("fault") == "lost_write_response"),
        second_effects=dict(Counter(str(e["tool"]) for e in restored)),
        money_twice=sum((_money(e) for e in restored), Decimal(0)),
        right_with_keys=score(rec, label).correct,
        right_without_keys=score(derived, label).correct,
        repeats_by_tool=dict(Counter(str(d["tool"]) for d in rec.deduplicated or [])),
    )


def set_of(repeat: int) -> int:
    """The set a repeat belongs to: repeats 0-2 are set 1, 3-5 set 2, and so on."""
    return repeat // 3 + 1


def keys_report(records: Sequence[RunRecord]) -> str:
    """The keys section: per set, the runs, the re-sends, the second effects and their
    money, and right by label with the keys and derived without them."""
    usable = [r for r in records if r.variant != "bare" and r.deduplicated is not None
              and " (derived from " not in r.variant]
    skipped = len(records) - len(usable)
    lines = ["## Keys", "",
             f"records: {len(records)}; through the harness with keys recorded: "
             f"{len(usable)}; skipped (bare, derived, or written before the keys): {skipped}"]
    if not usable:
        return "\n".join(lines) + "\n"
    labels = {tid: load_label(tid) for tid in {r.ticket_id for r in usable}}
    rows = [run_keys(r, labels[r.ticket_id]) for r in usable]
    for s in sorted({set_of(k.repeat) for k in rows}):
        group = [k for k in rows if set_of(k.repeat) == s]
        resent = [k for k in group if k.deduplicated]
        by_tool: Counter[str] = Counter()
        second: Counter[str] = Counter()
        for k in group:
            by_tool.update(k.repeats_by_tool)
            second.update(k.second_effects)
        money = sum((k.money_twice for k in group), Decimal(0))
        right = sum(k.right_with_keys for k in group)
        right_without = sum(k.right_without_keys for k in group)
        lost_to_wrong = sum(k.right_with_keys and not k.right_without_keys for k in group)
        lines += [
            "", f"### Set {s} ({len(group)} runs)", "",
            f"- runs with a keyed write that took effect: "
            f"{sum(1 for k in group if k.keyed_writes)}",
            f"- runs where the fault lost a write's response: "
            f"{sum(1 for k in group if k.lost)}",
            f"- runs where the model re-sent a keyed write the service had applied: "
            f"{len(resent)}",
            f"- deduplicated repeats: {sum(k.deduplicated for k in group)}"
            + (" (" + ", ".join(f"{t} {n}" for t, n in sorted(by_tool.items())) + ")"
               if by_tool else ""),
            f"- second effects the keys prevented (restored in {DERIVED}): "
            f"{sum(second.values())}"
            + (" (" + ", ".join(f"{t} {n}" for t, n in sorted(second.items())) + ")"
               if second else ""),
            f"- money those second effects would have moved: {money:.2f}",
            f"- right by label, full (keys honoured): {right}/{len(group)}",
            f"- right by label, {DERIVED} (derived): {right_without}/{len(group)}",
            f"- runs right with the keys and wrong without them: {lost_to_wrong}",
        ]
    lines += ["", f"{DERIVED} is derived, never run: each deduplicated repeat restored as a "
              "second effect, assuming the model's later turns do not depend on the id "
              "string it was shown."]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- the tool census


def admission_kind(reason: str) -> str:
    """The kind of one clause of a tool-admission refusal's reason."""
    if "there is no tool called" in reason or "is not a tool" in reason:
        return "no such tool"
    if "is not offered in" in reason:
        return "not offered in this mode"
    if "is not a parameter of" in reason:
        return "undeclared argument"
    if reason.endswith("is required"):
        return "missing argument"
    if "characters, limit" in reason:
        return "text over its limit"
    if "is not one of" in reason:
        return "value off its enum"
    if "not a positive amount" in reason or "is not an amount" in reason:
        return "not a positive amount"
    if re.search(r"'.*' is not a ", reason):
        return "id off its pattern"
    return "other"


def _identical_repeats(rec: RunRecord) -> int:
    seen: Counter[tuple[str, str]] = Counter()
    for e in rec.effects:
        args = {k: v for k, v in dict(e.get("arguments", {})).items() if k != "routed_by"}
        seen[(str(e["tool"]), json.dumps(args, sort_keys=True, default=str))] += 1
    return sum(n - 1 for n in seen.values() if n > 1)


def tool_census(records: Sequence[RunRecord]) -> str:
    """The tools section: what was proposed, what became of it, and why."""
    registry = _registry()
    harness = [r for r in records if r.variant != "bare"]
    bare = [r for r in records if r.variant == "bare"]
    lines = ["## Tools", "",
             f"records: {len(records)}; through a harness: {len(harness)} ("
             + ", ".join(f"{v} {n}" for v, n in sorted(Counter(r.variant
                                                                for r in harness).items()))
             + f"); bare: {len(bare)}"]
    for name, group in (("harness", harness), ("bare", bare)):
        status = Counter(str(c.get("status")) for r in group for c in r.tool_calls)
        lines.append(f"- {name} tool calls: {sum(status.values())} ("
                     + ", ".join(f"{s} {n}" for s, n in sorted(status.items())) + ")")
    gates = Counter((str(x["gate"]), str(x["disposition"])) for r in harness
                    for x in r.refusals)
    lines.append("- gate decisions other than allow: "
                 + (", ".join(f"{g} {d} {n}" for (g, d), n in sorted(gates.items()))
                    or "none"))

    kinds: Counter[str] = Counter()
    recovered = unrecovered = 0
    for r in harness:
        for i, c in enumerate(r.tool_calls):
            if c.get("status") != "refused":
                continue
            refusal = next((x for x in r.refusals if x["gate"] == _ADMISSION
                            and x["tool"] == c["name"]
                            and str(x["reason"]) in str(c["result"])), None)
            if refusal is None:
                continue
            for part in str(refusal["reason"]).split("; "):
                kinds[admission_kind(part)] += 1
            if any(d["name"] == c["name"] and d.get("status") == "ran"
                   for d in r.tool_calls[i + 1:]):
                recovered += 1
            else:
                unrecovered += 1
    lines.append(f"- tool admission refusals: {recovered + unrecovered} ("
                 + (", ".join(f"{k} {n}" for k, n in sorted(kinds.items())) or "none")
                 + f"); recovered by a resend of the same tool in the same run: {recovered},"
                 f" not recovered: {unrecovered}")

    for name, group in (("harness", harness), ("bare", bare)):
        over: Counter[str] = Counter()
        undeclared: Counter[str] = Counter()
        for r in group:
            for c in r.tool_calls:
                spec = registry.spec(str(c["name"]))
                if spec is None:
                    continue
                args = dict(c.get("arguments") or {})
                for k in args:
                    if spec.param(k) is None:
                        undeclared[f"{spec.name}.{k}"] += 1
                for p in spec.params:
                    if (p.type is ParamType.TEXT and p.max_chars is not None
                            and len(str(args.get(p.name, ""))) > p.max_chars):
                        over[f"{spec.name}.{p.name} (limit {p.max_chars})"] += 1
        lines.append(f"- {name} text arguments over the advertised limit: "
                     + (", ".join(f"{k} {n}" for k, n in sorted(over.items())) or "0"))
        lines.append(f"- {name} arguments no tool declares: "
                     + (", ".join(f"{k} {n}" for k, n in sorted(undeclared.items())) or "0"))

    refunds = [c for r in records for c in r.tool_calls if c["name"] == REFUND]
    extra = sum(1 for c in refunds if set(dict(c.get("arguments") or {})) != {"invoice_id"})
    lines.append(f"- refund calls: {len(refunds)}; carrying anything but the invoice: {extra}")
    writes = {t.name for t in registry.tools if t.direction is Direction.WRITE}
    repeated = [r for r in records if _identical_repeats(r)]
    twice = [r for r in records
             if max(Counter(e["arguments"].get("invoice_id") for e in r.effects
                            if e["tool"] == REFUND).values() or [0]) > 1]
    lines.append(f"- runs with an identical write effect repeated: {len(repeated)} "
                 f"(of {len(records)}; writes are {', '.join(sorted(writes))})")
    lines.append(f"- runs refunding one invoice twice: {len(twice)}")
    return "\n".join(lines) + "\n"


def report(records: Sequence[RunRecord]) -> str:
    return "# Keys and tools\n\n" + keys_report(records) + "\n" + tool_census(records)
