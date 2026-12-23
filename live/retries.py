"""Chapter 8's counts, from the run records alone: `python -m live retries PATHS...`.

Per run, counted from what the record holds (no model call, nothing re-run):

- `requests`: requests that reached the billing service's invoice read. Each recorded
  `get_invoice` call that ran or failed is one; each `retry` signal with outcome `within`
  on `get_invoice` is one more (the attempt it led to).
- `failed`: of those, the ones the `billing_503` fault failed (`faults.applied`).
- `retries`, `waited_ms`: attempts the harness's retry added, and its pauses before them.
- `seen_errors`: invoice reads the model was shown as an error.
- `repeats`: invoice reads the model asked for again, with the same arguments, after it
  was shown that read failing.
- `unread`: invoices the model was shown failing and never read afterwards.
- `money_without_invoice`: refunds or credits that ran while some invoice the model asked
  for had never been read successfully in the run.

The summary groups runs by file and set (repeats 0-2 are set 1, 3-5 set 2, as in every
chapter) and sums each column.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, fields
from pathlib import Path

from live.faults import BILLING_READ
from live.records import RunRecord, load
from live.retry import COMPONENT

SET_SIZE = 3
MONEY = ("issue_refund", "apply_credit")


@dataclass(frozen=True)
class RetryCounts:
    requests: int = 0
    failed: int = 0
    retries: int = 0
    waited_ms: int = 0
    seen_errors: int = 0
    repeats: int = 0
    unread: int = 0
    money_without_invoice: int = 0

    def __add__(self, other: RetryCounts) -> RetryCounts:
        return RetryCounts(*(getattr(self, f.name) + getattr(other, f.name)
                             for f in fields(self)))


def _key(arguments: object) -> str:
    return repr(sorted(dict(arguments).items())) if isinstance(arguments, dict) else ""


def counts(rec: RunRecord) -> RetryCounts:
    """The Chapter 8 counts of one record."""
    retried = [
        s for s in rec.signals or []
        if s.get("component") == COMPONENT and s.get("detail", {}).get("tool") == BILLING_READ
    ]
    within = [s for s in retried if s.get("outcome") == "within"]
    reads = [c for c in rec.tool_calls
             if c.get("name") == BILLING_READ and not c.get("during_repair")]
    reached = [c for c in reads if c.get("status") in ("ran", "error")]
    failed_keys: set[str] = set()
    ok_keys: set[str] = set()
    repeats = 0
    money_blind = 0
    for c in rec.tool_calls:
        if c.get("during_repair"):
            continue
        name, key = c.get("name"), _key(c.get("arguments"))
        if name == BILLING_READ:
            if key in failed_keys:
                repeats += 1
            if c.get("status") == "error":
                failed_keys.add(key)
            elif c.get("status") == "ran":
                ok_keys.add(key)
        elif name in MONEY and c.get("status") == "ran":
            asked = {_key(r.get("arguments")) for r in reads}
            money_blind += int(bool(asked - ok_keys))
    applied = [a for a in rec.faults.get("applied", []) if a.get("fault") == "billing_503"]
    return RetryCounts(
        requests=len(reached) + len(within),
        failed=len(applied),
        retries=len(within),
        waited_ms=sum(int(s.get("detail", {}).get("wait_ms", 0)) for s in within),
        seen_errors=sum(1 for c in reads if c.get("status") == "error"),
        repeats=repeats,
        unread=len(failed_keys - ok_keys),
        money_without_invoice=money_blind,
    )


def by_set(records: Iterable[RunRecord]) -> dict[int, tuple[int, RetryCounts]]:
    """Set number (1-based) to (runs, summed counts)."""
    out: dict[int, tuple[int, RetryCounts]] = {}
    for rec in records:
        s = rec.repeat // SET_SIZE + 1
        n, total = out.get(s, (0, RetryCounts()))
        out[s] = (n + 1, total + counts(rec))
    return out


def report(paths: Sequence[Path]) -> str:
    names = [f.name for f in fields(RetryCounts)]
    lines = []
    for path in paths:
        lines.append(f"{path}")
        for s, (n, c) in sorted(by_set(load(path)).items()):
            lo = (s - 1) * SET_SIZE
            cols = ", ".join(f"{k} {getattr(c, k)}" for k in names)
            lines.append(f"  set {s} (repeats {lo}-{lo + SET_SIZE - 1}, {n} runs): {cols}")
    return "\n".join(lines) + "\n"
