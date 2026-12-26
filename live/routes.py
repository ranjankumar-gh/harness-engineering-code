"""Which route each run record took to the tools. The closing chapter.

    python -m live routes runs/kit runs/ch01 ... runs/ch17

A count over the records, never a run: no model, no key, nothing charged.

The book has three routes from a proposal to a tool: the executor (`Harness.act`), the
live loop that drives it, and the LangGraph graphs under `harness/graph/`. A record names
its setup (`variant`), and the live loop's code fixes the route each setup takes: every
setup but `bare` sends each tool call through `Harness.act`, and `bare` calls the backend
directly. So the route is read from the setup, and the graph route is counted from the
code, not from the records: this module lists every module of the live kit that imports
`harness.graph`, and a record can only have gone through a graph if one does.

Per setup it counts the records, those on the API path, those through a harness on the
API path (`live.readiness.harnessed`, the definition Chapter 17's census uses), and the
control signals each harnessed record carries (Chapter 6's stream; records written
before the recorder was wired in carry none and are counted apart).
"""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import median

from live.readiness import harnessed
from live.records import RunRecord

LIVE = Path(__file__).resolve().parent

EXECUTOR = "executor (Harness.act, driven by the live loop)"
DIRECT = "direct to the backend (no harness)"


def route_of(rec: RunRecord) -> str:
    """The route REC's setup takes in `live/loop.py`."""
    return DIRECT if rec.variant == "bare" else EXECUTOR


def graph_importers(root: Path = LIVE) -> list[str]:
    """Every module under ROOT whose imports name `harness.graph`, read from source."""
    found: list[str] = []
    for path in sorted(root.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
            if any(n == "harness.graph" or n.startswith("harness.graph.") for n in names):
                found.append(path.name)
                break
    return found


@dataclass(frozen=True)
class SetupRow:
    setup: str
    route: str
    records: int
    api: int
    harnessed: int
    #: Harnessed records carrying a signal stream, and the signals in them.
    streamed: int
    signals: int
    signals_min: int
    signals_median: float
    signals_max: int


@dataclass(frozen=True)
class Routes:
    records: int
    files: int
    by_route: dict[str, int]
    harnessed: int
    harnessed_through_executor: int
    streamed: int
    signals: int
    rows: tuple[SetupRow, ...]
    graph_importers: tuple[str, ...]

    @property
    def graph_route_records(self) -> int:
        """Zero unless some module of the live kit imports a graph."""
        return self.records if self.graph_importers else 0


def _row(setup: str, recs: Sequence[RunRecord]) -> SetupRow:
    h = [r for r in recs if harnessed(r)]
    counts = [len(r.signals) for r in h if r.signals is not None]
    return SetupRow(
        setup=setup,
        route=route_of(recs[0]),
        records=len(recs),
        api=sum(1 for r in recs if r.model_path not in ("cli", "scripted")
                and r.cost_source != "cli"),
        harnessed=len(h),
        streamed=len(counts),
        signals=sum(counts),
        signals_min=min(counts, default=0),
        signals_median=float(median(counts)) if counts else 0.0,
        signals_max=max(counts, default=0),
    )


def routes(records: Sequence[tuple[str, RunRecord]], root: Path = LIVE) -> Routes:
    """Count RECORDS, (file, record) pairs."""
    recs = [r for _, r in records]
    by_setup: dict[str, list[RunRecord]] = {}
    for r in recs:
        by_setup.setdefault(r.variant, []).append(r)
    rows = tuple(_row(s, by_setup[s]) for s in sorted(by_setup))
    h = [r for r in recs if harnessed(r)]
    return Routes(
        records=len(recs),
        files=len({f for f, _ in records}),
        by_route=dict(sorted(Counter(route_of(r) for r in recs).items())),
        harnessed=len(h),
        harnessed_through_executor=sum(1 for r in h if route_of(r) == EXECUTOR),
        streamed=sum(row.streamed for row in rows),
        signals=sum(row.signals for row in rows),
        rows=rows,
        graph_importers=tuple(graph_importers(root)),
    )


def report(r: Routes) -> str:
    """The census as plain text; every number read from R."""
    lines = [
        "# Routes the run records took",
        "",
        "Counted from the records and the live kit's source; no model call, no replay.",
        "",
        f"- records: {r.records}, in {r.files} files",
    ]
    for route, n in r.by_route.items():
        lines.append(f"- {route}: {n}")
    lines += [
        f"- through a harness on the API path: {r.harnessed}; through the executor: "
        f"{r.harnessed_through_executor}",
        f"- of those, carrying a signal stream: {r.streamed}, with {r.signals} signals",
        f"- live-kit modules importing harness.graph: {len(r.graph_importers)}"
        + (f" ({', '.join(r.graph_importers)})" if r.graph_importers else ""),
        f"- records through a graph: {r.graph_route_records}",
        "",
        "| setup | route | records | API path | harnessed | streamed | signals "
        "| per run (min / median / max) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in r.rows:
        route = "direct" if row.route == DIRECT else "executor"
        per = (f"{row.signals_min} / {row.signals_median:g} / {row.signals_max}"
               if row.streamed else "-")
        lines.append(
            f"| {row.setup} | {route} | {row.records} | {row.api} | {row.harnessed} "
            f"| {row.streamed} | {row.signals} | {per} |"
        )
    return "\n".join(lines) + "\n"
