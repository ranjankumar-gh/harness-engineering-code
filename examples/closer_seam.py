"""The closing chapter: every place a graph module calls a control directly.

A census of the source, not a run. It reads the ten modules under `harness/graph/` as
text and imports none of them, so it runs with LangGraph uninstalled and with the
directory deleted (it then reports no modules).

A control is what Chapter 3's Role Test says it is: a class under `harness/components/`
that declares a `role`. A direct control call is a method call, inside a graph module, on
a name bound to one of those classes, by a parameter annotation or by construction in an
enclosing function. Two classes front a control without declaring a role (the effect
guard and the repair runner); their calls are listed apart, as wrappers, and are not in
the count.

For each call the census writes down what the call is passed and what the code keeps of
its result, beside what the executor (`Harness.act`) does with the same control:

- `no verdicts`: a gate handed an empty verdict map, where the executor hands every gate
  the verdicts made so far in the run;
- `verdicts fixed at build`: a verdict map the graph's factory captured when the graph was
  built, read by every run the graph ever serves;
- `part of the result dropped`: a field of the returned value bound to `_` or never read;
- `read only as true or false`: a returned record whose every use is a branch test.

The executor also writes every control's outcome to a recorder. No graph module mentions a
recorder, so that is reported once per module rather than once per call.

    uv run python -m examples.closer_seam
"""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parent.parent
GRAPH = ROOT / "harness" / "graph"
COMPONENTS = ROOT / "harness" / "components"

#: Classes that call a control on the caller's behalf and declare no role themselves.
WRAPPERS = {"EffectGuard": "perform", "RepairRunner": "run"}

NO_VERDICTS = "no verdicts"
FIXED_VERDICTS = "verdicts fixed at build"
DROPPED = "part of the result dropped"
BOOLEAN = "read only as true or false"
DRIFTS = (NO_VERDICTS, FIXED_VERDICTS, DROPPED, BOOLEAN)


@dataclass(frozen=True)
class Control:
    name: str
    role: str
    #: Method name to its return annotation as written ("None" when it returns nothing).
    returns: dict[str, str]
    #: A gate that declares `consumes = frozenset()`: it reads no verdict today, so an
    #: empty map changes nothing until it starts to.
    consumes_none: bool = False


@dataclass(frozen=True)
class Call:
    module: str
    line: int
    node: str
    control: str
    role: str
    method: str
    passes: str
    keeps: str
    drifts: tuple[str, ...] = ()


@dataclass(frozen=True)
class Seam:
    modules: tuple[str, ...]
    calls: tuple[Call, ...]
    wrappers: tuple[Call, ...]
    #: Modules whose source names a recorder anywhere.
    recording: tuple[str, ...] = field(default=())

    @property
    def drifted(self) -> tuple[Call, ...]:
        return tuple(c for c in self.calls if c.drifts)

    def by_drift(self) -> dict[str, int]:
        counts = Counter(d for c in self.calls for d in c.drifts)
        return {d: counts[d] for d in DRIFTS}


def controls(root: Path = COMPONENTS) -> dict[str, Control]:
    """Every class under ROOT that declares a role, plus the two wrappers (role "")."""
    found: dict[str, Control] = {}
    for path in sorted(root.glob("*.py")):
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if not isinstance(node, ast.ClassDef):
                continue
            role = ""
            consumes_none = False
            returns: dict[str, str] = {}
            for item in node.body:
                if (isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)
                        and item.target.id == "role" and item.value is not None):
                    role = ast.unparse(item.value).removeprefix("Role.").lower()
                if (isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)
                        and item.target.id == "consumes" and item.value is not None):
                    consumes_none = ast.unparse(item.value) == "frozenset()"
                if isinstance(item, ast.FunctionDef):
                    returns[item.name] = (
                        "None" if item.returns is None else ast.unparse(item.returns)
                    )
            if role or node.name in WRAPPERS:
                found[node.name] = Control(node.name, role, returns, consumes_none)
    return found


def _annotation_class(ann: ast.expr | None) -> str | None:
    if isinstance(ann, ast.Name):
        return ann.id
    if isinstance(ann, ast.Attribute):
        return ann.attr
    return None


def _bindings(fn: ast.FunctionDef, known: dict[str, Control]) -> dict[str, str]:
    """Names in FN's own scope bound to a known class: parameters by annotation, locals
    by `name = Class(...)`."""
    bound: dict[str, str] = {}
    for arg in fn.args.args + fn.args.kwonlyargs:
        cls = _annotation_class(arg.annotation)
        if cls in known:
            bound[arg.arg] = cls
    for stmt in fn.body:
        if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and isinstance(stmt.value, ast.Call)):
            cls = _annotation_class(stmt.value.func)
            if cls in known:
                bound[stmt.targets[0].id] = cls
    return bound


def _params(fn: ast.FunctionDef) -> set[str]:
    return {a.arg for a in fn.args.args + fn.args.kwonlyargs}


def _parents(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    return {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}


def _loads(fn: ast.FunctionDef, name: str, after: int) -> list[ast.Name]:
    return [n for n in ast.walk(fn) if isinstance(n, ast.Name) and n.id == name
            and isinstance(n.ctx, ast.Load) and n.lineno > after]


def _in_test(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    """Is NODE (or the attribute read it heads) used only as a branch condition?"""
    child, parent = node, parents.get(node)
    while isinstance(parent, (ast.Attribute, ast.UnaryOp, ast.BoolOp, ast.Compare)):
        child, parent = parent, parents.get(parent)
    return isinstance(parent, (ast.If, ast.IfExp, ast.While, ast.Assert)) and (
        getattr(parent, "test", None) is child
    )


def _verdicts(call: ast.Call, method: str, outer: set[str], inner: set[str]) -> str | None:
    if method != "decide":
        return None
    arg: ast.expr | None = call.args[2] if len(call.args) > 2 else next(
        (k.value for k in call.keywords if k.arg == "verdicts"), None)
    if isinstance(arg, ast.Dict) and not arg.keys:
        return NO_VERDICTS
    if isinstance(arg, ast.Name) and arg.id in outer and arg.id not in inner:
        return FIXED_VERDICTS
    return None


def _keeps(
    call: ast.Call, fn: ast.FunctionDef, parents: dict[ast.AST, ast.AST], returns: str,
) -> tuple[str, list[str]]:
    """What FN keeps of CALL's result, in words, and any drift that shows."""
    stmt = parents.get(call)
    caught = any(isinstance(p, ast.Try) and p.handlers for p in _ancestors(call, parents))
    if isinstance(stmt, ast.Expr):
        if returns == "None":
            how = "is caught and returned as a record" if caught else "propagates"
            return f"nothing returned; a refusal raises and {how}", []
        return f"the returned {returns} is discarded", [DROPPED]
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
        target = stmt.targets[0]
        if isinstance(target, ast.Tuple):
            names = [e.id if isinstance(e, ast.Name) else "?" for e in target.elts]
            dropped = [n for n in names if n == "_" or not _loads(fn, n, stmt.lineno)]
            tested = [n for n in names if n not in dropped
                      and all(_in_test(u, parents) for u in _loads(fn, n, stmt.lineno))]
            found: list[str] = []
            words = [f"keeps {', '.join(n for n in names if n not in dropped) or 'nothing'}"
                     f" of ({', '.join(names)})"]
            if dropped:
                words.append(f"drops {', '.join(dropped)}")
                found.append(DROPPED)
            if tested:
                words.append(f"reads {', '.join(tested)} only in a branch test")
                found.append(BOOLEAN)
            return "; ".join(words), found
        if isinstance(target, ast.Name):
            uses = _loads(fn, target.id, stmt.lineno)
            if not uses:
                return f"binds {target.id} and never reads it", [DROPPED]
            fields = sorted({p.attr for u in uses
                             if isinstance(p := parents.get(u), ast.Attribute)})
            whole = [u for u in uses if not isinstance(parents.get(u), ast.Attribute)]
            if all(_in_test(u, parents) for u in uses):
                return f"reads {target.id} only in a branch test", [BOOLEAN]
            parts = fields + (["the whole value"] if whole else [])
            return f"reads {target.id}: {', '.join(parts)}", []
    if isinstance(stmt, ast.Dict) or isinstance(stmt, ast.Return):
        return "returned through the state channel", []
    return f"used in {type(stmt).__name__}", []


def _ancestors(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> Iterator[ast.AST]:
    while node in parents:
        node = parents[node]
        yield node


def _functions(tree: ast.Module) -> Iterator[tuple[ast.FunctionDef, list[ast.FunctionDef]]]:
    """Every function with its enclosing functions, outermost first."""

    def walk(node: ast.AST, chain: list[ast.FunctionDef]) -> Iterator[
        tuple[ast.FunctionDef, list[ast.FunctionDef]]
    ]:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef):
                yield child, chain
                yield from walk(child, chain + [child])
            else:
                yield from walk(child, chain)

    yield from walk(tree, [])


def census(graph: Path = GRAPH, components: Path = COMPONENTS) -> Seam:
    known = controls(components)
    calls: list[Call] = []
    wrappers: list[Call] = []
    modules: list[str] = []
    recording: list[str] = []
    for path in sorted(graph.glob("*.py")) if graph.is_dir() else []:
        if path.name == "__init__.py":
            continue
        source = path.read_text(encoding="utf-8")
        modules.append(path.name)
        if "recorder" in source.lower():
            recording.append(path.name)
        tree = ast.parse(source)
        parents = _parents(tree)
        for fn, chain in _functions(tree):
            scope: dict[str, str] = {}
            for outer in chain:
                scope.update(_bindings(outer, known))
            scope.update(_bindings(fn, known))
            outer_params = set().union(*(_params(f) for f in chain)) if chain else set()
            for node in ast.walk(fn):
                if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and isinstance(node.func.value, ast.Name)
                        and node.func.value.id in scope):
                    continue
                # Only calls whose nearest enclosing function is FN; nested ones are
                # visited with their own scope.
                if next(p for p in _ancestors(node, parents)
                        if isinstance(p, ast.FunctionDef)) is not fn:
                    continue
                control = known[scope[node.func.value.id]]
                method = node.func.attr
                drifts: list[str] = []
                verdicts = _verdicts(node, method, outer_params, _params(fn))
                if verdicts:
                    drifts.append(verdicts)
                keeps, more = _keeps(node, fn, parents, control.returns.get(method, "?"))
                drifts.extend(more)
                passes = ", ".join(ast.unparse(a) for a in node.args) or "nothing"
                if verdicts == NO_VERDICTS and control.consumes_none:
                    passes += " (the gate consumes no verdict today)"
                record = Call(path.name, node.lineno, fn.name, control.name,
                              control.role or "wrapper", method, passes, keeps,
                              tuple(d for d in DRIFTS if d in drifts))
                (calls if control.role else wrappers).append(record)
    order = lambda c: (c.module, c.line)  # noqa: E731
    return Seam(tuple(modules), tuple(sorted(calls, key=order)),
                tuple(sorted(wrappers, key=order)), tuple(recording))


def report(seam: Seam) -> str:
    lines = [
        f"graph modules: {len(seam.modules)}; reaching a recorder: {len(seam.recording)}",
        f"direct control calls: {len(seam.calls)}, in "
        f"{len({c.module for c in seam.calls})} modules; with a drift: "
        f"{len(seam.drifted)}",
        "by drift: " + ", ".join(f"{d} {n}" for d, n in seam.by_drift().items()),
        "",
    ]
    for c in seam.calls + seam.wrappers:
        tag = "; ".join(c.drifts) if c.drifts else "-"
        lines.append(f"{c.module}:{c.line} {c.node} {c.control}.{c.method} ({c.role})")
        lines.append(f"    passes: {c.passes}")
        lines.append(f"    keeps:  {c.keeps}")
        lines.append(f"    drift:  {tag}")
    if seam.wrappers:
        lines.append("")
        lines.append(f"wrappers, not counted: {len(seam.wrappers)}")
    return "\n".join(lines) + "\n"


def main() -> None:
    print(report(census()), end="")


if __name__ == "__main__":
    main()
