"""Secrets scan for run records: the last guard before runs/ is committed.

    python -m live.scan runs/        exit 1 on any finding, 0 when clean

Scans *.jsonl, *.json and *.md under the given paths (files or directories), skipping binary
files. Flags `sk-ant-` keys, `Bearer ` tokens, `x-api-key` headers, `"api_key"` and
`"authorization"` JSON keys with a non-empty value, and the value of HARNESS_ANT_API_KEY or
INQUEST_ANTHROPIC_API_KEY
(each read once, stripped, ignored when shorter than 8 characters).
Placeholder values (`<...>`, REDACTED, `***`, `...`, empty, under 16 characters or with spaces)
and prose such as "Bearer authentication" are not findings.

Also flags any email address whose domain is not allowlisted, because the CLI puts the
logged-in account's email in every prompt and a model could echo it into a published
record. The allowlist is built at scan time: every domain of an address in `tickets/` or
`labels/` (the fictional world; today they hold none) plus the RFC 2606 reserved names
(`example.com`, `example.net`, `example.org` and anything under `.example`, `.test`,
`.invalid`, `.localhost`), subdomains included. The finding never shows the address.

The pattern checks always run. The env-value check works only if the committer's shell exports
HARNESS_ANT_API_KEY (the pre-commit hook inherits that shell's environment). A finding is
`path:line: kind` and names the variable; it never contains the secret. For `sk-ant-` keys it may show the first 6 characters and an ellipsis.
"""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path

ENV_VARS = ("HARNESS_ANT_API_KEY", "INQUEST_ANTHROPIC_API_KEY")
SUFFIXES = {".jsonl", ".json", ".md"}
ROOT = Path(__file__).resolve().parents[1]
#: Where the fictional world's addresses live; their domains are allowlisted at scan time.
WORLD_DIRS = (ROOT / "tickets", ROOT / "labels")
#: RFC 2606 reserved domains and top-level names: never a real person's address.
RESERVED_DOMAINS = frozenset({"example.com", "example.net", "example.org"})
RESERVED_TLDS = frozenset({"example", "test", "invalid", "localhost"})
EMAIL_FINDING = "email address (domain not allowlisted)"
_EMAIL = re.compile(
    r"[A-Za-z0-9._%+\-]+@(?P<d>[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,})"
)

_Q = r"""\\?["']"""  # a quote, optionally backslash-escaped (JSON nested in a string value)
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("sk-ant- key", re.compile(r"sk-ant-[A-Za-z0-9_\-]{8,}")),
    ("Bearer header", re.compile(r"Bearer\s+(?P<v>[A-Za-z0-9._~+/=\-]{20,})")),
    ("x-api-key header", re.compile(rf"x-api-key{_Q}?\s*[:=]\s*{_Q}?(?P<v>[^\s\"',}}\\]+)", re.I)),
    ("api_key value", re.compile(rf"{_Q}api_key{_Q}\s*:\s*{_Q}(?P<v>[^\"'\\]*)", re.I)),
    ("authorization value", re.compile(rf"{_Q}authorization{_Q}\s*:\s*{_Q}(?P<v>[^\"'\\]*)", re.I)),
]
_PLACEHOLDER = re.compile(r"^<.*>$|redacted|\*\*\*|\.\.\.", re.I)


def _real(kind: str, value: str) -> bool:
    """True when the captured value looks like a real secret, not a placeholder."""
    if kind == "Bearer header":
        return any(c.isdigit() for c in value)
    return len(value) >= 16 and " " not in value and not _PLACEHOLDER.search(value)


def world_domains(dirs: Iterable[Path] = WORLD_DIRS) -> frozenset[str]:
    """Every email domain used in DIRS (all text files, recursively), lower-cased."""
    found: set[str] = set()
    for d in dirs:
        if not d.is_dir():
            continue
        for f in sorted(d.rglob("*")):
            if not f.is_file():
                continue
            raw = f.read_bytes()
            if b"\x00" in raw:
                continue
            found.update(m.group("d").lower()
                         for m in _EMAIL.finditer(raw.decode("utf-8", errors="replace")))
    return frozenset(found)


def _allowed(domain: str, allow: frozenset[str]) -> bool:
    domain = domain.lower()
    if domain.rsplit(".", 1)[-1] in RESERVED_TLDS:
        return True
    return any(domain == a or domain.endswith("." + a) for a in allow | RESERVED_DOMAINS)


def _files(paths: Iterable[Path]) -> Iterator[Path]:
    for p in paths:
        if p.is_dir():
            yield from sorted(f for f in p.rglob("*") if f.is_file() and f.suffix in SUFFIXES)
        elif p.is_file() and p.suffix in SUFFIXES:
            yield p


def scan(paths: Iterable[Path]) -> list[str]:
    envs: dict[str, str] = {}
    for name in ENV_VARS:
        val = os.environ.get(name, "").strip()
        if len(val) >= 8:
            envs[name] = val
    findings: list[str] = []
    allow = world_domains()
    plist = list(paths)
    for p in plist:
        if not p.exists():
            findings.append(f"{p}: not found")
    for f in _files(plist):
        raw = f.read_bytes()
        if b"\x00" in raw:
            continue
        for n, line in enumerate(raw.decode("utf-8", errors="replace").splitlines(), 1):
            for kind, pat in _PATTERNS:
                for m in pat.finditer(line):
                    if "v" in pat.groupindex and not _real(kind, m.group("v")):
                        continue
                    shown = f"{kind} ({m.group()[:6]}\u2026)" if kind == "sk-ant- key" else kind
                    findings.append(f"{f}:{n}: {shown}")
            if any(not _allowed(m.group("d"), allow) for m in _EMAIL.finditer(line)):
                findings.append(f"{f}:{n}: {EMAIL_FINDING}")
            for name, val in envs.items():
                if val in line:
                    findings.append(f"{f}:{n}: {name} value")
    return findings


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")  # the ellipsis must not crash a cp1252 console
    args = sys.argv[1:] if argv is None else argv
    findings = scan(Path(a) for a in (args or ["runs"]))
    for line in findings:
        print(line, file=sys.stderr)
    if findings:
        print(f"live.scan: {len(findings)} possible secret(s) or address(es); nothing was "
              "committed.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
