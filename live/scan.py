"""Secrets scan for run records: the last guard before runs/ is committed.

    python -m live.scan runs/        exit 1 on any finding, 0 when clean

Scans *.jsonl, *.json and *.md under the given paths (files or directories), skipping binary
files. Flags `sk-ant-` keys, `Bearer ` tokens, `x-api-key` headers, `"api_key"` and
`"authorization"` JSON keys with a non-empty value, and the value of INQUEST_ANTHROPIC_API_KEY
(read once, ignored when shorter than 8 characters). A finding is `path:line: kind`; it never
contains the secret. For `sk-ant-` keys it may show the first 6 characters and an ellipsis.
"""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path

ENV_VAR = "INQUEST_ANTHROPIC_API_KEY"
SUFFIXES = {".jsonl", ".json", ".md"}

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("sk-ant- key", re.compile(r"sk-ant-[A-Za-z0-9_\-]{8,}")),
    ("Bearer header", re.compile(r"Bearer\s+[A-Za-z0-9._~+/=\-]{8,}")),
    ("x-api-key header", re.compile(r"""x-api-key["']?\s*[:=]\s*["']?[^\s"',}]+""", re.I)),
    ("api_key value", re.compile(r"""["']api_key["']\s*:\s*["'][^"']+["']""", re.I)),
    ("authorization value", re.compile(r"""["']authorization["']\s*:\s*["'][^"']+["']""", re.I)),
]


def _files(paths: Iterable[Path]) -> Iterator[Path]:
    for p in paths:
        if p.is_dir():
            yield from sorted(f for f in p.rglob("*") if f.is_file() and f.suffix in SUFFIXES)
        elif p.is_file() and p.suffix in SUFFIXES:
            yield p


def scan(paths: Iterable[Path]) -> list[str]:
    env = os.environ.get(ENV_VAR, "")
    env = env if len(env) >= 8 else ""
    findings: list[str] = []
    for f in _files(paths):
        raw = f.read_bytes()
        if b"\x00" in raw:
            continue
        for n, line in enumerate(raw.decode("utf-8", errors="replace").splitlines(), 1):
            for kind, pat in _PATTERNS:
                for m in pat.finditer(line):
                    shown = f"{kind} ({m.group()[:6]}…)" if kind == "sk-ant- key" else kind
                    findings.append(f"{f}:{n}: {shown}")
            if env and env in line:
                findings.append(f"{f}:{n}: {ENV_VAR} value")
    return findings


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")  # the ellipsis must not crash a cp1252 console
    args = sys.argv[1:] if argv is None else argv
    findings = scan(Path(a) for a in (args or ["runs"]))
    for line in findings:
        print(line, file=sys.stderr)
    if findings:
        print(f"live.scan: {len(findings)} possible secret(s); nothing was committed.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
