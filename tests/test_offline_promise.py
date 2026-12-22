"""The core is offline: no provider SDK is imported under harness/, tests/ or examples/."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROVIDERS = ("anthropic", "openai", "langchain_anthropic")
FORBIDDEN = re.compile(r"^\s*(import|from)\s+(" + "|".join(PROVIDERS) + r")\b")


def test_no_provider_import_in_core() -> None:
    hits = [
        f"{path.relative_to(ROOT)}:{n}: {line.strip()}"
        for folder in ("harness", "tests", "examples")
        for path in (ROOT / folder).rglob("*.py")
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if FORBIDDEN.match(line)
    ]
    assert hits == []
