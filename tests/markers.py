"""Skip marks shared by the suite. The closing chapter.

PyYAML is not a base dependency: it arrives with the `live` extra, and through
langchain-core with `graph`. `live.budget` falls back to JSON without it, so most of the
live kit runs on the base install, but a test that writes or reads a budget ledger in
YAML syntax cannot, and before this mark it failed instead of skipping.
"""

from __future__ import annotations

from importlib.util import find_spec

import pytest

requires_yaml = pytest.mark.skipif(
    find_spec("yaml") is None,
    reason="reads a budget ledger written in YAML; PyYAML comes with the live extra",
)
