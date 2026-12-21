"""The Haiku adapter, without a call: only what it does when the key is absent.

Skipped whole unless the `live` extra is installed. Nothing here imports a provider SDK
at module level, and the variable's name is read from the adapter, not written here.
"""

from __future__ import annotations

import importlib

import pytest


def test_haiku_model_needs_key(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("langchain_anthropic")
    adapter = importlib.import_module("live.anthropic_model")
    monkeypatch.delenv(adapter.KEY_ENV, raising=False)
    with pytest.raises(RuntimeError, match="not set"):
        adapter.HaikuModel()


def test_haiku_model_retries_are_a_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("langchain_anthropic")
    adapter = importlib.import_module("live.anthropic_model")
    monkeypatch.setenv(adapter.KEY_ENV, "placeholder-not-a-key")
    assert adapter.HaikuModel().max_retries == 2
    assert adapter.HaikuModel(max_retries=0).max_retries == 0
