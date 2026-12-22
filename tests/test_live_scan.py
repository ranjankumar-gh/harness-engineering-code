"""The secrets scan: finds planted fake keys, never echoes them, passes clean records."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from live.scan import main, scan

ENV = "HARNESS_ANT_API_KEY"


def fake_key() -> str:
    return "sk-ant-" + "x" * 40


def plant(tmp: Path, name: str, text: str) -> Path:
    p = tmp / "runs" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def test_planted_key_found(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    key = fake_key()
    f = plant(tmp_path, "a.jsonl", json.dumps({"ok": 1}) + "\n" + json.dumps({"note": key}) + "\n")
    findings = scan([tmp_path / "runs"])
    assert len(findings) == 1
    assert f"a.jsonl:2" in findings[0]
    assert "sk-ant- key" in findings[0]
    assert all(key not in x for x in findings)
    assert "sk-ant-" in findings[0] and "…" in findings[0]
    assert main([str(f.parent)]) == 1
    out = capsys.readouterr()
    assert key not in out.out + out.err


def test_clean_records_pass(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    plant(tmp_path, "a.jsonl", json.dumps({"ticket": "T01", "tokens_in": 5}) + "\n")
    plant(tmp_path, "b.md", "no secrets here\n")
    assert scan([tmp_path / "runs"]) == []
    assert main([str(tmp_path / "runs")]) == 0


def test_bearer_and_headers(tmp_path: Path) -> None:
    secret = "q1" * 15
    plant(tmp_path, "a.jsonl", f'{{"h": "Bearer {secret}"}}\n')
    plant(tmp_path, "b.json", f'{{"x-api-key": "{secret}"}}\n')
    plant(tmp_path, "c.jsonl", f'{{"api_key": "{secret}", "authorization": "{secret}"}}\n')
    plant(tmp_path, "d.md", f"x-api-key: {secret}\n")
    findings = scan([tmp_path / "runs"])
    assert len(findings) == 5
    assert all(secret not in x for x in findings)


def test_empty_values_not_flagged(tmp_path: Path) -> None:
    plant(tmp_path, "a.jsonl", '{"api_key": "", "authorization": null}\n')
    assert scan([tmp_path / "runs"]) == []


def test_env_value_found_not_printed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    val = "envval-" + "z" * 20
    monkeypatch.setenv(ENV, val)
    f = plant(tmp_path, "a.jsonl", f'{{"t": "leak {val} here"}}\n')
    findings = scan([f.parent])
    assert len(findings) == 1 and ENV in findings[0]
    assert val not in findings[0]
    main([str(f.parent)])
    out = capsys.readouterr()
    assert val not in out.out + out.err


def test_short_env_value_ignored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV, "abc")
    plant(tmp_path, "a.jsonl", '{"t": "abc abc"}\n')
    assert scan([tmp_path / "runs"]) == []


def test_binary_and_other_types_skipped(tmp_path: Path) -> None:
    p = tmp_path / "runs" / "x.json"
    p.parent.mkdir()
    p.write_bytes(b"\x00\x01" + fake_key().encode())
    plant(tmp_path, "notes.txt", fake_key())
    assert scan([tmp_path / "runs"]) == []


def test_missing_path_is_a_finding(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    missing = tmp_path / "nope"
    assert scan([missing]) == [f"{missing}: not found"]
    assert main([str(missing)]) == 1


def test_placeholders_and_prose_pass(tmp_path: Path) -> None:
    plant(tmp_path, "a.md", "Bearer authentication is used.\nx-api-key: <your key>\n")
    plant(tmp_path, "b.jsonl", '{"api_key": "<redacted>", "authorization": "REDACTED"}\n'
          '{"api_key": "***", "authorization": "..."}\n{"api_key": "", "x-api-key": "<key>"}\n')
    assert scan([tmp_path / "runs"]) == []


def test_escaped_quotes_caught(tmp_path: Path) -> None:
    secret = "k9" * 12
    plant(tmp_path, "a.jsonl", json.dumps({"body": json.dumps({"api_key": secret})}) + "\n")
    findings = scan([tmp_path / "runs"])
    assert len(findings) == 1 and secret not in findings[0]


def test_env_value_is_stripped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    val = "envval-" + "z" * 20
    monkeypatch.setenv(ENV, f"  {val}\n")
    plant(tmp_path, "a.jsonl", f'{{"t": "{val}"}}\n')
    assert len(scan([tmp_path / "runs"])) == 1


def test_email_on_unknown_domain_flagged_never_shown(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    address = "someone" + "@" + "".join(["mail", "box", "-real"]) + ".net"
    f = plant(tmp_path, "a.jsonl", json.dumps({"reply": f"Write to {address} today"}) + "\n")
    findings = scan([tmp_path / "runs"])
    assert findings == [f"{f}:1: email address (domain not allowlisted)"]
    assert main([str(f.parent)]) == 1
    out = capsys.readouterr()
    assert address not in out.out + out.err and "mailbox-real" not in out.out + out.err


def test_reserved_and_world_domains_allowed(tmp_path: Path) -> None:
    from live.scan import world_domains

    plant(tmp_path, "a.jsonl", json.dumps({"r": "a@example.com b@billing.example.org "
                                                "c@shop.test d@x.invalid"}) + "\n")
    assert scan([tmp_path / "runs"]) == []
    world = tmp_path / "world"
    world.mkdir()
    (world / "T99.toml").write_text('body = "from c@acme-billing.co"\n', encoding="utf-8")
    assert world_domains([world]) == frozenset({"acme-billing.co"})


def test_real_tickets_and_labels_scan_clean() -> None:
    from live.scan import ROOT

    tickets, labels = ROOT / "tickets", ROOT / "labels"
    as_scanned = [f for d in (tickets, labels) for f in d.rglob("*") if f.is_file()]
    assert as_scanned
    import live.scan as sc

    old = sc.SUFFIXES
    try:
        sc.SUFFIXES = old | {f.suffix for f in as_scanned}  # include .toml for this check
        assert scan([tickets, labels]) == []
    finally:
        sc.SUFFIXES = old


def test_legacy_env_value_still_found_and_named(tmp_path: Path,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    val = "zz" + "q" * 30
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setenv("INQUEST_ANTHROPIC_API_KEY", val)
    f = plant(tmp_path, "a.jsonl", json.dumps({"note": val}) + "\n")
    findings = scan([f])
    assert len(findings) == 1 and "INQUEST_ANTHROPIC_API_KEY" in findings[0]
    assert val not in findings[0]
