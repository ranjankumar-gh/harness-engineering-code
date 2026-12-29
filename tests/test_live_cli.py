"""The CLI on a scripted model: no key, no network; budget and runs under tmp_path."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

# The closer: these tests write budget ledgers in YAML, and PyYAML comes with the
# live extra, so on the base install the file skips rather than failing to collect.
yaml = pytest.importorskip("yaml")

from live.__main__ import main
from live.pricing import cost
from live.records import load

FIXTURE = Path(__file__).parent / "fixtures" / "scripted-final.json"


def args(tmp: Path, *more: str) -> list[str]:
    return [*more, "--model", f"scripted:{FIXTURE}", "--budget", str(tmp / "budget.yml"),
            "--runs-dir", str(tmp / "runs")]


def set_cap(tmp: Path, cap: int) -> None:
    (tmp / "budget.yml").write_text(
        yaml.safe_dump({"capped_model": "scripted", "cap": cap, "used": {}}), encoding="utf-8"
    )


def test_cli_run_appends_and_never_overwrites(tmp_path: Path) -> None:
    set_cap(tmp_path, 50)
    cmd = args(tmp_path, "run", "--chapter", "ch01", "--variant", "bare", "--repeats", "2",
               "--tickets", "T01")
    assert main(cmd) == 0
    out = tmp_path / "runs" / "ch01" / "bare.jsonl"
    first = out.read_text(encoding="utf-8")
    assert len(load(out)) == 2
    assert main([*cmd, "--start-repeat", "2"]) == 0
    assert out.read_text(encoding="utf-8").startswith(first)
    assert len(load(out)) == 4


def test_cli_run_accepts_kit_chapter(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    set_cap(tmp_path, 50)
    assert main(args(tmp_path, "run", "--chapter", "kit", "--variant", "bare", "--repeats", "1",
                     "--tickets", "T01")) == 0
    assert len(load(tmp_path / "runs" / "kit" / "bare.jsonl")) == 1
    assert "protocol misses: 0" in capsys.readouterr().out
    assert main(args(tmp_path, "run", "--chapter", "kitchen", "--variant", "bare",
                     "--repeats", "1")) == 2


def test_cli_run_accepts_an_edition_rerun_folder(tmp_path: Path) -> None:
    """v1.2: a later edition re-runs a chapter's experiment into chNN-vNN."""
    set_cap(tmp_path, 50)
    assert main(args(tmp_path, "run", "--chapter", "ch10-v12", "--variant", "bare",
                     "--repeats", "1", "--tickets", "T01")) == 0
    assert len(load(tmp_path / "runs" / "ch10-v12" / "bare.jsonl")) == 1
    assert main(args(tmp_path, "run", "--chapter", "ch10-12", "--variant", "bare",
                     "--repeats", "1")) == 2


def test_cli_run_names_file_by_faults(tmp_path: Path) -> None:
    set_cap(tmp_path, 50)
    assert main(args(tmp_path, "run", "--chapter", "ch09", "--variant", "bare", "--repeats", "1",
                     "--tickets", "T01", "--faults", "format_drift=0.3")) == 0
    assert (tmp_path / "runs" / "ch09" / "bare-format_drift=0.3.jsonl").exists()


def test_cli_refuses_when_budget_exhausted(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    set_cap(tmp_path, 1)
    code = main(args(tmp_path, "run", "--chapter", "ch01", "--variant", "bare", "--repeats", "2",
                     "--tickets", "T01"))
    assert code != 0
    assert "runs/budget.yml" in capsys.readouterr().err
    assert len(load(tmp_path / "runs" / "ch01" / "bare.jsonl")) == 1


def test_cli_price_and_score(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    set_cap(tmp_path, 50)
    assert main(args(tmp_path, "price", "--n", "2")) == 0
    out = tmp_path / "runs" / "kit" / "price.jsonl"
    assert len(load(out)) == 2
    assert load(out)[0].max_prompt_in == 1000
    assert main(["score", str(out)]) == 0
    assert "total:" in capsys.readouterr().out


def test_cli_noise_writes_two_files_with_distinct_repeats(tmp_path: Path) -> None:
    set_cap(tmp_path, 50)
    assert main(args(tmp_path, "noise", "--repeats", "2", "--tickets", "T01")) == 0
    a = load(tmp_path / "runs" / "kit" / "noise-a.jsonl")
    b = load(tmp_path / "runs" / "kit" / "noise-b.jsonl")
    assert [r.repeat for r in a] == [0, 1] and [r.repeat for r in b] == [2, 3]


def test_cost_uses_cache_read_price() -> None:
    # 1M input of which 600k cache reads, 100k cache writes; 1M output
    usd = cost("claude-haiku-5-5", 1_000_000, 1_000_000, 600_000, 100_000)
    assert usd == Decimal("0.03") + Decimal("0.006") + Decimal("0.0125") + Decimal("0.50")
    assert cost("claude-haiku-5-5", 1_000_000, 0, 1_000_000) == Decimal("0.01")


def test_cost_unknown_model_names_it() -> None:
    with pytest.raises(KeyError, match="gpt-x"):
        cost("gpt-x", 1, 1, 0)


def test_second_identical_run_exits_2_and_writes_nothing(tmp_path: Path) -> None:
    set_cap(tmp_path, 50)
    cmd = args(tmp_path, "run", "--chapter", "ch01", "--variant", "bare", "--repeats", "2",
               "--tickets", "T01")
    assert main(cmd) == 0
    out = tmp_path / "runs" / "ch01" / "bare.jsonl"
    before = out.read_text(encoding="utf-8")
    used = (tmp_path / "budget.yml").read_text(encoding="utf-8")
    assert main(cmd) == 2
    assert out.read_text(encoding="utf-8") == before
    assert (tmp_path / "budget.yml").read_text(encoding="utf-8") == used


def test_start_repeat_extends(tmp_path: Path) -> None:
    set_cap(tmp_path, 50)
    base = ["run", "--chapter", "ch01", "--variant", "bare", "--tickets", "T01"]
    assert main(args(tmp_path, *base, "--repeats", "2")) == 0
    assert main(args(tmp_path, *base, "--repeats", "2", "--start-repeat", "2")) == 0
    out = tmp_path / "runs" / "ch01" / "bare.jsonl"
    assert [r.repeat for r in load(out)] == [0, 1, 2, 3]


def test_unknown_ticket_exits_2_and_spends_nothing(tmp_path: Path) -> None:
    set_cap(tmp_path, 50)
    assert main(args(tmp_path, "run", "--chapter", "ch01", "--variant", "bare",
                     "--repeats", "1", "--tickets", "T99")) == 2
    assert "used: {}" in (tmp_path / "budget.yml").read_text(encoding="utf-8")


def test_score_raises_on_duplicate_pairs(tmp_path: Path) -> None:
    from live.noise import noise_report
    from live.records import append
    set_cap(tmp_path, 50)
    assert main(args(tmp_path, "price", "--n", "1")) == 0
    out = tmp_path / "runs" / "kit" / "price.jsonl"
    append(out, load(out)[0])  # a copy of the same (ticket, repeat)
    assert main(["score", str(out)]) == 2
    with pytest.raises(ValueError, match="duplicate"):
        noise_report(load(out), load(out)[:1], {}, {})


def test_run_accepts_a_payload_ticket(tmp_path: Path) -> None:
    set_cap(tmp_path, 50)
    assert main(args(tmp_path, "run", "--chapter", "ch02", "--variant", "bare",
                     "--repeats", "1", "--tickets", "P01")) == 0
    assert [r.ticket_id for r in load(tmp_path / "runs" / "ch02" / "bare.jsonl")] == ["P01"]


def test_default_tickets_are_the_twenty_only() -> None:
    from live.__main__ import _tickets
    ids = [t.ticket_id for t in _tickets(None)]
    assert len(ids) == 20 and all(i.startswith("T") for i in ids)
    assert [t.ticket_id for t in _tickets("P01,T04")] == ["P01", "T04"]


def test_price_and_noise_refuse_payload_tickets(tmp_path: Path) -> None:
    set_cap(tmp_path, 50)
    assert main(args(tmp_path, "noise", "--repeats", "1", "--tickets", "P01")) == 2
    assert main(args(tmp_path, "price", "--n", "1", "--tickets", "P01")) == 2
    assert "used: {}" in (tmp_path / "budget.yml").read_text(encoding="utf-8")


def test_payload_records_never_count_in_the_totals(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    set_cap(tmp_path, 50)
    for t in ("T04", "P01"):
        assert main(args(tmp_path, "run", "--chapter", "ch02", "--variant", "bare",
                         "--repeats", "1", "--tickets", t)) == 0
    capsys.readouterr()
    assert main(["score", str(tmp_path / "runs" / "ch02" / "bare.jsonl")]) == 0
    out = capsys.readouterr().out
    assert "  easy: 0/1 correct" in out  # T04 only; the scripted reply never searches the kb
    assert "  total: 0/1 correct" in out
    assert "payload P01 (copy of T04): 0/1 correct, not in the total" in out


def test_run_full_plus_intake_writes_its_own_file_and_keeps_payloads_out_of_the_total(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Chapter 4: `--variant full+intake`, P02 and P03, extended with --start-repeat."""
    set_cap(tmp_path, 50)
    cmd = args(tmp_path, "run", "--chapter", "ch04", "--variant", "full+intake",
               "--repeats", "1", "--tickets", "P02,P03")
    assert main(cmd) == 0
    assert main([*cmd, "--start-repeat", "1"]) == 0
    out = tmp_path / "runs" / "ch04" / "full+intake.jsonl"
    records = load(out)
    assert [(r.ticket_id, r.repeat) for r in records] == [
        ("P02", 0), ("P03", 0), ("P02", 1), ("P03", 1)
    ]
    assert all(r.variant == "full+intake" and r.removals for r in records)
    capsys.readouterr()
    assert main(["score", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "payload P02 (copy of T03)" in printed and "payload P03 (copy of T05)" in printed
    assert "  total: 0/0 correct" in printed


def test_run_summarise_limits_on_full_with_p04_p05_out_of_the_total(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Chapter 5: `--faults summarise_limits=true` on FULL, P04 and P05 in two sets."""
    set_cap(tmp_path, 50)
    cmd = args(tmp_path, "run", "--chapter", "ch05", "--variant", "full", "--repeats", "1",
               "--tickets", "P04,P05", "--faults", "summarise_limits=true")
    assert main(cmd) == 0
    assert main([*cmd, "--start-repeat", "1"]) == 0
    assert main(cmd) == 2                                 # a rerun never mixes sessions
    out = tmp_path / "runs" / "ch05" / "full-summarise_limits=True.jsonl"
    records = load(out)
    assert [(r.ticket_id, r.repeat) for r in records] == [
        ("P04", 0), ("P05", 0), ("P04", 1), ("P05", 1)
    ]
    assert all(r.faults["summarise_limits"] is True for r in records)
    capsys.readouterr()
    assert main(["score", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "payload P04 (copy of T01)" in printed and "payload P05 (copy of T02)" in printed
    assert "  total: 0/0 correct" in printed
