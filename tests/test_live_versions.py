"""Run records carry the code, ticket and label versions that produced them. Offline."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from live.__main__ import main, stale_labels_warnings
from live.loop import run_ticket
from live.model import ModelTurn, ScriptedModel
from live.records import RunRecord, load
from live.variants import BARE
from live.versions import code_commit, digest, labels_digest, tickets_digest
from tests.test_live_loop import a_ticket, final

ROOT = Path(__file__).resolve().parents[1]


def git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        check=True, capture_output=True,
    )


def make_repo(tmp: Path) -> Path:
    repo = tmp / "repo"
    (repo / "live").mkdir(parents=True)
    (repo / "live" / "a.py").write_text("x = 1\n", encoding="utf-8")
    git(repo, "init", "-q")
    git(repo, "add", "--", "live/a.py")
    git(repo, "commit", "-q", "-m", "init")
    return repo


def test_record_has_the_three_fields_in_format(tmp_path: Path) -> None:
    turn = ModelTurn(text=final(), tool_calls=(), tokens_in=1, tokens_out=1, cached_in=0)
    rec = run_ticket(
        a_ticket(), ScriptedModel([turn]), BARE,
        chapter="t", repeat=0, budget_path=tmp_path / "budget.yml",
    )
    assert rec.code_commit is not None
    assert re.fullmatch(r"([0-9a-f]{7,}(-dirty)?|unknown)", rec.code_commit)
    assert rec.tickets_digest is not None and re.fullmatch(r"[0-9a-f]{12}", rec.tickets_digest)
    assert rec.labels_digest is not None and re.fullmatch(r"[0-9a-f]{12}", rec.labels_digest)
    assert rec.tickets_digest == tickets_digest()
    assert rec.labels_digest == labels_digest()


def test_clean_tree_has_no_suffix_and_dirty_tree_has(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    clean = code_commit(repo)
    assert re.fullmatch(r"[0-9a-f]{7,}", clean)
    (repo / "live" / "a.py").write_text("x = 2\n", encoding="utf-8")
    assert code_commit(repo) == f"{clean}-dirty"


def test_untracked_file_does_not_make_it_dirty(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    clean = code_commit(repo)
    (repo / "live" / "new.py").write_text("y = 1\n", encoding="utf-8")
    assert code_commit(repo) == clean


def test_change_outside_watched_paths_is_not_dirty(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    (repo / "README.md").write_text("a\n", encoding="utf-8")
    git(repo, "add", "--", "README.md")
    git(repo, "commit", "-q", "-m", "readme")
    clean = code_commit(repo)
    (repo / "README.md").write_text("b\n", encoding="utf-8")
    assert code_commit(repo) == clean


def test_no_git_gives_unknown(tmp_path: Path) -> None:
    assert code_commit(tmp_path / "nowhere") == "unknown"


def test_digest_follows_content_and_ignores_line_endings(tmp_path: Path) -> None:
    (tmp_path / "a.toml").write_bytes(b"k = 1\r\n")
    first = digest(tmp_path)
    (tmp_path / "a.toml").write_bytes(b"k = 1\n")
    assert digest(tmp_path) == first
    (tmp_path / "a.toml").write_bytes(b"k = 2\n")
    assert digest(tmp_path) != first


@pytest.mark.parametrize(
    ("argv", "total"),
    [
        (["score", "runs/ch07/full-format_drift=0.3.jsonl"], "total: 56/60"),
        (["score", "runs/ch07/without-structured-output-format_drift=0.3.jsonl"],
         "total: 45/60"),
        (["score", "--as", "reject", "runs/ch07/full-format_drift=0.3.jsonl"], "total: 47/60"),
    ],
)
def test_committed_ch07_records_score_unchanged(
    argv: list[str], total: str, capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(ROOT)
    assert main(argv) == 0
    cap = capsys.readouterr()
    assert total in cap.out
    assert "warning: records were run against labels" not in cap.err
    assert all(r.labels_digest is None for r in load(ROOT / argv[-1]))


def sample(labels: str | None, tmp: Path) -> RunRecord:
    turn = ModelTurn(text=final(), tool_calls=(), tokens_in=1, tokens_out=1, cached_in=0)
    rec = run_ticket(
        a_ticket(), ScriptedModel([turn]), BARE,
        chapter="t", repeat=0, budget_path=tmp / "budget.yml",
    )
    return rec.model_copy(update={"labels_digest": labels})


def test_warning_fires_only_on_a_differing_digest(tmp_path: Path) -> None:
    assert stale_labels_warnings([sample(None, tmp_path)]) == []
    assert stale_labels_warnings([sample(labels_digest(), tmp_path)]) == []
    old = sample("000000000000", tmp_path)
    warn = stale_labels_warnings([old, old])
    assert len(warn) == 1 and "000000000000" in warn[0]
