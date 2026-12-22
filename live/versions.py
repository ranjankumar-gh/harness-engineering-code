"""Which code, tickets and labels produced a run record.

A record carries `code_commit`, `tickets_digest` and `labels_digest` so an old record
cannot be silently re-scored against labels that have since changed. All three are
optional on `RunRecord`: records written before them score unchanged.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: Tracked paths whose uncommitted changes mark the commit "-dirty".
TRACKED = ("harness", "live", "policies")


def code_commit(root: Path = ROOT) -> str:
    """Short HEAD SHA of ROOT, plus `-dirty` if tracked files under harness/, live/ or
    policies/ have uncommitted changes. `unknown` when git cannot answer."""
    try:
        sha = _git(root, "rev-parse", "--short", "HEAD")
        dirty = _git(root, "status", "--porcelain", "--untracked-files=no", "--", *TRACKED)
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{sha}-dirty" if dirty else sha


def _git(root: Path, *args: str) -> str:
    out = subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
    )
    return out.stdout.strip()


def digest(folder: Path) -> str:
    """First 12 hex of sha256 over every `*.toml` under FOLDER, in path order.

    Each file contributes its relative path and its bytes with line endings normalised,
    so a Windows checkout and a Linux one agree."""
    h = hashlib.sha256()
    for path in sorted(folder.rglob("*.toml")):
        h.update(path.relative_to(folder).as_posix().encode() + b"\0")
        h.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()[:12]


def tickets_digest(folder: Path | None = None) -> str:
    from live.tickets import TICKETS

    return digest(folder or TICKETS)


def labels_digest(folder: Path | None = None) -> str:
    from live.tickets import LABELS

    return digest(folder or LABELS)
