from __future__ import annotations

import subprocess
import time
from pathlib import Path

from ..config import Settings
from .pipeline import ingest_incremental

def _git_head(repo: Path) -> str | None:
    try:
        out = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        return None

def watch_git_repo(settings: Settings, repo: Path, poll_s: float = 5.0) -> None:
    repo = repo.resolve()
    last = _git_head(repo)
    if last is None:
        raise RuntimeError(f"Not a git repo: {repo}")
    # Ingest once at start
    ingest_incremental(settings, repo)

    while True:
        time.sleep(poll_s)
        cur = _git_head(repo)
        if cur and cur != last:
            last = cur
            ingest_incremental(settings, repo)
