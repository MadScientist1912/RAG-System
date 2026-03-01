from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

@dataclass
class FileState:
    sha1: str
    mtime: float
    chunk_ids: list[str] = field(default_factory=list)

@dataclass
class IndexState:
    version: int = 1
    files: dict[str, FileState] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> "IndexState":
        if not path.exists():
            return cls()
        raw = json.loads(path.read_text(encoding="utf-8"))
        st = cls(version=int(raw.get("version", 1)))
        files: dict[str, FileState] = {}
        for p, fs in raw.get("files", {}).items():
            files[p] = FileState(
                sha1=str(fs["sha1"]),
                mtime=float(fs.get("mtime", 0.0)),
                chunk_ids=list(fs.get("chunk_ids", [])),
            )
        st.files = files
        return st

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = {
            "version": self.version,
            "files": {p: {"sha1": fs.sha1, "mtime": fs.mtime, "chunk_ids": fs.chunk_ids} for p, fs in self.files.items()},
        }
        path.write_text(json.dumps(raw, indent=2, sort_keys=True), encoding="utf-8")
