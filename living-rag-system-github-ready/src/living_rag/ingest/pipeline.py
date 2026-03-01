from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from qdrant_client.http.models import PointStruct

from ..config import Settings
from ..embeddings import get_embedder
from ..utils import chunk_text, file_sha1, sha1_bytes
from ..vectorstore import QdrantStore
from .state import IndexState, FileState
from ..observability.tracing import get_tracer
from ..observability.events import append_event

SUPPORTED_EXT = {".md", ".txt", ".rst"}

def iter_files(root: Path) -> list[Path]:
    paths: list[Path] = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXT:
            paths.append(p)
    return sorted(paths)

def make_chunk_id(file_path: str, chunk_index: int, file_sha: str) -> str:
    key = f"{file_path}::{chunk_index}::{file_sha}".encode("utf-8")
    return sha1_bytes(key)

@dataclass
class IngestResult:
    added_chunks: int
    updated_chunks: int
    deleted_chunks: int
    total_chunks: int
    duration_s: float
    changed_files: int

def ingest_incremental(settings: Settings, source: Path | None = None) -> IngestResult:
    source = (source or settings.source_path).resolve()
    t0 = time.time()
    tracer = get_tracer(settings)

    embedder = get_embedder(settings.embeddings_backend, settings.embedding_dim)
    store = QdrantStore(url=settings.qdrant_url, collection=settings.collection, dim=embedder.dim)
    store.ensure_collection()

    state = IndexState.load(settings.state_path)

    current_files = iter_files(source)
    current_map = {str(p.relative_to(source)): p for p in current_files}
    prev_paths = set(state.files.keys())
    curr_paths = set(current_map.keys())

    removed = sorted(prev_paths - curr_paths)
    kept_or_added = sorted(curr_paths)

    deleted_chunk_ids: list[str] = []
    for rel in removed:
        fs = state.files.get(rel)
        if fs:
            deleted_chunk_ids.extend(fs.chunk_ids)
        state.files.pop(rel, None)

    changed_files = 0
    points: list[PointStruct] = []
    added_chunks = 0
    updated_chunks = 0

    with tracer.start_as_current_span("ingest.run") as span:
        span.set_attribute("source", str(source))
        span.set_attribute("removed_files", len(removed))

        if deleted_chunk_ids:
            store.delete_by_ids(deleted_chunk_ids)

        for rel in kept_or_added:
            path = current_map[rel]
            sha = file_sha1(path)
            mtime = path.stat().st_mtime
            prev = state.files.get(rel)
            if prev and prev.sha1 == sha:
                continue

            changed_files += 1

            if prev and prev.chunk_ids:
                store.delete_by_ids(prev.chunk_ids)

            text = path.read_text(encoding="utf-8", errors="ignore")
            chunks = chunk_text(text)
            new_chunk_ids: list[str] = []
            for i, ch in enumerate(chunks):
                cid = make_chunk_id(rel, i, sha)
                new_chunk_ids.append(cid)
                vec = embedder.embed(ch)
                payload = {
                    "source_path": rel,
                    "chunk_index": i,
                    "text": ch,
                    "mtime": mtime,
                    "sha1": sha,
                }
                points.append(PointStruct(id=cid, vector=vec.tolist(), payload=payload))

            if prev is None:
                added_chunks += len(new_chunk_ids)
            else:
                updated_chunks += len(new_chunk_ids)

            state.files[rel] = FileState(sha1=sha, mtime=mtime, chunk_ids=new_chunk_ids)

        if points:
            store.upsert(points)

        state.save(settings.state_path)

    duration = time.time() - t0
    total_chunks = sum(len(fs.chunk_ids) for fs in state.files.values())
    append_event(settings, {
        "ts": time.time(),
        "type": "ingest",
        "source": str(source),
        "added_chunks": added_chunks,
        "updated_chunks": updated_chunks,
        "deleted_chunks": len(deleted_chunk_ids),
        "total_chunks": total_chunks,
        "duration_s": duration,
        "changed_files": changed_files,
    })
    return IngestResult(
        added_chunks=added_chunks,
        updated_chunks=updated_chunks,
        deleted_chunks=len(deleted_chunk_ids),
        total_chunks=total_chunks,
        duration_s=duration,
        changed_files=changed_files,
    )
