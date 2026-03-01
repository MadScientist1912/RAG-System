from __future__ import annotations

import os
from pathlib import Path

import pytest

from living_rag.config import get_settings
from living_rag.ingest.pipeline import ingest_incremental
from living_rag.retrieval.hybrid import HybridRetriever

def _qdrant_up(url: str) -> bool:
    import httpx
    try:
        r = httpx.get(url.rstrip("/") + "/collections", timeout=2.0)
        return r.status_code == 200
    except Exception:
        return False

@pytest.mark.skipif(not _qdrant_up(os.getenv("LRAG_QDRANT_URL", "http://localhost:6333")), reason="Qdrant not running")
def test_ingest_and_retrieve(tmp_path: Path):
    settings = get_settings()
    # point to sample docs in repo
    res = ingest_incremental(settings, Path("data/source_docs"))
    assert res.total_chunks > 0

    retriever = HybridRetriever.from_state(settings)
    out = retriever.retrieve("password reset", top_k=3)
    assert len(out) == 3
    assert any("password" in (c.get("text","").lower()) for c in out)
