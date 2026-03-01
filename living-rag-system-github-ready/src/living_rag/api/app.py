from __future__ import annotations

import time
from fastapi import FastAPI
from pydantic import BaseModel, Field

from ..config import get_settings
from ..ingest.pipeline import ingest_incremental
from ..retrieval.hybrid import HybridRetriever
from ..generation import SimpleGenerator

app = FastAPI(title="Living RAG API", version="0.1.0")

class QueryRequest(BaseModel):
    query: str
    top_k: int = Field(default=8, ge=1, le=50)

class QueryResponse(BaseModel):
    answer: str
    retrieved: list[dict]
    timings: dict

@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    settings = get_settings()

    t0 = time.time()
    retriever = HybridRetriever.from_state(settings)
    load_ms = (time.time() - t0) * 1000.0

    t1 = time.time()
    contexts = retriever.retrieve(req.query, top_k=req.top_k)
    retrieval_ms = (time.time() - t1) * 1000.0

    gen = SimpleGenerator(settings)
    t2 = time.time()
    answer = gen.generate(req.query, contexts)
    gen_ms = (time.time() - t2) * 1000.0

    return QueryResponse(
        answer=answer,
        retrieved=[
            {
                "id": c["id"],
                "score": c["score"],
                "rrf_dense": c.get("rrf_dense"),
                "rrf_bm25": c.get("rrf_bm25"),
                "freshness": c.get("freshness"),
                "source_path": (c.get("payload") or {}).get("source_path"),
                "chunk_index": (c.get("payload") or {}).get("chunk_index"),
            }
            for c in contexts
        ],
        timings={"load_ms": load_ms, "retrieval_ms": retrieval_ms, "generation_ms": gen_ms},
    )

@app.post("/ingest")
def ingest():
    settings = get_settings()
    res = ingest_incremental(settings, settings.source_path)
    return res.__dict__

@app.get("/health")
def health():
    return {"ok": True}
