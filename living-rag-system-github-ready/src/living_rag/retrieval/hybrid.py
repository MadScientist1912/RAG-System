from __future__ import annotations

import math
import time
from dataclasses import dataclass

from ..config import Settings
from ..embeddings import get_embedder
from ..vectorstore import QdrantStore
from ..observability.tracing import get_tracer
from ..observability.events import append_event
from ..ingest.state import IndexState
from .bm25 import BM25Index

def _rrf(rank: int, k: int) -> float:
    return 1.0 / (k + rank)

def _freshness_boost(mtime: float, now: float, half_life_days: float) -> float:
    age_days = max(0.0, (now - mtime) / 86400.0)
    if half_life_days <= 0:
        return 0.0
    return math.exp(-math.log(2) * age_days / half_life_days)

@dataclass
class HybridRetriever:
    settings: Settings
    bm25: BM25Index
    store: QdrantStore
    embedder: any

    @classmethod
    def from_state(cls, settings: Settings) -> "HybridRetriever":
        embedder = get_embedder(settings.embeddings_backend, settings.embedding_dim)
        store = QdrantStore(url=settings.qdrant_url, collection=settings.collection, dim=embedder.dim)
        store.ensure_collection()

        state = IndexState.load(settings.state_path)
        client = store.client()

        chunk_ids: list[str] = []
        for fs in state.files.values():
            chunk_ids.extend(fs.chunk_ids)

        chunks: list[dict] = []
        if chunk_ids:
            pts = client.retrieve(collection_name=store.collection, ids=chunk_ids, with_payload=True, with_vectors=False)
            for p in pts:
                payload = p.payload or {}
                chunks.append({
                    "id": str(p.id),
                    "text": str(payload.get("text", "")),
                    "meta": {
                        "source_path": payload.get("source_path"),
                        "chunk_index": payload.get("chunk_index"),
                        "mtime": float(payload.get("mtime", 0.0) or 0.0),
                        "sha1": payload.get("sha1"),
                    }
                })
        bm25 = BM25Index.build(chunks)
        return cls(settings=settings, bm25=bm25, store=store, embedder=embedder)

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict]:
        top_k = top_k or self.settings.top_k
        tracer = get_tracer(self.settings)
        now = time.time()

        with tracer.start_as_current_span("retrieval.hybrid") as span:
            span.set_attribute("top_k", top_k)
            span.set_attribute("alpha_dense", self.settings.alpha_dense)

            t0 = time.time()
            with tracer.start_as_current_span("retrieval.dense"):
                qv = self.embedder.embed(query)
                dense = self.store.search(qv, limit=max(top_k, 12))
            dense_ms = (time.time() - t0) * 1000.0

            t1 = time.time()
            with tracer.start_as_current_span("retrieval.bm25"):
                sparse = self.bm25.search(query, top_k=max(top_k, 12))
            bm25_ms = (time.time() - t1) * 1000.0

            dense_rank = {r["id"]: i + 1 for i, r in enumerate(dense)}
            sparse_rank = {r["id"]: i + 1 for i, r in enumerate(sparse)}
            all_ids = set(dense_rank) | set(sparse_rank)

            payload_map = {}
            for r in dense:
                payload_map[r["id"]] = r.get("payload", {})
            for r in sparse:
                payload_map.setdefault(r["id"], {}).update(r.get("meta", {}))

            fused = []
            for cid in all_ids:
                rrf_dense = _rrf(dense_rank[cid], self.settings.rrf_k) if cid in dense_rank else 0.0
                rrf_bm25 = _rrf(sparse_rank[cid], self.settings.rrf_k) if cid in sparse_rank else 0.0
                base = self.settings.alpha_dense * rrf_dense + (1.0 - self.settings.alpha_dense) * rrf_bm25

                mtime = float(payload_map.get(cid, {}).get("mtime", 0.0) or 0.0)
                fresh = _freshness_boost(mtime, now, self.settings.freshness_half_life_days)
                score = base + self.settings.freshness_weight * fresh

                fused.append({
                    "id": cid,
                    "score": float(score),
                    "rrf_dense": float(rrf_dense),
                    "rrf_bm25": float(rrf_bm25),
                    "freshness": float(fresh),
                    "payload": payload_map.get(cid, {}),
                })

            fused.sort(key=lambda x: x["score"], reverse=True)
            results = fused[:top_k]

            # hydrate text from qdrant
            ids = [r["id"] for r in results]
            # lightweight explanation attributes for tracing UI
            span.set_attribute("retrieval_mode", "hybrid_rrf")
            span.set_attribute("retrieved_ids", ",".join(ids[: min(len(ids), 10)]))
            texts = {}
            if ids:
                client = self.store.client()
                pts = client.retrieve(collection_name=self.store.collection, ids=ids, with_payload=True, with_vectors=False)
                for p in pts:
                    pl = p.payload or {}
                    texts[str(p.id)] = str(pl.get("text", ""))
                    # Ensure payload includes source_path etc.
                    for r in results:
                        if r["id"] == str(p.id):
                            r["payload"] = pl

            for r in results:
                r["text"] = texts.get(r["id"], "")

            span.set_attribute("dense_latency_ms", dense_ms)
            span.set_attribute("bm25_latency_ms", bm25_ms)
            span.set_attribute("retrieved", len(results))

            append_event(self.settings, {
                "ts": now,
                "type": "retrieve",
                "query": query,
                "dense_latency_ms": dense_ms,
                "bm25_latency_ms": bm25_ms,
                "top_k": top_k,
                "results": [
                    {
                        "id": r["id"],
                        "score": r["score"],
                        "rrf_dense": r["rrf_dense"],
                        "rrf_bm25": r["rrf_bm25"],
                        "freshness": r["freshness"],
                        "source_path": (r.get("payload") or {}).get("source_path"),
                        "chunk_index": (r.get("payload") or {}).get("chunk_index"),
                    } for r in results
                ],
            })

            return results
