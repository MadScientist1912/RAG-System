from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct

@dataclass
class QdrantStore:
    url: str
    collection: str
    dim: int

    def client(self) -> QdrantClient:
        return QdrantClient(url=self.url)

    def ensure_collection(self) -> None:
        c = self.client()
        existing = {col.name for col in c.get_collections().collections}
        if self.collection in existing:
            return
        c.create_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
        )

    def upsert(self, points: list[PointStruct]) -> None:
        c = self.client()
        self.ensure_collection()
        c.upsert(collection_name=self.collection, points=points)

    def delete_by_ids(self, ids: list[str]) -> None:
        if not ids:
            return
        c = self.client()
        c.delete(collection_name=self.collection, points_selector=ids)

    def search(self, query_vector: np.ndarray, limit: int = 8) -> list[dict]:
        c = self.client()
        self.ensure_collection()
        res = c.search(
            collection_name=self.collection,
            query_vector=query_vector.tolist(),
            limit=limit,
            with_payload=True,
        )
        out = []
        for r in res:
            out.append({
                "id": str(r.id),
                "score": float(r.score),
                "payload": r.payload or {},
            })
        return out
