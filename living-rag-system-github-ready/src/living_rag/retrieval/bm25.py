from __future__ import annotations

from dataclasses import dataclass
from typing import List

from rank_bm25 import BM25Okapi

from ..utils import tokenize

@dataclass
class BM25Index:
    chunk_ids: list[str]
    texts: list[str]
    metas: list[dict]
    bm25: BM25Okapi

    @classmethod
    def build(cls, chunks: list[dict]) -> "BM25Index":
        chunk_ids = [c["id"] for c in chunks]
        texts = [c["text"] for c in chunks]
        metas = [c.get("meta", {}) for c in chunks]
        tokenized = [tokenize(t) for t in texts]
        bm25 = BM25Okapi(tokenized)
        return cls(chunk_ids=chunk_ids, texts=texts, metas=metas, bm25=bm25)

    def search(self, query: str, top_k: int = 8) -> list[dict]:
        qtok = tokenize(query)
        scores = self.bm25.get_scores(qtok)
        import numpy as np
        idx = np.argsort(scores)[::-1][:top_k]
        out = []
        for i in idx:
            out.append({
                "id": self.chunk_ids[int(i)],
                "score": float(scores[int(i)]),
                "text": self.texts[int(i)],
                "meta": self.metas[int(i)],
            })
        return out
