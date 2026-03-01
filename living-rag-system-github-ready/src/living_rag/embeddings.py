from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Protocol

from .utils import tokenize

class Embedder(Protocol):
    dim: int
    def embed(self, text: str) -> np.ndarray: ...

@dataclass
class HashEmbedder:
    dim: int = 384

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = tokenize(text)
        if not tokens:
            return vec
        import hashlib
        for t in tokens:
            hh = int(hashlib.sha1(t.encode("utf-8")).hexdigest()[:8], 16)
            idx = hh % self.dim
            vec[idx] += 1.0
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self._model = SentenceTransformer(model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, text: str) -> np.ndarray:
        emb = self._model.encode([text], normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(emb[0], dtype=np.float32)

def get_embedder(backend: str, dim: int) -> Embedder:
    backend = (backend or "hash").lower()
    if backend in {"hash", "hashed"}:
        return HashEmbedder(dim=dim)
    if backend in {"sentence_transformers", "st", "sbert"}:
        return SentenceTransformerEmbedder()
    raise ValueError(f"Unknown embeddings backend: {backend}")
