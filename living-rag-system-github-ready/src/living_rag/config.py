from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class Settings:
    # Data source
    source_path: Path = Path(os.getenv("LRAG_SOURCE", "data/source_docs")).resolve()

    # Qdrant
    qdrant_url: str = os.getenv("LRAG_QDRANT_URL", "http://localhost:6333")
    collection: str = os.getenv("LRAG_COLLECTION", "living_rag_chunks")

    # Embeddings
    embeddings_backend: str = os.getenv("LRAG_EMBEDDINGS_BACKEND", "hash")  # hash | sentence_transformers
    embedding_dim: int = int(os.getenv("LRAG_EMBEDDING_DIM", "384"))

    # Hybrid retrieval
    top_k: int = int(os.getenv("LRAG_TOP_K", "8"))
    rrf_k: int = int(os.getenv("LRAG_RRF_K", "60"))  # RRF constant
    alpha_dense: float = float(os.getenv("LRAG_ALPHA_DENSE", "0.55"))  # weight for dense vs bm25
    freshness_half_life_days: float = float(os.getenv("LRAG_FRESHNESS_HALF_LIFE_DAYS", "14"))
    freshness_weight: float = float(os.getenv("LRAG_FRESHNESS_WEIGHT", "0.10"))

    # Artifacts
    artifacts_dir: Path = Path(os.getenv("LRAG_ARTIFACTS_DIR", "artifacts")).resolve()
    state_path: Path = artifacts_dir / "state.json"
    events_path: Path = artifacts_dir / "events.jsonl"

    # Observability (Phoenix)
    phoenix_project_name: str = os.getenv("PHOENIX_PROJECT_NAME", "living-rag")
    phoenix_endpoint: str = os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:6006")
    enable_tracing: bool = os.getenv("LRAG_TRACING", "1") not in {"0", "false", "False"}

def get_settings() -> Settings:
    s = Settings()
    s.artifacts_dir.mkdir(parents=True, exist_ok=True)
    return s
