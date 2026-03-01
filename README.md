# Living RAG System (auto-updating vector index + hybrid retrieval + Phoenix observability)

This repo is a **"Living RAG"** reference implementation:

- **Living ingestion**: watches a data source (local folder or local git repo) and **incrementally updates** a Qdrant vector index when files change.
- **Hybrid search**: combines **BM25 keyword search** with **dense vector retrieval**, fused using **Reciprocal Rank Fusion (RRF)**.
- **Observability**: OpenTelemetry spans for **retrieval latency vs generation latency** and per-chunk scoring/explanations, viewable in **Arize Phoenix**.

## Quickstart

### 1) Start dependencies (Qdrant + Phoenix)

```bash
docker compose up -d
```

- Phoenix UI: http://localhost:6006
- Qdrant: http://localhost:6333

### 2) Install + run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install -e ".[dev]"
```

### 3) Ingest sample docs

```bash
lrag ingest --source data/source_docs
```

### 4) Ask a question (API)

```bash
lrag serve
# Open: http://127.0.0.1:8000/docs
```

Example request:

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query":"What is our password reset policy?","top_k":6}'
```

### 5) Watch for changes ("Living" mode)

In one terminal:

```bash
lrag watch --source data/source_docs
```

Edit any file in `data/source_docs/` and the system will re-chunk + re-embed + upsert only changed chunks.

### 6) Dashboard (latency + freshness + retrieval explanations)

```bash
lrag dashboard
# http://localhost:8501
```

## Embeddings
Default is a **deterministic hash embedding** (no downloads). For higher quality:

```bash
export LRAG_EMBEDDINGS_BACKEND=sentence_transformers
```

This uses `sentence-transformers` (downloads a model on first run).

## Phoenix tracing
By default, traces are sent to local Phoenix:

```bash
export PHOENIX_COLLECTOR_ENDPOINT="http://localhost:6006"
export PHOENIX_PROJECT_NAME="living-rag"
```

## Notes
- BM25 is computed with `rank-bm25`. For large corpora, replace this with Elasticsearch/OpenSearch BM25.
- Dense vectors are stored in Qdrant. For hybrid at scale, you can also use Qdrant sparse vectors; this repo keeps BM25 explicit for clarity.

## Repo layout
- `src/living_rag/ingest/` incremental ingestion + state
- `src/living_rag/retrieval/` BM25 + dense + RRF fusion + freshness boost
- `src/living_rag/observability/` Phoenix/OpenTelemetry spans and event logs
- `src/living_rag/api/` FastAPI app
- `apps/dashboard.py` Streamlit dashboard

