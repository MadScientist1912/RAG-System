from __future__ import annotations

import json
from pathlib import Path
import time

import pandas as pd
import streamlit as st

ARTIFACTS = Path("artifacts")
EVENTS = ARTIFACTS / "events.jsonl"
STATE = ARTIFACTS / "state.json"

st.set_page_config(page_title="Living RAG Dashboard", layout="wide")

st.title("Living RAG Dashboard")
st.caption("Retrieval latency vs generation latency • Freshness • Hybrid (BM25 + dense) explanations")

colA, colB, colC, colD = st.columns(4)
with colA:
    st.metric("Phoenix UI", "http://localhost:6006")
with colB:
    st.metric("Qdrant", "http://localhost:6333")
with colC:
    st.metric("Events file", str(EVENTS))
with colD:
    st.metric("State file", str(STATE))

def load_events() -> pd.DataFrame:
    if not EVENTS.exists():
        return pd.DataFrame()
    rows = []
    for line in EVENTS.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["ts"], unit="s", utc=True)
    return df.sort_values("ts")

df = load_events()

tab1, tab2, tab3 = st.tabs(["Latency", "Freshness / Index", "Retrieval Explain"])

with tab1:
    st.subheader("Latency (retrieval vs generation)")
    if df.empty:
        st.info("No events yet. Run `lrag ingest` then hit the /query endpoint.")
    else:
        r = df[df["type"] == "retrieve"].copy()
        g = df[df["type"] == "generate"].copy()

        c1, c2 = st.columns(2)
        with c1:
            if not r.empty:
                st.line_chart(r.set_index("ts")[["dense_latency_ms", "bm25_latency_ms"]])
            else:
                st.info("No retrieval events yet.")
        with c2:
            if not g.empty:
                st.line_chart(g.set_index("ts")[["generation_latency_ms"]])
            else:
                st.info("No generation events yet.")

        st.subheader("Latest timings")
        if not r.empty:
            st.write(r.tail(5)[["ts", "query", "dense_latency_ms", "bm25_latency_ms", "top_k"]])
        if not g.empty:
            st.write(g.tail(5)[["ts", "query", "generation_latency_ms"]])

with tab2:
    st.subheader("Index state + freshness")
    if not STATE.exists():
        st.info("No state.json yet. Run `lrag ingest`.")
    else:
        state = json.loads(STATE.read_text(encoding="utf-8"))
        files = state.get("files", {})
        rows = []
        now = time.time()
        for p, fs in files.items():
            mtime = float(fs.get("mtime", 0.0) or 0.0)
            age_days = (now - mtime) / 86400.0 if mtime else None
            rows.append({
                "path": p,
                "chunks": len(fs.get("chunk_ids", [])),
                "mtime": pd.to_datetime(mtime, unit="s", utc=True) if mtime else None,
                "age_days": age_days,
            })
        sdf = pd.DataFrame(rows).sort_values("age_days", ascending=True)
        st.dataframe(sdf, use_container_width=True)
        if not sdf.empty:
            st.bar_chart(sdf.set_index("path")[["chunks"]])

with tab3:
    st.subheader("Why was a chunk retrieved?")
    r = df[df["type"] == "retrieve"].copy()
    if r.empty:
        st.info("No retrieval events yet.")
    else:
        # pick a retrieval event
        options = [
            f"{row.ts} | {row.query[:70]}"
            for row in r.itertuples()
        ]
        idx = st.selectbox("Select retrieval event", list(range(len(options))), format_func=lambda i: options[i])
        row = r.iloc[int(idx)]
        st.write({"query": row.get("query"), "dense_latency_ms": row.get("dense_latency_ms"), "bm25_latency_ms": row.get("bm25_latency_ms")})
        results = row.get("results", [])
        if isinstance(results, str):
            try:
                results = json.loads(results)
            except Exception:
                results = []
        if results:
            edf = pd.DataFrame(results)
            st.dataframe(edf, use_container_width=True)
        else:
            st.info("No per-result info found in this event.")

st.divider()
st.caption("Tip: Open Phoenix and inspect traces to see span timings and attributes per request.")
