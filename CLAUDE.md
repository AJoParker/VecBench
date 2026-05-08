# CLAUDE.md — VecBench Codebase Guide

This file is for AI assistants working in this codebase. Read it before making changes.

## What this project is

VecBench is a semantic search benchmark comparing three vector backends — FAISS,
Weaviate, and Pinecone — over a dataset of federal job postings from the USAJobs API.

It is a portfolio project demonstrating AI engineering skills:
embeddings, vector indexing, ANN search, latency benchmarking, and recall analysis.

## Architecture

```
data/fetch_jobs.py     → data/jobs.json          (raw fetch + normalize)
embeddings/embed.py    → data/embeddings.npy      (sentence-transformers)
                       → data/job_ids.json        (parallel ID list for FAISS)
                       → data/faiss.index         (serialized IndexFlatIP)
                       → Weaviate FederalJob       (Docker collection)
                       → Pinecone vecbench index   (managed cloud)

backends/base.py           Abstract VectorBackend interface
backends/faiss_backend.py  FAISS implementation
backends/weaviate_backend.py  Weaviate implementation
backends/pinecone_backend.py  Pinecone implementation
backends/__init__.py       BACKENDS registry dict

search.py      CLI: embed query → search all backends → Rich side-by-side display
benchmark.py   CLI: 20-query latency + Recall@k report across all backends
```

## Key invariants — do not break these

1. **All backends implement VectorBackend** (`backends/base.py`).
   `connect()` returns bool (never raises). `search()` returns `(list[SearchResult], float)`.

2. **L2-normalized vectors everywhere.**
   `embed.py` sets `normalize_embeddings=True`. All backends expect this.
   Mixing normalized and unnormalized vectors silently breaks similarity scores.

3. **FAISS position ↔ job_ids.json alignment.**
   `embeddings[i]` corresponds to `job_ids[i]`. Never shuffle or filter one without the other.

4. **Model consistency.**
   `all-MiniLM-L6-v2` is used everywhere. If you change the model, delete all
   `data/embeddings.npy`, `data/job_ids.json`, and `data/faiss.index` and re-run embed.py.
   Mixing model outputs across index and query silently produces garbage results.

5. **Pinecone stores metadata in the index.**
   Unlike FAISS (which needs `jobs.json` for metadata lookup), Pinecone stores
   title/org/location directly on each vector. `PineconeBackend.search()` returns
   this from `match.metadata` — no secondary lookup needed.

6. **Weaviate collection name is "FederalJob".**
   Hardcoded in `weaviate_backend.py` and `embed.py`. Change both if you rename it.

## Adding a new backend

1. Create `backends/your_backend.py` subclassing `VectorBackend`
2. Implement `connect()`, `search()`, `close()`
3. Add it to `BACKENDS` dict in `backends/__init__.py`
4. Add ingest function to `embeddings/embed.py`
5. It will automatically appear in `search.py` and `benchmark.py`

## Running the full pipeline

```bash
# 1. Fetch data
python data/fetch_jobs.py

# 2. Start Weaviate
docker compose up -d

# 3. Configure Pinecone (optional)
cp .env.example .env
# Edit .env with your PINECONE_API_KEY and PINECONE_INDEX_NAME

# 4. Build all indexes
python embeddings/embed.py

# 5. Search
python search.py "machine learning engineer kubernetes"

# 6. Benchmark
python benchmark.py --output results/benchmark.json
```

## Dependencies

- Python 3.12+ (faiss-cpu 1.13.2 uses cp310-abi3 wheel — works on 3.10+)
- faiss-cpu 1.13.2 (not 1.9.0 — no arm64 wheels for that version)
- Install with uv: `uv add -r requirements.txt`

## Owner

Joel Parker / Parker Software LLC
GitHub: AJoParker
