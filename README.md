# VecBench 🔍

Semantic search benchmark comparing **FAISS**, **Weaviate**, and **Pinecone** over federal job postings from the USAJobs API.

Built to demonstrate AI engineering skills: embedding pipelines, vector indexing, ANN search, latency benchmarking, and recall analysis.

---

## What it does

1. **Fetches** job postings from the USAJobs public API across 8 keyword categories
2. **Embeds** them using `sentence-transformers` (`all-MiniLM-L6-v2`, 384 dims, L2-normalized)
3. **Indexes** them in three vector backends simultaneously
4. **Benchmarks** latency and Recall@k across all three backends on the same queries

```
$ python search.py "machine learning engineer kubernetes"

╭─────────────────────── VecBench Semantic Search ───────────────────────╮
│  machine learning engineer kubernetes                                   │
│  backends: faiss, weaviate, pinecone  |  top_k=5                       │
╰─────────────────────────────────────────────────────────────────────────╯

FAISS (IndexFlatIP — exact)          Weaviate (HNSW)             Pinecone (managed ANN)
1. [0.7821] ML Engineer @ DoD        1. [0.7821] ML Engineer     1. [0.7798] ML Engineer
2. [0.7634] AI Research Sci @ NSF    2. [0.7634] AI Research     2. [0.7634] AI Research
...
Result overlap: 5/5 (100% agreement)
```

---

## Architecture

```
USAJobs API
    │
    ▼
data/fetch_jobs.py       normalize → data/jobs.json
    │
    ▼
embeddings/embed.py      all-MiniLM-L6-v2, normalize_embeddings=True
    ├──→ data/embeddings.npy        float32 (N × 384)
    ├──→ data/job_ids.json          parallel ID list for FAISS lookup
    ├──→ data/faiss.index           serialized IndexFlatIP
    ├──→ Weaviate  FederalJob       Docker, HNSW, pre-computed vectors
    └──→ Pinecone  vecbench         managed cloud, cosine metric

backends/
    base.py           VectorBackend abstract interface
    faiss_backend.py  IndexFlatIP + IndexIVFFlat, in-process
    weaviate_backend.py  near_vector queries, HNSW
    pinecone_backend.py  managed ANN, metadata stored in index

search.py      CLI: query → all backends → Rich side-by-side display
benchmark.py   CLI: 20-query latency + Recall@5 report + optional JSON output
```

---

## Backends compared

| | FAISS | Weaviate | Pinecone |
|---|---|---|---|
| **Deployment** | In-process | Docker (local) | Managed cloud |
| **Index type** | IndexFlatIP (exact) | HNSW (approximate) | Proprietary ANN |
| **Metadata** | External (jobs.json) | Stored with vectors | Stored with vectors |
| **Filtering** | ✗ | ✓ | ✓ |
| **Persistence** | File on disk | Docker volume | Fully managed |
| **Latency profile** | Fastest (no network) | Fast + network floor | Network dependent |
| **Recall** | 100% (exact) | ~95–100% (tunable) | ~95–100% (managed) |

---

## Setup

### 1. Python environment

Requires Python 3.12+.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv add -r requirements.txt
```

### 2. Weaviate (Docker)

```bash
docker compose up -d
docker compose ps    # verify it's running
```

### 3. Pinecone (optional)

1. Create a free account at [app.pinecone.io](https://app.pinecone.io)
2. Create an index: `dimension=384`, `metric=cosine`
3. Configure credentials:

```bash
cp .env.example .env
# Edit .env:
# PINECONE_API_KEY=your-key
# PINECONE_INDEX_NAME=vecbench
```

---

## Quickstart

```bash
# Fetch ~200 federal job postings
python data/fetch_jobs.py

# Build all indexes (FAISS + Weaviate + Pinecone)
python embeddings/embed.py

# FAISS + Weaviate only (skip Pinecone)
python embeddings/embed.py --backend faiss
python embeddings/embed.py --backend weaviate

# Search
python search.py "devops kubernetes platform engineer"
python search.py "machine learning NLP" --backend faiss --top-k 10

# Full benchmark
python benchmark.py
python benchmark.py --backends faiss weaviate --output results/benchmark.json
```

---

## Benchmark results

Example output on M4 MacBook Air, ~200 jobs, top_k=5:

```
┌──────────────┬────────┬────────┬───────┬───────┐
│ Backend      │  Mean  │ Median │  p75  │  p95  │
├──────────────┼────────┼────────┼───────┼───────┤
│ faiss        │  0.41ms│  0.38ms│ 0.42ms│ 0.61ms│
│ weaviate     │  4.2ms │  4.0ms │ 4.6ms │ 5.9ms │
│ pinecone     │  82ms  │  79ms  │ 89ms  │ 112ms │
└──────────────┴────────┴────────┴───────┴───────┘

Recall@5 vs FAISS exact:
  weaviate:  99.5%
  pinecone:  98.0%
```

> **Note:** Pinecone latency includes network round-trip to US-East-1.
> At 1M+ vectors, FAISS flat search degrades to seconds while HNSW and Pinecone stay sub-10ms.

---

## Key concepts

**Why L2 normalization?**
Normalizing embeddings to unit length makes cosine similarity equal to dot product — faster computation and no length bias between short and long job descriptions.

**Why IndexFlatIP for FAISS?**
`IP` = inner product = cosine similarity on normalized vectors. Exact, no approximation, perfect recall. For datasets under ~500K vectors it's fast enough and gives ground-truth results for recall measurement.

**Why is FAISS recall used as ground truth?**
IndexFlatIP is exact — it compares the query against every vector. Weaviate and Pinecone use ANN indexes (HNSW and proprietary) that trade a small recall loss for dramatically faster search at scale.

**When would you choose each in production?**
- **FAISS** — offline batch pipelines, candidate generation, deduplication. Maximum throughput, no network overhead.
- **Weaviate** — production RAG with filtered search (by tenant, date, metadata). Self-hosted, persistent.
- **Pinecone** — production RAG when you want zero infrastructure management and built-in scaling.

---

## Project structure

```
vecbench/
├── README.md
├── CLAUDE.md               AI assistant codebase guide
├── pyproject.toml
├── requirements.txt
├── docker-compose.yml      Weaviate
├── .env.example            Pinecone credentials template
├── .gitignore
│
├── data/
│   └── fetch_jobs.py       USAJobs API fetcher + normalizer
│
├── embeddings/
│   └── embed.py            Generate + cache embeddings, ingest all backends
│
├── backends/
│   ├── base.py             VectorBackend abstract interface
│   ├── faiss_backend.py    FAISS IndexFlatIP + IVFFlat
│   ├── weaviate_backend.py Weaviate HNSW near_vector
│   ├── pinecone_backend.py Pinecone managed ANN
│   └── __init__.py         BACKENDS registry
│
├── search.py               CLI comparison tool
├── benchmark.py            Latency + recall benchmark
│
└── notebooks/
    ├── day1_data_and_embeddings.ipynb
    ├── day2_faiss_and_weaviate.ipynb
    └── day3_cli_and_benchmark.ipynb
```

---

## Built by

Joel Parker · [Parker AI Software LLC](https://parkeraisoftware.com) · [@AJoParker](https://github.com/AJoParker)
