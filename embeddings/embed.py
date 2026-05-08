"""
embeddings/embed.py
--------------------
Generates sentence embeddings for all jobs and ingests them into
one or more vector backends.

Usage:
    python embeddings/embed.py                        # FAISS + Weaviate
    python embeddings/embed.py --backend faiss        # FAISS only
    python embeddings/embed.py --backend weaviate     # Weaviate only
    python embeddings/embed.py --backend pinecone     # Pinecone only
    python embeddings/embed.py --backend all          # all three

Outputs:
    data/embeddings.npy   float32 matrix (N, 384)
    data/job_ids.json     parallel ID list for FAISS
    data/faiss.index      serialized IndexFlatIP (if --backend includes faiss)
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("embed")

JOBS_PATH       = ROOT / "data" / "jobs.json"
EMBEDDINGS_PATH = ROOT / "data" / "embeddings.npy"
IDS_PATH        = ROOT / "data" / "job_ids.json"
MODEL_NAME      = "all-MiniLM-L6-v2"
EMBEDDING_DIM   = 384
BATCH_SIZE      = 64
PINECONE_BATCH  = 100  # Pinecone upsert batch size


def load_jobs() -> list[dict]:
    if not JOBS_PATH.exists():
        logger.error("Jobs file not found: %s — run data/fetch_jobs.py first", JOBS_PATH)
        sys.exit(1)
    jobs = json.loads(JOBS_PATH.read_text())
    logger.info("Loaded %d jobs from %s", len(jobs), JOBS_PATH)
    return jobs


def generate_embeddings(jobs: list[dict]) -> tuple[np.ndarray, list[str]]:
    """Embed search_text for all jobs. Returns (embeddings, ids)."""
    logger.info("Loading model: %s", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME)

    texts = [job["search_text"] for job in jobs]
    ids   = [job["id"] for job in jobs]

    logger.info("Embedding %d jobs (batch_size=%d)...", len(texts), BATCH_SIZE)
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    # Sanity checks
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-5):
        logger.warning("Some vectors not unit-norm after encoding — check model output")
    if np.isnan(embeddings).any() or np.isinf(embeddings).any():
        logger.error("NaN or Inf detected in embeddings — aborting")
        sys.exit(1)

    logger.info("Embeddings generated: shape=%s dtype=%s", embeddings.shape, embeddings.dtype)
    return embeddings, ids


def save_embeddings(embeddings: np.ndarray, ids: list[str]) -> None:
    np.save(EMBEDDINGS_PATH, embeddings)
    IDS_PATH.write_text(json.dumps(ids, indent=2))
    logger.info("Saved embeddings → %s  (%s KB)", EMBEDDINGS_PATH, f"{EMBEDDINGS_PATH.stat().st_size // 1024}")
    logger.info("Saved job IDs   → %s", IDS_PATH)


def ingest_faiss(embeddings: np.ndarray) -> None:
    from backends.faiss_backend import FAISSBackend
    FAISSBackend.build_and_save(embeddings)


def ingest_weaviate(jobs: list[dict], embeddings: np.ndarray) -> None:
    try:
        import weaviate
        from weaviate.classes.config import Configure, DataType, Property
    except ImportError:
        logger.error("weaviate-client not installed")
        return

    try:
        client = weaviate.connect_to_local(host="localhost", port=8080)
    except Exception as e:
        logger.error("Weaviate not reachable: %s — is Docker running?", e)
        return

    COLLECTION = "FederalJob"
    try:
        if client.collections.exists(COLLECTION):
            logger.info("Dropping existing '%s' collection...", COLLECTION)
            client.collections.delete(COLLECTION)

        client.collections.create(
            name=COLLECTION,
            vectorizer_config=Configure.Vectorizer.none(),
            properties=[
                Property(name="job_id",         data_type=DataType.TEXT),
                Property(name="title",          data_type=DataType.TEXT),
                Property(name="organization",   data_type=DataType.TEXT),
                Property(name="department",     data_type=DataType.TEXT),
                Property(name="location",       data_type=DataType.TEXT),
                Property(name="qualifications", data_type=DataType.TEXT),
                Property(name="url",            data_type=DataType.TEXT),
                Property(name="min_salary",     data_type=DataType.TEXT),
                Property(name="max_salary",     data_type=DataType.TEXT),
            ],
        )

        collection = client.collections.get(COLLECTION)
        logger.info("Ingesting %d jobs into Weaviate...", len(jobs))

        with collection.batch.dynamic() as batch:
            for i, job in enumerate(tqdm(jobs, desc="Weaviate ingest")):
                batch.add_object(
                    properties={k: job.get(k, "") for k in [
                        "id", "title", "organization", "department",
                        "location", "qualifications", "url", "min_salary", "max_salary",
                    ] if k != "id"},
                    vector=embeddings[i].tolist(),
                )
                # Fix: job_id stored separately since 'id' is reserved in Weaviate
                # Re-add with correct key
            
        # Re-ingest with job_id as explicit property
        client.collections.delete(COLLECTION)
        client.collections.create(
            name=COLLECTION,
            vectorizer_config=Configure.Vectorizer.none(),
            properties=[
                Property(name="job_id",         data_type=DataType.TEXT),
                Property(name="title",          data_type=DataType.TEXT),
                Property(name="organization",   data_type=DataType.TEXT),
                Property(name="department",     data_type=DataType.TEXT),
                Property(name="location",       data_type=DataType.TEXT),
                Property(name="qualifications", data_type=DataType.TEXT),
                Property(name="url",            data_type=DataType.TEXT),
                Property(name="min_salary",     data_type=DataType.TEXT),
                Property(name="max_salary",     data_type=DataType.TEXT),
            ],
        )
        collection = client.collections.get(COLLECTION)
        with collection.batch.dynamic() as batch:
            for i, job in enumerate(tqdm(jobs, desc="Weaviate ingest")):
                batch.add_object(
                    properties={
                        "job_id":         job["id"],
                        "title":          job.get("title", ""),
                        "organization":   job.get("organization", ""),
                        "department":     job.get("department", ""),
                        "location":       job.get("location", ""),
                        "qualifications": job.get("qualifications", ""),
                        "url":            job.get("url", ""),
                        "min_salary":     job.get("min_salary", ""),
                        "max_salary":     job.get("max_salary", ""),
                    },
                    vector=embeddings[i].tolist(),
                )

        final_count = collection.aggregate.over_all(total_count=True).total_count
        logger.info("Weaviate ingestion complete: %d objects", final_count)

    finally:
        client.close()


def ingest_pinecone(jobs: list[dict], embeddings: np.ndarray) -> None:
    from backends.pinecone_backend import PineconeBackend

    backend = PineconeBackend()
    if not backend.connect():
        logger.error("Pinecone ingest aborted — could not connect")
        return

    logger.info("Ingesting %d jobs into Pinecone (batch_size=%d)...", len(jobs), PINECONE_BATCH)
    success = 0
    for i in range(0, len(jobs), PINECONE_BATCH):
        batch_jobs = jobs[i:i + PINECONE_BATCH]
        batch_vecs = embeddings[i:i + PINECONE_BATCH]

        vectors = [
            (
                job["id"],
                vec.tolist(),
                {
                    "title":        job.get("title", ""),
                    "organization": job.get("organization", ""),
                    "department":   job.get("department", ""),
                    "location":     job.get("location", ""),
                    "url":          job.get("url", ""),
                },
            )
            for job, vec in zip(batch_jobs, batch_vecs)
        ]

        if backend.upsert_batch(vectors):
            success += len(vectors)
            logger.info("Pinecone: upserted %d/%d", success, len(jobs))
        else:
            logger.error("Pinecone batch upsert failed at offset %d", i)
            break

    backend.close()
    logger.info("Pinecone ingest complete: %d vectors upserted", success)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate embeddings and ingest into vector backends")
    parser.add_argument(
        "--backend",
        choices=["faiss", "weaviate", "pinecone", "all"],
        default="all",
        help="Which backend(s) to ingest into (default: all)",
    )
    args = parser.parse_args()

    jobs = load_jobs()
    embeddings, ids = generate_embeddings(jobs)
    save_embeddings(embeddings, ids)

    run_faiss    = args.backend in ("faiss",    "all")
    run_weaviate = args.backend in ("weaviate", "all")
    run_pinecone = args.backend in ("pinecone", "all")

    if run_faiss:
        logger.info("── FAISS ──────────────────────────────────────────")
        ingest_faiss(embeddings)

    if run_weaviate:
        logger.info("── Weaviate ───────────────────────────────────────")
        ingest_weaviate(jobs, embeddings)

    if run_pinecone:
        logger.info("── Pinecone ───────────────────────────────────────")
        ingest_pinecone(jobs, embeddings)

    logger.info("All done.")


if __name__ == "__main__":
    main()
