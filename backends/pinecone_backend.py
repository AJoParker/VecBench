"""
backends/pinecone_backend.py
-----------------------------
Pinecone vector search backend.

Pinecone is a managed vector database — no Docker, no self-hosting.
Vectors and metadata are upserted to a Pinecone index via the API.

Setup:
    1. Create a free account at https://app.pinecone.io
    2. Create an index with dimension=384, metric=cosine
    3. Copy your API key and index name into .env:
         PINECONE_API_KEY=your-key-here
         PINECONE_INDEX_NAME=vecbench

Ingest:
    python embeddings/embed.py --backend pinecone

Architecture notes:
    Pinecone uses its own proprietary ANN implementation (not HNSW).
    It handles sharding, replication, and scaling fully managed.
    Metadata is stored alongside vectors — no separate jobs.json lookup needed.
    Upserts are async; allow a few seconds after ingestion before querying.
"""

import logging
import os
import time
from pathlib import Path

from .base import SearchResult, VectorBackend

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 384


def _load_env() -> None:
    """Load .env file if python-dotenv is available."""
    try:
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).parent.parent / ".env")
    except ImportError:
        pass  # fall through to os.environ


class PineconeBackend(VectorBackend):
    name = "pinecone"

    def __init__(
        self,
        api_key: str | None = None,
        index_name: str | None = None,
    ):
        _load_env()
        self.api_key    = api_key    or os.environ.get("PINECONE_API_KEY", "")
        self.index_name = index_name or os.environ.get("PINECONE_INDEX_NAME", "vecbench")
        self._index     = None

    def connect(self) -> bool:
        if not self.api_key:
            logger.error(
                "PINECONE_API_KEY not set. "
                "Add it to .env or export it as an environment variable."
            )
            return False
        try:
            from pinecone import Pinecone

            pc = Pinecone(api_key=self.api_key)

            available = [idx.name for idx in pc.list_indexes()]
            if self.index_name not in available:
                logger.error(
                    "Pinecone index '%s' not found. Available: %s\n"
                    "Create it at https://app.pinecone.io with dimension=%d, metric=cosine",
                    self.index_name, available, EMBEDDING_DIM,
                )
                return False

            self._index = pc.Index(self.index_name)
            stats = self._index.describe_index_stats()
            total = stats.get("total_vector_count", 0)
            logger.info("Pinecone connected: index='%s', vectors=%d", self.index_name, total)

            if total == 0:
                logger.warning(
                    "Pinecone index is empty — run: python embeddings/embed.py --backend pinecone"
                )
            return True

        except ImportError:
            logger.error("pinecone package not installed — run: pip install pinecone")
            return False
        except Exception:
            logger.exception("Failed to connect to Pinecone")
            return False

    def close(self) -> None:
        self._index = None

    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
    ) -> tuple[list[SearchResult], float]:
        if self._index is None:
            logger.error("Pinecone not connected — call connect() first")
            return [], 0.0

        try:
            t0 = time.perf_counter()
            response = self._index.query(
                vector=query_vector,
                top_k=top_k,
                include_metadata=True,
            )
            latency_ms = (time.perf_counter() - t0) * 1000

            results: list[SearchResult] = []
            for rank, match in enumerate(response.get("matches", [])):
                meta = match.get("metadata", {})
                results.append(SearchResult(
                    job_id=match.get("id", ""),
                    # Pinecone returns cosine similarity directly (0–1 for normalized vecs)
                    score=float(match.get("score", 0.0)),
                    rank=rank + 1,
                    title=meta.get("title", ""),
                    organization=meta.get("organization", ""),
                    location=meta.get("location", ""),
                ))

            logger.debug("Pinecone search: top_k=%d latency=%.3fms", top_k, latency_ms)
            return results, latency_ms

        except Exception:
            logger.exception("Pinecone search failed")
            return [], 0.0

    # ── Ingest (called by embed.py) ────────────────────────────────────────────

    def upsert_batch(self, vectors: list[tuple[str, list[float], dict]]) -> bool:
        """
        Upsert a batch of vectors with metadata into Pinecone.

        Args:
            vectors: list of (id, vector, metadata_dict) tuples

        Returns:
            True on success, False on failure
        """
        if self._index is None:
            logger.error("Pinecone not connected")
            return False
        try:
            # Pinecone upsert format: list of dicts with id, values, metadata
            batch = [
                {"id": vid, "values": vec, "metadata": meta}
                for vid, vec, meta in vectors
            ]
            self._index.upsert(vectors=batch)
            logger.debug("Pinecone upserted %d vectors", len(batch))
            return True
        except Exception:
            logger.exception("Pinecone upsert failed")
            return False
