"""
backends/weaviate_backend.py
-----------------------------
Weaviate vector search backend (HNSW, pre-computed vectors).

Requires Weaviate running locally via Docker:
    docker compose up -d

The FederalJob collection is created and ingested by embeddings/embed.py.
This backend is read-only — it only queries an existing collection.
"""

import logging
import time

from .base import SearchResult, VectorBackend

logger = logging.getLogger(__name__)

COLLECTION    = "FederalJob"
EMBEDDING_DIM = 384


class WeaviateBackend(VectorBackend):
    name = "weaviate"

    def __init__(self, host: str = "localhost", port: int = 8080):
        self.host       = host
        self.port       = port
        self._client    = None
        self._collection = None

    def connect(self) -> bool:
        try:
            import weaviate
            self._client     = weaviate.connect_to_local(host=self.host, port=self.port)
            self._collection = self._client.collections.get(COLLECTION)

            count = self._collection.aggregate.over_all(total_count=True).total_count
            logger.info("Weaviate connected: %d objects in '%s'", count, COLLECTION)
            return True
        except Exception:
            logger.exception("Failed to connect to Weaviate at %s:%d", self.host, self.port)
            return False

    def close(self) -> None:
        if self._client:
            try:
                self._client.close()
            except Exception:
                pass
        self._client     = None
        self._collection = None

    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
    ) -> tuple[list[SearchResult], float]:
        if self._collection is None:
            logger.error("Weaviate not connected — call connect() first")
            return [], 0.0

        try:
            from weaviate.classes.query import MetadataQuery

            t0 = time.perf_counter()
            response = self._collection.query.near_vector(
                near_vector=query_vector,
                limit=top_k,
                return_metadata=MetadataQuery(certainty=True),
                return_properties=["job_id", "title", "organization", "location"],
            )
            latency_ms = (time.perf_counter() - t0) * 1000

            results: list[SearchResult] = []
            for rank, obj in enumerate(response.objects):
                p = obj.properties
                results.append(SearchResult(
                    job_id=p.get("job_id", ""),
                    score=obj.metadata.certainty or 0.0,
                    rank=rank + 1,
                    title=p.get("title", ""),
                    organization=p.get("organization", ""),
                    location=p.get("location", ""),
                ))

            logger.debug("Weaviate search: top_k=%d latency=%.3fms", top_k, latency_ms)
            return results, latency_ms

        except Exception:
            logger.exception("Weaviate search failed")
            return [], 0.0
