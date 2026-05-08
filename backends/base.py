"""
backends/base.py
----------------
Abstract interface that all vector backends must implement.

Adding a new backend (e.g. Milvus, Qdrant) means:
  1. Subclass VectorBackend
  2. Implement connect(), search(), close()
  3. Register it in BACKENDS dict in search.py / benchmark.py

This keeps search.py and benchmark.py backend-agnostic.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class SearchResult:
    """A single result returned by any backend."""
    job_id: str
    score: float   # cosine similarity, 0–1, higher = more similar
    rank: int
    title: str = ""
    organization: str = ""
    location: str = ""


class VectorBackend(ABC):
    """Abstract base class for a vector search backend."""

    name: str = "base"

    @abstractmethod
    def connect(self) -> bool:
        """
        Initialize connection / load index.
        Returns True on success, False if backend is unavailable.
        Should never raise — log and return False instead.
        """

    @abstractmethod
    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
    ) -> tuple[list[SearchResult], float]:
        """
        Search for top_k most similar vectors.

        Args:
            query_vector: L2-normalized float list of length EMBEDDING_DIM
            top_k:        number of results to return

        Returns:
            (results, latency_ms)
        """

    @abstractmethod
    def close(self) -> None:
        """Release any held resources (connections, file handles, etc.)."""

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *_):
        self.close()
