"""
backends/faiss_backend.py
-------------------------
FAISS vector search backend.

Wraps a serialized IndexFlatIP (exact cosine search on L2-normalized vectors).
Runs entirely in-process — no server, no network overhead.

Index types implemented:
  IndexFlatIP   — exact brute-force inner product. Perfect recall. O(N×D) per query.
  IndexIVFFlat  — approximate inverted-file index. Faster at scale. Requires training.

For datasets under ~500K vectors, IndexFlatIP is the right default.
"""

import json
import logging
import time
from pathlib import Path

import faiss
import numpy as np

from .base import SearchResult, VectorBackend

logger = logging.getLogger(__name__)

ROOT          = Path(__file__).parent.parent
INDEX_PATH    = ROOT / "data" / "faiss.index"
IDS_PATH      = ROOT / "data" / "job_ids.json"
JOBS_PATH     = ROOT / "data" / "jobs.json"
EMBEDDING_DIM = 384


class FAISSBackend(VectorBackend):
    name = "faiss"

    def __init__(
        self,
        index_path: Path = INDEX_PATH,
        ids_path: Path = IDS_PATH,
        jobs_path: Path = JOBS_PATH,
    ):
        self.index_path  = index_path
        self.ids_path    = ids_path
        self.jobs_path   = jobs_path
        self._index: faiss.Index | None = None
        self._ids: list[str] = []
        self._jobs_by_id: dict[str, dict] = {}

    def connect(self) -> bool:
        for path in (self.index_path, self.ids_path, self.jobs_path):
            if not path.exists():
                logger.error("FAISS artifact missing: %s — run embeddings/embed.py first", path)
                return False
        try:
            self._index      = faiss.read_index(str(self.index_path))
            self._ids        = json.loads(self.ids_path.read_text())
            jobs             = json.loads(self.jobs_path.read_text())
            self._jobs_by_id = {j["id"]: j for j in jobs}

            if self._index.ntotal != len(self._ids):
                logger.error(
                    "Index/ID mismatch: %d vectors vs %d IDs",
                    self._index.ntotal, len(self._ids),
                )
                return False

            logger.info("FAISS loaded: %d vectors (%s)", self._index.ntotal, type(self._index).__name__)
            return True
        except Exception:
            logger.exception("Failed to load FAISS index")
            return False

    def close(self) -> None:
        self._index      = None
        self._ids        = []
        self._jobs_by_id = {}

    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        nprobe: int = 10,
    ) -> tuple[list[SearchResult], float]:
        if self._index is None:
            logger.error("FAISS not loaded — call connect() first")
            return [], 0.0

        q = np.array(query_vector, dtype=np.float32).reshape(1, -1)
        if hasattr(self._index, "nprobe"):
            self._index.nprobe = nprobe

        t0 = time.perf_counter()
        scores, indices = self._index.search(q, top_k)
        latency_ms = (time.perf_counter() - t0) * 1000

        results: list[SearchResult] = []
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0])):
            if idx == -1:
                continue
            job_id = self._ids[idx]
            job    = self._jobs_by_id.get(job_id, {})
            results.append(SearchResult(
                job_id=job_id,
                score=float(score),
                rank=rank + 1,
                title=job.get("title", ""),
                organization=job.get("organization", ""),
                location=job.get("location", ""),
            ))

        logger.debug("FAISS search: top_k=%d latency=%.3fms", top_k, latency_ms)
        return results, latency_ms

    @staticmethod
    def build_and_save(
        embeddings: np.ndarray,
        index_path: Path = INDEX_PATH,
        index_type: str = "flat",
        nlist: int = 50,
    ) -> None:
        assert embeddings.dtype == np.float32, "FAISS requires float32"
        n, d = embeddings.shape
        assert d == EMBEDDING_DIM, f"Expected dim {EMBEDDING_DIM}, got {d}"

        logger.info("Building FAISS %s index over %d vectors...", index_type.upper(), n)

        if index_type == "flat":
            index = faiss.IndexFlatIP(d)
        elif index_type == "ivf":
            quantizer = faiss.IndexFlatIP(d)
            index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)
            logger.info("Training IVF index (nlist=%d)...", nlist)
            index.train(embeddings)
        else:
            raise ValueError(f"Unknown index_type: {index_type!r}")

        index.add(embeddings)
        faiss.write_index(index, str(index_path))
        logger.info("FAISS index saved: %d vectors → %s", index.ntotal, index_path)
