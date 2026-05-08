"""
Vector search backends for VecBench.

All backends implement the VectorBackend interface from base.py.
Import from here to keep call sites clean.
"""

from .base import SearchResult, VectorBackend
from .faiss_backend import FAISSBackend
from .weaviate_backend import WeaviateBackend
from .pinecone_backend import PineconeBackend

# Registry used by search.py and benchmark.py
BACKENDS: dict[str, type[VectorBackend]] = {
    "faiss":    FAISSBackend,
    "weaviate": WeaviateBackend,
    "pinecone": PineconeBackend,
}

__all__ = [
    "SearchResult",
    "VectorBackend",
    "FAISSBackend",
    "WeaviateBackend",
    "PineconeBackend",
    "BACKENDS",
]
