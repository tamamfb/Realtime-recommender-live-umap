"""Vector retrieval interface shared by Qdrant and FAISS backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass(slots=True)
class RetrievedCandidate:
    """Candidate returned by an ANN vector search backend."""

    item_id: int
    score: float
    cluster_id: int | None = None


@runtime_checkable
class BaseVectorRetriever(Protocol):
    """Protocol implemented by both QdrantRetriever and FAISSRetriever."""

    backend_name: str

    async def search(
        self,
        domain: str,
        query_vector: np.ndarray,
        top_k: int = 200,
        category_filter: str | None = None,
    ) -> list[RetrievedCandidate]:
        """Return top_k nearest items for a normalized query vector."""
        ...

    def is_domain_loaded(self, domain: str) -> bool:
        """Return True when the given domain index/collection is ready to serve."""
        ...
