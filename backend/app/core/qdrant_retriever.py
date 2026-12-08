"""Qdrant gRPC vector retriever and dual Qdrant/FAISS router."""

from __future__ import annotations

import logging

import numpy as np
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from backend.app.core.faiss_retriever import FAISSRetriever
from backend.app.core.retriever import RetrievedCandidate

logger = logging.getLogger(__name__)


class QdrantRetriever:
    """Async Qdrant gRPC implementation of BaseVectorRetriever."""

    backend_name: str = "qdrant"

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6333,
        grpc_port: int = 6334,
        timeout: float = 3.0,
    ) -> None:
        self._client = AsyncQdrantClient(
            host=host,
            port=port,
            grpc_port=grpc_port,
            prefer_grpc=True,
            timeout=timeout,
        )
        self._available_collections: set[str] = set()
        self.available: bool = False

    async def refresh_collections(self) -> set[str]:
        """Probe Qdrant server and cache available collection names."""
        try:
            resp = await self._client.get_collections()
            self._available_collections = {c.name for c in resp.collections}
            self.available = True
        except Exception as exc:
            logger.warning("Qdrant unavailable (%s); falling back to FAISS.", exc)
            self._available_collections = set()
            self.available = False
        return self._available_collections

    def is_domain_loaded(self, domain: str) -> bool:
        return self.available and domain in self._available_collections

    async def search(
        self,
        domain: str,
        query_vector: np.ndarray,
        top_k: int = 200,
        category_filter: str | None = None,
    ) -> list[RetrievedCandidate]:
        q_filter = None
        if category_filter:
            q_filter = Filter(
                must=[
                    FieldCondition(
                        key="primary_category",
                        match=MatchValue(value=category_filter),
                    )
                ]
            )

        resp = await self._client.query_points(
            collection_name=domain,
            query=np.asarray(query_vector, dtype=np.float32).tolist(),
            query_filter=q_filter,
            limit=top_k,
            with_payload=True,
        )
        results: list[RetrievedCandidate] = []
        for pt in resp.points:
            cid = None
            if pt.payload and "cluster_id" in pt.payload:
                cid = int(pt.payload["cluster_id"])
            results.append(
                RetrievedCandidate(item_id=int(pt.id), score=float(pt.score), cluster_id=cid)
            )
        return results

    async def close(self) -> None:
        await self._client.close()


class DualRetrieverRouter:
    """Routes ANN search to Qdrant or FAISS with safe fallback when Qdrant is offline."""

    def __init__(
        self,
        faiss_retriever: FAISSRetriever,
        qdrant_retriever: QdrantRetriever | None = None,
        default_backend: str = "qdrant",
    ) -> None:
        self.faiss = faiss_retriever
        self.qdrant = qdrant_retriever
        self.default_backend = default_backend

    def status_summary(self) -> dict[str, object]:
        return {
            "default_backend": self.default_backend,
            "faiss_ready": True,
            "qdrant_ready": bool(self.qdrant and self.qdrant.available),
        }

    async def search(
        self,
        domain: str,
        query_vector: np.ndarray,
        top_k: int = 200,
        category_filter: str | None = None,
        preferred_backend: str | None = None,
    ) -> tuple[list[RetrievedCandidate], str]:
        choice = preferred_backend or self.default_backend
        if choice == "qdrant" and self.qdrant is not None and self.qdrant.is_domain_loaded(domain):
            try:
                res = await self.qdrant.search(
                    domain=domain,
                    query_vector=query_vector,
                    top_k=top_k,
                    category_filter=category_filter,
                )
                return res, "qdrant"
            except Exception as exc:
                logger.warning("Qdrant search failed (%s); falling back to FAISS.", exc)

        res = await self.faiss.search(
            domain=domain,
            query_vector=query_vector,
            top_k=top_k,
            category_filter=category_filter,
        )
        return res, "faiss"
