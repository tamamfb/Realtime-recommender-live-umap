"""In-process FAISS vector retriever supporting IVF-SQ8, HNSW, and Flat indexes."""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import faiss  # noqa: E402
import numpy as np  # noqa: E402

from backend.app.core.retriever import RetrievedCandidate  # noqa: E402
from backend.app.store.domain_registry import DomainRegistry  # noqa: E402


class FAISSRetriever:
    """In-process C++ FAISS implementation of BaseVectorRetriever."""

    backend_name: str = "faiss"

    def __init__(self, registry: DomainRegistry, nprobe: int = 32) -> None:
        self._registry = registry
        self._indexes: dict[str, faiss.Index] = {}
        for dom in registry.list_domains():
            if dom.faiss_index_path.is_file():
                idx = faiss.read_index(str(dom.faiss_index_path))
                if hasattr(idx, "nprobe"):
                    idx.nprobe = nprobe
                self._indexes[dom.domain_id] = idx

    def is_domain_loaded(self, domain: str) -> bool:
        return domain in self._indexes

    async def search(
        self,
        domain: str,
        query_vector: np.ndarray,
        top_k: int = 200,
        category_filter: str | None = None,
    ) -> list[RetrievedCandidate]:
        idx = self._indexes.get(domain)
        dom = self._registry.get(domain)
        if idx is None or dom is None or idx.ntotal == 0:
            return []

        q = np.ascontiguousarray(query_vector.reshape(1, -1), dtype=np.float32)

        target_cid: int | None = None
        if category_filter:
            target_cid = dom.category_to_cluster.get(category_filter)
            if target_cid is None:
                return []
            fetch_k = min(idx.ntotal, max(top_k * 6, 600))
        else:
            fetch_k = min(idx.ntotal, top_k)

        scores, ids = idx.search(q, fetch_k)
        row_scores = scores[0]
        row_ids = ids[0]

        results: list[RetrievedCandidate] = []
        for raw_id, raw_score in zip(row_ids, row_scores, strict=True):
            iid = int(raw_id)
            if iid < 0 or iid >= dom.num_items:
                continue
            cid = int(dom.cluster_ids[iid])
            if target_cid is not None and cid != target_cid:
                continue
            results.append(RetrievedCandidate(item_id=iid, score=float(raw_score), cluster_id=cid))
            if len(results) >= top_k:
                break
        return results
