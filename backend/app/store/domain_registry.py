"""DomainPack loader, SQLite metadata store, and memory-mapped embedding registry."""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from backend.app.core.onnx_engine import DomainONNXEngine
from ml.schemas import EMBEDDING_DIM, DomainManifest

REQUIRED_DOMAIN_FILES = (
    "manifest.json",
    "item_embeddings.f32",
    "user_tower.onnx",
    "umap_projector.onnx",
    "metadata.sqlite",
)


@dataclass(slots=True)
class ItemMetadata:
    """Hydrated item record returned by SQLite."""

    item_id: int
    external_id: str
    title: str
    subtitle: str
    primary_category: str
    cluster_id: int
    tags: list[str]
    popularity_score: float
    umap_x: float
    umap_y: float


def _row_to_item(row: tuple) -> ItemMetadata:
    return ItemMetadata(
        item_id=int(row[0]),
        external_id=str(row[1]),
        title=str(row[2]),
        subtitle=str(row[3]),
        primary_category=str(row[4]),
        cluster_id=int(row[5]),
        tags=json.loads(row[6]) if row[6] else [],
        popularity_score=float(row[7]),
        umap_x=float(row[8]),
        umap_y=float(row[9]),
    )


class LoadedDomain:
    """In-memory handle for one compiled DomainPack."""

    def __init__(self, artifact_dir: Path) -> None:
        self.artifact_dir = artifact_dir
        manifest_data = json.loads((artifact_dir / "manifest.json").read_text(encoding="utf-8"))
        self.manifest = DomainManifest.model_validate(manifest_data)
        self.domain_id = self.manifest.domain_id
        self.num_items = self.manifest.num_items
        self.emb_dim = self.manifest.embedding_dim or EMBEDDING_DIM

        self.umap_bin_path = artifact_dir / "umap_points.bin"
        self.faiss_index_path = artifact_dir / "faiss.index"
        self.embeddings = np.memmap(
            artifact_dir / "item_embeddings.f32",
            dtype=np.float32,
            mode="r",
            shape=(self.num_items, self.emb_dim),
        )
        self.onnx = DomainONNXEngine(
            user_tower_path=artifact_dir / "user_tower.onnx",
            umap_projector_path=artifact_dir / "umap_projector.onnx",
            emb_dim=self.emb_dim,
        )

        self._db_lock = threading.Lock()
        self._conn = sqlite3.connect(
            f"file:{(artifact_dir / 'metadata.sqlite').as_posix()}?mode=ro",
            uri=True,
            check_same_thread=False,
        )

        # Compact vectorized lookup tables (~13 MB for 1M items) for sub-ms Bandit features.
        self.cluster_ids = np.zeros(self.num_items, dtype=np.uint8)
        self.popularities = np.zeros(self.num_items, dtype=np.float32)
        self.umap_xy = np.zeros((self.num_items, 2), dtype=np.float32)

        cur = self._conn.execute(
            "SELECT item_id, cluster_id, popularity_score, umap_x, umap_y "
            "FROM items ORDER BY item_id"
        )
        for iid, cid, pop, ux, uy in cur:
            idx = int(iid)
            if 0 <= idx < self.num_items:
                self.cluster_ids[idx] = int(cid)
                self.popularities[idx] = float(pop)
                self.umap_xy[idx, 0] = float(ux)
                self.umap_xy[idx, 1] = float(uy)

        self.category_to_cluster: dict[str, int] = {
            c.name: c.cluster_id for c in self.manifest.clusters
        }

    def get_items_by_ids(self, item_ids: list[int]) -> dict[int, ItemMetadata]:
        """Hydrate item metadata in a single parameterized SQLite query."""
        if not item_ids:
            return {}
        unique_ids = [int(i) for i in dict.fromkeys(item_ids)]
        placeholders = ",".join("?" for _ in unique_ids)
        sql = (
            "SELECT item_id, external_id, title, subtitle, primary_category, "
            "cluster_id, tags_json, popularity_score, umap_x, umap_y "
            f"FROM items WHERE item_id IN ({placeholders})"
        )
        with self._db_lock:
            rows = self._conn.execute(sql, unique_ids).fetchall()
        return {int(row[0]): _row_to_item(row) for row in rows}

    def get_item(self, item_id: int) -> ItemMetadata | None:
        """Fetch a single item by primary key for hover tooltip or interaction."""
        sql = (
            "SELECT item_id, external_id, title, subtitle, primary_category, "
            "cluster_id, tags_json, popularity_score, umap_x, umap_y "
            "FROM items WHERE item_id = ?"
        )
        with self._db_lock:
            row = self._conn.execute(sql, (int(item_id),)).fetchone()
        return _row_to_item(row) if row is not None else None

    def get_cold_start_items(
        self,
        limit: int = 20,
        category_filter: str | None = None,
    ) -> list[ItemMetadata]:
        """Return popular items stratified across clusters (or filtered by category)."""
        base_cols = (
            "SELECT item_id, external_id, title, subtitle, primary_category, "
            "cluster_id, tags_json, popularity_score, umap_x, umap_y FROM items "
        )
        with self._db_lock:
            if category_filter:
                rows = self._conn.execute(
                    base_cols + "WHERE primary_category = ? ORDER BY popularity_score DESC LIMIT ?",
                    (category_filter, limit),
                ).fetchall()
                return [_row_to_item(r) for r in rows]

            active_cids = [c.cluster_id for c in self.manifest.clusters if c.count > 0]
            if not active_cids:
                rows = self._conn.execute(
                    base_cols + "ORDER BY popularity_score DESC LIMIT ?", (limit,)
                ).fetchall()
                return [_row_to_item(r) for r in rows]

            per_cluster = max(2, (limit + len(active_cids) - 1) // len(active_cids))
            buckets: list[list[ItemMetadata]] = []
            for cid in active_cids:
                rows = self._conn.execute(
                    base_cols + "WHERE cluster_id = ? ORDER BY popularity_score DESC LIMIT ?",
                    (int(cid), per_cluster),
                ).fetchall()
                if rows:
                    buckets.append([_row_to_item(r) for r in rows])

        # Round-robin interleave across clusters for diverse first impression.
        out: list[ItemMetadata] = []
        depth = 0
        while len(out) < limit:
            added = False
            for bucket in buckets:
                if depth < len(bucket):
                    out.append(bucket[depth])
                    added = True
                    if len(out) >= limit:
                        break
            if not added:
                break
            depth += 1
        return out

    def close(self) -> None:
        """Close SQLite connection and release mmap reference."""
        with self._db_lock:
            self._conn.close()
        del self.embeddings


class DomainRegistry:
    """Discovers and manages all complete DomainPacks under artifacts/domains/."""

    def __init__(self, artifacts_dir: Path) -> None:
        self.artifacts_dir = artifacts_dir
        self._domains: dict[str, LoadedDomain] = {}
        self.reload()

    def reload(self) -> None:
        """Scan artifacts/domains and mount every complete DomainPack."""
        domains_root = self.artifacts_dir / "domains"
        if not domains_root.exists():
            return
        for entry in sorted(domains_root.iterdir()):
            if not entry.is_dir():
                continue
            if not all((entry / req).is_file() for req in REQUIRED_DOMAIN_FILES):
                continue
            if entry.name not in self._domains:
                self._domains[entry.name] = LoadedDomain(entry)

    def list_domains(self) -> list[LoadedDomain]:
        """Return loaded domains sorted by domain_id."""
        return [self._domains[k] for k in sorted(self._domains)]

    def ready_domain_ids(self) -> list[str]:
        """Return sorted list of mounted domain IDs."""
        return sorted(self._domains)

    def get(self, domain_id: str) -> LoadedDomain | None:
        """Lookup a loaded domain by ID."""
        return self._domains.get(domain_id)

    def close(self) -> None:
        """Release all loaded domain resources."""
        for dom in self._domains.values():
            dom.close()
        self._domains.clear()
