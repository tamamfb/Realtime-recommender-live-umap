"""Builders for SQLite metadata hydration DB, FAISS index, and Qdrant collection."""

from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch  # noqa: E402, F401, I001
import faiss  # noqa: E402, I001
import numpy as np
import polars as pl
from tqdm import tqdm

from ml.schemas import EMBEDDING_DIM


def build_metadata_sqlite(processed_dir: Path, artifact_dir: Path) -> Path:
    """Create artifacts/domains/<domain>/metadata.sqlite from items.parquet and umap_xy.npy."""
    items_df = pl.read_parquet(
        processed_dir / "items.parquet",
        columns=[
            "item_id",
            "external_id",
            "title",
            "subtitle",
            "primary_category",
            "cluster_id",
            "tags",
            "popularity_score",
        ],
    )
    n_items = items_df.height
    umap_path = processed_dir / "umap_xy.npy"
    if umap_path.is_file():
        umap_xy = np.load(umap_path)
    else:
        umap_xy = np.zeros((n_items, 2), dtype=np.float32)

    artifact_dir.mkdir(parents=True, exist_ok=True)
    db_path = artifact_dir / "metadata.sqlite"
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA journal_mode=OFF;")
        conn.execute("PRAGMA synchronous=OFF;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        conn.execute(
            """
            CREATE TABLE items (
                item_id INTEGER PRIMARY KEY,
                external_id TEXT NOT NULL,
                title TEXT NOT NULL,
                subtitle TEXT NOT NULL,
                primary_category TEXT NOT NULL,
                cluster_id INTEGER NOT NULL,
                tags_json TEXT NOT NULL,
                popularity_score REAL NOT NULL,
                umap_x REAL NOT NULL,
                umap_y REAL NOT NULL
            );
            """
        )

        item_ids = items_df["item_id"].to_list()
        ext_ids = items_df["external_id"].to_list()
        titles = items_df["title"].to_list()
        subtitles = items_df["subtitle"].to_list()
        cats = items_df["primary_category"].to_list()
        cids = items_df["cluster_id"].to_list()
        tags_list = items_df["tags"].to_list()
        pops = items_df["popularity_score"].to_list()

        batch_size = 50_000
        with conn:
            for start in tqdm(
                range(0, n_items, batch_size), desc="Writing metadata.sqlite", leave=False
            ):
                end = min(start + batch_size, n_items)
                rows = [
                    (
                        int(item_ids[i]),
                        str(ext_ids[i]),
                        str(titles[i]),
                        str(subtitles[i]),
                        str(cats[i]),
                        int(cids[i]),
                        json.dumps(tags_list[i] or []),
                        float(pops[i]),
                        float(umap_xy[i, 0]),
                        float(umap_xy[i, 1]),
                    )
                    for i in range(start, end)
                ]
                conn.executemany(
                    "INSERT INTO items VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    rows,
                )

        conn.execute("CREATE INDEX idx_items_category ON items(primary_category);")
        conn.execute("CREATE INDEX idx_items_popularity ON items(popularity_score DESC);")
        conn.commit()
    finally:
        conn.close()

    return db_path


def build_faiss_index(
    processed_dir: Path,
    artifact_dir: Path,
    nlist: int = 2048,
    nprobe: int = 32,
    seed: int = 42,
) -> dict[str, float]:
    """Build FAISS IVF-SQ8 (or FlatIP for small sets), save index, and benchmark P50/P95/P99."""
    items_count = pl.scan_parquet(processed_dir / "items.parquet").select(pl.len()).collect().item()
    emb_path = artifact_dir / "item_embeddings.f32"
    emb_mmap = np.memmap(emb_path, dtype=np.float32, mode="r", shape=(items_count, EMBEDDING_DIM))

    if items_count >= 100_000:
        quantizer = faiss.IndexFlatIP(EMBEDDING_DIM)
        index: faiss.Index = faiss.IndexIVFScalarQuantizer(
            quantizer,
            EMBEDDING_DIM,
            nlist,
            faiss.METRIC_INNER_PRODUCT,
            faiss.ScalarQuantizer.QT_8bit,
        )
        rng = np.random.default_rng(seed)
        train_size = min(items_count, max(120_000, 40 * nlist))
        train_idx = np.sort(rng.choice(items_count, size=train_size, replace=False))
        train_vecs = np.ascontiguousarray(emb_mmap[train_idx], dtype=np.float32)
        index.train(train_vecs)
        del train_vecs

        add_bs = 100_000
        for start in tqdm(
            range(0, items_count, add_bs), desc="Adding vectors to FAISS", leave=False
        ):
            end = min(start + add_bs, items_count)
            chunk = np.ascontiguousarray(emb_mmap[start:end], dtype=np.float32)
            index.add(chunk)
        index.nprobe = nprobe
    else:
        index = faiss.IndexFlatIP(EMBEDDING_DIM)
        all_vecs = np.ascontiguousarray(emb_mmap[:], dtype=np.float32)
        index.add(all_vecs)

    index_path = artifact_dir / "faiss.index"
    faiss.write_index(index, str(index_path))

    # Latency benchmark: 200 single-vector Top-200 queries.
    rng = np.random.default_rng(seed + 1)
    q_idx = rng.integers(0, items_count, size=200)
    queries = np.ascontiguousarray(emb_mmap[q_idx], dtype=np.float32)
    del emb_mmap

    k = min(200, items_count)
    for i in range(10):
        index.search(queries[i : i + 1], k)

    latencies_ms: list[float] = []
    for i in range(len(queries)):
        t0 = time.perf_counter()
        index.search(queries[i : i + 1], k)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    stats = {
        "faiss_p50_ms": float(np.percentile(arr, 50)),
        "faiss_p95_ms": float(np.percentile(arr, 95)),
        "faiss_p99_ms": float(np.percentile(arr, 99)),
    }
    print(
        f"[FAISS] ntotal={index.ntotal} | "
        f"P50={stats['faiss_p50_ms']:.2f}ms | "
        f"P95={stats['faiss_p95_ms']:.2f}ms | P99={stats['faiss_p99_ms']:.2f}ms"
    )
    return stats


def build_qdrant_collection(
    domain: str,
    processed_dir: Path,
    artifact_dir: Path,
    host: str = "localhost",
    port: int = 6333,
    grpc_port: int = 6334,
    batch_size: int = 2500,
) -> dict[str, object]:
    """Create & populate Qdrant INT8-quantized collection, or skip cleanly if unreachable."""
    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        Distance,
        PayloadSchemaType,
        PointStruct,
        ScalarQuantization,
        ScalarQuantizationConfig,
        ScalarType,
        VectorParams,
    )

    client = QdrantClient(host=host, port=port, grpc_port=grpc_port, prefer_grpc=True, timeout=10.0)
    try:
        client.get_collections()
    except Exception as exc:
        print(
            f"[Qdrant] Warning: server unreachable at {host}:{port} ({exc}). "
            "Skipping Qdrant upsert."
        )
        return {"status": "skipped_unreachable"}

    items_df = pl.read_parquet(
        processed_dir / "items.parquet", columns=["primary_category", "cluster_id"]
    )
    n_items = items_df.height
    cats = items_df["primary_category"].to_list()
    cids = items_df["cluster_id"].to_list()

    emb_mmap = np.memmap(
        artifact_dir / "item_embeddings.f32",
        dtype=np.float32,
        mode="r",
        shape=(n_items, EMBEDDING_DIM),
    )

    if client.collection_exists(domain):
        client.delete_collection(domain)

    client.create_collection(
        collection_name=domain,
        vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        quantization_config=ScalarQuantization(
            scalar=ScalarQuantizationConfig(type=ScalarType.INT8, quantile=0.99, always_ram=True)
        ),
    )
    client.create_payload_index(domain, "primary_category", PayloadSchemaType.KEYWORD)
    client.create_payload_index(domain, "cluster_id", PayloadSchemaType.INTEGER)

    for start in tqdm(
        range(0, n_items, batch_size), desc=f"Upserting Qdrant '{domain}'", leave=False
    ):
        end = min(start + batch_size, n_items)
        vecs = emb_mmap[start:end]
        points = [
            PointStruct(
                id=i,
                vector=vecs[i - start].tolist(),
                payload={"primary_category": cats[i], "cluster_id": int(cids[i])},
            )
            for i in range(start, end)
        ]
        client.upsert(collection_name=domain, points=points, wait=False)

    del emb_mmap
    print(f"[Qdrant] Collection '{domain}' populated with {n_items} vectors.")
    return {"status": "ok", "num_points": n_items}
