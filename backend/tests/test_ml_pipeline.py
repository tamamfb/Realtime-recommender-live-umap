"""Unit tests for Two-Tower models, LogQ loss, ONNX parity, umap_points.bin, and indexing."""

from __future__ import annotations

import sqlite3
import struct
from pathlib import Path

import faiss
import numpy as np
import polars as pl
import torch

from ml.indexing.build_indexes import build_faiss_index, build_metadata_sqlite
from ml.models.parametric_umap import (
    ParametricUMAPNet,
    export_and_verify_umap_onnx,
    write_umap_points_bin,
)
from ml.models.train_two_tower import export_and_verify_user_tower_onnx
from ml.models.two_tower import InBatchInfoNCELoss, ItemTower, SessionUserTower
from ml.schemas import EMBEDDING_DIM, NUMERIC_FEATURE_DIM, UMAP_BIN_MAGIC, UMAP_BIN_VERSION


def test_two_tower_shapes_unit_norms_and_logq_loss() -> None:
    """ItemTower and SessionUserTower emit unit vectors and LogQ InfoNCE decreases with training."""
    torch.manual_seed(0)
    item_tower = ItemTower()
    user_tower = SessionUserTower(emb_dim=EMBEDDING_DIM, max_seq_len=20)
    loss_logq = InBatchInfoNCELoss(temperature=0.07, use_logq=True)
    loss_plain = InBatchInfoNCELoss(temperature=0.07, use_logq=False)

    text_emb = torch.randn(16, 384)
    cluster_id = torch.randint(0, 12, (16,))
    numeric = torch.rand(16, NUMERIC_FEATURE_DIM)
    item_vecs = item_tower(text_emb, cluster_id, numeric)
    assert item_vecs.shape == (16, EMBEDDING_DIM)
    assert torch.allclose(item_vecs.norm(dim=-1), torch.ones(16), atol=1e-5)

    hist_embs = torch.nn.functional.normalize(torch.randn(16, 20, EMBEDDING_DIM), dim=-1)
    actions = torch.ones(16, 20)
    actions[:, 0] = -0.6
    mask = torch.ones(16, 20)
    user_vecs = user_tower(hist_embs, actions, mask)
    assert user_vecs.shape == (16, EMBEDDING_DIM)
    assert torch.allclose(user_vecs.norm(dim=-1), torch.ones(16), atol=1e-5)

    probs = torch.full((16,), 1.0 / 16.0)
    l_plain = loss_plain(user_vecs, item_vecs)
    assert torch.isfinite(l_plain)

    opt = torch.optim.Adam(list(item_tower.parameters()) + list(user_tower.parameters()), lr=5e-3)
    l_start = float(loss_logq(user_vecs, item_vecs, probs).item())
    for _ in range(5):
        opt.zero_grad()
        iv = item_tower(text_emb, cluster_id, numeric)
        uv = user_tower(hist_embs, actions, mask)
        loss = loss_logq(uv, iv, probs)
        loss.backward()
        opt.step()
    l_end = float(loss.item())
    assert l_end < l_start


def test_onnx_export_parity_and_umap_binary(tmp_path: Path) -> None:
    """Both user_tower.onnx and umap_projector.onnx match PyTorch, and umap_points.bin decodes."""
    user_tower = SessionUserTower()
    u_diff = export_and_verify_user_tower_onnx(user_tower, tmp_path / "user_tower.onnx")
    assert u_diff < 1e-4

    umap_net = ParametricUMAPNet()
    p_diff, avg_ms = export_and_verify_umap_onnx(umap_net, tmp_path / "umap_projector.onnx")
    assert p_diff < 1e-4
    assert avg_ms >= 0.0

    n = 64
    xy = np.random.uniform(-1.0, 1.0, size=(n, 2)).astype(np.float32)
    cids = np.random.randint(0, 12, size=(n,), dtype=np.uint8)
    bin_path = tmp_path / "umap_points.bin"
    write_umap_points_bin(bin_path, xy, cids, num_clusters=12)

    raw = bin_path.read_bytes()
    assert len(raw) == 16 + n * 9
    magic, ver, count, n_clusters = struct.unpack("<4sIII", raw[:16])
    assert magic == UMAP_BIN_MAGIC
    assert ver == UMAP_BIN_VERSION
    assert count == n
    assert n_clusters == 12

    decoded_xy = np.frombuffer(raw[16 : 16 + n * 8], dtype="<f4").reshape(n, 2)
    decoded_cids = np.frombuffer(raw[16 + n * 8 :], dtype=np.uint8)
    assert np.allclose(decoded_xy, xy)
    assert np.array_equal(decoded_cids, cids)


def test_sqlite_and_faiss_index_roundtrip(tmp_path: Path) -> None:
    """build_metadata_sqlite and build_faiss_index produce searchable artifacts."""
    n = 50
    processed = tmp_path / "processed"
    artifacts = tmp_path / "artifacts"
    processed.mkdir()
    artifacts.mkdir()

    items_df = pl.DataFrame(
        {
            "item_id": pl.Series(np.arange(n, dtype=np.uint32)),
            "external_id": [f"trk_{i}" for i in range(n)],
            "title": [f"Track {i}" for i in range(n)],
            "subtitle": [f"Artist {i}" for i in range(n)],
            "primary_category": ["Pop" if i % 2 == 0 else "Rock" for i in range(n)],
            "cluster_id": pl.Series([i % 2 for i in range(n)], dtype=pl.UInt8),
            "tags": [["pop"] for _ in range(n)],
            "popularity_score": pl.Series(np.linspace(0.1, 0.9, n), dtype=pl.Float32),
        }
    )
    items_df.write_parquet(processed / "items.parquet")

    umap_xy = np.random.uniform(-1, 1, size=(n, 2)).astype(np.float32)
    np.save(processed / "umap_xy.npy", umap_xy)

    rng = np.random.default_rng(7)
    embs = rng.normal(size=(n, EMBEDDING_DIM)).astype(np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    mmap = np.memmap(
        artifacts / "item_embeddings.f32", dtype=np.float32, mode="w+", shape=(n, EMBEDDING_DIM)
    )
    mmap[:] = embs
    mmap.flush()
    del mmap

    db_path = build_metadata_sqlite(processed, artifacts)
    conn = sqlite3.connect(str(db_path))
    row_count = conn.execute("SELECT COUNT(*) FROM items").fetchone()[0]
    conn.close()
    assert row_count == n

    stats = build_faiss_index(processed, artifacts)
    assert stats["faiss_p99_ms"] >= 0.0

    idx = faiss.read_index(str(artifacts / "faiss.index"))
    scores, ids = idx.search(embs[3:4], 5)
    assert int(ids[0, 0]) == 3
    assert scores[0, 0] > 0.99


def test_music_mpd_adapter_prepare_and_sessions(tmp_path: Path) -> None:
    """Music1MAdapter parses MPD slice JSON into items.parquet, manifest, and disjoint splits."""
    import json

    from ml.adapters.music_1m import Music1MAdapter

    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    art_dir = tmp_path / "artifacts"
    raw_dir.mkdir()

    playlists = []
    genres = ["Chill Lo-Fi", "Workout Rap", "Rock Classics", "EDM Party", "Jazz Coffee"]
    for pid in range(15):
        tracks = [
            {
                "pos": j,
                "track_uri": f"spotify:track:trk_{(pid * 3 + j) % 40}",
                "track_name": f"Song {(pid * 3 + j) % 40}",
                "artist_name": f"Artist {((pid * 3 + j) % 40) % 10}",
                "album_name": f"Album {((pid * 3 + j) % 40) % 8}",
                "duration_ms": 180_000 + j * 10_000,
            }
            for j in range(8)
        ]
        playlists.append(
            {
                "pid": pid,
                "name": genres[pid % len(genres)],
                "num_followers": pid + 1,
                "tracks": tracks,
            }
        )

    (raw_dir / "mpd.slice.0-14.json").write_text(
        json.dumps({"playlists": playlists}), encoding="utf-8"
    )

    adapter = Music1MAdapter()
    manifest = adapter.prepare(
        raw_dir=raw_dir, output_dir=proc_dir, manifest_dir=art_dir, num_items=40
    )
    assert manifest.num_items == 40
    assert (art_dir / "manifest.json").is_file()

    splits = adapter.generate_sessions(raw_dir=raw_dir, processed_dir=proc_dir)
    assert splits["train"] > 0 and splits["val"] > 0 and splits["test"] > 0

    tr_pids = set(pl.read_parquet(proc_dir / "interactions_train.parquet")["session_id"].to_list())
    va_pids = set(pl.read_parquet(proc_dir / "interactions_val.parquet")["session_id"].to_list())
    te_pids = set(pl.read_parquet(proc_dir / "interactions_test.parquet")["session_id"].to_list())
    assert tr_pids.isdisjoint(va_pids)
    assert tr_pids.isdisjoint(te_pids)
    assert va_pids.isdisjoint(te_pids)
