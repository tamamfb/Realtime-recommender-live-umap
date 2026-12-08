"""Phase 3 tests: Bandit Sherman-Morrison exactness, SessionStore, API E2E, and live 1M P99."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.core.bandit import (
    CONTEXT_DIM,
    BanditState,
    rerank_candidates,
    sherman_morrison_update,
)
from backend.app.main import create_app
from backend.app.store.session_store import InMemorySessionStore, SessionSnapshot
from ml.indexing.build_indexes import build_faiss_index, build_metadata_sqlite
from ml.models.parametric_umap import (
    ParametricUMAPNet,
    export_and_verify_umap_onnx,
    write_umap_points_bin,
)
from ml.models.train_two_tower import export_and_verify_user_tower_onnx
from ml.models.two_tower import SessionUserTower
from ml.schemas import EMBEDDING_DIM, ClusterInfo, DomainManifest


def test_sherman_morrison_matches_exact_inverse_and_explore_badges() -> None:
    """Sherman-Morrison rank-1 update matches np.linalg.inv and alpha triggers explore badges."""
    rng = np.random.default_rng(123)
    state = BanditState.default_prior()
    a_exact = np.eye(CONTEXT_DIM, dtype=np.float64)

    for _ in range(12):
        x = rng.normal(size=(CONTEXT_DIM,)).astype(np.float32)
        reward = float(rng.choice([0.0, 0.7, 1.0]))
        a_exact = a_exact + np.outer(x.astype(np.float64), x.astype(np.float64))
        state = sherman_morrison_update(state, x, reward)

    exact_inv = np.linalg.inv(a_exact)
    max_err = float(np.max(np.abs(state.A_inv.astype(np.float64) - exact_inv)))
    assert max_err < 1e-5
    assert state.n_updates == 12

    # Candidate 0: high exploit, low variance; Candidate 1: lower exploit, huge variance.
    ctx = np.zeros((4, CONTEXT_DIM), dtype=np.float32)
    ctx[0, 0] = 1.0
    ctx[0, 1] = 0.9
    ctx[1, 5] = 8.0
    ctx[2, 1] = 0.7
    ctx[3, 1] = 0.6

    fresh = BanditState.default_prior()
    greedy = rerank_candidates(fresh, [10, 11, 12, 13], ctx, alpha=0.0, mode="linucb", top_n=4)
    assert greedy[0].item_id == 10
    assert all(c.badge == "exploit" for c in greedy)

    explore = rerank_candidates(fresh, [10, 11, 12, 13], ctx, alpha=1.5, mode="linucb", top_n=4)
    assert explore[0].item_id == 11
    assert explore[0].badge == "explore"

    ts = rerank_candidates(
        fresh, [10, 11, 12, 13], ctx, alpha=0.8, mode="thompson", top_n=4, rng=rng
    )
    assert len(ts) == 4


async def test_in_memory_session_store_ttl_and_isolation() -> None:
    """InMemorySessionStore persists snapshot fields and evicts expired sessions."""
    store = InMemorySessionStore(ttl_seconds=60)
    snap = SessionSnapshot(domain="music_1m", session_id="s1")
    snap.events.append({"item_id": 5, "action": "like", "ts": 1.0})
    snap.seen.add(5)
    snap.user_vec = np.ones(EMBEDDING_DIM, dtype=np.float32)
    await store.save(snap)

    loaded = await store.load("music_1m", "s1")
    assert len(loaded.events) == 1
    assert 5 in loaded.seen
    assert loaded.user_vec is not None and loaded.user_vec[0] == 1.0

    # TTL=0 expires immediately on next load.
    short_store = InMemorySessionStore(ttl_seconds=0)
    await short_store.save(snap)
    time.sleep(0.02)
    expired = await short_store.load("music_1m", "s1")
    assert len(expired.events) == 0
    assert len(expired.seen) == 0


def _build_mini_domain_pack(artifacts_root: Path, domain_id: str = "mini_music") -> Path:
    """Create a complete synthetic DomainPack for fast FastAPI integration testing."""
    n = 60
    processed = artifacts_root / "_tmp_proc"
    dom_dir = artifacts_root / "domains" / domain_id
    processed.mkdir(parents=True)
    dom_dir.mkdir(parents=True)

    cats = ["Pop", "Jazz & Blues", "Electronic & EDM"]
    items_df = pl.DataFrame(
        {
            "item_id": pl.Series(np.arange(n, dtype=np.uint32)),
            "external_id": [f"trk:{i}" for i in range(n)],
            "title": [f"Track {i}" for i in range(n)],
            "subtitle": [f"Artist {i % 10}" for i in range(n)],
            "primary_category": [cats[i % 3] for i in range(n)],
            "cluster_id": pl.Series([i % 3 for i in range(n)], dtype=pl.UInt8),
            "tags": [[cats[i % 3].lower()] for i in range(n)],
            "popularity_score": pl.Series(np.linspace(0.2, 0.99, n), dtype=pl.Float32),
        }
    )
    items_df.write_parquet(processed / "items.parquet")

    rng = np.random.default_rng(42)
    embs = rng.normal(size=(n, EMBEDDING_DIM)).astype(np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    mmap = np.memmap(
        dom_dir / "item_embeddings.f32", dtype=np.float32, mode="w+", shape=(n, EMBEDDING_DIM)
    )
    mmap[:] = embs
    mmap.flush()
    del mmap

    umap_xy = rng.uniform(-1.0, 1.0, size=(n, 2)).astype(np.float32)
    np.save(processed / "umap_xy.npy", umap_xy)
    write_umap_points_bin(
        dom_dir / "umap_points.bin", umap_xy, np.array([i % 3 for i in range(n)], dtype=np.uint8), 3
    )

    manifest = DomainManifest(
        domain_id=domain_id,
        display_name="Mini Music",
        num_items=n,
        clusters=[
            ClusterInfo(cluster_id=0, name="Pop", color_hex="#FF4D8D", count=20),
            ClusterInfo(cluster_id=1, name="Jazz & Blues", color_hex="#3B82F6", count=20),
            ClusterInfo(cluster_id=2, name="Electronic & EDM", color_hex="#06B6D4", count=20),
        ],
        created_at=datetime.now(UTC).isoformat(),
    )
    (dom_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    export_and_verify_user_tower_onnx(SessionUserTower(), dom_dir / "user_tower.onnx")
    export_and_verify_umap_onnx(ParametricUMAPNet(), dom_dir / "umap_projector.onnx")
    build_metadata_sqlite(processed, dom_dir)
    build_faiss_index(processed, dom_dir)
    return dom_dir


def test_api_end_to_end_on_mini_domain_pack(tmp_path: Path) -> None:
    """Exercise /domains, /umap.bin, /session/init, /interact, /rerank, /item, and /metrics."""
    _build_mini_domain_pack(tmp_path, "mini_music")
    settings = Settings(
        artifacts_dir=tmp_path,
        retriever_backend="faiss",
        redis_url="redis://127.0.0.1:6399/0",  # Force clean fallback to InMemorySessionStore.
    )

    with TestClient(create_app(settings=settings)) as client:
        d_resp = client.get("/api/v1/domains")
        assert d_resp.status_code == 200
        d_json = d_resp.json()
        assert len(d_json["domains"]) == 1
        assert d_json["domains"][0]["domain_id"] == "mini_music"

        bin_resp = client.get("/api/v1/domains/mini_music/umap.bin")
        assert bin_resp.status_code == 200
        assert bin_resp.content[:4] == b"UMAP"

        init_resp = client.post("/api/v1/session/init", json={"domain": "mini_music"})
        assert init_resp.status_code == 200
        init_data = init_resp.json()
        sid = init_data["session_id"]
        assert len(init_data["recommendations"]) == 20

        seen_ids: set[int] = set()
        for step, action in enumerate(["like", "click", "skip", "like"], start=1):
            pick = init_data["recommendations"][step]["item_id"]
            seen_ids.add(pick)
            inter = client.post(
                "/api/v1/interact",
                json={
                    "domain": "mini_music",
                    "session_id": sid,
                    "item_id": pick,
                    "action": action,
                    "alpha": 0.7,
                },
            )
            assert inter.status_code == 200
            payload = inter.json()
            assert payload["user_state"]["num_interactions"] == step
            assert len(payload["user_state"]["trajectory"]) == step
            rec_ids = {r["item_id"] for r in payload["recommendations"]}
            assert rec_ids.isdisjoint(seen_ids)

        # Re-rank with category filter & Thompson Sampling without adding an interaction.
        rr = client.post(
            "/api/v1/rerank",
            json={
                "domain": "mini_music",
                "session_id": sid,
                "alpha": 1.2,
                "bandit_mode": "thompson",
                "category_filter": "Jazz & Blues",
            },
        )
        assert rr.status_code == 200
        rr_data = rr.json()
        assert rr_data["user_state"]["num_interactions"] == 4
        assert all(r["primary_category"] == "Jazz & Blues" for r in rr_data["recommendations"])

        item_resp = client.get("/api/v1/item/mini_music/0")
        assert item_resp.status_code == 200
        assert item_resp.json()["item_id"] == 0

        m_resp = client.get("/api/v1/metrics")
        assert m_resp.status_code == 200
        assert "recsys_requests_total" in m_resp.text


def test_live_1m_music_serving_and_p99_latency() -> None:
    """Verify live 1,000,000-item music_1m serving meets <25ms ANN P99 & <100ms total P99."""
    art_dir = Path("./artifacts")
    if not (art_dir / "domains" / "music_1m" / "faiss.index").is_file():
        pytest.skip("1M music_1m DomainPack not built yet.")

    settings = Settings(
        artifacts_dir=art_dir,
        retriever_backend="faiss",
        redis_url="redis://127.0.0.1:6399/0",
    )
    ann_times: list[float] = []
    total_times: list[float] = []

    with TestClient(create_app(settings=settings)) as client:
        init_resp = client.post("/api/v1/session/init", json={"domain": "music_1m"})
        assert init_resp.status_code == 200
        data = init_resp.json()
        sid = data["session_id"]

        seen: set[int] = set()
        actions = ["like", "click", "click", "skip", "like"]
        for step in range(25):
            # Pick top unseen recommendation.
            target_id = data["recommendations"][0]["item_id"]
            seen.add(target_id)
            resp = client.post(
                "/api/v1/interact",
                json={
                    "domain": "music_1m",
                    "session_id": sid,
                    "item_id": target_id,
                    "action": actions[step % len(actions)],
                    "alpha": 0.5,
                    "retriever_backend": "faiss",
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            rec_ids = [r["item_id"] for r in data["recommendations"]]
            assert len(rec_ids) == 20
            assert seen.isdisjoint(rec_ids)
            assert len(data["candidates_xy"]) == 200
            ann_times.append(data["telemetry"]["ann_ms"])
            total_times.append(data["telemetry"]["total_ms"])

        assert len(data["user_state"]["trajectory"]) == 25
        ann_p99 = float(np.percentile(ann_times, 99))
        total_p99 = float(np.percentile(total_times, 99))
        assert ann_p99 < 25.0, f"ANN P99 too high: {ann_p99:.2f}ms"
        assert total_p99 < 100.0, f"Server total P99 too high: {total_p99:.2f}ms"


def test_multi_domain_discovery_and_switching() -> None:
    """Verify all 3 compiled DomainPacks (music_1m, movies, arxiv_papers) load and serve."""
    art_dir = Path("./artifacts")
    expected = ("music_1m", "movies", "arxiv_papers")
    if not all((art_dir / "domains" / d / "faiss.index").is_file() for d in expected):
        pytest.skip("Not all 3 multi-domain packs are built yet.")

    settings = Settings(
        artifacts_dir=art_dir,
        retriever_backend="faiss",
        redis_url="redis://127.0.0.1:6399/0",
    )
    with TestClient(create_app(settings=settings)) as client:
        resp = client.get("/api/v1/domains")
        assert resp.status_code == 200
        ids = {d["domain_id"] for d in resp.json()["domains"]}
        assert set(expected).issubset(ids)

        for dom in expected:
            init = client.post("/api/v1/session/init", json={"domain": dom})
            assert init.status_code == 200
            payload = init.json()
            assert len(payload["recommendations"]) == 20
            inter = client.post(
                "/api/v1/interact",
                json={
                    "domain": dom,
                    "session_id": payload["session_id"],
                    "item_id": payload["recommendations"][0]["item_id"],
                    "action": "like",
                    "alpha": 0.6,
                },
            )
            assert inter.status_code == 200
            assert len(inter.json()["recommendations"]) == 20
