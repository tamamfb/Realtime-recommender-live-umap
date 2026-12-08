"""Phase 1 smoke tests for FastAPI health endpoint and canonical schemas."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.app.config import Settings
from backend.app.main import create_app
from ml.schemas import NUMERIC_FEATURE_DIM, CanonicalItem, ClusterInfo, DomainManifest


def test_health_endpoint_ok(tmp_path: Path) -> None:
    """GET /health should return 200 and discover compiled DomainPack manifests."""
    domain_dir = tmp_path / "domains" / "music_1m"
    domain_dir.mkdir(parents=True)
    (domain_dir / "manifest.json").write_text(
        json.dumps({"domain_id": "music_1m", "display_name": "Music 1M"}),
        encoding="utf-8",
    )

    settings = Settings(artifacts_dir=tmp_path, retriever_backend="faiss")
    client = TestClient(create_app(settings=settings))

    resp = client.get("/health")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["status"] == "ok"
    assert payload["retriever_backend"] == "faiss"
    assert payload["loaded_domains"] == ["music_1m"]


def test_canonical_item_and_manifest_validation() -> None:
    """CanonicalItem and DomainManifest validate valid inputs and reject bad ranges."""
    item = CanonicalItem(
        item_id=0,
        external_id="spotify:track:123",
        title="Midnight City",
        subtitle="M83",
        primary_category="Synthpop",
        cluster_id=3,
        tags=["electronic", "indie"],
        text_blob="Midnight City by M83 - Synthpop electronic indie",
        numeric_features=[0.1] * NUMERIC_FEATURE_DIM,
        popularity_score=0.85,
    )
    assert item.item_id == 0

    manifest = DomainManifest(
        domain_id="music_1m",
        display_name="Music 1M",
        num_items=1,
        clusters=[ClusterInfo(cluster_id=3, name="Synthpop", color_hex="#38BDF8", count=1)],
        created_at="2026-12-08T10:00:00Z",
    )
    assert manifest.embedding_dim == 128

    with pytest.raises(ValidationError):
        CanonicalItem(
            item_id=1,
            external_id="bad:1",
            title="Invalid Pop",
            primary_category="Pop",
            cluster_id=0,
            text_blob="Invalid Pop",
            numeric_features=[0.0] * NUMERIC_FEATURE_DIM,
            popularity_score=1.5,
        )
