"""Pydantic API request and response contracts for Phase 3 endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from ml.schemas import ClusterInfo


class DomainSummary(BaseModel):
    """Public metadata for a loaded DomainPack."""

    domain_id: str
    display_name: str
    description: str
    num_items: int
    embedding_dim: int
    clusters: list[ClusterInfo]
    umap_bin_url: str


class DomainsResponse(BaseModel):
    """Response for GET /api/v1/domains."""

    domains: list[DomainSummary]
    default_retriever: str
    qdrant_ready: bool
    session_store: str


class SessionInitRequest(BaseModel):
    """Request body for POST /api/v1/session/init."""

    domain: str = "music_1m"
    session_id: str | None = None
    category_filter: str | None = None
    retriever_backend: Literal["qdrant", "faiss"] | None = None


class InteractRequest(BaseModel):
    """Request body for POST /api/v1/interact."""

    domain: str = "music_1m"
    session_id: str = Field(..., min_length=1)
    item_id: int = Field(..., ge=0)
    action: Literal["click", "like", "skip"]
    alpha: float = Field(default=0.5, ge=0.0, le=2.5)
    bandit_mode: Literal["linucb", "thompson"] = "linucb"
    retriever_backend: Literal["qdrant", "faiss"] | None = None
    category_filter: str | None = None


class RerankRequest(BaseModel):
    """Request body for POST /api/v1/rerank (alpha slider, mode, or category change)."""

    domain: str = "music_1m"
    session_id: str = Field(..., min_length=1)
    alpha: float = Field(default=0.5, ge=0.0, le=2.5)
    bandit_mode: Literal["linucb", "thompson"] = "linucb"
    retriever_backend: Literal["qdrant", "faiss"] | None = None
    category_filter: str | None = None


class RecommendedItem(BaseModel):
    """Hydrated ranked recommendation returned to the UI."""

    item_id: int
    external_id: str
    title: str
    subtitle: str
    primary_category: str
    cluster_id: int
    tags: list[str]
    popularity_score: float
    umap_xy: tuple[float, float]
    score: float
    exploit_score: float
    explore_bonus: float
    badge: Literal["exploit", "explore"]


class TrajectoryPoint(BaseModel):
    """Single point on the user's live 2D UMAP path."""

    x: float
    y: float
    step: int
    item_id: int
    action: str


class UserStateResponse(BaseModel):
    """Current 2D position, trajectory, and interaction counts."""

    umap_xy: tuple[float, float]
    trajectory: list[TrajectoryPoint]
    num_interactions: int
    bandit_updates: int


class LatencyTelemetry(BaseModel):
    """Per-stage latency breakdown in milliseconds."""

    store_ms: float
    user_tower_ms: float
    umap_ms: float
    ann_ms: float
    bandit_ms: float
    hydration_ms: float
    total_ms: float
    retriever_backend: str
    bandit_mode: str


class RecommendationResponse(BaseModel):
    """Unified response returned by /session/init, /interact, and /rerank."""

    domain: str
    session_id: str
    recommendations: list[RecommendedItem]
    candidates_xy: list[tuple[float, float]]
    user_state: UserStateResponse
    telemetry: LatencyTelemetry


class ItemDetailResponse(BaseModel):
    """Single item detail for UMAP map hover tooltips."""

    item_id: int
    external_id: str
    title: str
    subtitle: str
    primary_category: str
    cluster_id: int
    tags: list[str]
    popularity_score: float
    umap_xy: tuple[float, float]
