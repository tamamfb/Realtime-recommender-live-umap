"""Canonical schemas and DatasetAdapter protocol for multi-domain DomainPacks."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field

EMBEDDING_DIM = 128
NUMERIC_FEATURE_DIM = 8
UMAP_BIN_MAGIC = b"UMAP"
UMAP_BIN_VERSION = 1


class ClusterInfo(BaseModel):
    """Metadata describing a semantic cluster/category in a domain's UMAP space."""

    cluster_id: int = Field(..., ge=0, le=255)
    name: str = Field(..., min_length=1)
    color_hex: str = Field(..., pattern=r"^#[0-9A-Fa-f]{6}$")
    count: int = Field(..., ge=0)


class DomainManifest(BaseModel):
    """Self-describing manifest stored at artifacts/domains/<domain_id>/manifest.json."""

    domain_id: str = Field(..., min_length=1)
    display_name: str = Field(..., min_length=1)
    description: str = ""
    num_items: int = Field(..., ge=0)
    embedding_dim: int = Field(default=EMBEDDING_DIM, ge=1)
    clusters: list[ClusterInfo] = Field(default_factory=list)
    created_at: str = Field(..., min_length=1)


class CanonicalItem(BaseModel):
    """Unified item representation produced by every DatasetAdapter."""

    item_id: int = Field(..., ge=0)
    external_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    subtitle: str = ""
    primary_category: str = Field(..., min_length=1)
    cluster_id: int = Field(..., ge=0, le=255)
    tags: list[str] = Field(default_factory=list)
    text_blob: str = Field(..., min_length=1)
    numeric_features: list[float] = Field(
        ..., min_length=NUMERIC_FEATURE_DIM, max_length=NUMERIC_FEATURE_DIM
    )
    popularity_score: float = Field(..., ge=0.0, le=1.0)


@runtime_checkable
class DatasetAdapter(Protocol):
    """Contract implemented by domain-specific offline data preparation adapters."""

    domain_id: str
    display_name: str

    def prepare(self, raw_dir: Path, output_dir: Path) -> DomainManifest:
        """Normalize raw domain dataset into canonical parquet files and return manifest."""
        ...
