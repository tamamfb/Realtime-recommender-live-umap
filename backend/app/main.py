"""FastAPI application entrypoint, lifespan wiring, and health check endpoint."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.routes import router as api_router
from backend.app.config import Settings, get_settings
from backend.app.core.faiss_retriever import FAISSRetriever
from backend.app.core.qdrant_retriever import DualRetrieverRouter, QdrantRetriever
from backend.app.store.domain_registry import DomainRegistry
from backend.app.store.session_store import create_session_store


def discover_domains(artifacts_dir: Path) -> list[str]:
    """Scan artifacts/domains/<domain_id>/manifest.json for compiled DomainPacks."""
    domains_root = artifacts_dir / "domains"
    if not domains_root.exists():
        return []
    return sorted(
        entry.name
        for entry in domains_root.iterdir()
        if entry.is_dir() and (entry / "manifest.json").is_file()
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        registry = DomainRegistry(cfg.artifacts_dir)
        faiss_ret = FAISSRetriever(registry=registry)
        qdrant_ret = QdrantRetriever(
            host=cfg.qdrant_host,
            port=cfg.qdrant_port,
            grpc_port=cfg.qdrant_grpc_port,
        )
        await qdrant_ret.refresh_collections()
        retriever = DualRetrieverRouter(
            faiss_retriever=faiss_ret,
            qdrant_retriever=qdrant_ret,
            default_backend=cfg.retriever_backend,
        )
        session_store = await create_session_store(cfg.redis_url)

        app.state.settings = cfg
        app.state.registry = registry
        app.state.retriever = retriever
        app.state.session_store = session_store

        try:
            yield
        finally:
            await session_store.close()
            await qdrant_ret.close()
            registry.close()

    app = FastAPI(
        title="Real-Time Recommender & Live UMAP API",
        version="0.2.0",
        description="Multi-domain sub-200ms recommender with Two-Tower retrieval and live UMAP.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(api_router)

    @app.get("/health")
    def health() -> dict[str, object]:
        registry: DomainRegistry | None = getattr(app.state, "registry", None)
        retriever: DualRetrieverRouter | None = getattr(app.state, "retriever", None)
        store = getattr(app.state, "session_store", None)
        return {
            "status": "ok",
            "app_env": cfg.app_env,
            "retriever_backend": cfg.retriever_backend,
            "loaded_domains": discover_domains(cfg.artifacts_dir),
            "ready_domains": registry.ready_domain_ids() if registry is not None else [],
            "session_store": store.backend_name if store is not None else "uninitialized",
            "retrievers": retriever.status_summary() if retriever is not None else {},
            "artifacts_dir": str(cfg.artifacts_dir),
        }

    return app


app = create_app()
