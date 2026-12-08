"""FastAPI v1 endpoints for real-time recommendation, UMAP binary serving, and metrics."""

from __future__ import annotations

import time
import uuid

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from backend.app.api.schemas import (
    DomainsResponse,
    DomainSummary,
    InteractRequest,
    ItemDetailResponse,
    LatencyTelemetry,
    RecommendationResponse,
    RecommendedItem,
    RerankRequest,
    SessionInitRequest,
    TrajectoryPoint,
    UserStateResponse,
)
from backend.app.core.bandit import (
    ACTION_REWARD,
    ACTION_TO_MODEL_WEIGHT,
    build_context_matrix,
    rerank_candidates,
    sherman_morrison_update,
)
from backend.app.core.metrics import RECSYS_REQUESTS_TOTAL, RECSYS_STAGE_LATENCY_MS
from backend.app.core.qdrant_retriever import DualRetrieverRouter
from backend.app.store.domain_registry import DomainRegistry, ItemMetadata, LoadedDomain
from backend.app.store.session_store import BaseSessionStore, SessionSnapshot

router = APIRouter(prefix="/api/v1", tags=["recommender"])


def _get_domain_or_404(registry: DomainRegistry, domain_id: str) -> LoadedDomain:
    dom = registry.get(domain_id)
    if dom is None:
        raise HTTPException(status_code=404, detail=f"Domain '{domain_id}' is not loaded.")
    return dom


def _session_history_stats(
    dom: LoadedDomain, events: list[dict]
) -> tuple[list[int], list[int], dict[int, int], int | None]:
    pos_ids: list[int] = []
    neg_ids: list[int] = []
    cluster_counts: dict[int, int] = {}
    last_pos_cluster: int | None = None

    for ev in events:
        iid = int(ev["item_id"])
        act = str(ev["action"])
        if act in ("click", "like"):
            pos_ids.append(iid)
            cid = int(dom.cluster_ids[iid])
            cluster_counts[cid] = cluster_counts.get(cid, 0) + 1
            last_pos_cluster = cid
        elif act == "skip":
            neg_ids.append(iid)
    return pos_ids, neg_ids, cluster_counts, last_pos_cluster


def _meta_to_recommended(
    meta: ItemMetadata,
    score: float,
    exploit_score: float,
    explore_bonus: float,
    badge: str,
) -> RecommendedItem:
    return RecommendedItem(
        item_id=meta.item_id,
        external_id=meta.external_id,
        title=meta.title,
        subtitle=meta.subtitle,
        primary_category=meta.primary_category,
        cluster_id=meta.cluster_id,
        tags=meta.tags,
        popularity_score=meta.popularity_score,
        umap_xy=(meta.umap_x, meta.umap_y),
        score=score,
        exploit_score=exploit_score,
        explore_bonus=explore_bonus,
        badge="explore" if badge == "explore" else "exploit",
    )


async def _retrieve_rerank_and_hydrate(
    dom: LoadedDomain,
    retriever: DualRetrieverRouter,
    snapshot: SessionSnapshot,
    user_vec: np.ndarray,
    alpha: float,
    bandit_mode: str,
    preferred_backend: str | None,
    category_filter: str | None,
) -> tuple[
    list[RecommendedItem],
    list[tuple[float, float]],
    dict[str, float],
    str,
]:
    """Shared Top-200 ANN -> Seen Filter -> Bandit Top-20 -> SQLite Hydration pipeline."""
    t_ann0 = time.perf_counter()
    fetch_k = min(dom.num_items, 200 + len(snapshot.seen) + 20)
    raw_cands, used_backend = await retriever.search(
        domain=dom.domain_id,
        query_vector=user_vec,
        top_k=fetch_k,
        category_filter=category_filter,
        preferred_backend=preferred_backend,
    )
    ann_ms = (time.perf_counter() - t_ann0) * 1000.0

    filtered_ids: list[int] = []
    filtered_scores: list[float] = []
    for cand in raw_cands:
        if cand.item_id in snapshot.seen:
            continue
        filtered_ids.append(cand.item_id)
        filtered_scores.append(cand.score)
        if len(filtered_ids) >= 200:
            break

    t_ban0 = time.perf_counter()
    pos_ids, neg_ids, cluster_counts, last_pos_cid = _session_history_stats(dom, snapshot.events)
    ctx_mat = build_context_matrix(
        candidate_ids=filtered_ids,
        ann_scores=filtered_scores,
        user_vec=user_vec,
        item_embeddings=dom.embeddings,
        cluster_ids=dom.cluster_ids,
        popularities=dom.popularities,
        pos_history_ids=pos_ids,
        neg_history_ids=neg_ids,
        session_cluster_counts=cluster_counts,
        last_pos_cluster=last_pos_cid,
    )
    ranked = rerank_candidates(
        state=snapshot.bandit,
        candidate_ids=filtered_ids,
        context_matrix=ctx_mat,
        alpha=alpha,
        mode=bandit_mode,
        top_n=20,
    )
    bandit_ms = (time.perf_counter() - t_ban0) * 1000.0

    # Cache contexts for shown Top-20 so next interaction can run exact Sherman-Morrison.
    snapshot.shown_contexts = {r.item_id: r.context_vec for r in ranked}

    t_hyd0 = time.perf_counter()
    top_ids = [r.item_id for r in ranked]
    meta_map = dom.get_items_by_ids(top_ids)
    recs: list[RecommendedItem] = []
    for r in ranked:
        meta = meta_map.get(r.item_id)
        if meta is None:
            continue
        recs.append(
            _meta_to_recommended(
                meta=meta,
                score=r.total_score,
                exploit_score=r.exploit_score,
                explore_bonus=r.explore_bonus,
                badge=r.badge,
            )
        )
    hydration_ms = (time.perf_counter() - t_hyd0) * 1000.0

    if filtered_ids:
        cand_xy_arr = dom.umap_xy[np.asarray(filtered_ids, dtype=np.int64)]
        candidates_xy = [(float(p[0]), float(p[1])) for p in cand_xy_arr]
    else:
        candidates_xy = []

    timings = {
        "ann_ms": ann_ms,
        "bandit_ms": bandit_ms,
        "hydration_ms": hydration_ms,
    }
    return recs, candidates_xy, timings, used_backend


def _record_prometheus(
    endpoint: str,
    domain: str,
    telemetry: LatencyTelemetry,
) -> None:
    RECSYS_REQUESTS_TOTAL.labels(
        endpoint=endpoint, domain=domain, backend=telemetry.retriever_backend
    ).inc()
    for stage_name, val in (
        ("store", telemetry.store_ms),
        ("user_tower", telemetry.user_tower_ms),
        ("umap", telemetry.umap_ms),
        ("ann", telemetry.ann_ms),
        ("bandit", telemetry.bandit_ms),
        ("hydration", telemetry.hydration_ms),
        ("total", telemetry.total_ms),
    ):
        RECSYS_STAGE_LATENCY_MS.labels(stage=stage_name, domain=domain).observe(val)


@router.get("/domains", response_model=DomainsResponse)
async def list_domains(request: Request) -> DomainsResponse:
    registry: DomainRegistry = request.app.state.registry
    retriever: DualRetrieverRouter = request.app.state.retriever
    store: BaseSessionStore = request.app.state.session_store

    summaries = [
        DomainSummary(
            domain_id=dom.domain_id,
            display_name=dom.manifest.display_name,
            description=dom.manifest.description,
            num_items=dom.num_items,
            embedding_dim=dom.emb_dim,
            clusters=dom.manifest.clusters,
            umap_bin_url=f"/api/v1/domains/{dom.domain_id}/umap.bin",
        )
        for dom in registry.list_domains()
    ]
    r_status = retriever.status_summary()
    return DomainsResponse(
        domains=summaries,
        default_retriever=str(r_status["default_backend"]),
        qdrant_ready=bool(r_status["qdrant_ready"]),
        session_store=store.backend_name,
    )


@router.get("/domains/{domain}/umap.bin")
async def get_domain_umap_bin(domain: str, request: Request) -> FileResponse:
    registry: DomainRegistry = request.app.state.registry
    dom = _get_domain_or_404(registry, domain)
    if not dom.umap_bin_path.is_file():
        raise HTTPException(status_code=404, detail=f"umap_points.bin missing for '{domain}'.")
    return FileResponse(
        path=dom.umap_bin_path,
        media_type="application/octet-stream",
        filename=f"{domain}_umap_points.bin",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@router.post("/session/init", response_model=RecommendationResponse)
async def init_session(req: SessionInitRequest, request: Request) -> RecommendationResponse:
    t_total0 = time.perf_counter()
    registry: DomainRegistry = request.app.state.registry
    retriever: DualRetrieverRouter = request.app.state.retriever
    store: BaseSessionStore = request.app.state.session_store

    dom = _get_domain_or_404(registry, req.domain)
    sid = req.session_id or str(uuid.uuid4())
    snapshot = SessionSnapshot(domain=dom.domain_id, session_id=sid)

    t_hyd0 = time.perf_counter()
    cold_items = dom.get_cold_start_items(limit=20, category_filter=req.category_filter)
    hydration_ms = (time.perf_counter() - t_hyd0) * 1000.0

    cold_ids = [m.item_id for m in cold_items]
    cold_scores = [m.popularity_score for m in cold_items]
    zero_u = np.zeros(dom.emb_dim, dtype=np.float32)
    ctx_mat = build_context_matrix(
        candidate_ids=cold_ids,
        ann_scores=cold_scores,
        user_vec=zero_u,
        item_embeddings=dom.embeddings,
        cluster_ids=dom.cluster_ids,
        popularities=dom.popularities,
        pos_history_ids=[],
        neg_history_ids=[],
        session_cluster_counts={},
        last_pos_cluster=None,
    )
    snapshot.shown_contexts = {cold_ids[i]: ctx_mat[i] for i in range(len(cold_ids))}

    t_store0 = time.perf_counter()
    await store.save(snapshot)
    store_ms = (time.perf_counter() - t_store0) * 1000.0

    recs = [
        _meta_to_recommended(
            meta=m,
            score=m.popularity_score,
            exploit_score=m.popularity_score,
            explore_bonus=0.0,
            badge="exploit",
        )
        for m in cold_items
    ]
    candidates_xy = [(m.umap_x, m.umap_y) for m in cold_items]
    used_backend = req.retriever_backend or str(retriever.status_summary()["default_backend"])

    total_ms = (time.perf_counter() - t_total0) * 1000.0
    telemetry = LatencyTelemetry(
        store_ms=round(store_ms, 3),
        user_tower_ms=0.0,
        umap_ms=0.0,
        ann_ms=0.0,
        bandit_ms=0.0,
        hydration_ms=round(hydration_ms, 3),
        total_ms=round(total_ms, 3),
        retriever_backend=used_backend,
        bandit_mode="linucb",
    )
    _record_prometheus("session_init", dom.domain_id, telemetry)

    return RecommendationResponse(
        domain=dom.domain_id,
        session_id=sid,
        recommendations=recs,
        candidates_xy=candidates_xy,
        user_state=UserStateResponse(
            umap_xy=(0.0, 0.0),
            trajectory=[],
            num_interactions=0,
            bandit_updates=0,
        ),
        telemetry=telemetry,
    )


@router.post("/interact", response_model=RecommendationResponse)
async def interact(req: InteractRequest, request: Request) -> RecommendationResponse:
    t_total0 = time.perf_counter()
    registry: DomainRegistry = request.app.state.registry
    retriever: DualRetrieverRouter = request.app.state.retriever
    store: BaseSessionStore = request.app.state.session_store

    dom = _get_domain_or_404(registry, req.domain)
    if req.item_id >= dom.num_items:
        raise HTTPException(
            status_code=404,
            detail=f"item_id {req.item_id} out of range for domain '{dom.domain_id}'.",
        )

    t_store0 = time.perf_counter()
    snapshot = await store.load(dom.domain_id, req.session_id)
    store_read_ms = (time.perf_counter() - t_store0) * 1000.0

    # Sherman-Morrison Bandit online update from previous interaction context.
    ctx_vec = snapshot.shown_contexts.get(req.item_id)
    if ctx_vec is None:
        pos_ids, neg_ids, cluster_counts, last_pos_cid = _session_history_stats(
            dom, snapshot.events
        )
        base_u = (
            snapshot.user_vec
            if snapshot.user_vec is not None
            else np.zeros(dom.emb_dim, dtype=np.float32)
        )
        ctx_vec = build_context_matrix(
            candidate_ids=[req.item_id],
            ann_scores=[float(dom.popularities[req.item_id])],
            user_vec=base_u,
            item_embeddings=dom.embeddings,
            cluster_ids=dom.cluster_ids,
            popularities=dom.popularities,
            pos_history_ids=pos_ids,
            neg_history_ids=neg_ids,
            session_cluster_counts=cluster_counts,
            last_pos_cluster=last_pos_cid,
        )[0]
    snapshot.bandit = sherman_morrison_update(snapshot.bandit, ctx_vec, ACTION_REWARD[req.action])

    snapshot.events.append({"item_id": req.item_id, "action": req.action, "ts": time.time()})
    snapshot.seen.add(req.item_id)

    # Real-time User Tower ONNX inference over recent <=20 events.
    t_ut0 = time.perf_counter()
    recent_events = snapshot.events[-dom.onnx.max_seq_len :]
    hist_ids = np.asarray([int(ev["item_id"]) for ev in recent_events], dtype=np.int64)
    hist_embs = np.asarray(dom.embeddings[hist_ids], dtype=np.float32)
    act_weights = np.asarray(
        [ACTION_TO_MODEL_WEIGHT[str(ev["action"])] for ev in recent_events],
        dtype=np.float32,
    )
    user_vec = dom.onnx.predict_user_embedding(hist_embs, act_weights)
    snapshot.user_vec = user_vec
    user_tower_ms = (time.perf_counter() - t_ut0) * 1000.0

    # Parametric UMAP ONNX projection (<1ms).
    t_umap0 = time.perf_counter()
    ux, uy = dom.onnx.project_umap(user_vec)
    umap_ms = (time.perf_counter() - t_umap0) * 1000.0

    snapshot.trajectory.append(
        {
            "x": ux,
            "y": uy,
            "step": len(snapshot.events),
            "item_id": req.item_id,
            "action": req.action,
        }
    )

    recs, candidates_xy, stage_ms, used_backend = await _retrieve_rerank_and_hydrate(
        dom=dom,
        retriever=retriever,
        snapshot=snapshot,
        user_vec=user_vec,
        alpha=req.alpha,
        bandit_mode=req.bandit_mode,
        preferred_backend=req.retriever_backend,
        category_filter=req.category_filter,
    )

    t_save0 = time.perf_counter()
    await store.save(snapshot)
    store_write_ms = (time.perf_counter() - t_save0) * 1000.0

    total_ms = (time.perf_counter() - t_total0) * 1000.0
    telemetry = LatencyTelemetry(
        store_ms=round(store_read_ms + store_write_ms, 3),
        user_tower_ms=round(user_tower_ms, 3),
        umap_ms=round(umap_ms, 3),
        ann_ms=round(stage_ms["ann_ms"], 3),
        bandit_ms=round(stage_ms["bandit_ms"], 3),
        hydration_ms=round(stage_ms["hydration_ms"], 3),
        total_ms=round(total_ms, 3),
        retriever_backend=used_backend,
        bandit_mode=req.bandit_mode,
    )
    _record_prometheus("interact", dom.domain_id, telemetry)

    return RecommendationResponse(
        domain=dom.domain_id,
        session_id=req.session_id,
        recommendations=recs,
        candidates_xy=candidates_xy,
        user_state=UserStateResponse(
            umap_xy=(ux, uy),
            trajectory=[TrajectoryPoint(**pt) for pt in snapshot.trajectory[-50:]],
            num_interactions=len(snapshot.events),
            bandit_updates=snapshot.bandit.n_updates,
        ),
        telemetry=telemetry,
    )


@router.post("/rerank", response_model=RecommendationResponse)
async def rerank(req: RerankRequest, request: Request) -> RecommendationResponse:
    """Re-rank or filter current session without recording a new click/like/skip."""
    t_total0 = time.perf_counter()
    registry: DomainRegistry = request.app.state.registry
    retriever: DualRetrieverRouter = request.app.state.retriever
    store: BaseSessionStore = request.app.state.session_store

    dom = _get_domain_or_404(registry, req.domain)

    t_store0 = time.perf_counter()
    snapshot = await store.load(dom.domain_id, req.session_id)
    store_read_ms = (time.perf_counter() - t_store0) * 1000.0

    if snapshot.user_vec is None:
        t_hyd0 = time.perf_counter()
        cold_items = dom.get_cold_start_items(limit=20, category_filter=req.category_filter)
        hydration_ms = (time.perf_counter() - t_hyd0) * 1000.0
        recs = [
            _meta_to_recommended(
                meta=m,
                score=m.popularity_score,
                exploit_score=m.popularity_score,
                explore_bonus=0.0,
                badge="exploit",
            )
            for m in cold_items
        ]
        candidates_xy = [(m.umap_x, m.umap_y) for m in cold_items]
        used_backend = req.retriever_backend or str(retriever.status_summary()["default_backend"])
        total_ms = (time.perf_counter() - t_total0) * 1000.0
        telemetry = LatencyTelemetry(
            store_ms=round(store_read_ms, 3),
            user_tower_ms=0.0,
            umap_ms=0.0,
            ann_ms=0.0,
            bandit_ms=0.0,
            hydration_ms=round(hydration_ms, 3),
            total_ms=round(total_ms, 3),
            retriever_backend=used_backend,
            bandit_mode=req.bandit_mode,
        )
        return RecommendationResponse(
            domain=dom.domain_id,
            session_id=req.session_id,
            recommendations=recs,
            candidates_xy=candidates_xy,
            user_state=UserStateResponse(
                umap_xy=(0.0, 0.0),
                trajectory=[],
                num_interactions=0,
                bandit_updates=snapshot.bandit.n_updates,
            ),
            telemetry=telemetry,
        )

    recs, candidates_xy, stage_ms, used_backend = await _retrieve_rerank_and_hydrate(
        dom=dom,
        retriever=retriever,
        snapshot=snapshot,
        user_vec=snapshot.user_vec,
        alpha=req.alpha,
        bandit_mode=req.bandit_mode,
        preferred_backend=req.retriever_backend,
        category_filter=req.category_filter,
    )

    t_save0 = time.perf_counter()
    await store.save(snapshot)
    store_write_ms = (time.perf_counter() - t_save0) * 1000.0

    last_xy = (
        (float(snapshot.trajectory[-1]["x"]), float(snapshot.trajectory[-1]["y"]))
        if snapshot.trajectory
        else (0.0, 0.0)
    )
    total_ms = (time.perf_counter() - t_total0) * 1000.0
    telemetry = LatencyTelemetry(
        store_ms=round(store_read_ms + store_write_ms, 3),
        user_tower_ms=0.0,
        umap_ms=0.0,
        ann_ms=round(stage_ms["ann_ms"], 3),
        bandit_ms=round(stage_ms["bandit_ms"], 3),
        hydration_ms=round(stage_ms["hydration_ms"], 3),
        total_ms=round(total_ms, 3),
        retriever_backend=used_backend,
        bandit_mode=req.bandit_mode,
    )
    _record_prometheus("rerank", dom.domain_id, telemetry)

    return RecommendationResponse(
        domain=dom.domain_id,
        session_id=req.session_id,
        recommendations=recs,
        candidates_xy=candidates_xy,
        user_state=UserStateResponse(
            umap_xy=last_xy,
            trajectory=[TrajectoryPoint(**pt) for pt in snapshot.trajectory[-50:]],
            num_interactions=len(snapshot.events),
            bandit_updates=snapshot.bandit.n_updates,
        ),
        telemetry=telemetry,
    )


@router.get("/item/{domain}/{item_id}", response_model=ItemDetailResponse)
async def get_item_detail(domain: str, item_id: int, request: Request) -> ItemDetailResponse:
    registry: DomainRegistry = request.app.state.registry
    dom = _get_domain_or_404(registry, domain)
    meta = dom.get_item(item_id)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"item_id {item_id} not found in '{domain}'.")
    return ItemDetailResponse(
        item_id=meta.item_id,
        external_id=meta.external_id,
        title=meta.title,
        subtitle=meta.subtitle,
        primary_category=meta.primary_category,
        cluster_id=meta.cluster_id,
        tags=meta.tags,
        popularity_score=meta.popularity_score,
        umap_xy=(meta.umap_x, meta.umap_y),
    )


@router.get("/metrics")
async def prometheus_metrics() -> PlainTextResponse:
    return PlainTextResponse(
        content=generate_latest().decode("utf-8"), media_type=CONTENT_TYPE_LATEST
    )
