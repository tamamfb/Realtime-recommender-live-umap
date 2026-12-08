"""Offline 1M-catalog evaluation comparing Popularity, MiniLM, InfoNCE, and InfoNCE+LogQ."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib  # noqa: E402
import torch  # noqa: E402

matplotlib.use("Agg")

import faiss  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import polars as pl  # noqa: E402

from ml.models.train_two_tower import (  # noqa: E402
    _pack_sessions,
    train_two_tower_pipeline,
)
from ml.models.two_tower import ItemTower, SessionUserTower  # noqa: E402
from ml.schemas import EMBEDDING_DIM, NUMERIC_FEATURE_DIM  # noqa: E402

ACTION_WEIGHTS = {2: 1.5, 1: 1.0, -1: -0.6}


def _compute_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    is_tail: np.ndarray,
) -> dict[str, float]:
    """Compute Recall@10, Recall@50, NDCG@10, MRR@10, and Tail-Item Ratio@10."""
    n = len(targets)
    r10 = 0.0
    r50 = 0.0
    ndcg10 = 0.0
    mrr10 = 0.0
    tail10 = 0.0

    for i in range(n):
        tgt = int(targets[i])
        row = preds[i]
        tail10 += float(is_tail[row[:10]].mean())

        matches50 = np.where(row[:50] == tgt)[0]
        if len(matches50) > 0:
            r50 += 1.0
            rank = int(matches50[0])
            if rank < 10:
                r10 += 1.0
                ndcg10 += 1.0 / np.log2(rank + 2.0)
                mrr10 += 1.0 / (rank + 1.0)

    return {
        "recall_at_10": r10 / n,
        "recall_at_50": r50 / n,
        "ndcg_at_10": ndcg10 / n,
        "mrr_at_10": mrr10 / n,
        "tail_ratio_at_10": tail10 / n,
    }


def _eval_popularity(
    pop_top_ids: np.ndarray,
    hist_ids: list[list[int]],
    targets: np.ndarray,
    is_tail: np.ndarray,
) -> dict[str, float]:
    n = len(targets)
    preds = np.empty((n, 50), dtype=np.int64)
    for i in range(n):
        seen = set(hist_ids[i])
        picked = [int(pid) for pid in pop_top_ids if int(pid) not in seen][:50]
        preds[i] = picked
    return _compute_metrics(preds, targets, is_tail)


def _query_faiss_filtered(
    index: faiss.Index,
    queries: np.ndarray,
    hist_ids: list[list[int]],
    k: int = 50,
) -> np.ndarray:
    n = len(queries)
    fetch_k = k + 25
    _, raw_ids = index.search(np.ascontiguousarray(queries, dtype=np.float32), fetch_k)
    preds = np.empty((n, k), dtype=np.int64)
    for i in range(n):
        seen = set(hist_ids[i])
        row = [int(x) for x in raw_ids[i] if x >= 0 and int(x) not in seen][:k]
        if len(row) < k:
            row.extend([0] * (k - len(row)))
        preds[i] = row
    return preds


def _plot_offline_chart(results: dict[str, dict[str, float]], out_png: Path) -> None:
    methods = list(results.keys())
    metrics = [
        ("ndcg_at_10", "NDCG@10"),
        ("recall_at_10", "Recall@10"),
        ("recall_at_50", "Recall@50"),
        ("tail_ratio_at_10", "Tail Ratio@10 (Anti-Collapse)"),
    ]
    colors = ["#64748B", "#3B82F6", "#F59E0B", "#10B981"]

    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.3), dpi=160)
    fig.patch.set_facecolor("#060913")

    for ax, (m_key, m_title) in zip(axes, metrics, strict=True):
        ax.set_facecolor("#0b101e")
        vals = [results[m][m_key] for m in methods]
        bars = ax.bar(range(len(methods)), vals, color=colors, width=0.62, edgecolor="#1e293b")
        ax.set_title(m_title, fontsize=10, fontweight="bold", color="#f8fafc", pad=10)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(
            ["Pop", "Text\nCosine", "Two-Tower\n(No LogQ)", "Two-Tower\n(+LogQ)"],
            fontsize=8,
            color="#cbd5e1",
        )
        ax.grid(axis="y", alpha=0.18, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        top_lim = max(vals) * 1.25 if max(vals) > 0 else 1.0
        ax.set_ylim(0, top_lim)
        for bar, val in zip(bars, vals, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + top_lim * 0.03,
                f"{val:.4f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#f1f5f9",
                fontweight="bold",
            )

    fig.suptitle(
        "Offline Retrieval Benchmark — 1,000,000 Spotify Tracks (2,000 Held-Out Real Playlists)",
        fontsize=12,
        fontweight="bold",
        color="#f8fafc",
        y=1.02,
    )
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight", facecolor="#060913")
    plt.close(fig)


def run_offline_evaluation(
    domain: str = "music_1m",
    num_queries: int = 2000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    processed_dir = Path("./data/processed") / domain
    artifact_dir = Path("./artifacts/domains") / domain
    bench_dir = Path("./artifacts/benchmarks")
    bench_dir.mkdir(parents=True, exist_ok=True)

    items_df = pl.read_parquet(
        processed_dir / "items.parquet",
        columns=["item_id", "cluster_id", "numeric_features", "popularity_score"],
    )
    n_items = items_df.height
    pop_np = items_df["popularity_score"].to_numpy().astype(np.float32)
    pop_thresh = float(np.percentile(pop_np, 80))
    is_tail = pop_np <= pop_thresh
    pop_top_ids = np.argsort(-pop_np)[:120]

    test_df = pl.read_parquet(processed_dir / "interactions_test.parquet").head(num_queries)
    raw_hist = test_df["history_ids"].to_list()
    raw_acts = test_df["history_actions"].to_list()
    targets = test_df["target_item_id"].to_numpy().astype(np.int64)
    n_q = len(targets)

    # 1. Popularity baseline.
    results: dict[str, dict[str, float]] = {}
    results["Popularity Baseline"] = _eval_popularity(pop_top_ids, raw_hist, targets, is_tail)
    print("[OfflineEval] Popularity:", results["Popularity Baseline"])

    # 2. Zero-Shot MiniLM Text Cosine over full 1M catalog.
    text_mmap = np.memmap(
        processed_dir / "text_embeddings.f16", dtype=np.float16, mode="r", shape=(n_items, 384)
    )
    text_queries = np.zeros((n_q, 384), dtype=np.float32)
    for i in range(n_q):
        ids = raw_hist[i]
        acts = raw_acts[i]
        pos_ids = [int(iid) for iid, act in zip(ids, acts, strict=True) if act > 0]
        if not pos_ids:
            pos_ids = [int(iid) for iid in ids]
        vecs = np.asarray(text_mmap[pos_ids], dtype=np.float32)
        w = np.linspace(0.5, 1.5, len(pos_ids), dtype=np.float32)[:, None]
        q = (vecs * w).sum(axis=0)
        q /= max(float(np.linalg.norm(q)), 1e-8)
        text_queries[i] = q

    quant_384 = faiss.IndexFlatIP(384)
    idx_text = faiss.IndexIVFScalarQuantizer(
        quant_384, 384, 1024, faiss.METRIC_INNER_PRODUCT, faiss.ScalarQuantizer.QT_8bit
    )
    rng = np.random.default_rng(seed)
    tr_sample = np.sort(rng.choice(n_items, size=min(n_items, 60_000), replace=False))
    idx_text.train(np.ascontiguousarray(text_mmap[tr_sample], dtype=np.float32))
    for s in range(0, n_items, 100_000):
        e = min(s + 100_000, n_items)
        idx_text.add(np.ascontiguousarray(text_mmap[s:e], dtype=np.float32))
    idx_text.nprobe = 24
    preds_text = _query_faiss_filtered(idx_text, text_queries, raw_hist, k=50)
    results["Zero-Shot Text Cosine"] = _compute_metrics(preds_text, targets, is_tail)
    del idx_text, text_mmap
    print("[OfflineEval] Zero-Shot Text Cosine:", results["Zero-Shot Text Cosine"])

    # 3. Two-Tower (InfoNCE without LogQ) ablation.
    nologq_ckpt = processed_dir / "two_tower_nologq.pt"
    if not nologq_ckpt.is_file():
        print("[OfflineEval] Training 5-epoch Two-Tower (no LogQ) ablation on GPU...")
        train_two_tower_pipeline(
            processed_dir=processed_dir,
            artifact_dir=artifact_dir,
            epochs=5,
            batch_size=2048,
            use_logq=False,
            ckpt_name="two_tower_nologq.pt",
            export_artifacts=False,
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_nl = torch.load(nologq_ckpt, map_location=device, weights_only=True)
    cluster_np = items_df["cluster_id"].to_numpy().astype(np.int64)
    numeric_np = np.asarray(items_df["numeric_features"].to_list(), dtype=np.float32)
    num_clusters = int(cluster_np.max()) + 1

    item_tower = ItemTower(
        text_dim=384,
        num_clusters=max(num_clusters, 12),
        num_numeric=NUMERIC_FEATURE_DIM,
        emb_dim=EMBEDDING_DIM,
    ).to(device)
    user_tower = SessionUserTower(emb_dim=EMBEDDING_DIM, max_seq_len=20).to(device)
    item_tower.load_state_dict(ckpt_nl["item_tower"])
    user_tower.load_state_dict(ckpt_nl["user_tower"])
    item_tower.eval()
    user_tower.eval()

    text_mmap = np.memmap(
        processed_dir / "text_embeddings.f16", dtype=np.float16, mode="r", shape=(n_items, 384)
    )
    nl_item_embs = np.empty((n_items, EMBEDDING_DIM), dtype=np.float32)
    with torch.inference_mode():
        for s in range(0, n_items, 16384):
            e = min(s + 16384, n_items)
            t = torch.from_numpy(np.array(text_mmap[s:e], dtype=np.float32)).to(device)
            c = torch.from_numpy(cluster_np[s:e]).to(device)
            nf = torch.from_numpy(numeric_np[s:e]).to(device)
            nl_item_embs[s:e] = item_tower(t, c, nf).cpu().numpy()
    del text_mmap

    te_hist, te_act, te_mask, _ = _pack_sessions(test_df, max_seq_len=20)
    nl_queries = np.empty((n_q, EMBEDDING_DIM), dtype=np.float32)
    with torch.inference_mode():
        for s in range(0, n_q, 512):
            e = min(s + 512, n_q)
            h_embs = torch.from_numpy(nl_item_embs[te_hist[s:e]]).to(device)
            a_t = torch.from_numpy(te_act[s:e]).to(device)
            m_t = torch.from_numpy(te_mask[s:e]).to(device)
            nl_queries[s:e] = user_tower(h_embs, a_t, m_t).cpu().numpy()

    quant_128 = faiss.IndexFlatIP(EMBEDDING_DIM)
    idx_nl = faiss.IndexIVFScalarQuantizer(
        quant_128,
        EMBEDDING_DIM,
        2048,
        faiss.METRIC_INNER_PRODUCT,
        faiss.ScalarQuantizer.QT_8bit,
    )
    tr_s2 = np.sort(rng.choice(n_items, size=min(n_items, 120_000), replace=False))
    idx_nl.train(np.ascontiguousarray(nl_item_embs[tr_s2], dtype=np.float32))
    for s in range(0, n_items, 100_000):
        e = min(s + 100_000, n_items)
        idx_nl.add(np.ascontiguousarray(nl_item_embs[s:e], dtype=np.float32))
    idx_nl.nprobe = 32
    preds_nl = _query_faiss_filtered(idx_nl, nl_queries, raw_hist, k=50)
    results["Two-Tower (InfoNCE, no LogQ)"] = _compute_metrics(preds_nl, targets, is_tail)
    del idx_nl, nl_item_embs
    print("[OfflineEval] Two-Tower (no LogQ):", results["Two-Tower (InfoNCE, no LogQ)"])

    # 4. Production Two-Tower (InfoNCE + LogQ) via user_tower.onnx + production faiss.index.
    prod_embs = np.memmap(
        artifact_dir / "item_embeddings.f32",
        dtype=np.float32,
        mode="r",
        shape=(n_items, EMBEDDING_DIM),
    )
    ort_sess = ort.InferenceSession(
        str(artifact_dir / "user_tower.onnx"), providers=["CPUExecutionProvider"]
    )
    prod_queries = np.empty((n_q, EMBEDDING_DIM), dtype=np.float32)
    for s in range(0, n_q, 256):
        e = min(s + 256, n_q)
        h_embs = np.asarray(prod_embs[te_hist[s:e]], dtype=np.float32)
        prod_queries[s:e] = ort_sess.run(
            None,
            {
                "history_embs": h_embs,
                "action_weights": te_act[s:e],
                "mask": te_mask[s:e],
            },
        )[0]
    del prod_embs

    idx_prod = faiss.read_index(str(artifact_dir / "faiss.index"))
    if hasattr(idx_prod, "nprobe"):
        idx_prod.nprobe = 32
    preds_prod = _query_faiss_filtered(idx_prod, prod_queries, raw_hist, k=50)
    results["Two-Tower (InfoNCE + LogQ)"] = _compute_metrics(preds_prod, targets, is_tail)
    print("[OfflineEval] Two-Tower (+LogQ):", results["Two-Tower (InfoNCE + LogQ)"])

    (bench_dir / "offline_eval.json").write_text(
        json.dumps({"domain": domain, "num_queries": n_q, "results": results}, indent=2),
        encoding="utf-8",
    )
    _plot_offline_chart(results, bench_dir / "offline_ndcg_comparison.png")
    return results


if __name__ == "__main__":
    run_offline_evaluation()
