"""1,000,000-Item ANN Benchmark comparing FAISS FlatIP, IVF-SQ8, IVF-PQ32, HNSW32 (+ Qdrant)."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import faiss  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ml.schemas import EMBEDDING_DIM  # noqa: E402


def _measure_index(
    name: str,
    index: faiss.Index,
    queries: np.ndarray,
    gt_ids: np.ndarray,
) -> dict[str, float]:
    # Warmup
    for i in range(10):
        index.search(queries[i : i + 1], 200)

    lat_ms: list[float] = []
    recalls: list[float] = []
    t_all0 = time.perf_counter()
    for i in range(len(queries)):
        q = queries[i : i + 1]
        t0 = time.perf_counter()
        _, ids = index.search(q, 200)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        got = set(int(x) for x in ids[0][:100] if x >= 0)
        gt = set(int(x) for x in gt_ids[i][:100])
        recalls.append(len(got & gt) / 100.0)
    total_s = time.perf_counter() - t_all0

    with tempfile.NamedTemporaryFile(suffix=".index", delete=True) as tmp:
        tmp_path = tmp.name
    faiss.write_index(index, tmp_path)
    size_mb = Path(tmp_path).stat().st_size / (1024 * 1024)
    Path(tmp_path).unlink(missing_ok=True)

    arr = np.asarray(lat_ms, dtype=np.float64)
    stats = {
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "qps": float(len(queries) / total_s),
        "recall_at_100": float(np.mean(recalls)),
        "index_mb": float(size_mb),
    }
    print(
        f"[ANN 1M] {name:26s} | P50={stats['p50_ms']:6.2f}ms | P99={stats['p99_ms']:6.2f}ms | "
        f"QPS={stats['qps']:6.1f} | R@100={stats['recall_at_100']:.4f} | Size={size_mb:.1f}MB"
    )
    return stats


def _plot_ann_chart(results: dict[str, dict[str, float]], out_png: Path) -> None:
    names = list(results.keys())
    p99 = [results[k]["p99_ms"] for k in names]
    rec = [results[k]["recall_at_100"] * 100.0 for k in names]
    sizes = [results[k]["index_mb"] for k in names]
    colors = ["#64748B", "#10B981", "#3B82F6", "#F59E0B"]

    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5), dpi=160)
    fig.patch.set_facecolor("#060913")

    for ax in (ax1, ax2):
        ax.set_facecolor("#0b101e")
        ax.grid(alpha=0.18, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    bars = ax1.bar(range(len(names)), p99, color=colors[: len(names)], width=0.55)
    ax1.axhline(25.0, color="#EF4444", linestyle="--", lw=1.4, label="Target SLA (<25ms P99)")
    ax1.set_yscale("log")
    ax1.set_xticks(range(len(names)))
    ax1.set_xticklabels(names, fontsize=8, rotation=10)
    ax1.set_ylabel("P99 Latency (ms, log scale)", fontsize=9)
    ax1.set_title("1M-Item Retrieval P99 Latency (Top-200)", fontsize=10.5, fontweight="bold")
    ax1.legend(fontsize=8)
    for b, v in zip(bars, p99, strict=True):
        ax1.text(b.get_x() + b.get_width() / 2, v * 1.12, f"{v:.2f}ms", ha="center", fontsize=8)

    for idx, n_label in enumerate(names):
        ax2.scatter(
            sizes[idx],
            rec[idx],
            s=190,
            color=colors[idx % len(colors)],
            edgecolors="#ffffff",
            linewidth=1.5,
            zorder=5,
        )
        ax2.annotate(
            f"{n_label}\n({rec[idx]:.1f}% | {sizes[idx]:.0f}MB)",
            (sizes[idx], rec[idx]),
            textcoords="offset points",
            xytext=(8, -6 if idx % 2 == 0 else 8),
            fontsize=7.8,
            color="#e2e8f0",
        )
    ax2.set_title("Recall@100 vs Memory Footprint (1M Items)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Index Size (MB)", fontsize=9)
    ax2.set_ylabel("Recall@100 vs Exact Flat (%)", fontsize=9)
    ax2.set_ylim(max(50, min(rec) - 8), 103)

    fig.suptitle(
        "1,000,000-Vector ANN Index Benchmark (128-d L2-Normalized Embeddings)",
        fontsize=11.5,
        fontweight="bold",
        color="#f8fafc",
        y=1.02,
    )
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight", facecolor="#060913")
    plt.close(fig)


def run_ann_1m_benchmark(domain: str = "music_1m", num_queries: int = 250, seed: int = 42) -> dict:
    artifact_dir = Path("./artifacts/domains") / domain
    bench_dir = Path("./artifacts/benchmarks")
    bench_dir.mkdir(parents=True, exist_ok=True)

    emb_path = artifact_dir / "item_embeddings.f32"
    n_items = emb_path.stat().st_size // (EMBEDDING_DIM * 4)
    embs = np.memmap(emb_path, dtype=np.float32, mode="r", shape=(n_items, EMBEDDING_DIM))
    all_vecs = np.ascontiguousarray(embs[:], dtype=np.float32)
    del embs

    rng = np.random.default_rng(seed)
    q_idx = rng.integers(0, n_items, size=num_queries)
    queries = np.ascontiguousarray(all_vecs[q_idx], dtype=np.float32)

    # 1. Exact FlatIP baseline.
    idx_flat = faiss.IndexFlatIP(EMBEDDING_DIM)
    idx_flat.add(all_vecs)
    _, gt_ids = idx_flat.search(queries, 100)

    results: dict[str, dict[str, float]] = {}
    results["FAISS FlatIP (Exact)"] = _measure_index(
        "FAISS FlatIP (Exact)", idx_flat, queries, gt_ids
    )
    del idx_flat

    # 2. Production IVF2048,SQ8.
    idx_sq8 = faiss.read_index(str(artifact_dir / "faiss.index"))
    if hasattr(idx_sq8, "nprobe"):
        idx_sq8.nprobe = 32
    results["FAISS IVF2048,SQ8"] = _measure_index("FAISS IVF2048,SQ8", idx_sq8, queries, gt_ids)
    del idx_sq8

    # 3. High-compression IVF2048,PQ32.
    train_idx = np.sort(rng.choice(n_items, size=min(n_items, 120_000), replace=False))
    train_vecs = np.ascontiguousarray(all_vecs[train_idx], dtype=np.float32)

    quant_pq = faiss.IndexFlatIP(EMBEDDING_DIM)
    idx_pq = faiss.IndexIVFPQ(quant_pq, EMBEDDING_DIM, 2048, 32, 8, faiss.METRIC_INNER_PRODUCT)
    idx_pq.train(train_vecs)
    idx_pq.add(all_vecs)
    idx_pq.nprobe = 32
    results["FAISS IVF2048,PQ32"] = _measure_index("FAISS IVF2048,PQ32", idx_pq, queries, gt_ids)
    del idx_pq, train_vecs

    # 4. Graph-based HNSW32.
    idx_hnsw = faiss.IndexHNSWFlat(EMBEDDING_DIM, 32, faiss.METRIC_INNER_PRODUCT)
    idx_hnsw.hnsw.efConstruction = 64
    idx_hnsw.add(all_vecs)
    idx_hnsw.hnsw.efSearch = 64
    results["FAISS HNSW32"] = _measure_index("FAISS HNSW32", idx_hnsw, queries, gt_ids)
    del idx_hnsw, all_vecs

    payload = {
        "domain": domain,
        "num_items": n_items,
        "num_queries": num_queries,
        "results": results,
    }
    (bench_dir / "ann_1m_benchmark.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    _plot_ann_chart(results, bench_dir / "ann_1m_latency_recall.png")
    return payload


if __name__ == "__main__":
    run_ann_1m_benchmark()
