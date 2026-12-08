"""DatasetAdapter for arXiv ML Research Papers (CShorten/ML-ArXiv-Papers)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
from huggingface_hub import hf_hub_download

from ml.schemas import NUMERIC_FEATURE_DIM, ClusterInfo, DomainManifest

HF_ARXIV_REPO = "CShorten/ML-ArXiv-Papers"
HF_ARXIV_FILE = "ML-Arxiv-Papers.csv"

ARXIV_CLUSTERS: list[tuple[int, str, str]] = [
    (0, "LLMs & NLP", "#06B6D4"),
    (1, "Computer Vision", "#3B82F6"),
    (2, "Reinforcement Learning", "#F59E0B"),
    (3, "Generative & Diffusion", "#EC4899"),
    (4, "Graphs & GNNs", "#A855F7"),
    (5, "Robotics & Control", "#84CC16"),
    (6, "Theory & Optimization", "#10B981"),
    (7, "Bio & Medical AI", "#EF4444"),
    (8, "Privacy & Robustness", "#F97316"),
    (9, "Deep Learning General", "#94A3B8"),
]

_TOPIC_RULES: list[tuple[int, tuple[str, ...]]] = [
    (
        3,
        ("diffusion", "generative", "gan", "vae", "score-based", "flow matching", "autoregressive"),
    ),
    (
        2,
        (
            "reinforcement learning",
            "q-learning",
            "policy gradient",
            "bandit",
            "mdp",
            "actor-critic",
            "rlhf",
        ),
    ),
    (
        0,
        (
            "language model",
            "llm",
            "nlp",
            "transformer",
            "translation",
            "bert",
            "question answering",
            "text",
            "speech",
            "token",
        ),
    ),
    (
        1,
        (
            "vision",
            "image",
            "object detection",
            "segmentation",
            "video",
            "3d",
            "nerf",
            "gaussian splatting",
            "pose",
        ),
    ),
    (
        4,
        (
            "graph neural",
            "gnn",
            "knowledge graph",
            "node classification",
            "link prediction",
            "molecular graph",
        ),
    ),
    (
        5,
        (
            "robot",
            "autonomous",
            "navigation",
            "manipulation",
            "control",
            "trajectory",
            "uav",
            "lidar",
        ),
    ),
    (
        7,
        (
            "medical",
            "clinical",
            "protein",
            "genomic",
            "molecule",
            "drug",
            "radiology",
            "eeg",
            "mri",
            "healthcare",
        ),
    ),
    (
        8,
        (
            "adversarial",
            "privacy",
            "federated",
            "differential privacy",
            "watermark",
            "robustness",
            "backdoor",
            "fairness",
        ),
    ),
    (
        6,
        (
            "convergence",
            "generalization bound",
            "convex",
            "gradient descent",
            "pac-bayes",
            "regret",
            "sample complexity",
        ),
    ),
]


def _classify_paper(title: str, abstract: str) -> tuple[int, list[str]]:
    text = f"{title} {abstract[:400]}".lower()
    matched_tags: list[str] = []
    chosen_cid = 9
    for cid, kws in _TOPIC_RULES:
        hits = [kw for kw in kws if kw in text]
        if hits:
            if chosen_cid == 9:
                chosen_cid = cid
            for h in hits:
                if h not in matched_tags:
                    matched_tags.append(h)
                    if len(matched_tags) >= 5:
                        break
    return chosen_cid, matched_tags


class ArxivPapersAdapter:
    """Adapter for building the 100K arXiv ML Research Papers DomainPack."""

    domain_id: str = "arxiv_papers"
    display_name: str = "arXiv ML Papers (100K)"

    def download_raw_shards(
        self,
        raw_dir: Path,
        num_items: int = 100_000,
    ) -> list[Path]:
        raw_dir.mkdir(parents=True, exist_ok=True)
        local = raw_dir / HF_ARXIV_FILE
        if local.is_file():
            return [local]
        downloaded = Path(
            hf_hub_download(
                repo_id=HF_ARXIV_REPO,
                filename=HF_ARXIV_FILE,
                repo_type="dataset",
                local_dir=str(raw_dir),
            )
        )
        return [downloaded]

    def prepare(
        self,
        raw_dir: Path,
        output_dir: Path,
        manifest_dir: Path | None = None,
        num_items: int = 100_000,
    ) -> DomainManifest:
        csv_path = raw_dir / HF_ARXIV_FILE
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing {csv_path}. Run download first.")

        output_dir.mkdir(parents=True, exist_ok=True)
        m_dir = manifest_dir or output_dir

        df = (
            pl.scan_csv(str(csv_path), glob=False, ignore_errors=True)
            .select(["title", "abstract"])
            .filter(pl.col("title").is_not_null() & pl.col("abstract").is_not_null())
            .with_columns(
                pl.col("title").cast(pl.String).str.replace_all(r"\s+", " ").str.strip_chars(),
                pl.col("abstract").cast(pl.String).str.replace_all(r"\s+", " ").str.strip_chars(),
            )
            .filter(
                (pl.col("title").str.len_chars() > 8) & (pl.col("abstract").str.len_chars() > 50)
            )
            .unique(subset=["title"], keep="first")
            .limit(num_items)
            .collect(engine="streaming")
        )

        n = df.height
        if n == 0:
            raise RuntimeError("Filtered arXiv dataset produced 0 rows.")

        titles = df["title"].to_list()
        abstracts = df["abstract"].to_list()
        cluster_lookup = {cid: name for cid, name, _ in ARXIV_CLUSTERS}

        ext_ids: list[str] = []
        subtitles: list[str] = []
        primary_cats: list[str] = []
        cluster_ids = np.empty(n, dtype=np.uint8)
        tags_col: list[list[str]] = []
        text_blobs: list[str] = []
        numeric_mat = np.empty((n, NUMERIC_FEATURE_DIM), dtype=np.float32)
        pop_scores = np.empty(n, dtype=np.float32)

        for i in range(n):
            t = titles[i]
            ab = abstracts[i]
            cid, tags = _classify_paper(t, ab)
            cat_name = cluster_lookup[cid]
            cluster_ids[i] = cid
            primary_cats.append(cat_name)
            ext_ids.append(f"arxiv:{i:06d}")
            tags_col.append(tags if tags else [cat_name.lower()])
            subtitles.append(f"{cat_name} • {len(ab.split())} words")
            text_blobs.append(f"{t} | Topic: {cat_name} | {ab[:360]}")

            # 8 normalized paper-structure & topical signals.
            title_len = min(len(t) / 140.0, 1.0)
            abs_len = min(len(ab) / 1800.0, 1.0)
            has_eq = 1.0 if ("$" in ab or "bound" in ab.lower() or "theorem" in ab.lower()) else 0.0
            has_code = 1.0 if ("github" in ab.lower() or "code" in ab.lower()) else 0.0
            has_bench = (
                1.0
                if ("benchmark" in ab.lower() or "sota" in ab.lower() or "outperform" in ab.lower())
                else 0.0
            )
            tag_richness = min(len(tags) / 5.0, 1.0)
            recency_proxy = float(i) / max(n - 1, 1)
            density = min(len(set(ab.lower().split()[:80])) / 65.0, 1.0)

            numeric_mat[i] = (
                title_len,
                abs_len,
                has_eq,
                has_code,
                has_bench,
                tag_richness,
                recency_proxy,
                density,
            )
            pop_scores[i] = min(max(0.35 + 0.35 * tag_richness + 0.3 * has_code, 0.05), 1.0)

        items_df = pl.DataFrame(
            {
                "item_id": pl.Series(np.arange(n, dtype=np.uint32)),
                "external_id": pl.Series(ext_ids, dtype=pl.String),
                "title": pl.Series(titles, dtype=pl.String),
                "subtitle": pl.Series(subtitles, dtype=pl.String),
                "primary_category": pl.Series(primary_cats, dtype=pl.String),
                "cluster_id": pl.Series(cluster_ids, dtype=pl.UInt8),
                "tags": pl.Series(tags_col, dtype=pl.List(pl.String)),
                "text_blob": pl.Series(text_blobs, dtype=pl.String),
                "numeric_features": pl.Series(
                    numeric_mat.tolist(), dtype=pl.Array(pl.Float32, NUMERIC_FEATURE_DIM)
                ),
                "popularity_score": pl.Series(pop_scores, dtype=pl.Float32),
            }
        )
        items_df.write_parquet(output_dir / "items.parquet", compression="zstd")

        counts = np.bincount(cluster_ids, minlength=len(ARXIV_CLUSTERS))
        clusters = [
            ClusterInfo(cluster_id=cid, name=name, color_hex=color, count=int(counts[cid]))
            for cid, name, color in ARXIV_CLUSTERS
        ]
        manifest = DomainManifest(
            domain_id=self.domain_id,
            display_name=self.display_name,
            description=(
                "100K arXiv ML papers across LLMs, Vision, RL, Diffusion, GNNs, and Theory."
            ),
            num_items=n,
            clusters=clusters,
            created_at=datetime.now(UTC).isoformat(),
        )
        m_dir.mkdir(parents=True, exist_ok=True)
        (m_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        return manifest

    def generate_sessions(
        self,
        raw_dir: Path,  # noqa: ARG002
        processed_dir: Path,
        num_sessions: int = 60_000,
        seed: int = 42,
    ) -> dict[str, int]:
        """Generate coherent researcher literature-review sessions split 80/10/10."""
        df = pl.read_parquet(
            processed_dir / "items.parquet",
            columns=["item_id", "cluster_id", "numeric_features", "popularity_score"],
        )
        cluster_ids = df["cluster_id"].to_numpy()
        numeric = np.asarray(df["numeric_features"].to_list(), dtype=np.float32)
        pop = df["popularity_score"].to_numpy().astype(np.float32)

        cluster_pools: dict[int, np.ndarray] = {}
        for cid in range(len(ARXIV_CLUSTERS)):
            pool = np.where(cluster_ids == cid)[0].astype(np.int32)
            if len(pool) > 0:
                cluster_pools[cid] = pool
        active_clusters = list(cluster_pools.keys())
        c_weights = np.array([len(cluster_pools[c]) for c in active_clusters], dtype=np.float64)
        c_weights /= c_weights.sum()

        rng = np.random.default_rng(seed)
        s_ids: list[int] = []
        h_ids: list[list[int]] = []
        h_acts: list[list[int]] = []
        t_ids: list[int] = []

        for sid in range(num_sessions):
            n_c = 1 if rng.random() < 0.72 else min(2, len(active_clusters))
            chosen = rng.choice(active_clusters, size=n_c, replace=False, p=c_weights)
            seq_len = int(rng.integers(6, 17))

            anchor = int(rng.choice(cluster_pools[int(chosen[0])]))
            mood = numeric[anchor]
            cands = np.concatenate(
                [
                    rng.choice(
                        cluster_pools[int(c)],
                        size=min(48, len(cluster_pools[int(c)])),
                        replace=False,
                    )
                    for c in chosen
                ]
            )
            dists = np.linalg.norm(numeric[cands] - mood[None, :], axis=1)
            scores = np.exp(-2.8 * dists) * (0.4 + 0.6 * pop[cands])
            probs = scores / max(float(scores.sum()), 1e-8)

            picks = rng.choice(cands, size=min(seq_len, len(cands)), replace=False, p=probs)
            if len(picks) < 4:
                continue

            other = [c for c in active_clusters if c not in chosen]
            hist: list[int] = []
            acts: list[int] = []
            for item in picks[:-1]:
                hist.append(int(item))
                acts.append(2 if rng.random() < 0.38 else 1)
                if other and rng.random() < 0.12:
                    neg_c = int(rng.choice(other))
                    hist.append(int(rng.choice(cluster_pools[neg_c])))
                    acts.append(-1)

            s_ids.append(sid)
            h_ids.append(hist[-20:])
            h_acts.append(acts[-20:])
            t_ids.append(int(picks[-1]))

        perm = rng.permutation(len(s_ids))
        n_tr = int(0.8 * len(s_ids))
        n_va = int(0.1 * len(s_ids))
        splits = {
            "train": perm[:n_tr],
            "val": perm[n_tr : n_tr + n_va],
            "test": perm[n_tr + n_va :],
        }
        out: dict[str, int] = {}
        for name, idxs in splits.items():
            pl.DataFrame(
                {
                    "session_id": pl.Series([s_ids[i] for i in idxs], dtype=pl.Int64),
                    "history_ids": pl.Series([h_ids[i] for i in idxs], dtype=pl.List(pl.Int32)),
                    "history_actions": pl.Series([h_acts[i] for i in idxs], dtype=pl.List(pl.Int8)),
                    "target_item_id": pl.Series([t_ids[i] for i in idxs], dtype=pl.Int32),
                }
            ).write_parquet(processed_dir / f"interactions_{name}.parquet", compression="zstd")
            out[name] = len(idxs)
        return out
