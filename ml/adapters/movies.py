"""DatasetAdapter for TMDB Movies (ada-datadruids/full_tmdb_movies_dataset)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
from huggingface_hub import hf_hub_download

from ml.schemas import NUMERIC_FEATURE_DIM, ClusterInfo, DomainManifest

HF_MOVIES_REPO = "ada-datadruids/full_tmdb_movies_dataset"
HF_MOVIES_FILE = "TMDB_movie_dataset_v11.csv"

MOVIE_CLUSTERS: list[tuple[int, str, str]] = [
    (0, "Action & Sci-Fi", "#06B6D4"),
    (1, "Drama", "#3B82F6"),
    (2, "Comedy", "#F59E0B"),
    (3, "Thriller & Mystery", "#A855F7"),
    (4, "Horror", "#EF4444"),
    (5, "Romance", "#EC4899"),
    (6, "Animation & Family", "#84CC16"),
    (7, "Documentary", "#10B981"),
    (8, "Crime & Noir", "#F97316"),
    (9, "Fantasy & Adventure", "#EAB308"),
]

_MOVIE_GENRE_RULES: list[tuple[int, tuple[str, ...]]] = [
    (6, ("animation", "family")),
    (7, ("documentary",)),
    (4, ("horror",)),
    (0, ("science fiction", "sci-fi", "action", "war")),
    (9, ("fantasy", "adventure")),
    (8, ("crime", "western")),
    (3, ("thriller", "mystery")),
    (5, ("romance", "music")),
    (2, ("comedy",)),
    (1, ("drama", "history")),
]


def _classify_movie_genres(genres_str: str) -> int:
    lower = genres_str.lower()
    for cid, keywords in _MOVIE_GENRE_RULES:
        if any(kw in lower for kw in keywords):
            return cid
    return 1


class MoviesAdapter:
    """Adapter for building the TMDB Movies DomainPack."""

    domain_id: str = "movies"
    display_name: str = "Movies & Cinema (50K TMDB)"

    def download_raw_shards(
        self,
        raw_dir: Path,
        num_items: int = 50_000,
    ) -> list[Path]:
        raw_dir.mkdir(parents=True, exist_ok=True)
        local = raw_dir / HF_MOVIES_FILE
        if local.is_file():
            return [local]
        downloaded = Path(
            hf_hub_download(
                repo_id=HF_MOVIES_REPO,
                filename=HF_MOVIES_FILE,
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
        num_items: int = 50_000,
    ) -> DomainManifest:
        csv_path = raw_dir / HF_MOVIES_FILE
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing {csv_path}. Run download first.")

        output_dir.mkdir(parents=True, exist_ok=True)
        m_dir = manifest_dir or output_dir

        cols = [
            "id",
            "title",
            "vote_average",
            "vote_count",
            "release_date",
            "revenue",
            "runtime",
            "adult",
            "overview",
            "popularity",
            "tagline",
            "genres",
            "keywords",
        ]
        df = (
            pl.scan_csv(str(csv_path), glob=False, ignore_errors=True)
            .select(cols)
            .filter(
                pl.col("id").is_not_null()
                & pl.col("title").is_not_null()
                & pl.col("genres").is_not_null()
                & pl.col("overview").is_not_null()
                & (~pl.col("adult").fill_null(False))
            )
            .with_columns(
                pl.col("id").cast(pl.String),
                pl.col("title").cast(pl.String).str.strip_chars(),
                pl.col("genres").cast(pl.String).str.strip_chars(),
                pl.col("overview").cast(pl.String).str.strip_chars(),
                pl.col("tagline").fill_null("").cast(pl.String).str.strip_chars(),
                pl.col("keywords").fill_null("").cast(pl.String).str.strip_chars(),
                pl.col("release_date").fill_null("2000-01-01").cast(pl.String),
                pl.col("vote_average").fill_null(6.0).cast(pl.Float32),
                pl.col("vote_count").fill_null(0).cast(pl.Float32),
                pl.col("popularity").fill_null(0.0).cast(pl.Float32),
                pl.col("runtime").fill_null(100).cast(pl.Float32),
                pl.col("revenue").fill_null(0).cast(pl.Float32),
            )
            .filter(
                (pl.col("title").str.len_chars() > 0)
                & (pl.col("genres").str.len_chars() > 0)
                & (pl.col("overview").str.len_chars() > 20)
            )
            .unique(subset=["id"], keep="first")
            .sort(["vote_count", "popularity"], descending=[True, True])
            .limit(num_items)
            .collect(engine="streaming")
        )

        n = df.height
        if n == 0:
            raise RuntimeError("Filtered TMDB dataset produced 0 rows.")

        ext_ids = df["id"].to_list()
        titles = df["title"].to_list()
        genres_list = df["genres"].to_list()
        overviews = df["overview"].to_list()
        taglines = df["tagline"].to_list()
        keywords_list = df["keywords"].to_list()
        release_dates = df["release_date"].to_list()

        vote_avg = np.clip(df["vote_average"].to_numpy().astype(np.float32), 0.0, 10.0) / 10.0
        vote_cnt = np.log1p(np.maximum(df["vote_count"].to_numpy().astype(np.float32), 0.0))
        vote_cnt_norm = vote_cnt / max(float(vote_cnt.max()), 1e-6)
        pop_log = np.log1p(np.maximum(df["popularity"].to_numpy().astype(np.float32), 0.0))
        pop_norm = pop_log / max(float(pop_log.max()), 1e-6)
        runtime_norm = np.clip(df["runtime"].to_numpy().astype(np.float32), 30.0, 240.0) / 240.0
        rev_log = np.log1p(np.maximum(df["revenue"].to_numpy().astype(np.float32), 0.0))
        rev_norm = rev_log / max(float(rev_log.max()), 1e-6)

        cluster_lookup = {cid: name for cid, name, _ in MOVIE_CLUSTERS}
        subtitles: list[str] = []
        primary_cats: list[str] = []
        cluster_ids = np.empty(n, dtype=np.uint8)
        tags_col: list[list[str]] = []
        text_blobs: list[str] = []
        numeric_mat = np.empty((n, NUMERIC_FEATURE_DIM), dtype=np.float32)

        for i in range(n):
            g_str = genres_list[i]
            cid = _classify_movie_genres(g_str)
            cat_name = cluster_lookup[cid]
            cluster_ids[i] = cid
            primary_cats.append(cat_name)

            year_str = str(release_dates[i])[:4]
            year_val = int(year_str) if year_str.isdigit() else 2000
            year_norm = min(max((year_val - 1920) / 110.0, 0.0), 1.0)
            subtitles.append(f"{year_val} | ★ {float(vote_avg[i]) * 10:.1f}")

            g_tags = [p.strip() for p in g_str.split(",") if p.strip()][:3]
            kw_tags = [p.strip() for p in keywords_list[i].split(",") if p.strip()][:3]
            tags = list(dict.fromkeys(g_tags + kw_tags))[:5]
            tags_col.append(tags)

            tl = f" | {taglines[i]}" if taglines[i] else ""
            text_blobs.append(
                f"{titles[i]} ({year_val}) | Genres: {', '.join(g_tags)}{tl} | {overviews[i][:320]}"
            )

            genre_cnt_norm = min(len(g_tags) / 5.0, 1.0)
            overview_len_norm = min(len(overviews[i]) / 600.0, 1.0)
            numeric_mat[i] = (
                float(vote_avg[i]),
                float(vote_cnt_norm[i]),
                float(pop_norm[i]),
                float(runtime_norm[i]),
                year_norm,
                float(rev_norm[i]),
                genre_cnt_norm,
                overview_len_norm,
            )

        pop_scores = np.clip(0.65 * vote_cnt_norm + 0.35 * pop_norm, 0.0, 1.0).astype(np.float32)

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

        counts = np.bincount(cluster_ids, minlength=len(MOVIE_CLUSTERS))
        clusters = [
            ClusterInfo(cluster_id=cid, name=name, color_hex=color, count=int(counts[cid]))
            for cid, name, color in MOVIE_CLUSTERS
        ]
        manifest = DomainManifest(
            domain_id=self.domain_id,
            display_name=self.display_name,
            description=(
                "50K TMDB films with synopsis embeddings, release era, ratings, and genre clusters."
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
        num_sessions: int = 40_000,
        seed: int = 42,
    ) -> dict[str, int]:
        """Generate coherent multi-interest viewer sessions split 80/10/10."""
        df = pl.read_parquet(
            processed_dir / "items.parquet",
            columns=["item_id", "cluster_id", "numeric_features", "popularity_score"],
        )
        cluster_ids = df["cluster_id"].to_numpy()
        numeric = np.asarray(df["numeric_features"].to_list(), dtype=np.float32)
        pop = df["popularity_score"].to_numpy().astype(np.float32)

        cluster_pools: dict[int, np.ndarray] = {}
        for cid in range(len(MOVIE_CLUSTERS)):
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
            n_c = 1 if rng.random() < 0.68 else min(2, len(active_clusters))
            chosen = rng.choice(active_clusters, size=n_c, replace=False, p=c_weights)
            seq_len = int(rng.integers(6, 17))

            anchor = int(rng.choice(cluster_pools[int(chosen[0])]))
            mood = numeric[anchor]
            cands = np.concatenate(
                [
                    rng.choice(
                        cluster_pools[int(c)],
                        size=min(40, len(cluster_pools[int(c)])),
                        replace=False,
                    )
                    for c in chosen
                ]
            )
            dists = np.linalg.norm(numeric[cands] - mood[None, :], axis=1)
            scores = np.exp(-3.0 * dists) * (0.4 + 0.6 * pop[cands])
            probs = scores / max(float(scores.sum()), 1e-8)

            picks = rng.choice(cands, size=min(seq_len, len(cands)), replace=False, p=probs)
            if len(picks) < 4:
                continue

            other = [c for c in active_clusters if c not in chosen]
            hist: list[int] = []
            acts: list[int] = []
            for item in picks[:-1]:
                hist.append(int(item))
                acts.append(2 if rng.random() < 0.35 else 1)
                if other and rng.random() < 0.14:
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
