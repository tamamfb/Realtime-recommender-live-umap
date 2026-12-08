"""DatasetAdapter for 1M Spotify tracks (jaxliu/Spotify_Million_Playlist_Dataset_Challenge)."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
from huggingface_hub import HfApi, hf_hub_download

from ml.schemas import NUMERIC_FEATURE_DIM, ClusterInfo, DomainManifest

HF_DATASET_REPO = "jaxliu/Spotify_Million_Playlist_Dataset_Challenge"
HF_BACKUP_REPO = "shilpa-r/million-playlist-fixed"

MUSIC_CLUSTERS: list[tuple[int, str, str]] = [
    (0, "Pop", "#FF4D8D"),
    (1, "Hip-Hop & Rap", "#F59E0B"),
    (2, "Rock & Alternative", "#EF4444"),
    (3, "Electronic & EDM", "#06B6D4"),
    (4, "Indie & Lo-Fi", "#A855F7"),
    (5, "R&B & Soul", "#EC4899"),
    (6, "Jazz & Blues", "#3B82F6"),
    (7, "Classical & Soundtrack", "#10B981"),
    (8, "Metal & Punk", "#F97316"),
    (9, "Latin & Reggaeton", "#EAB308"),
    (10, "Country & Folk", "#84CC16"),
    (11, "World & Other", "#94A3B8"),
]

# Keyword precedence matters: specific genres/vibes come before broad terms like "pop" or "rock".
_GENRE_RULES: list[tuple[int, tuple[str, ...]]] = [
    (8, ("metal", "punk", "hardcore", "thrash", "deathcore", "screamo", "emo", "mosh")),
    (
        9,
        (
            "latin",
            "reggaeton",
            "salsa",
            "bachata",
            "corrido",
            "cumbia",
            "spanish",
            "espanol",
            "urbano",
            "flamenco",
            "samba",
            "bossa",
            "fiesta",
        ),
    ),
    (
        7,
        (
            "classical",
            "orchestra",
            "symphony",
            "opera",
            "soundtrack",
            "score",
            "piano",
            "disney",
            "broadway",
            "musical",
            "instrumental",
        ),
    ),
    (6, ("jazz", "blues", "bebop", "swing", "fusion", "saxophone", "trumpet")),
    (
        1,
        (
            "hip hop",
            "hip-hop",
            "hiphop",
            "rap",
            "trap",
            "drill",
            "grime",
            "turnup",
            "hype",
            "lit",
            "workout",
            "gym",
            "running",
        ),
    ),
    (
        3,
        (
            "electronic",
            "edm",
            "house",
            "techno",
            "trance",
            "dubstep",
            "dnb",
            "synth",
            "ambient",
            "electro",
            "rave",
            "club",
            "party",
            "dance",
        ),
    ),
    (
        4,
        (
            "indie",
            "lo-fi",
            "lofi",
            "chill",
            "study",
            "sleep",
            "relax",
            "focus",
            "coffee",
            "vibes",
            "late night",
            "shoegaze",
        ),
    ),
    (5, ("r&b", "rnb", "soul", "funk", "motown", "gospel", "slow jams", "groove")),
    (
        10,
        (
            "country",
            "folk",
            "bluegrass",
            "americana",
            "acoustic",
            "campfire",
            "road trip",
            "roadtrip",
            "tailgate",
        ),
    ),
    (
        2,
        (
            "rock",
            "alternative",
            "alt",
            "grunge",
            "classic rock",
            "90s",
            "80s",
            "70s",
            "guitar",
        ),
    ),
    (0, ("pop", "k-pop", "kpop", "top 40", "hits", "throwback", "summer", "happy", "feels")),
]

_TOKEN_RE = re.compile(r"[a-z0-9&+-]{3,}")
_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "playlist",
    "music",
    "songs",
    "mix",
    "new",
    "best",
    "good",
    "all",
    "you",
    "your",
    "one",
    "day",
    "time",
    "out",
}


def _classify_playlist_name(name: str) -> tuple[int | None, list[str]]:
    """Classify a playlist title into a macro-cluster (if matched) and extract vibe tokens."""
    lower = name.lower()
    matched_cluster: int | None = None
    for cid, keywords in _GENRE_RULES:
        if any(kw in lower for kw in keywords):
            matched_cluster = cid
            break
    tokens = [t for t in _TOKEN_RE.findall(lower) if t not in _STOPWORDS][:3]
    return matched_cluster, tokens


def _iter_slice_playlists(slice_paths: list[Path]):
    """Yield playlist dicts from a list of MPD slice JSON files."""
    for path in slice_paths:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        yield from data.get("playlists", [])


class Music1MAdapter:
    """Adapter for building the 1,000,000-track music DomainPack from Spotify MPD."""

    domain_id: str = "music_1m"
    display_name: str = "Music (1M Spotify Tracks)"

    def download_raw_shards(
        self,
        raw_dir: Path,
        num_items: int = 1_000_000,
        repo_id: str = HF_DATASET_REPO,
    ) -> list[Path]:
        """Download MPD slice JSON files in parallel until >= 1.02 * num_items unique tracks."""
        raw_dir.mkdir(parents=True, exist_ok=True)
        target_unique = int(num_items * 1.02)

        existing = sorted(raw_dir.rglob("mpd.slice.*.json"))
        seen_uris: set[str] = set()
        if existing:
            for pl_obj in _iter_slice_playlists(existing):
                for tr in pl_obj.get("tracks", ()):
                    uri = tr.get("track_uri")
                    if uri:
                        seen_uris.add(uri)
            if len(seen_uris) >= target_unique:
                return existing

        api = HfApi()
        repos = [repo_id]
        if repo_id == HF_DATASET_REPO:
            repos.append(HF_BACKUP_REPO)

        existing_names = {p.name for p in existing}
        downloaded: list[Path] = list(existing)

        for current_repo in repos:
            if len(seen_uris) >= target_unique:
                break
            remote_files = sorted(
                f
                for f in api.list_repo_files(current_repo, repo_type="dataset")
                if f.endswith(".json") and "mpd.slice." in f
            )
            remaining = [rf for rf in remote_files if Path(rf).name not in existing_names]
            if not remaining:
                continue

            batch_size = 20
            for i in range(0, len(remaining), batch_size):
                if len(seen_uris) >= target_unique:
                    break
                batch = remaining[i : i + batch_size]

                def _dl(rel_path: str, active_repo: str = current_repo) -> Path | None:
                    for attempt in range(2):
                        try:
                            return Path(
                                hf_hub_download(
                                    repo_id=active_repo,
                                    filename=rel_path,
                                    repo_type="dataset",
                                    local_dir=str(raw_dir),
                                    force_download=(attempt > 0),
                                )
                            )
                        except Exception as exc:
                            if attempt == 1:
                                print(f"[Download] Warning: skipping {rel_path} ({exc})")
                                return None
                    return None

                with ThreadPoolExecutor(max_workers=6) as pool:
                    new_paths = [p for p in pool.map(_dl, batch) if p is not None]

                for p in new_paths:
                    downloaded.append(p)
                    existing_names.add(p.name)
                    for pl_obj in _iter_slice_playlists([p]):
                        for tr in pl_obj.get("tracks", ()):
                            uri = tr.get("track_uri")
                            if uri:
                                seen_uris.add(uri)
                print(
                    f"[Download:{current_repo}] Slices={len(downloaded)} | "
                    f"Unique tracks={len(seen_uris):,}"
                )

        if not downloaded:
            raise RuntimeError(f"No mpd.slice.*.json files found in {repos}")

        return sorted(set(downloaded))

    def prepare(
        self,
        raw_dir: Path,
        output_dir: Path,
        manifest_dir: Path | None = None,
        num_items: int = 1_000_000,
    ) -> DomainManifest:
        """Stream MPD slices to aggregate top num_items tracks -> items.parquet + manifest.json."""
        slice_paths = sorted(raw_dir.rglob("mpd.slice.*.json"))
        if not slice_paths:
            raise FileNotFoundError(f"No mpd.slice.*.json files found under {raw_dir}.")

        output_dir.mkdir(parents=True, exist_ok=True)
        m_dir = manifest_dir or output_dir
        n_clusters = len(MUSIC_CLUSTERS)

        # Compact per-track accumulator:
        # [count, track_name, artist_name, album_name, duration_ms,
        #  sum_rel_pos, sum_pl_len, sum_log_followers, cluster_votes[12], vibe_tags]
        tracks: dict[str, list] = {}
        artist_counts: Counter[str] = Counter()
        album_counts: Counter[str] = Counter()
        artist_unique_tracks: dict[str, set[str]] = defaultdict(set)
        artist_cluster_votes: dict[str, list[int]] = {}

        for pl_obj in _iter_slice_playlists(slice_paths):
            pl_name = str(pl_obj.get("name") or "")
            pl_tracks = pl_obj.get("tracks") or ()
            pl_len = len(pl_tracks)
            if pl_len == 0:
                continue
            log_fol = math.log1p(max(0, int(pl_obj.get("num_followers") or 0)))
            pl_cluster, pl_tokens = _classify_playlist_name(pl_name)

            denom_pos = max(1, pl_len - 1)
            for idx, tr in enumerate(pl_tracks):
                uri = tr.get("track_uri")
                t_name = (tr.get("track_name") or "").strip()
                a_name = (tr.get("artist_name") or "").strip()
                if not uri or not t_name or not a_name:
                    continue
                alb_name = (tr.get("album_name") or "").strip()
                dur_ms = int(tr.get("duration_ms") or 200_000)
                rel_pos = idx / denom_pos

                artist_counts[a_name] += 1
                if alb_name:
                    album_counts[alb_name] += 1
                if len(artist_unique_tracks[a_name]) < 64:
                    artist_unique_tracks[a_name].add(uri)

                if pl_cluster is not None:
                    av = artist_cluster_votes.get(a_name)
                    if av is None:
                        av = [0] * n_clusters
                        artist_cluster_votes[a_name] = av
                    av[pl_cluster] += 1

                rec = tracks.get(uri)
                if rec is None:
                    votes = [0] * n_clusters
                    if pl_cluster is not None:
                        votes[pl_cluster] = 1
                    tags = list(pl_tokens)
                    tracks[uri] = [
                        1,
                        t_name,
                        a_name,
                        alb_name,
                        dur_ms,
                        rel_pos,
                        float(pl_len),
                        log_fol,
                        votes,
                        tags,
                    ]
                else:
                    rec[0] += 1
                    rec[5] += rel_pos
                    rec[6] += float(pl_len)
                    rec[7] += log_fol
                    if pl_cluster is not None:
                        rec[8][pl_cluster] += 1
                    if pl_tokens and len(rec[9]) < 5:
                        for tok in pl_tokens:
                            if tok not in rec[9]:
                                rec[9].append(tok)
                                if len(rec[9]) >= 5:
                                    break

        if not tracks:
            raise RuntimeError("No valid tracks parsed from MPD slices.")

        # Select top num_items tracks sorted by playlist frequency descending.
        sorted_items = sorted(tracks.items(), key=lambda kv: (-kv[1][0], kv[0]))[:num_items]
        del tracks
        n = len(sorted_items)

        cluster_lookup = {cid: name for cid, name, _ in MUSIC_CLUSTERS}
        max_count = max(rec[0] for _, rec in sorted_items)
        max_log_cnt = max(math.log1p(max_count), 1e-6)
        max_art_log = max(math.log1p(artist_counts.most_common(1)[0][1]), 1e-6)
        max_alb_log = (
            max(math.log1p(album_counts.most_common(1)[0][1]), 1e-6) if album_counts else 1.0
        )

        ext_ids: list[str] = []
        titles: list[str] = []
        subtitles: list[str] = []
        primary_cats: list[str] = []
        cluster_ids = np.empty(n, dtype=np.uint8)
        tags_col: list[list[str]] = []
        text_blobs: list[str] = []
        numeric_mat = np.empty((n, NUMERIC_FEATURE_DIM), dtype=np.float32)
        pop_scores = np.empty(n, dtype=np.float32)

        for i, (uri, rec) in enumerate(sorted_items):
            cnt, t_name, a_name, alb_name, dur_ms, sum_pos, sum_plen, sum_fol, votes, tags = rec

            # Pick track majority cluster -> fallback to artist majority cluster -> World & Other.
            best_vote = max(votes)
            if best_vote > 0:
                cid = int(votes.index(best_vote))
            else:
                av = artist_cluster_votes.get(a_name)
                if av is not None and max(av) > 0:
                    cid = int(av.index(max(av)))
                else:
                    cid = 11

            cat_name = cluster_lookup[cid]
            ext_ids.append(uri)
            titles.append(t_name)
            subtitles.append(a_name)
            primary_cats.append(cat_name)
            cluster_ids[i] = cid
            tags_col.append(tags)

            vibe_str = ", ".join(tags[:4]) if tags else cat_name.lower()
            alb_part = f" | Album: {alb_name}" if alb_name else ""
            text_blobs.append(f"{t_name} by {a_name} | {cat_name} | Vibes: {vibe_str}{alb_part}")

            log_cnt = math.log1p(cnt) / max_log_cnt
            dur_norm = min(max((dur_ms - 60_000.0) / 360_000.0, 0.0), 1.0)
            art_norm = math.log1p(artist_counts[a_name]) / max_art_log
            alb_norm = math.log1p(album_counts.get(alb_name, 0)) / max_alb_log
            avg_plen_norm = min((sum_plen / cnt) / 200.0, 1.0)
            avg_rel_pos = min(max(sum_pos / cnt, 0.0), 1.0)
            avg_fol_norm = min((sum_fol / cnt) / 10.0, 1.0)
            art_div = min(len(artist_unique_tracks[a_name]) / 20.0, 1.0)

            numeric_mat[i] = (
                log_cnt,
                dur_norm,
                art_norm,
                alb_norm,
                avg_plen_norm,
                avg_rel_pos,
                avg_fol_norm,
                art_div,
            )
            pop_scores[i] = log_cnt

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

        counts = np.bincount(cluster_ids, minlength=n_clusters)
        clusters = [
            ClusterInfo(cluster_id=cid, name=name, color_hex=color, count=int(counts[cid]))
            for cid, name, color in MUSIC_CLUSTERS
        ]
        manifest = DomainManifest(
            domain_id=self.domain_id,
            display_name=self.display_name,
            description=(
                "1M real Spotify tracks & user playlist sessions from Spotify Million Playlist "
                "Dataset (MPD) with 8-d co-occurrence/audio metadata features."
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
        raw_dir: Path,
        processed_dir: Path,
        max_train: int = 240_000,
        max_val: int = 24_000,
        max_test: int = 24_000,
        seed: int = 42,
    ) -> dict[str, int]:
        """Extract real playlist prefix-target sessions split deterministically by pid % 10."""
        slice_paths = sorted(raw_dir.rglob("mpd.slice.*.json"))
        if not slice_paths:
            raise FileNotFoundError(f"No mpd.slice.*.json files found under {raw_dir}.")

        items_df = pl.read_parquet(
            processed_dir / "items.parquet", columns=["item_id", "external_id", "cluster_id"]
        )
        uri_to_id = dict(
            zip(items_df["external_id"].to_list(), items_df["item_id"].to_list(), strict=True)
        )
        item_cluster = items_df["cluster_id"].to_numpy()
        n_items = len(item_cluster)

        cluster_pools: dict[int, np.ndarray] = {}
        for cid in range(len(MUSIC_CLUSTERS)):
            arr = np.where(item_cluster == cid)[0].astype(np.int32)
            if len(arr) > 0:
                cluster_pools[cid] = arr
        active_clusters = list(cluster_pools.keys())

        rng = np.random.default_rng(seed)
        buckets: dict[str, list[tuple[int, list[int], list[int], int]]] = {
            "train": [],
            "val": [],
            "test": [],
        }
        caps = {"train": max_train, "val": max_val, "test": max_test}

        for pl_obj in _iter_slice_playlists(slice_paths):
            pid = int(pl_obj.get("pid") or 0)
            mod = pid % 10
            split = "train" if mod <= 7 else ("val" if mod == 8 else "test")

            mapped: list[int] = []
            seen_local: set[int] = set()
            for tr in pl_obj.get("tracks", ()):
                iid = uri_to_id.get(tr.get("track_uri"))
                if iid is not None and iid not in seen_local:
                    seen_local.add(iid)
                    mapped.append(iid)

            if len(mapped) < 6:
                continue

            # Extract up to 2 prefix-target samples per playlist.
            cut_points = [len(mapped) - 1]
            if len(mapped) >= 12:
                cut_points.append(len(mapped) // 2)

            for cut in cut_points:
                if cut < 4:
                    continue
                target_id = mapped[cut]
                raw_hist = mapped[max(0, cut - 18) : cut]

                hist_ids: list[int] = []
                hist_acts: list[int] = []
                dom_cid = int(item_cluster[target_id])
                other_clusters = [c for c in active_clusters if c != dom_cid]

                for pos_i, iid in enumerate(raw_hist):
                    hist_ids.append(iid)
                    # Early/anchor tracks weighted slightly more as "like" (2) vs "click" (1).
                    hist_acts.append(2 if (pos_i == 0 or rng.random() < 0.3) else 1)
                    if other_clusters and rng.random() < 0.12:
                        neg_c = int(rng.choice(other_clusters))
                        neg_id = int(rng.choice(cluster_pools[neg_c]))
                        if neg_id != target_id:
                            hist_ids.append(neg_id)
                            hist_acts.append(-1)

                buckets[split].append((pid, hist_ids[-20:], hist_acts[-20:], target_id))

            if all(len(buckets[k]) >= caps[k] * 2 for k in buckets):
                break

        # Fallback if synthetic/tiny dataset has few playlists in val/test buckets.
        if (not buckets["val"] or not buckets["test"]) and len(buckets["train"]) >= 6:
            all_rows = buckets["train"] + buckets["val"] + buckets["test"]
            perm = rng.permutation(len(all_rows))
            n_tr = max(1, int(0.8 * len(all_rows)))
            n_va = max(1, int(0.1 * len(all_rows)))
            buckets["train"] = [all_rows[i] for i in perm[:n_tr]]
            buckets["val"] = [all_rows[i] for i in perm[n_tr : n_tr + n_va]]
            buckets["test"] = [all_rows[i] for i in perm[n_tr + n_va :]]

        counts_out: dict[str, int] = {}
        for split_name, rows in buckets.items():
            cap = caps[split_name]
            if len(rows) > cap:
                pick = rng.choice(len(rows), size=cap, replace=False)
                rows = [rows[int(i)] for i in pick]
            elif len(rows) == 0 and n_items > 0:
                rows = []

            split_df = pl.DataFrame(
                {
                    "session_id": pl.Series([r[0] for r in rows], dtype=pl.Int64),
                    "history_ids": pl.Series([r[1] for r in rows], dtype=pl.List(pl.Int32)),
                    "history_actions": pl.Series([r[2] for r in rows], dtype=pl.List(pl.Int8)),
                    "target_item_id": pl.Series([r[3] for r in rows], dtype=pl.Int32),
                }
            )
            split_df.write_parquet(
                processed_dir / f"interactions_{split_name}.parquet", compression="zstd"
            )
            counts_out[split_name] = len(rows)

        return counts_out
