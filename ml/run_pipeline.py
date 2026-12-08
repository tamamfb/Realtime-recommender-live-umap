"""CLI orchestrator for end-to-end offline DomainPack compilation."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from ml.adapters.arxiv_papers import ArxivPapersAdapter
from ml.adapters.movies import MoviesAdapter
from ml.adapters.music_1m import Music1MAdapter
from ml.indexing.build_indexes import (
    build_faiss_index,
    build_metadata_sqlite,
    build_qdrant_collection,
)
from ml.models.encode_text import encode_domain_texts, ensure_encoder_cached
from ml.models.parametric_umap import train_parametric_umap_pipeline
from ml.models.train_two_tower import train_two_tower_pipeline

DOMAIN_DEFAULTS = {
    "music_1m": 1_000_000,
    "movies": 50_000,
    "arxiv_papers": 100_000,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compile a multi-domain Recommender DomainPack.")
    parser.add_argument(
        "--domain",
        default="music_1m",
        choices=["music_1m", "movies", "arxiv_papers"],
    )
    parser.add_argument("--num-items", type=int, default=None)
    parser.add_argument(
        "--stage",
        default="all",
        choices=["all", "download", "prepare", "encode", "train", "umap", "index", "qdrant"],
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--skip-qdrant", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("./artifacts"))
    return parser.parse_args()


def _get_adapter(domain: str):
    if domain == "music_1m":
        return Music1MAdapter()
    if domain == "movies":
        return MoviesAdapter()
    if domain == "arxiv_papers":
        return ArxivPapersAdapter()
    raise ValueError(f"Unsupported domain: {domain}")


def main() -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    args = parse_args()
    num_items = args.num_items or DOMAIN_DEFAULTS[args.domain]

    raw_dir = args.data_dir / "raw" / args.domain
    processed_dir = args.data_dir / "processed" / args.domain
    artifact_dir = args.artifacts_dir / "domains" / args.domain

    adapter = _get_adapter(args.domain)
    stage = args.stage

    if stage in ("all", "download"):
        print(f"[1/6] Downloading raw shards for {args.domain} (target {num_items:,} items)...")
        shards = adapter.download_raw_shards(raw_dir=raw_dir, num_items=num_items)
        print(f"      Available shards: {len(shards)}")
        ensure_encoder_cached()
        print("      SentenceTransformer cache ready.")

    if stage in ("all", "prepare"):
        print(f"[2/6] Preparing canonical items & sessions for {args.domain}...")
        manifest = adapter.prepare(
            raw_dir=raw_dir,
            output_dir=processed_dir,
            manifest_dir=artifact_dir,
            num_items=num_items,
        )
        splits = adapter.generate_sessions(raw_dir=raw_dir, processed_dir=processed_dir)
        print(f"      Prepared {manifest.num_items:,} items | Sessions: {splits}")

    if stage in ("all", "encode"):
        print(f"[3/6] Encoding text_blob on GPU for {args.domain}...")
        emb_path = encode_domain_texts(processed_dir=processed_dir)
        print(f"      Saved {emb_path}")

    if stage in ("all", "train"):
        print(f"[4/6] Training Two-Tower (epochs={args.epochs}) + exporting user_tower.onnx...")
        metrics = train_two_tower_pipeline(
            processed_dir=processed_dir,
            artifact_dir=artifact_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
        print(f"      Metrics: {metrics}")

    if stage in ("all", "umap"):
        print("[5/6] Training Parametric UMAP + generating umap_points.bin...")
        umap_metrics = train_parametric_umap_pipeline(
            processed_dir=processed_dir,
            artifact_dir=artifact_dir,
        )
        print(f"      UMAP metrics: {umap_metrics}")

    if stage in ("all", "index"):
        print("[6/6] Building metadata.sqlite + FAISS index...")
        db_path = build_metadata_sqlite(processed_dir=processed_dir, artifact_dir=artifact_dir)
        faiss_stats = build_faiss_index(processed_dir=processed_dir, artifact_dir=artifact_dir)
        print(f"      SQLite: {db_path} | FAISS: {faiss_stats}")
        if not args.skip_qdrant:
            q_res = build_qdrant_collection(
                domain=args.domain,
                processed_dir=processed_dir,
                artifact_dir=artifact_dir,
            )
            print(f"      Qdrant: {q_res}")

    if stage == "qdrant":
        q_res = build_qdrant_collection(
            domain=args.domain,
            processed_dir=processed_dir,
            artifact_dir=artifact_dir,
        )
        print(f"Qdrant: {q_res}")


if __name__ == "__main__":
    main()
