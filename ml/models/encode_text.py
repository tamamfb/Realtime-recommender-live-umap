"""Chunked GPU text encoding into memory-mapped float16 embeddings."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

DEFAULT_TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TEXT_EMB_DIM = 384


def ensure_encoder_cached(model_name: str = DEFAULT_TEXT_MODEL) -> str:
    """Download/cache SentenceTransformer weights locally so GPU encoding can run offline."""
    _ = SentenceTransformer(model_name, device="cpu")
    return model_name


def encode_domain_texts(
    processed_dir: Path,
    model_name: str = DEFAULT_TEXT_MODEL,
    batch_size: int = 1024,
    chunk_size: int = 50_000,
) -> Path:
    """Encode items.parquet text_blob into data/processed/<domain>/text_embeddings.f16."""
    items_path = processed_dir / "items.parquet"
    if not items_path.is_file():
        raise FileNotFoundError(f"Missing items.parquet at {items_path}")

    df = pl.read_parquet(items_path, columns=["text_blob"])
    texts = df["text_blob"].to_list()
    n = len(texts)

    out_path = processed_dir / "text_embeddings.f16"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        # Avoid Windows torch cu128 cuDNN SDPA symbol issue while keeping full cuBLAS GPU speed.
        torch.backends.cudnn.enabled = False

    model_kwargs = {"attn_implementation": "eager"}
    try:
        model = SentenceTransformer(
            model_name, device=device, local_files_only=True, model_kwargs=model_kwargs
        )
    except Exception:
        model = SentenceTransformer(model_name, device=device, model_kwargs=model_kwargs)

    model.eval()
    mmap = np.memmap(out_path, dtype=np.float16, mode="w+", shape=(n, TEXT_EMB_DIM))

    try:
        for start in tqdm(range(0, n, chunk_size), desc="Encoding text_blob", unit="chunk"):
            end = min(start + chunk_size, n)
            batch_texts = texts[start:end]
            with torch.inference_mode():
                if device == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        embs = model.encode(
                            batch_texts,
                            batch_size=batch_size,
                            normalize_embeddings=True,
                            convert_to_numpy=True,
                            show_progress_bar=False,
                        )
                else:
                    embs = model.encode(
                        batch_texts,
                        batch_size=batch_size,
                        normalize_embeddings=True,
                        convert_to_numpy=True,
                        show_progress_bar=False,
                    )
            mmap[start:end] = np.asarray(embs, dtype=np.float16)
        mmap.flush()
    finally:
        del mmap

    return out_path
