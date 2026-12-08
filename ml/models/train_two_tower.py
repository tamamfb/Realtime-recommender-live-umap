"""Train Two-Tower retrieval model on GPU, encode all items, and export user_tower.onnx."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import polars as pl
import torch
from tqdm import tqdm

from ml.models.two_tower import InBatchInfoNCELoss, ItemTower, SessionUserTower
from ml.schemas import EMBEDDING_DIM, NUMERIC_FEATURE_DIM

ACTION_TO_WEIGHT = {2: 1.5, 1: 1.0, -1: -0.6}


def _pack_sessions(
    split_df: pl.DataFrame, max_seq_len: int = 20
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert variable-length interaction histories into fixed [N, L] tensors."""
    n = split_df.height
    hist_ids = np.zeros((n, max_seq_len), dtype=np.int64)
    act_weights = np.zeros((n, max_seq_len), dtype=np.float32)
    masks = np.zeros((n, max_seq_len), dtype=np.float32)
    targets = split_df["target_item_id"].to_numpy().astype(np.int64)

    raw_ids = split_df["history_ids"].to_list()
    raw_acts = split_df["history_actions"].to_list()

    for row_idx in range(n):
        ids = raw_ids[row_idx][-max_seq_len:]
        acts = raw_acts[row_idx][-max_seq_len:]
        seq_len = len(ids)
        if seq_len == 0:
            continue
        offset = max_seq_len - seq_len
        hist_ids[row_idx, offset:] = ids
        act_weights[row_idx, offset:] = [ACTION_TO_WEIGHT.get(int(a), 1.0) for a in acts]
        masks[row_idx, offset:] = 1.0

    return hist_ids, act_weights, masks, targets


def export_and_verify_user_tower_onnx(
    user_tower: SessionUserTower,
    onnx_path: Path,
    max_seq_len: int = 20,
    emb_dim: int = EMBEDDING_DIM,
) -> float:
    """Export SessionUserTower to ONNX (opset 17) and verify numeric parity with ORT CPU."""
    cpu_model = SessionUserTower(emb_dim=emb_dim, max_seq_len=max_seq_len).cpu().eval()
    cpu_model.load_state_dict({k: v.detach().cpu() for k, v in user_tower.state_dict().items()})

    dummy_hist = torch.randn(2, max_seq_len, emb_dim, dtype=torch.float32)
    dummy_hist = torch.nn.functional.normalize(dummy_hist, p=2, dim=-1)
    dummy_acts = torch.ones(2, max_seq_len, dtype=torch.float32)
    dummy_mask = torch.ones(2, max_seq_len, dtype=torch.float32)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        cpu_model,
        (dummy_hist, dummy_acts, dummy_mask),
        str(onnx_path),
        input_names=["history_embs", "action_weights", "mask"],
        output_names=["user_embedding"],
        dynamic_axes={
            "history_embs": {0: "batch_size"},
            "action_weights": {0: "batch_size"},
            "mask": {0: "batch_size"},
            "user_embedding": {0: "batch_size"},
        },
        opset_version=17,
        dynamo=False,
    )

    with torch.inference_mode():
        pt_out = cpu_model(dummy_hist, dummy_acts, dummy_mask).numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(
        None,
        {
            "history_embs": dummy_hist.numpy(),
            "action_weights": dummy_acts.numpy(),
            "mask": dummy_mask.numpy(),
        },
    )[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    if max_diff >= 1e-4:
        raise AssertionError(f"user_tower.onnx parity failed: max_abs_diff={max_diff:.6f}")
    return max_diff


def train_two_tower_pipeline(
    processed_dir: Path,
    artifact_dir: Path,
    epochs: int = 5,
    batch_size: int = 2048,
    lr: float = 2e-3,
    max_seq_len: int = 20,
    seed: int = 42,
    use_logq: bool = True,
    ckpt_name: str = "two_tower.pt",
    export_artifacts: bool = True,
) -> dict[str, float]:
    """Train Two-Tower, encode all N items, export user_tower.onnx, and return val metrics."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    items_df = pl.read_parquet(
        processed_dir / "items.parquet",
        columns=["cluster_id", "numeric_features", "popularity_score"],
    )
    n_items = items_df.height
    cluster_ids_np = items_df["cluster_id"].to_numpy().astype(np.int64)
    num_clusters = int(cluster_ids_np.max()) + 1
    numeric_np = np.asarray(items_df["numeric_features"].to_list(), dtype=np.float32)
    pop_np = items_df["popularity_score"].to_numpy().astype(np.float32)

    text_mmap = np.memmap(
        processed_dir / "text_embeddings.f16", dtype=np.float16, mode="r", shape=(n_items, 384)
    )
    text_embs_cpu = torch.from_numpy(np.array(text_mmap, dtype=np.float16))
    del text_mmap

    cluster_cpu = torch.from_numpy(cluster_ids_np)
    numeric_cpu = torch.from_numpy(numeric_np)

    train_df = pl.read_parquet(processed_dir / "interactions_train.parquet")
    val_df = pl.read_parquet(processed_dir / "interactions_val.parquet")

    tr_hist, tr_act, tr_mask, tr_tgt = _pack_sessions(train_df, max_seq_len=max_seq_len)
    va_hist, va_act, va_mask, va_tgt = _pack_sessions(val_df, max_seq_len=max_seq_len)

    # Item empirical sampling probability for LogQ popularity debiasing.
    freq = np.bincount(tr_tgt, minlength=n_items).astype(np.float32) + 1.0
    freq_probs = freq / freq.sum()
    # Blend empirical frequency with item popularity metadata.
    item_probs_cpu = torch.from_numpy(
        0.7 * freq_probs + 0.3 * ((pop_np + 1e-3) / (pop_np + 1e-3).sum())
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"

    # Keep item feature tensors on GPU (~800 MB for 1M items -> fits easily in 12 GB).
    text_dev = text_embs_cpu.to(device)
    cluster_dev = cluster_cpu.to(device)
    numeric_dev = numeric_cpu.to(device)
    item_probs_dev = item_probs_cpu.to(device)

    item_tower = ItemTower(
        text_dim=384,
        num_clusters=max(num_clusters, 12),
        num_numeric=NUMERIC_FEATURE_DIM,
        emb_dim=EMBEDDING_DIM,
    ).to(device)
    user_tower = SessionUserTower(emb_dim=EMBEDDING_DIM, max_seq_len=max_seq_len).to(device)
    criterion = InBatchInfoNCELoss(temperature=0.07, use_logq=use_logq).to(device)

    optimizer = torch.optim.AdamW(
        list(item_tower.parameters()) + list(user_tower.parameters()),
        lr=lr,
        weight_decay=1e-4,
    )
    eff_batch = min(batch_size, max(32, len(tr_tgt)))
    steps_per_epoch = max(1, (len(tr_tgt) + eff_batch - 1) // eff_batch)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs * steps_per_epoch)
    )

    best_val_r10 = -1.0
    ckpt_path = processed_dir / ckpt_name
    rng = np.random.default_rng(seed)

    def _gather_item_vecs(indices: torch.Tensor) -> torch.Tensor:
        t = text_dev[indices].float()
        c = cluster_dev[indices]
        nf = numeric_dev[indices]
        return item_tower(t, c, nf)

    for epoch in range(1, epochs + 1):
        item_tower.train()
        user_tower.train()
        perm = rng.permutation(len(tr_tgt))
        total_loss = 0.0
        n_batches = 0

        for start in tqdm(
            range(0, len(tr_tgt), eff_batch), desc=f"Epoch {epoch}/{epochs}", leave=False
        ):
            b_idx = perm[start : start + eff_batch]
            if len(b_idx) < 8:
                continue
            b_hist = torch.from_numpy(tr_hist[b_idx]).to(device)
            b_act = torch.from_numpy(tr_act[b_idx]).to(device)
            b_mask = torch.from_numpy(tr_mask[b_idx]).to(device)
            b_tgt = torch.from_numpy(tr_tgt[b_idx]).to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                flat_hist = b_hist.reshape(-1)
                hist_vecs = _gather_item_vecs(flat_hist).reshape(
                    len(b_idx), max_seq_len, EMBEDDING_DIM
                )
                user_vecs = user_tower(hist_vecs, b_act, b_mask)
                tgt_vecs = _gather_item_vecs(b_tgt)
                loss = criterion(user_vecs, tgt_vecs, item_probs_dev[b_tgt])

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(item_tower.parameters()) + list(user_tower.parameters()), 2.0
            )
            optimizer.step()
            scheduler.step()

            total_loss += float(loss.item())
            n_batches += 1

        # Validation In-Batch Recall@10.
        item_tower.eval()
        user_tower.eval()
        val_hits = 0
        val_total = 0
        val_bs = min(1024, max(32, len(va_tgt)))
        with torch.inference_mode():
            for start in range(0, len(va_tgt), val_bs):
                end = min(start + val_bs, len(va_tgt))
                if end - start < 10:
                    continue
                b_hist = torch.from_numpy(va_hist[start:end]).to(device)
                b_act = torch.from_numpy(va_act[start:end]).to(device)
                b_mask = torch.from_numpy(va_mask[start:end]).to(device)
                b_tgt = torch.from_numpy(va_tgt[start:end]).to(device)

                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    hist_vecs = _gather_item_vecs(b_hist.reshape(-1)).reshape(
                        end - start, max_seq_len, EMBEDDING_DIM
                    )
                    u_vecs = user_tower(hist_vecs, b_act, b_mask)
                    v_vecs = _gather_item_vecs(b_tgt)
                    sim = u_vecs @ v_vecs.T

                top10 = torch.topk(sim, k=min(10, sim.shape[1]), dim=1).indices
                diag = torch.arange(end - start, device=device).unsqueeze(1)
                val_hits += int((top10 == diag).any(dim=1).sum().item())
                val_total += end - start

        val_r10 = val_hits / max(1, val_total)
        avg_loss = total_loss / max(1, n_batches)
        print(
            f"[TwoTower] Epoch {epoch}/{epochs} | "
            f"train_loss={avg_loss:.4f} | val_inbatch_recall@10={val_r10:.4f}"
        )

        if val_r10 >= best_val_r10:
            best_val_r10 = val_r10
            torch.save(
                {
                    "item_tower": item_tower.state_dict(),
                    "user_tower": user_tower.state_dict(),
                    "val_inbatch_recall_at_10": val_r10,
                },
                ckpt_path,
            )

    # Load best checkpoint.
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    item_tower.load_state_dict(ckpt["item_tower"])
    user_tower.load_state_dict(ckpt["user_tower"])
    item_tower.eval()

    if not export_artifacts:
        return {"val_inbatch_recall_at_10": float(best_val_r10)}

    artifact_dir.mkdir(parents=True, exist_ok=True)
    emb_out_path = artifact_dir / "item_embeddings.f32"
    mmap_out = np.memmap(emb_out_path, dtype=np.float32, mode="w+", shape=(n_items, EMBEDDING_DIM))

    enc_bs = 16384
    with torch.inference_mode():
        for start in tqdm(
            range(0, n_items, enc_bs), desc="Encoding item_embeddings.f32", leave=False
        ):
            end = min(start + enc_bs, n_items)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                vecs = item_tower(
                    text_dev[start:end].float(), cluster_dev[start:end], numeric_dev[start:end]
                )
            mmap_out[start:end] = vecs.float().cpu().numpy()
        mmap_out.flush()
    del mmap_out

    onnx_diff = export_and_verify_user_tower_onnx(
        user_tower, artifact_dir / "user_tower.onnx", max_seq_len=max_seq_len
    )
    metrics = {
        "val_inbatch_recall_at_10": float(best_val_r10),
        "user_tower_onnx_max_diff": onnx_diff,
    }
    (processed_dir / "two_tower_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    return metrics
