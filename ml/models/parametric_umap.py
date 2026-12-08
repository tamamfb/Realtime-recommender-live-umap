"""Parametric UMAP MLP trainer (<1ms CPU ONNX) + binary umap_points.bin builder."""

from __future__ import annotations

import struct
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
import umap

from ml.schemas import EMBEDDING_DIM, UMAP_BIN_MAGIC, UMAP_BIN_VERSION


class ParametricUMAPNet(nn.Module):
    """Lightweight MLP mapping 128-d L2-normalized embeddings to 2D UMAP coordinates."""

    def __init__(self, emb_dim: int = EMBEDDING_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _scale_to_unit_square(coords: np.ndarray) -> np.ndarray:
    """Robustly normalize 2D coordinates into [-1.0, 1.0]^2 via 0.5-99.5% quantile clipping."""
    out = coords.astype(np.float32).copy()
    for axis in (0, 1):
        lo, hi = np.percentile(out[:, axis], [0.5, 99.5])
        span = max(float(hi - lo), 1e-6)
        mid = 0.5 * (lo + hi)
        out[:, axis] = np.clip((out[:, axis] - mid) / (0.5 * span), -1.05, 1.05)
    return out


def write_umap_points_bin(
    out_path: Path,
    umap_xy: np.ndarray,
    cluster_ids: np.ndarray,
    num_clusters: int,
) -> None:
    """Write binary columnar asset: 16B header + float32[N,2] positions + uint8[N] clusters."""
    n = len(cluster_ids)
    assert umap_xy.shape == (n, 2)
    pos_bytes = np.ascontiguousarray(umap_xy, dtype="<f4").tobytes()
    cls_bytes = np.ascontiguousarray(cluster_ids, dtype=np.uint8).tobytes()
    header = struct.pack("<4sIII", UMAP_BIN_MAGIC, UMAP_BIN_VERSION, n, num_clusters)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(header)
        f.write(pos_bytes)
        f.write(cls_bytes)


def export_and_verify_umap_onnx(
    model: ParametricUMAPNet,
    onnx_path: Path,
    emb_dim: int = EMBEDDING_DIM,
) -> tuple[float, float]:
    """Export ParametricUMAPNet to ONNX and benchmark CPU single-query latency."""
    cpu_model = ParametricUMAPNet(emb_dim=emb_dim).cpu().eval()
    cpu_model.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})

    dummy = F.normalize(torch.randn(4, emb_dim, dtype=torch.float32), p=2, dim=-1)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        cpu_model,
        (dummy,),
        str(onnx_path),
        input_names=["embedding"],
        output_names=["umap_xy"],
        dynamic_axes={"embedding": {0: "batch_size"}, "umap_xy": {0: "batch_size"}},
        opset_version=17,
        dynamo=False,
    )

    with torch.inference_mode():
        pt_out = cpu_model(dummy).numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"embedding": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    if max_diff >= 1e-4:
        raise AssertionError(f"umap_projector.onnx parity failed: max_abs_diff={max_diff:.6f}")

    # Single-vector latency check.
    single = dummy[:1].numpy()
    for _ in range(20):
        sess.run(None, {"embedding": single})
    t0 = time.perf_counter()
    iters = 200
    for _ in range(iters):
        sess.run(None, {"embedding": single})
    avg_ms = ((time.perf_counter() - t0) / iters) * 1000.0
    return max_diff, avg_ms


def train_parametric_umap_pipeline(
    processed_dir: Path,
    artifact_dir: Path,
    sample_size: int = 50_000,
    epochs: int = 30,
    batch_size: int = 1024,
    seed: int = 42,
) -> dict[str, float]:
    """Fit UMAP on stratified sample, distill into ParametricUMAPNet, and project all items."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    items_df = pl.read_parquet(processed_dir / "items.parquet", columns=["cluster_id"])
    n_items = items_df.height
    cluster_ids = items_df["cluster_id"].to_numpy().astype(np.uint8)
    num_clusters = int(cluster_ids.max()) + 1

    emb_mmap = np.memmap(
        artifact_dir / "item_embeddings.f32",
        dtype=np.float32,
        mode="r",
        shape=(n_items, EMBEDDING_DIM),
    )

    # Stratified sample across clusters.
    take_total = min(n_items, sample_size)
    if take_total == n_items:
        sample_idx = np.arange(n_items)
    else:
        picked = []
        for cid in range(num_clusters):
            c_idx = np.where(cluster_ids == cid)[0]
            if len(c_idx) == 0:
                continue
            k = max(1, int(round(take_total * (len(c_idx) / n_items))))
            picked.append(rng.choice(c_idx, size=min(k, len(c_idx)), replace=False))
        sample_idx = np.concatenate(picked)[:take_total]

    sample_x = np.array(emb_mmap[sample_idx], dtype=np.float32)
    reducer = umap.UMAP(
        n_neighbors=15,
        min_dist=0.15,
        metric="cosine",
        random_state=seed,
        low_memory=True,
    )
    raw_xy = reducer.fit_transform(sample_x)
    target_xy = _scale_to_unit_square(raw_xy)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ParametricUMAPNet(emb_dim=EMBEDDING_DIM).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    x_tensor = torch.from_numpy(sample_x).to(device)
    y_tensor = torch.from_numpy(target_xy).to(device)
    eff_bs = min(batch_size, len(sample_x))

    final_loss = 0.0
    for _epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(sample_x), device=device)
        epoch_loss = 0.0
        steps = 0
        for start in range(0, len(sample_x), eff_bs):
            idx = perm[start : start + eff_bs]
            bx = x_tensor[idx]
            by = y_tensor[idx]
            optimizer.zero_grad(set_to_none=True)
            pred = model(bx)
            mse_loss = F.mse_loss(pred, by)
            # Local pairwise distance preservation.
            if len(idx) >= 16:
                half = len(idx) // 2
                d_pred = torch.norm(pred[:half] - pred[half : 2 * half], dim=1)
                d_tgt = torch.norm(by[:half] - by[half : 2 * half], dim=1)
                dist_loss = F.l1_loss(d_pred, d_tgt)
                loss = mse_loss + 0.25 * dist_loss
            else:
                loss = mse_loss
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            steps += 1
        scheduler.step()
        final_loss = epoch_loss / max(1, steps)

    # Project all N items on GPU.
    model.eval()
    all_xy = np.empty((n_items, 2), dtype=np.float32)
    proj_bs = 16384
    with torch.inference_mode():
        for start in range(0, n_items, proj_bs):
            end = min(start + proj_bs, n_items)
            batch_x = torch.from_numpy(np.array(emb_mmap[start:end], dtype=np.float32)).to(device)
            all_xy[start:end] = model(batch_x).cpu().numpy()
    del emb_mmap

    all_xy = _scale_to_unit_square(all_xy)
    np.save(processed_dir / "umap_xy.npy", all_xy)
    write_umap_points_bin(artifact_dir / "umap_points.bin", all_xy, cluster_ids, num_clusters)

    onnx_diff, avg_ms = export_and_verify_umap_onnx(model, artifact_dir / "umap_projector.onnx")
    print(
        f"[ParametricUMAP] loss={final_loss:.5f} | "
        f"onnx_diff={onnx_diff:.2e} | cpu_latency={avg_ms:.3f}ms"
    )
    return {
        "umap_loss": final_loss,
        "umap_onnx_max_diff": onnx_diff,
        "umap_cpu_latency_ms": avg_ms,
    }
