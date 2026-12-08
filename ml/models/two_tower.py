"""Two-Tower neural retrieval architecture and In-Batch InfoNCE + LogQ loss."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.schemas import EMBEDDING_DIM, NUMERIC_FEATURE_DIM


class ItemTower(nn.Module):
    """Encodes item text embedding, category ID, and numeric metadata into L2-normed R^128."""

    def __init__(
        self,
        text_dim: int = 384,
        num_clusters: int = 12,
        num_numeric: int = NUMERIC_FEATURE_DIM,
        emb_dim: int = EMBEDDING_DIM,
    ) -> None:
        super().__init__()
        self.cat_emb = nn.Embedding(num_clusters, 32)
        in_dim = text_dim + 32 + num_numeric
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, emb_dim),
        )

    def forward(
        self,
        text_emb: torch.Tensor,
        cluster_id: torch.Tensor,
        numeric_feats: torch.Tensor,
    ) -> torch.Tensor:
        cat = self.cat_emb(cluster_id)
        x = torch.cat([text_emb, cat, numeric_feats], dim=-1)
        out = self.net(x)
        return F.normalize(out, p=2, dim=-1)


class SessionUserTower(nn.Module):
    """ONNX-compatible session encoder pooling positive & negative recent interactions."""

    def __init__(self, emb_dim: int = EMBEDDING_DIM, max_seq_len: int = 20) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.max_seq_len = max_seq_len

        # Monotonically increasing bias toward newer positions (index L-1 is most recent).
        init_recency = torch.linspace(-1.5, 1.5, max_seq_len)
        self.recency_logits = nn.Parameter(init_recency)
        self.attn_proj = nn.Sequential(
            nn.Linear(emb_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        self.fusion = nn.Sequential(
            nn.Linear(emb_dim * 3, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, emb_dim),
        )

    def forward(
        self,
        history_embs: torch.Tensor,
        action_weights: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute L2-normalized user vector from [B, L, D] embeddings and action weights."""
        seq_len = history_embs.shape[1]
        pos_w = F.relu(action_weights) * mask
        neg_w = F.relu(-action_weights) * mask

        recency = torch.softmax(self.recency_logits[-seq_len:], dim=0).unsqueeze(0)
        pos_rec_w = pos_w * recency
        pos_rec_norm = pos_rec_w / (pos_rec_w.sum(dim=1, keepdim=True) + 1e-6)
        pos_recency_vec = torch.bmm(pos_rec_norm.unsqueeze(1), history_embs).squeeze(1)

        # Gated attention over positive items using finite -1e4 mask for ONNX stability.
        pos_indicator = (pos_w > 0.0).to(history_embs.dtype)
        attn_logits = self.attn_proj(history_embs).squeeze(-1)
        attn_logits = attn_logits * pos_indicator + (1.0 - pos_indicator) * (-1e4)
        attn_probs = torch.softmax(attn_logits, dim=1) * pos_indicator
        attn_probs = attn_probs / (attn_probs.sum(dim=1, keepdim=True) + 1e-6)
        pos_attn_vec = torch.bmm(attn_probs.unsqueeze(1), history_embs).squeeze(1)

        neg_norm = neg_w / (neg_w.sum(dim=1, keepdim=True) + 1e-6)
        neg_vec = torch.bmm(neg_norm.unsqueeze(1), history_embs).squeeze(1)

        concat = torch.cat([pos_attn_vec, pos_recency_vec, neg_vec], dim=-1)
        out = pos_recency_vec + self.fusion(concat)
        return F.normalize(out, p=2, dim=-1)


class InBatchInfoNCELoss(nn.Module):
    """In-batch contrastive InfoNCE with optional LogQ sampling-bias correction."""

    def __init__(self, temperature: float = 0.07, use_logq: bool = True) -> None:
        super().__init__()
        self.temperature = temperature
        self.use_logq = use_logq

    def forward(
        self,
        user_vecs: torch.Tensor,
        item_vecs: torch.Tensor,
        item_probs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits = (user_vecs @ item_vecs.T) / self.temperature
        if self.use_logq and item_probs is not None:
            log_q = torch.log(item_probs.clamp_min(1e-8)).unsqueeze(0)
            logits = logits - log_q
        targets = torch.arange(logits.shape[0], device=logits.device)
        return F.cross_entropy(logits, targets)
