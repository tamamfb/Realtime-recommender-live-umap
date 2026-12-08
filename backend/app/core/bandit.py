"""Contextual Bandit re-ranker (LinUCB & Thompson Sampling) with O(d^2) Sherman-Morrison update."""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

CONTEXT_DIM = 16

ACTION_REWARD: dict[str, float] = {
    "like": 1.0,
    "click": 0.7,
    "skip": 0.0,
}

ACTION_TO_MODEL_WEIGHT: dict[str, float] = {
    "like": 1.5,
    "click": 1.0,
    "skip": -0.6,
}


@dataclass(slots=True)
class BanditState:
    """LinUCB / Thompson Sampling posterior parameters in R^16."""

    A_inv: np.ndarray  # shape (16, 16), float32
    b: np.ndarray  # shape (16,), float32
    n_updates: int = 0

    @classmethod
    def default_prior(cls) -> BanditState:
        """Informative warm prior aligned with Two-Tower cosine, novelty, and skip repulsion."""
        a_inv = np.eye(CONTEXT_DIM, dtype=np.float32)
        b = np.zeros(CONTEXT_DIM, dtype=np.float32)
        b[0] = 0.10  # bias
        b[1] = 1.50  # cos(u_t, v_i)
        b[2] = 0.40  # cos(u_t, v_i)^2
        b[3] = 0.60  # cos(v_last_pos, v_i)
        b[6] = 0.35  # novelty (1 - max_cos_seen)
        b[7] = 0.25  # popularity_norm
        b[11] = 0.20  # category diversity bonus
        b[14] = -0.70  # max cosine to skipped items
        return cls(A_inv=a_inv, b=b, n_updates=0)

    def to_bytes_dict(self) -> dict[bytes, bytes]:
        return {
            b"A_inv": np.ascontiguousarray(self.A_inv, dtype=np.float32).tobytes(),
            b"b": np.ascontiguousarray(self.b, dtype=np.float32).tobytes(),
            b"n_updates": struct.pack("<I", self.n_updates),
        }

    @classmethod
    def from_bytes_dict(cls, raw: dict[bytes, bytes]) -> BanditState:
        if not raw or b"A_inv" not in raw or b"b" not in raw:
            return cls.default_prior()
        a_inv = (
            np.frombuffer(raw[b"A_inv"], dtype=np.float32).reshape(CONTEXT_DIM, CONTEXT_DIM).copy()
        )
        b = np.frombuffer(raw[b"b"], dtype=np.float32).reshape(CONTEXT_DIM).copy()
        n_upd = struct.unpack("<I", raw[b"n_updates"])[0] if b"n_updates" in raw else 0
        return cls(A_inv=a_inv, b=b, n_updates=n_upd)


@dataclass(slots=True)
class RankedCandidate:
    """Re-ranked candidate with explainability scores and Exploit/Explore badge."""

    item_id: int
    total_score: float
    exploit_score: float
    explore_bonus: float
    badge: str  # "exploit" | "explore"
    context_vec: np.ndarray


def build_context_matrix(
    candidate_ids: list[int],
    ann_scores: list[float],
    user_vec: np.ndarray,
    item_embeddings: np.memmap | np.ndarray,
    cluster_ids: np.ndarray,
    popularities: np.ndarray,
    pos_history_ids: list[int],
    neg_history_ids: list[int],
    session_cluster_counts: dict[int, int],
    last_pos_cluster: int | None,
) -> np.ndarray:
    """Construct vectorized (M, 16) float32 context features in <0.5ms for M=200 candidates."""
    m = len(candidate_ids)
    if m == 0:
        return np.zeros((0, CONTEXT_DIM), dtype=np.float32)

    idx = np.asarray(candidate_ids, dtype=np.int64)
    cand_vecs = np.asarray(item_embeddings[idx], dtype=np.float32)  # (M, 128)
    cand_cids = cluster_ids[idx]
    cand_pops = popularities[idx]

    # Feature 1 & 2: Two-Tower cosine similarity & quadratic term.
    cos_u = cand_vecs @ user_vec.astype(np.float32)
    # Fallback to ANN score if user_vec is cold-start/zero.
    if float(np.linalg.norm(user_vec)) < 1e-6:
        cos_u = np.asarray(ann_scores, dtype=np.float32)
    cos_u_sq = cos_u * np.abs(cos_u)

    # Features 3-5: Similarity against positive session history.
    if pos_history_ids:
        pos_idx = np.asarray(pos_history_ids[-10:], dtype=np.int64)
        pos_vecs = np.asarray(item_embeddings[pos_idx], dtype=np.float32)
        pos_sims = cand_vecs @ pos_vecs.T  # (M, P)
        last_pos_cos = pos_sims[:, -1]
        max_pos_cos = pos_sims.max(axis=1)
        mean_pos_cos = pos_sims.mean(axis=1)
    else:
        last_pos_cos = cos_u
        max_pos_cos = np.zeros(m, dtype=np.float32)
        mean_pos_cos = np.zeros(m, dtype=np.float32)

    novelty = np.clip(1.0 - max_pos_cos, 0.0, 2.0)

    # Feature 14: Repulsion from skipped items.
    if neg_history_ids:
        neg_idx = np.asarray(neg_history_ids[-10:], dtype=np.int64)
        neg_vecs = np.asarray(item_embeddings[neg_idx], dtype=np.float32)
        neg_sims = cand_vecs @ neg_vecs.T
        max_neg_cos = np.maximum(neg_sims.max(axis=1), 0.0)
    else:
        max_neg_cos = np.zeros(m, dtype=np.float32)

    # Features 9-11: Cluster match, session cluster frequency, and diversity bonus.
    if last_pos_cluster is not None:
        last_cat_match = (cand_cids == last_pos_cluster).astype(np.float32)
    else:
        last_cat_match = np.zeros(m, dtype=np.float32)

    total_sess = max(1, sum(session_cluster_counts.values()))
    cat_freq = np.array(
        [session_cluster_counts.get(int(c), 0) / total_sess for c in cand_cids],
        dtype=np.float32,
    )
    diversity_bonus = 1.0 - cat_freq

    # Features 12-13: ANN rank decay and score margin vs top-1.
    rank_decay = 1.0 / np.log2(np.arange(2, m + 2, dtype=np.float32))
    top_score = float(cos_u.max())
    score_gap = np.clip(top_score - cos_u, 0.0, 2.0)

    maturity = np.full(m, min(len(pos_history_ids) / 10.0, 1.0), dtype=np.float32)

    ctx = np.column_stack(
        [
            np.ones(m, dtype=np.float32),  # 0: bias
            cos_u,  # 1: user alignment
            cos_u_sq,  # 2: squared alignment
            last_pos_cos,  # 3: recency alignment
            max_pos_cos,  # 4: max seen positive similarity
            mean_pos_cos,  # 5: mean seen positive similarity
            novelty,  # 6: novelty (1 - max_pos_cos)
            cand_pops,  # 7: normalized popularity
            1.0 - cand_pops,  # 8: long-tail indicator
            last_cat_match,  # 9: last positive category match
            cat_freq,  # 10: session cluster concentration
            diversity_bonus,  # 11: underrepresented cluster bonus
            rank_decay,  # 12: ANN rank prior
            score_gap,  # 13: margin to top-1 candidate
            max_neg_cos,  # 14: skip repulsion similarity
            maturity,  # 15: session maturity
        ]
    ).astype(np.float32)
    return ctx


def rerank_candidates(
    state: BanditState,
    candidate_ids: list[int],
    context_matrix: np.ndarray,
    alpha: float = 0.5,
    mode: str = "linucb",
    top_n: int = 20,
    rng: np.random.Generator | None = None,
) -> list[RankedCandidate]:
    """Re-rank M candidates using LinUCB or Thompson Sampling and assign Exploit/Explore badges."""
    m = len(candidate_ids)
    if m == 0:
        return []

    theta_hat = state.A_inv @ state.b
    exploit_scores = context_matrix @ theta_hat

    if mode == "thompson":
        gen = rng or np.random.default_rng()
        scale = max(float(alpha), 1e-4)
        cov = (scale * scale) * 0.5 * (state.A_inv + state.A_inv.T)
        theta_sample = gen.multivariate_normal(theta_hat, cov).astype(np.float32)
        total_scores = context_matrix @ theta_sample
        explore_bonuses = np.maximum(total_scores - exploit_scores, 0.0)
    else:
        # Vectorized quadratic form: diag(X @ A_inv @ X^T) = sum((X @ A_inv) * X, axis=1)
        x_ainv = context_matrix @ state.A_inv
        quad = np.sum(x_ainv * context_matrix, axis=1)
        explore_bonuses = float(alpha) * np.sqrt(np.maximum(quad, 0.0))
        total_scores = exploit_scores + explore_bonuses

    exploit_order = np.argsort(-exploit_scores)
    exploit_rank = np.empty(m, dtype=np.int32)
    exploit_rank[exploit_order] = np.arange(m, dtype=np.int32)

    final_order = np.argsort(-total_scores)[:top_n]
    ranked: list[RankedCandidate] = []
    for final_pos, idx in enumerate(final_order):
        tot = float(total_scores[idx])
        exp_s = float(exploit_scores[idx])
        bon = float(explore_bonuses[idx])
        promoted = (int(exploit_rank[idx]) - final_pos) >= 2
        high_bonus = bon > 0.25 * max(abs(tot), 1e-4)
        badge = "explore" if (bon > 1e-5 and (promoted or high_bonus)) else "exploit"
        ranked.append(
            RankedCandidate(
                item_id=int(candidate_ids[idx]),
                total_score=tot,
                exploit_score=exp_s,
                explore_bonus=bon,
                badge=badge,
                context_vec=context_matrix[idx],
            )
        )
    return ranked


def sherman_morrison_update(
    state: BanditState,
    x: np.ndarray,
    reward: float,
) -> BanditState:
    """Exact O(d^2) Sherman-Morrison rank-1 update of A^-1 and reward vector b."""
    x64 = np.asarray(x, dtype=np.float64).reshape(CONTEXT_DIM)
    a_inv64 = np.asarray(state.A_inv, dtype=np.float64)
    b64 = np.asarray(state.b, dtype=np.float64)

    ax = a_inv64 @ x64
    denom = 1.0 + float(np.dot(x64, ax))
    a_inv_new = a_inv64 - np.outer(ax, ax) / max(denom, 1e-9)
    # Keep symmetry to avoid floating-point drift across many updates.
    a_inv_new = 0.5 * (a_inv_new + a_inv_new.T)
    b_new = b64 + float(reward) * x64

    return BanditState(
        A_inv=a_inv_new.astype(np.float32),
        b=b_new.astype(np.float32),
        n_updates=state.n_updates + 1,
    )
