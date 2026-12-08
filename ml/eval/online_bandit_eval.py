"""Online Contextual Bandit exploration regret & CTR simulation over real 1M embeddings."""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from backend.app.core.bandit import (  # noqa: E402
    CONTEXT_DIM,
    BanditState,
    build_context_matrix,
    rerank_candidates,
    sherman_morrison_update,
)
from ml.schemas import EMBEDDING_DIM  # noqa: E402


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -12.0, 12.0)))


def _plot_bandit_regret(summary: dict, out_png: Path) -> None:
    policies = summary["policies"]
    steps = list(range(1, summary["num_steps"] + 1))
    palette = {
        "Greedy (alpha=0.0)": ("#64748B", "--"),
        "Epsilon-Greedy (eps=0.15)": ("#3B82F6", "-."),
        "LinUCB (alpha=0.6)": ("#10B981", "-"),
        "Thompson Sampling (alpha=0.6)": ("#F59E0B", "-"),
    }

    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6), dpi=160)
    fig.patch.set_facecolor("#060913")

    for ax in (ax1, ax2):
        ax.set_facecolor("#0b101e")
        ax.grid(alpha=0.18, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for name, p_data in policies.items():
        color, ls = palette.get(name, ("#22D3EE", "-"))
        ax1.plot(steps, p_data["cum_regret_curve"], label=name, color=color, linestyle=ls, lw=2.2)
        ax2.plot(steps, p_data["rolling_ctr_curve"], label=name, color=color, linestyle=ls, lw=2.2)

    ax1.set_title(
        "Cumulative Exploration Regret (Lower is Better)", fontsize=10.5, fontweight="bold"
    )
    ax1.set_xlabel("Interaction Step", fontsize=9)
    ax1.set_ylabel("Cumulative Regret", fontsize=9)
    ax1.legend(fontsize=8, frameon=True, facecolor="#0f172a", edgecolor="#1e293b")

    ax2.set_title("Online Moving-Average CTR (Higher is Better)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Interaction Step", fontsize=9)
    ax2.set_ylabel("CTR (10-step Rolling)", fontsize=9)
    ax2.legend(fontsize=8, frameon=True, facecolor="#0f172a", edgecolor="#1e293b")

    fig.suptitle(
        f"Online Contextual Bandit Benchmark — {summary['num_users']} Users x "
        f"{summary['num_steps']} Steps (1M Music Catalog)",
        fontsize=11.5,
        fontweight="bold",
        color="#f8fafc",
        y=1.02,
    )
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight", facecolor="#060913")
    plt.close(fig)


def run_online_bandit_simulation(
    domain: str = "music_1m",
    num_users: int = 250,
    num_steps: int = 80,
    slate_size: int = 80,
    seed: int = 42,
) -> dict:
    processed_dir = Path("./data/processed") / domain
    artifact_dir = Path("./artifacts/domains") / domain
    bench_dir = Path("./artifacts/benchmarks")
    bench_dir.mkdir(parents=True, exist_ok=True)

    items_df = pl.read_parquet(
        processed_dir / "items.parquet", columns=["cluster_id", "popularity_score"]
    )
    n_items = items_df.height
    cluster_ids = items_df["cluster_id"].to_numpy()
    popularities = items_df["popularity_score"].to_numpy().astype(np.float32)

    emb_mmap = np.memmap(
        artifact_dir / "item_embeddings.f32",
        dtype=np.float32,
        mode="r",
        shape=(n_items, EMBEDDING_DIM),
    )

    rng = np.random.default_rng(seed)
    policy_names = [
        "Greedy (alpha=0.0)",
        "Epsilon-Greedy (eps=0.15)",
        "LinUCB (alpha=0.6)",
        "Thompson Sampling (alpha=0.6)",
    ]

    regret_curves = {p: np.zeros((num_users, num_steps), dtype=np.float64) for p in policy_names}
    ctr_curves = {p: np.zeros((num_users, num_steps), dtype=np.float64) for p in policy_names}
    update_times_ms: list[float] = []

    for u_idx in range(num_users):
        # Unseen user ground-truth taste vector in 128-d + linear reward weights over 16-d context.
        seed_item = int(rng.integers(0, n_items))
        u_taste = np.array(emb_mmap[seed_item], dtype=np.float32)
        theta_star = np.zeros(CONTEXT_DIM, dtype=np.float32)
        theta_star[0] = -1.1
        theta_star[1] = 2.6 + float(rng.normal(0.0, 0.35))  # alignment
        theta_star[3] = 1.1 + float(rng.normal(0.0, 0.25))  # recency
        theta_star[6] = 1.4 + float(rng.normal(0.0, 0.4))  # novelty preference
        theta_star[8] = 0.8 + float(rng.normal(0.0, 0.4))  # tail discovery
        theta_star[11] = 0.9 + float(rng.normal(0.0, 0.3))  # diversity
        theta_star[14] = -1.6  # skip penalty

        # Cold-start uninformed prior (b=0) so policies must learn user preferences online.
        states = {
            p: BanditState(
                A_inv=np.eye(CONTEXT_DIM, dtype=np.float32),
                b=np.zeros(CONTEXT_DIM, dtype=np.float32),
            )
            for p in policy_names
        }
        pos_hist = {p: [seed_item] for p in policy_names}
        neg_hist = {p: [] for p in policy_names}
        c_counts = {p: {int(cluster_ids[seed_item]): 1} for p in policy_names}
        last_cid = {p: int(cluster_ids[seed_item]) for p in policy_names}

        for t in range(num_steps):
            cand_ids = rng.integers(0, n_items, size=slate_size).tolist()
            ann_scores = [0.5] * slate_size

            for p_name in policy_names:
                ctx_mat = build_context_matrix(
                    candidate_ids=cand_ids,
                    ann_scores=ann_scores,
                    user_vec=u_taste,
                    item_embeddings=emb_mmap,
                    cluster_ids=cluster_ids,
                    popularities=popularities,
                    pos_history_ids=pos_hist[p_name],
                    neg_history_ids=neg_hist[p_name],
                    session_cluster_counts=c_counts[p_name],
                    last_pos_cluster=last_cid[p_name],
                )
                oracle_probs = _sigmoid(ctx_mat @ theta_star)
                best_prob = float(oracle_probs.max())

                if p_name == "Greedy (alpha=0.0)":
                    chosen_idx = 0
                    ranked = rerank_candidates(
                        states[p_name], cand_ids, ctx_mat, alpha=0.0, top_n=1
                    )
                    chosen_item = ranked[0].item_id
                    chosen_idx = cand_ids.index(chosen_item)
                elif p_name == "Epsilon-Greedy (eps=0.15)":
                    if rng.random() < 0.15:
                        chosen_idx = int(rng.integers(0, slate_size))
                        chosen_item = cand_ids[chosen_idx]
                    else:
                        ranked = rerank_candidates(
                            states[p_name], cand_ids, ctx_mat, alpha=0.0, top_n=1
                        )
                        chosen_item = ranked[0].item_id
                        chosen_idx = cand_ids.index(chosen_item)
                elif p_name == "LinUCB (alpha=0.6)":
                    ranked = rerank_candidates(
                        states[p_name], cand_ids, ctx_mat, alpha=0.6, mode="linucb", top_n=1
                    )
                    chosen_item = ranked[0].item_id
                    chosen_idx = cand_ids.index(chosen_item)
                else:
                    ranked = rerank_candidates(
                        states[p_name],
                        cand_ids,
                        ctx_mat,
                        alpha=0.6,
                        mode="thompson",
                        top_n=1,
                        rng=rng,
                    )
                    chosen_item = ranked[0].item_id
                    chosen_idx = cand_ids.index(chosen_item)

                chosen_prob = float(oracle_probs[chosen_idx])
                regret_curves[p_name][u_idx, t] = best_prob - chosen_prob
                click = 1.0 if rng.random() < chosen_prob else 0.0
                ctr_curves[p_name][u_idx, t] = click

                t0 = time.perf_counter()
                states[p_name] = sherman_morrison_update(states[p_name], ctx_mat[chosen_idx], click)
                update_times_ms.append((time.perf_counter() - t0) * 1000.0)

                if click > 0.5:
                    pos_hist[p_name].append(chosen_item)
                    cid = int(cluster_ids[chosen_item])
                    c_counts[p_name][cid] = c_counts[p_name].get(cid, 0) + 1
                    last_cid[p_name] = cid
                else:
                    neg_hist[p_name].append(chosen_item)

    del emb_mmap

    policies_out = {}
    for p_name in policy_names:
        mean_regret = regret_curves[p_name].mean(axis=0)
        cum_regret = np.cumsum(mean_regret)
        mean_ctr = ctr_curves[p_name].mean(axis=0)
        # 10-step rolling average CTR.
        kernel = np.ones(10) / 10.0
        rolling = np.convolve(np.pad(mean_ctr, (9, 0), mode="edge"), kernel, mode="valid")
        policies_out[p_name] = {
            "final_cumulative_regret": float(cum_regret[-1]),
            "mean_ctr": float(mean_ctr.mean()),
            "final_10step_ctr": float(rolling[-1]),
            "cum_regret_curve": [round(float(x), 4) for x in cum_regret],
            "rolling_ctr_curve": [round(float(x), 4) for x in rolling],
        }
        print(
            f"[OnlineBandit] {p_name:30s} | "
            f"CumRegret={cum_regret[-1]:.3f} | MeanCTR={mean_ctr.mean():.4f}"
        )

    upd_arr = np.asarray(update_times_ms, dtype=np.float64)
    summary = {
        "domain": domain,
        "num_users": num_users,
        "num_steps": num_steps,
        "sherman_morrison_p50_ms": float(np.percentile(upd_arr, 50)),
        "sherman_morrison_p99_ms": float(np.percentile(upd_arr, 99)),
        "policies": policies_out,
    }
    (bench_dir / "online_bandit_eval.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    _plot_bandit_regret(summary, bench_dir / "online_bandit_regret.png")
    return summary


if __name__ == "__main__":
    run_online_bandit_simulation()
