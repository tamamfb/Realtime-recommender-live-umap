# Interactive Real-Time Recommender & Live UMAP Vector Explorer

A domain-agnostic, sub-5ms server-side (**<200ms end-to-end**) adaptive recommendation engine over **1,000,000+ items** powered by **Two-Tower Neural Retrieval (InfoNCE + LogQ)**, **Dual ANN Vector Indexing (Qdrant & FAISS)**, **Online Contextual Bandit Re-ranking (LinUCB / Thompson Sampling)**, and a **60 FPS WebGL2 Live 2D UMAP Explorer**.

See [ARCHITECTURE.md](./ARCHITECTURE.md) for the complete system design, latency budgets, and multi-domain `DomainPack` specification.

---

## Compiled Multi-Domain Catalogs

One unified serving engine powers three distinct domains hot-loaded via `DomainPack` bundles:

| Domain ID | Dataset Source | Items | Clusters | FAISS P99 Latency |
| :--- | :--- | :---: | :---: | :---: |
| `music_1m` | Spotify Million Playlist Dataset + Tracks | **1,000,000** | 12 | `2.02 ms` (`IVF2048,SQ8`) |
| `arxiv_papers` | ML arXiv Research Papers (`CShorten/ML-ArXiv-Papers`) | **100,000** | 10 | `0.24 ms` (`IVF2048,SQ8`) |
| `movies` | TMDB Movies (`ada-datadruids/full_tmdb_movies_dataset`) | **50,000** | 10 | `0.63 ms` (`FlatIP`) |

---

## Benchmark Results (Measured on `music_1m` — 1,000,000 Items)

### 1. Offline Full-Catalog Retrieval (`2,000` Held-Out Real Playlists)

Evaluated over the complete **1,000,000-track** corpus (`ml/eval/offline_eval.py`):

| Method | Recall@10 | Recall@50 | NDCG@10 | MRR@10 | Tail Ratio@10 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Popularity Baseline | `0.0065` | `0.0200` | `0.0038` | `0.0030` | `0.0000` |
| Zero-Shot Text Cosine (`MiniLM`) | `0.0200` | `0.0380` | `0.0115` | `0.0090` | `0.5864` |
| Two-Tower (`InfoNCE`, no LogQ) | `0.0365` | `0.0875` | `0.0177` | `0.0120` | `0.2908` |
| **Two-Tower (`InfoNCE + LogQ`)** | **`0.0685`** | **`0.1640`** | **`0.0383`** | **`0.0293`** | `0.1489` |

![Offline Retrieval Benchmark](artifacts/benchmarks/offline_ndcg_comparison.png)

### 2. Online Contextual Bandit Exploration (`250` Cold-Start Users $\times$ `80` Steps)

Simulated sequential interaction benchmark comparing policies (`ml/eval/online_bandit_eval.py`, `Sherman-Morrison` update P50 = `0.011 ms`, P99 = `0.025 ms`):

| Policy | Final Cumulative Regret | Mean Online CTR |
| :--- | :---: | :---: |
| Greedy ($\alpha = 0.0$) | `7.864` | `0.8075` |
| $\varepsilon$-Greedy ($\varepsilon = 0.15$) | `7.858` | `0.8133` |
| **LinUCB ($\alpha = 0.6$)** | **`7.155`** | **`0.8186`** |
| Thompson Sampling ($\alpha = 0.6$) | `10.186` | `0.7758` |

![Online Bandit Regret](artifacts/benchmarks/online_bandit_regret.png)

### 3. 1,000,000-Vector ANN Index Trade-Offs (`128-d` L2-Normalized)

Measured on 250 Top-200 retrieval queries (`benchmarks/ann_benchmark.py`):

| Index Type | P50 (ms) | P99 (ms) | Single-Thread QPS | Recall@100 vs Flat | Index Size |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `FAISS FlatIP (Exact)` | `8.16` | `9.86` | `119.7` | `1.0000` | `488.3 MB` |
| **`FAISS IVF2048,SQ8`** *(Default)* | **`1.43`** | **`2.37`** | **`671.7`** | **`0.9820`** | **`130.7 MB`** |
| `FAISS IVF2048,PQ32` | `0.49` | `0.65` | `1915.4` | `0.7293` | `39.3 MB` |
| `FAISS HNSW32` | `0.19` | `0.24` | `4574.1` | `0.9478` | `747.8 MB` |

![1M ANN Benchmark](artifacts/benchmarks/ann_1m_latency_recall.png)

### 4. End-to-End FastAPI Serving Latency (50 Interactions on Live 1M Index)

- `user_tower.onnx` (CPU): `P50 = 0.16 ms` | `P99 = 0.40 ms`
- `umap_projector.onnx` (CPU): `P50 = 0.04 ms` | `P99 = 0.08 ms`
- `ann_ms` (1M FAISS Top-200): `P50 = 1.12 ms` | `P99 = 1.32 ms`
- `bandit_ms` (LinUCB 200 $\to$ 20): `P50 = 0.25 ms` | `P99 = 0.43 ms`
- `hydration_ms` (SQLite Top-20): `P50 = 0.31 ms` | `P99 = 0.72 ms`
- **Total Server Pipeline:** **`P50 = 2.08 ms` | `P99 = 2.75 ms`**

---

## Tech Stack

- **ML & Offline Indexing:** PyTorch (`cu128` BF16), In-Batch InfoNCE + LogQ Correction, Parametric UMAP, ONNX Runtime, Polars
- **Serving & Feature Store:** FastAPI, Redis (session vector, seen set, trajectory, bandit state), SQLite metadata hydration
- **Dual Vector Engine:** Qdrant (gRPC, HNSW + INT8 Scalar Quantization) & FAISS (`FlatIP`, `IVF2048,SQ8`, `IVF2048,PQ32`, `HNSW32`)
- **Frontend:** React 18, TypeScript, Deck.gl WebGL2 (binary `umap_points.bin` VBOs), Tailwind CSS
- **Observability & Benchmarking:** Prometheus metrics (`/api/v1/metrics`), Locust load testing

---

## Quickstart

### Option A: One-Command Full-Stack Docker Compose

```bash
# Starts Redis + Qdrant + FastAPI Backend (:8000) + React/Nginx Frontend (:3000)
docker compose up --build -d
```

Open **`http://localhost:3000`** once all containers report healthy. *(Optional: populate Qdrant collections with `uv run python -m ml.run_pipeline --domain music_1m --stage qdrant`.)*

### Option B: Local Dev Mode

```bash
# 1. Copy environment variables
cp .env.example .env

# 2. Install Python dependencies (CUDA 12.8 PyTorch + dev tools)
uv sync --extra ml --extra dev

# 3. Run Backend API (http://127.0.0.1:8000) — falls back cleanly to FAISS + in-memory store
uv run uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# 4. Run Interactive WebGL2 Frontend (http://localhost:5173)
cd frontend && npm install && npm run dev
```

---

## 30-Second LinkedIn Demo Script

1. **0:00–0:05:** Open the split-screen WebGL2 app directly on **`Music (1M Spotify Tracks)`** (1,000,000 points rendered smoothly at 60 FPS; HUD shows `1,000,000 items`).
2. **0:05–0:15:** Click **Like** on 3 tracks from one genre (e.g., *Hip-Hop* or *Electronic*) — show the white **Live User Vector** beacon gliding across the UMAP space, leaving a trajectory path while the Top-200 cyan ANN halo and Top-20 feed shift in **`~2–3 ms` server latency**.
3. **0:15–0:22:** Drag the **Exploration Slider ($\alpha$)** from `0.0` to `1.4` — watch amber **`EXPLORE`** badges surface novel out-of-cluster discoveries via LinUCB uncertainty bonuses.
4. **0:22–0:30:** Switch the **Domain Switcher** dropdown to **`arXiv ML Papers (100K)`** and **`Movies & Cinema (50K TMDB)`** to prove the exact same serving engine generalizes across domains.

### Compiling Additional Domains & Running Benchmarks

```bash
# Compile any DomainPack end-to-end (music_1m | movies | arxiv_papers)
uv run python -m ml.run_pipeline --domain movies --stage all
uv run python -m ml.run_pipeline --domain arxiv_papers --stage all

# Reproduce all benchmarks & PNG charts
uv run python -m ml.eval.offline_eval
uv run python -m ml.eval.online_bandit_eval
uv run python -m benchmarks.ann_benchmark

# Run Locust load test (with backend running on :8000)
uv run locust -f benchmarks/locustfile.py --host http://127.0.0.1:8000

# Run tests & linter
uv run ruff check .
uv run pytest -v
```
