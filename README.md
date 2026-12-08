# VectorPulse — Real-Time Multi-Domain Recommender & Live 2D UMAP Explorer

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch & ONNX](https://img.shields.io/badge/PyTorch_%2B_ONNX-cu128-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Sub--5ms_Serving-009688?style=flat-square&logo=fastapi&logoColor=white)
![FAISS & Qdrant](https://img.shields.io/badge/ANN-FAISS_%2F_Qdrant-2563EB?style=flat-square)
![React 18 + Deck.gl](https://img.shields.io/badge/Frontend-React_18_%2B_Deck.gl_WebGL2-141414?style=flat-square&logo=react&logoColor=white)
![Docker Compose](https://img.shields.io/badge/Docker-Full--Stack_Compose-2496ED?style=flat-square&logo=docker&logoColor=white)

A domain-agnostic, **sub-5ms server-side** (**<200ms end-to-end**) adaptive recommendation engine over **1,000,000+ items** without online model retraining — powered by **Two-Tower Neural Retrieval (InfoNCE + LogQ)**, **Dual ANN Vector Indexing (FAISS & Qdrant)**, **Online Contextual Bandit Re-ranking (LinUCB / Thompson Sampling)**, and a **60 FPS WebGL2 Live 2D UMAP Explorer**.

See [ARCHITECTURE.md](./ARCHITECTURE.md) for the complete system design, latency budgets, and multi-domain `DomainPack` specification.

---

## Demo

<!-- Paste your GitHub-hosted video URL below (drag & drop full-tour.mp4 into a GitHub Issue or README editor to generate a https://github.com/user-attachments/assets/... link, or link an unlisted/public YouTube demo) -->
> **4-Minute Full Walkthrough (`1920x1080 @ 60 FPS`):** *Upload `full-tour.mp4` via GitHub Issue/README drag-and-drop and paste the generated `https://github.com/user-attachments/assets/...` URL right here to render the embedded player.*

### Interactive Product Tour (VectorPulse UI)

1. **Cold-Start 1M WebGL2 Map (`Music 1M`):** Launch directly into **1,000,000 Spotify tracks** rendered smoothly at 60 FPS from a compact `8.58 MB` binary vertex buffer (`umap_points.bin`), complete with hover metadata inspection and topic cluster filters.
2. **Real-Time User Vector & Trajectory (`Like` / `Skip`):** Click **Like** or **Skip** on tracks in the feed or directly on map points — `user_tower.onnx` (`0.16 ms` P50) and `umap_projector.onnx` (`0.04 ms` P50) move the live user vector beacon across the 2D UMAP space, leaving a trajectory path while the Top-200 ANN halo and Top-20 feed adapt in **`~2–3 ms` server latency**.
3. **Bandit Exploration & Engine Controls:** Drag the **`Familiar ↔ Surprise me (α)`** slider to surface novel out-of-cluster discoveries (`EXPLORE` badges), toggle **LinUCB** vs. **Thompson Sampling** or **FAISS** vs. **Qdrant** inside Engine Settings, and inspect per-stage timings in the **Engine Telemetry** popover.
4. **Hot-Swappable Multi-Domain Switching:** Switch domains in the top pill bar to **`arXiv 100K`** or **`Movies 50K`** to watch the exact same serving engine adapt across research papers and cinema without code changes.

---

## System Architecture

```mermaid
flowchart LR
    U["User Interaction<br/>(Click / Like / Skip)"] --> API["FastAPI + Redis Session Store<br/>(Seen Set, Trajectory, A_inv & b)"]
    API --> SM["Sherman-Morrison Bandit Update<br/>(O(d²) Online Context Update)"]
    SM --> UT["user_tower.onnx<br/>(0.16 ms P50 CPU)"]
    UT --> UMAP["umap_projector.onnx<br/>(0.04 ms P50 → Live XY)"]
    UT --> ANN["1M Dual ANN Top-200<br/>FAISS IVF2048,SQ8 / Qdrant gRPC<br/>(1.12 ms P50)"]
    ANN --> BR["LinUCB / Thompson Re-rank<br/>(Top-200 → Top-20, 0.25 ms P50)"]
    BR --> HYD["SQLite Metadata Hydration<br/>(0.31 ms P50)"]
    UMAP --> UI["60 FPS Deck.gl WebGL2 UI<br/>(VectorPulse Feed + Live Map)"]
    HYD --> UI
```

---

## Key Features

- **Sub-5ms Real-Time Adaptation Without Retraining:** Every interaction updates the session's `user_tower.onnx` embedding over the trailing interaction window (`<= 20` events) and updates the contextual bandit's inverse covariance matrix in `O(d²)` via Sherman-Morrison (`0.011 ms` P50), keeping total server-side pipeline latency at **`2.08 ms` P50 / `2.75 ms` P99** on 1M items.
- **60 FPS WebGL2 1M-Point UMAP Explorer:** Streams pre-projected 2D coordinates and cluster IDs as a single binary `umap_points.bin` (`8.58 MB` for 1M items: 16B `"UMAP"` header + `float32[N,2]` + `uint8[N]`) into Deck.gl `ScatterplotLayer` / `PathLayer` GPU buffers, supporting smooth pan/zoom, debounced hover inspection, click-to-interact, topic cluster filtering, and live trajectory rendering.
- **Online Contextual Bandits (`LinUCB` & `Thompson Sampling`):** Scores Top-200 ANN candidates using a 16-dimensional contextual feature matrix (`build_context_matrix`) balancing ANN similarity, popularity priors, and cluster novelty; users control the exploit-vs-explore trade-off live via the `α` slider.
- **Dual ANN Retrieval Engine (`FAISS` & `Qdrant`):** Defaults to memory-mapped `FAISS IVF2048,SQ8` (`130.7 MB` for 1M 128-d vectors, `0.9820` Recall@100) with hot-switchable routing (`DualRetrieverRouter`) to **Qdrant** over gRPC using HNSW + INT8 scalar quantization and payload category filtering.
- **Pluggable Multi-Domain `DomainPack` & Telemetry HUD:** Any catalog compiles into a standardized directory bundle (`manifest.json`, `item_embeddings.f32`, `metadata.sqlite`, `faiss.index`, `umap_points.bin`, `user_tower.onnx`, `umap_projector.onnx`). The UI exposes full per-stage server latency (`user_tower_ms`, `umap_ms`, `ann_ms`, `bandit_ms`, `hydration_ms`, `store_ms`) alongside Prometheus `/api/v1/metrics`.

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

### 2. Online Contextual Bandit Exploration (`250` Cold-Start Users × `80` Steps)

Simulated sequential interaction benchmark comparing policies (`ml/eval/online_bandit_eval.py`, Sherman-Morrison update P50 = `0.011 ms`, P99 = `0.025 ms`):

| Policy | Final Cumulative Regret | Mean Online CTR |
| :--- | :---: | :---: |
| Greedy (`α = 0.0`) | `7.864` | `0.8075` |
| ε-Greedy (`ε = 0.15`) | `7.858` | `0.8133` |
| **LinUCB (`α = 0.6`)** | **`7.155`** | **`0.8186`** |
| Thompson Sampling (`α = 0.6`) | `10.186` | `0.7758` |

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
- `bandit_ms` (LinUCB 200 → 20): `P50 = 0.25 ms` | `P99 = 0.43 ms`
- `hydration_ms` (SQLite Top-20): `P50 = 0.31 ms` | `P99 = 0.72 ms`
- **Total Server Pipeline:** **`P50 = 2.08 ms` | `P99 = 2.75 ms`**

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status, loaded/ready domains, active session store, and retriever health. |
| `GET` | `/api/v1/domains` | List compiled `DomainPack` catalogs with item counts, clusters, and Qdrant readiness. |
| `GET` | `/api/v1/domains/{domain}/umap.bin` | Stream compact binary UMAP buffer (`"UMAP"` 16B header + `float32[N,2]` + `uint8[N]`). |
| `POST` | `/api/v1/session/init` | Initialize a session, compute cold-start bandit contexts, and return Top-20 items. |
| `POST` | `/api/v1/interact` | Apply Sherman-Morrison bandit update, run ONNX User Tower + UMAP + ANN + re-rank. |
| `POST` | `/api/v1/rerank` | Re-rank or category-filter the current session (`α`, `linucb`/`thompson`, `faiss`/`qdrant`) without logging an event. |
| `GET` | `/api/v1/item/{domain}/{item_id}` | Hydrate full item metadata and UMAP coordinates for map hover inspection. |
| `GET` | `/api/v1/metrics` | Prometheus text-format latency histograms and request counters (`RECSYS_STAGE_LATENCY_MS`). |

---

## Project Structure

```text
02-realtime-recommender-live-umap/
├── ARCHITECTURE.md            # System design, latency budgets & DomainPack spec
├── docker-compose.yml         # Redis + Qdrant + FastAPI (:8000) + React/Nginx (:3000)
├── pyproject.toml             # Python 3.12 dependencies (CUDA 12.8 PyTorch, FAISS, ONNX)
├── artifacts/
│   ├── benchmarks/            # Saved evaluation JSON reports & PNG plots
│   └── domains/               # Compiled DomainPack bundles (ignored binaries, manifest tracked)
├── backend/
│   ├── Dockerfile
│   ├── app/
│   │   ├── api/               # FastAPI v1 routes & Pydantic schemas
│   │   ├── core/              # ONNX engine, FAISS/Qdrant dual router, LinUCB/Thompson bandit, metrics
│   │   └── store/             # DomainRegistry (SQLite + mmap) & Redis/in-memory session store
│   └── tests/                 # API, ML pipeline, and health check unit/integration tests
├── ml/
│   ├── adapters/              # Dataset adapters (music_1m, arxiv_papers, movies)
│   ├── eval/                  # Offline full-catalog eval & online bandit regret simulations
│   ├── indexing/              # FAISS & Qdrant index builders
│   ├── models/                # Text encoding, Two-Tower (InfoNCE + LogQ), Parametric UMAP
│   └── run_pipeline.py        # End-to-end DomainPack compiler CLI
├── benchmarks/
│   ├── ann_benchmark.py       # 1M-vector FAISS FlatIP / IVF-SQ8 / IVF-PQ32 / HNSW32 sweep
│   └── locustfile.py          # HTTP load test profile
└── frontend/                  # VectorPulse WebGL2 UI (React 18 + TypeScript + Deck.gl + Tailwind)
```

---

## Tech Stack

- **ML & Offline Indexing:** PyTorch (`cu128` BF16), In-Batch InfoNCE + LogQ Correction, Parametric UMAP, ONNX Runtime, Polars
- **Serving & Feature Store:** FastAPI, Redis (session vector, seen set, trajectory, bandit state), SQLite metadata hydration
- **Dual Vector Engine:** Qdrant (gRPC, HNSW + INT8 Scalar Quantization) & FAISS (`FlatIP`, `IVF2048,SQ8`, `IVF2048,PQ32`, `HNSW32`)
- **Frontend:** React 18, TypeScript, Deck.gl WebGL2 (binary `umap_points.bin` VBOs), Tailwind CSS
- **Observability & Benchmarking:** Prometheus metrics (`/api/v1/metrics`), Locust load testing

---

## Quickstart & Reproduction

> [!IMPORTANT]
> Heavy compiled binary artifacts (`*.f32`, `*.index`, `*.bin`, `*.sqlite`, `*.onnx`) and raw datasets are excluded via `.gitignore`. Before launching the server on a fresh clone, compile at least one `DomainPack` (starting with `movies` 50K is fastest):
>
> ```bash
> uv sync --extra ml --extra dev
> uv run python -m ml.run_pipeline --domain movies --stage all
> ```

### Option A: One-Command Full-Stack Docker Compose

```bash
# Starts Redis + Qdrant + FastAPI Backend (:8000) + React/Nginx Frontend (:3000)
docker compose up --build -d
```

Open **`http://localhost:3000`** once all containers report healthy (API docs at `http://localhost:8000/docs`).  
*(Optional: populate Qdrant collections after starting containers via `uv run python -m ml.run_pipeline --domain music_1m --stage qdrant`.)*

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

### Compiling Additional Domains & Running Benchmarks

```bash
# Compile remaining DomainPacks end-to-end (music_1m | arxiv_papers | movies)
uv run python -m ml.run_pipeline --domain arxiv_papers --stage all
uv run python -m ml.run_pipeline --domain music_1m --stage all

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
