# System Architecture: Multi-Domain Real-Time Recommender & Live UMAP Vector Explorer

> **Project ID:** `#1` (Track 1 — Big Tech & Fintech)  
> **Core Value Proposition:** Session-based, sub-200ms end-to-end adaptive recommendation engine over **1,000,000 items** combining **Two-Tower Neural Retrieval**, **Dual ANN Vector Indexing (Qdrant + FAISS)**, **Online Contextual Bandit Re-ranking (LinUCB / Thompson Sampling)**, and a **60 FPS WebGL2 Live 2D UMAP Explorer**—architected as a **domain-agnostic engine** supporting **Music**, **Movies/Books**, and **Scientific Papers (arXiv)** via pluggable `DomainPack` bundles.

---

## 1. System Overview & Target SLAs

Conventional batch collaborative filtering takes hours to reflect new user intent and suffers from cold-start latency and filter bubbles. This system updates the user's latent preference vector and re-ranks candidates **in-session without model retraining**:

| Metric / Capability | Target SLA | Architectural Mechanism |
| :--- | :--- | :--- |
| **End-to-End Interaction Update** | `< 200 ms` (client-to-client) | Async FastAPI + Redis state + CPU ONNX Runtime |
| **ANN Retrieval Latency (1M Items)** | `< 25 ms` P99 (Top-200) | Dual backend: Qdrant (HNSW + INT8 SQ) & FAISS (IVF-SQ8 / HNSW) |
| **User Embedding Inference** | `< 5 ms` P99 (CPU) | Exported `user_tower.onnx` (no GPU needed in serving) |
| **Live 2D UMAP Projection** | `< 1 ms` P99 (CPU) | Parametric UMAP MLP (`umap_projector.onnx`) |
| **Contextual Bandit Update** | `< 0.5 ms` P99 | `O(d^2)` Sherman-Morrison rank-1 inverse covariance update |
| **1M-Point Map Rendering** | `60 FPS` | Binary columnar `umap_points.bin` loaded into Deck.gl WebGL2 buffers |
| **Offline Quality Benchmark** | Beats baselines on `NDCG@10` & `Recall@50` | Temporal split evaluation (InfoNCE + LogQ correction) |
| **Online Exploration Benchmark** | Lowest cumulative regret | Simulated oracle evaluation comparing Greedy vs ε-Greedy vs LinUCB vs TS |

---

## 2. High-Level Architecture Diagram

```mermaid
flowchart TB
    subgraph Offline["1. Offline Training & Indexing Plane (Local RTX 5070 Ti 12GB)"]
        RAW["Raw Domain Datasets (Music 1M / Books & Movies / arXiv)"] --> ADAPTER["DatasetAdapter -> Canonical Item & Interaction Parquet"]
        ADAPTER --> EMB["Text Encoder (all-MiniLM-L6-v2) + Metadata Features"]
        EMB --> TT["Two-Tower PyTorch Training (BF16, In-Batch InfoNCE + LogQ)"]
        TT --> IT["Item Tower -> Encode 1M Items (128-d L2-norm)"]
        TT --> UT["User/Session Tower -> Export user_tower.onnx"]
        IT --> ANN_BUILD["Build Vector Indexes: Qdrant Collection + FAISS Index"]
        IT --> PUMAP["Fit UMAP 2D -> Train Parametric UMAP MLP -> umap_projector.onnx"]
        PUMAP --> BIN["Export umap_points.bin + meta.sqlite"]
    end

    subgraph Online["2. Online Real-Time Serving Plane (CPU / Docker Compose)"]
        GW["FastAPI Inference Gateway"]
        REDIS[("Redis Online Feature Store (Session Vec, Seen Set, Trajectory, Bandit State)")]
        ONNX_U["ONNX Runtime: user_tower.onnx (<5ms)"]
        ONNX_P["ONNX Runtime: umap_projector.onnx (<1ms)"]
        RET{"BaseVectorRetriever (1M Items, <25ms P99)"}
        QDRANT[("Qdrant (HNSW + INT8 SQ, Multi-Domain Collections)")]
        FAISS[("FAISS In-Process (IVF-SQ8 / HNSW / Flat Benchmark)")]
        BANDIT["Contextual Bandit Re-Ranker (LinUCB / Thompson Sampling)"]
        META[("Metadata Store (SQLite / Redis Cache)")]

        GW <--> REDIS
        GW --> ONNX_U
        ONNX_U --> ONNX_P
        ONNX_U --> RET
        RET --> QDRANT
        RET --> FAISS
        RET --> BANDIT
        BANDIT --> META
    end

    subgraph Frontend["3. Interactive WebGL2 Frontend Plane (React + Deck.gl)"]
        UI_SW["Domain Switcher (Music / Movies & Books / arXiv) + Alpha Explore Slider"]
        UI_FEED["Left Pane: Top-20 Ranked Cards (Click / Like / Skip + Exploit/Explore Badges)"]
        UI_MAP["Right Pane: Deck.gl WebGL2 1M-Point UMAP + Candidate Glow + User Trajectory"]
        UI_HUD["Live Latency Telemetry HUD (User Vec, ANN P99, Bandit, Total ms)"]

        UI_SW --> GW
        UI_FEED --> GW
        GW --> UI_FEED
        GW --> UI_MAP
        GW --> UI_HUD
    end
```

---

## 3. Multi-Domain Pluggable Design (`DomainPack`)

To prove the engine generalizes across industries (Streaming Audio, E-Commerce/Media, Knowledge/Research) without duplicating serving code, **domain-specific logic is isolated into offline adapters**, while the online serving layer operates strictly on a **Canonical Schema** and self-contained **`DomainPack` artifacts**.

### 3.1 Canonical Item Schema
Every domain adapter normalizes raw records into a unified `items.parquet` schema:

| Column | Type | Description |
| :--- | :--- | :--- |
| `item_id` | `uint32` | Dense contiguous integer ID `0 .. N-1` (aligned across FAISS, Qdrant, UMAP binary, and SQLite) |
| `external_id` | `string` | Original source ID (e.g., Spotify URI, ISBN/TMDB ID, arXiv ID) |
| `title` | `string` | Display title |
| `subtitle` | `string` | Artist / Author / Year & Venue |
| `primary_category` | `string` | Top-level cluster/genre (mapped to `cluster_id: uint8` for UMAP coloring & filtering) |
| `tags` | `list[string]` | Sub-genres, keywords, or subject codes |
| `text_blob` | `string` | Concatenated title + description/abstract/tags used for pretrained semantic embedding |
| `numeric_features` | `float32[K]` | Standardized domain-specific numeric signals (padded/projected to fixed `K=8` in the canonical table) |
| `popularity_score` | `float32` | Normalized log-popularity `[0, 1]` used for LogQ debiasing and Bandit context |

### 3.2 `DomainPack` Bundle Layout
Each compiled domain lives under `artifacts/domains/<domain_id>/` and is hot-loaded by FastAPI at startup (or on demand):

```text
artifacts/domains/<domain_id>/
├── manifest.json            # Domain metadata, cluster palette, feature dim, metric baselines
├── user_tower.onnx          # Domain-trained User/Session Tower (<5ms CPU inference)
├── umap_projector.onnx      # Domain-trained Parametric UMAP MLP (128-d -> 2-d in <1ms)
├── item_embeddings.f32      # Memory-mapped 1M x 128 float32 matrix (512 MB) for fast cosine context ops
├── faiss.index              # Pre-built FAISS index (IVF4096,SQ8 or HNSW32)
├── umap_points.bin          # Columnar binary buffer for WebGL2 ScatterplotLayer (~9 MB raw)
└── metadata.sqlite          # Indexed item metadata for <2ms Top-20 hydration
```

### 3.3 Phased Domain Rollout
1. **Domain 1 (Flagship — Build End-to-End First): `music_1m` (Spotify 1M Tracks / MPD)**
   - **Why first:** 1M+ real tracks, rich audio features (`danceability`, `energy`, `valence`, `tempo`), playlist co-occurrence interactions, and intuitive UMAP clusters (Lo-Fi, Classical, Metal, Hip-Hop, EDM) that make 30-second LinkedIn demos immediately understandable.
2. **Domain 2: `books_movies` (Amazon Books / MovieLens + TMDB Metadata)**
   - **Why:** High-signal metadata text (synopses, reviews, genres) demonstrating cross-media personalization and category filtering.
3. **Domain 3: `arxiv_papers` (arXiv / Semantic Scholar 1M+ Abstracts)**
   - **Why:** Showcases technical/enterprise knowledge discovery across CS, Physics, Math, and Quantitative Biology clusters.

---

## 4. Offline ML & Indexing Pipeline

### 4.1 Hardware & Training Environment (`RTX 5070 Ti Laptop — 12 GB VRAM`)
- **GPU Architecture:** NVIDIA Blackwell (`sm_120`), 12 GB GDDR7 VRAM.
- **Runtime Stack:** PyTorch `>= 2.7` compiled with CUDA `12.8` (`cu128`), `torch.amp.autocast(dtype=torch.bfloat16)` for high-throughput training.
- **Why 12 GB VRAM is more than sufficient:**
  - Pre-encoding 1M item `text_blob` strings with `all-MiniLM-L6-v2` (384-d) at `batch_size=1024` in FP16/BF16 uses `< 2.5 GB` VRAM and completes in minutes.
  - Training the Two-Tower MLP/GRU on cached embeddings with `batch_size=2048` (large batch = 2,047 in-batch negatives per sample) uses `< 3 GB` VRAM, leaving ample headroom while running at peak Tensor Core throughput.

### 4.2 Two-Tower Neural Retrieval Architecture
Both towers output L2-normalized vectors in a shared $\mathbb{R}^{128}$ space so inner product equals cosine similarity:

- **Item Tower $g_{\theta}(x_i) \to \mathbf{v}_i \in \mathbb{R}^{128}$:**
  - Inputs: Frozen/fine-tuned `384-d` text embedding + learned `32-d` primary category embedding + `8-d` standardized numeric features.
  - Network: Concatenation $\to$ Linear($424 \to 256$) $\to$ LayerNorm $\to$ GELU $\to$ Dropout(0.1) $\to$ Linear($256 \to 128$) $\to$ L2-Normalize.
- **User / Session Tower $f_{\phi}(S_t) \to \mathbf{u}_t \in \mathbb{R}^{128}$:**
  - Inputs: Last $N \le 20$ session item embeddings $\{\mathbf{v}_{i_1}, \dots, \mathbf{v}_{i_N}\}$, action type embeddings (`like=+1.5`, `click=+1.0`, `skip=-0.5`), and continuous relative time-decay positional encoding.
  - Network: Exponentially recency-weighted attention pooling (plus fallback zero-state cold-start blending) $\to$ 2-layer residual MLP $\to$ L2-Normalize.
  - **Fast Inference Fallback / Online Blending:** When a user interacts, `user_tower.onnx` runs in `< 5 ms` on CPU over the latest 20 session items from Redis, producing an updated $\mathbf{u}_t$ without retraining.
- **Training Objective — In-Batch InfoNCE with LogQ Popularity Correction:**
  $$\mathcal{L} = -\frac{1}{B} \sum_{j=1}^{B} \log \frac{\exp\left(\frac{\mathbf{u}_j^\top \mathbf{v}_j}{\tau} - \log p_j\right)}{\sum_{k=1}^{B} \exp\left(\frac{\mathbf{u}_j^\top \mathbf{v}_k}{\tau} - \log p_k\right)}$$
  where $\tau = 0.07$ (learnable or fixed temperature) and $p_k$ is item sampling probability estimated via frequency/streaming count-min sketch. Subtracting $\log p_k$ eliminates popularity bias so niche items remain discoverable.

### 4.3 Parametric UMAP Projector (`<1ms` Live Coordinates)
Standard `umap.transform()` takes `100–300 ms` per query and requires retaining the full graph in memory. Instead:
1. Run UMAP offline (`n_neighbors=15`, `min_dist=0.1`, `metric="cosine"`) on the 1M item embeddings (or fit on a 200k stratified sample and transform the remaining 800k offline) to obtain canonical 2D coordinates $(x_i, y_i) \in [-1, 1]^2$.
2. Train a lightweight **Parametric UMAP MLP** $h_{\psi}: \mathbb{R}^{128} \to \mathbb{R}^2$ (3 layers: `128 -> 256 -> 128 -> 2`, GELU) using MSE + neighborhood distance-preservation loss against the offline UMAP coordinates.
3. Export to `umap_projector.onnx`. Projecting the live user vector $\mathbf{u}_t$ to `(x, y)` during serving takes **`< 1 ms`**.

---

## 5. Dual Vector Retrieval Layer: Qdrant vs. FAISS

To maximize both **production engineering credibility** and **low-level retrieval benchmarking**, the backend defines a strict `BaseVectorRetriever` interface and ships **both Qdrant and FAISS** selectable at runtime (`RETRIEVER_BACKEND=qdrant|faiss` or via query parameter for side-by-side comparison).

### 5.1 Interface Contract
```python
class BaseVectorRetriever(Protocol):
    async def search(
        self,
        domain: str,
        query_vector: np.ndarray,  # shape (128,), float32 L2-normalized
        top_k: int = 200,
        category_filter: str | None = None,
    ) -> list[RetrievedCandidate]: ...
```

### 5.2 Backend Comparison & Memory Budget (1,000,000 × 128-d `float32`)
Raw uncompressed size of 1M × 128 `float32` vectors = **512 MB**.

| Dimension | Qdrant (`HNSW + INT8 Scalar Quantization`) | FAISS (`IVF4096,SQ8` / `HNSW32`) |
| :--- | :--- | :--- |
| **Deployment Mode** | Dedicated microservice via Docker Compose (gRPC) | In-process C++ library inside FastAPI worker |
| **Approximate RAM (1M vecs)** | ~130–200 MB quantized vectors + HNSW graph (~400 MB total) | ~135 MB (`IVF4096,SQ8`) to ~380 MB (`HNSW32`) |
| **Filtered Retrieval** | Native payload indexing (e.g., filter by `primary_category`) during HNSW traversal | Post-filtering (over-fetch `top_k * 3` then filter) |
| **Multi-Domain Isolation** | Native named collections per domain (`music_1m`, `books_movies`, `arxiv_papers`) | Separate `faiss.Index` instances per domain |
| **Expected P99 Latency (1M)** | `8 – 20 ms` | `3 – 12 ms` |
| **Primary Showcase Value** | Cloud-native microservice architecture, gRPC, filtered ANN search | Ultra-low-latency systems depth, exact vs. IVF-PQ vs. HNSW trade-off benchmarks |

---

## 6. Online Feature Store (Redis)

The demo requires **zero login**: each browser tab receives a cryptographically random `session_id` (UUIDv4) backed by Redis keys with a sliding **2-hour TTL (`7200s`)** so public traffic cannot exhaust memory.

| Redis Key Pattern | Data Type | Payload / Size | Purpose |
| :--- | :--- | :--- | :--- |
| `sess:{dom}:{sid}:events` | `List` (LPUSH + LTRIM 0..49) | JSON `{item_id, action, ts}` | Latest 50 interactions for `user_tower.onnx` (top 20 fed to model) |
| `sess:{dom}:{sid}:vec` | `String` (Binary) | `512 bytes` (`float32[128]`) | Current L2-normalized user interest vector |
| `sess:{dom}:{sid}:traj` | `List` (RPUSH + LTRIM -50..-1) | JSON `{x, y, step, item_id, action}` | Ordered 2D UMAP coordinates for rendering user path in WebGL2 |
| `sess:{dom}:{sid}:seen` | `Set` | `item_id` strings | O(1) deduplication so clicked/skipped items are never repeated |
| `bandit:{dom}:{sid}:state` | `Hash` (Binary) | `A_inv` (`16x16` float32 = 1 KB), `b` (`16` float32 = 64 B), `n_updates` | Per-session Contextual Bandit state (initialized from global prior) |

---

## 7. Contextual Bandit Re-Ranker (Explore vs. Exploit)

ANN retrieval returns `Top-200` relevant candidates; the Contextual Bandit re-ranks them to `Top-20` to balance **immediate relevance** against **information gain**.

### 7.1 Compact Context Vector ($\mathbf{x}_{u,i} \in \mathbb{R}^{16}$)
Constructed in vectorized NumPy in `< 1 ms` for all 200 candidates simultaneously:
1. `cos(u_t, v_i)` — primary Two-Tower alignment score
2. `cos(v_last_pos, v_i)` — similarity to most recent positive click/like
3. `max_cos_seen` & `mean_cos_seen` — novelty relative to recent session history (anti-redundancy)
4. `popularity_norm` — normalized item popularity
5. `category_match` — binary indicator matching recent dominant category
6. `category_entropy_bonus` — diversity signal for underrepresented clusters in session
7. Non-linear interaction / quadratic bias terms (`16` features total, including bias `1.0`).

### 7.2 LinUCB Scoring & Online Update
$$\text{Score}(u, i) = \underbrace{\hat{\theta}^\top \mathbf{x}_{u,i}}_{\text{Exploit Score}} + \underbrace{\alpha \sqrt{\mathbf{x}_{u,i}^\top A^{-1} \mathbf{x}_{u,i}}}_{\text{Explore Bonus}}$$
where $\hat{\theta} = A^{-1} b$ and $\alpha \in [0.0, 2.0]$ is controlled live via the **UI Exploration Slider**.

- **Explainability Tag:** Any item in the Top-20 whose rank improved significantly due to the uncertainty term $\alpha \sqrt{\mathbf{x}^\top A^{-1} \mathbf{x}}$ (or where `explore_bonus > 0.25 * total_score`) is tagged `"explore"` instead of `"exploit"` in the API response and highlighted visually in the UI.
- **Thompson Sampling Mode (Alternative):** Samples $\tilde{\theta} \sim \mathcal{N}(\hat{\theta}, \nu^2 A^{-1})$ for stochastic exploration (available as a toggle and in the Regret Benchmark).
- **Rank-1 Sherman-Morrison Update (`< 0.2 ms`):** On feedback reward $r \in \{+1.0 \text{ (like)}, +0.7 \text{ (click)}, 0.0 \text{ (skip)}\}$ for context vector $\mathbf{x}$:
  $$A_{\text{new}}^{-1} = A^{-1} - \frac{(A^{-1}\mathbf{x})(A^{-1}\mathbf{x})^\top}{1 + \mathbf{x}^\top A^{-1}\mathbf{x}}, \qquad b_{\text{new}} = b + r \mathbf{x}$$

---

## 8. REST API Contract & P99 Latency Budget

### 8.1 Endpoints
- `GET /api/v1/domains` — Lists loaded domains (`music_1m`, `books_movies`, `arxiv_papers`), item counts, cluster color legend, and UMAP binary asset URLs.
- `POST /api/v1/session/init` — Creates an anonymous `session_id`, returns initial cold-start Top-20 recommendations + starting `(x, y)` center.
- `POST /api/v1/interact` — Ingests `{domain, session_id, item_id, action: "click"|"like"|"skip", alpha, retriever_backend, bandit_mode}`. Updates Redis, Bandit, User Vector, UMAP `(x, y)`, runs ANN Top-200 + Bandit Re-rank, and returns:
  - `recommendations`: Top-20 hydrated items (`item_id`, `title`, `subtitle`, `category`, `score`, `exploit_score`, `explore_bonus`, `badge: "exploit" | "explore"`, `umap_xy`)
  - `candidates_xy`: Top-200 `(x, y)` points for map glow
  - `user_state`: `{umap_xy, trajectory}`
  - `telemetry`: `{redis_ms, user_tower_ms, umap_ms, ann_ms, bandit_ms, hydration_ms, total_ms, retriever_backend}`
- `GET /api/v1/metrics` — Prometheus-compatible metrics endpoint (request rate, P50/P95/P99 latency histograms per stage).

### 8.2 Server-Side Latency Budget (Target `< 50 ms` Server P99, `< 200 ms` E2E)

| Pipeline Stage | Budget (P99) | Notes |
| :--- | :---: | :--- |
| 1. Request validation + Redis pipeline read | `~3–5 ms` | Single pipelined Redis round-trip |
| 2. `user_tower.onnx` CPU inference | `~3–5 ms` | `onnxruntime` IntraOp tuned, batch=1 |
| 3. `umap_projector.onnx` CPU inference | `< 1 ms` | 3-layer small MLP |
| 4. ANN Top-200 Retrieval (1M vectors) | `8–20 ms` | FAISS `IVF-SQ8`/`HNSW` or Qdrant gRPC `INT8` |
| 5. Deduplication + LinUCB Re-rank (200 $\to$ 20) + Sherman-Morrison | `~2–3 ms` | Vectorized NumPy + mmap `item_embeddings.f32` |
| 6. Metadata hydration (SQLite/Redis) + JSON response | `~2–4 ms` | Single `WHERE item_id IN (...)` query |
| **Total Backend P99** | **`~20–38 ms`** | Leaves >160ms headroom for network + browser render within 200ms E2E |

---

## 9. Interactive WebGL2 Frontend (`React + TypeScript + Deck.gl`)

### 9.1 Binary Columnar Asset (`umap_points.bin`)
Sending 1,000,000 JSON objects (`~80 MB`) would freeze the browser. Instead, the frontend fetches a single static binary file (`~9 MB` raw, `~4.5 MB` gzipped/brotli, cached by browser) structured as tightly packed typed arrays:

```text
Header (16 bytes): magic ("UMAP") | version (uint32) | num_points (uint32) | num_clusters (uint32)
Body (N * 9 bytes, aligned or separate flat buffers):
  - positions: float32[2 * N]   -> 8 bytes/point (8.0 MB for 1M)
  - cluster_id: uint8[N]        -> 1 byte/point  (1.0 MB for 1M)
```
Deck.gl passes the `Float32Array` and `Uint8Array` directly into WebGL2 Vertex Buffer Objects (VBOs) with **zero JavaScript object allocation**.

### 9.2 Visualization Layer Stack
1. **`ScatterplotLayer` (Base Catalog):** Renders all 1,000,000 points colored by `cluster_id` with subtle opacity; supports hover tooltip (lazy lookup via `/api/v1/item/{id}` on debounced hover) and click-to-seed interaction directly on the map.
2. **`ScatterplotLayer` (Candidate Glow):** Highlights the **Top-200 ANN candidates** (soft cyan halo) and **Top-20 final recommendations** (bright emerald for `Exploit`, amber/gold for `Explore`).
3. **`PathLayer` + `ScatterplotLayer` (User Trajectory):** Draws the animated vector path as the user clicks across items (`click 1 -> click 2 -> click 3`), with a pulsing beacon at current `(x, y)`.
4. **Telemetry HUD & Controls:**
   - **Domain Switcher:** Instant toggle between `Music (1M)`, `Movies & Books`, and `arXiv Papers`.
   - **Exploration Slider ($\alpha$):** Live slider (`0.0` Pure Exploit $\leftrightarrow$ `1.5` High Exploration) + `LinUCB / Thompson Sampling` + `Qdrant / FAISS` toggle.
   - **Live Latency Waterfall:** Real-time readout (`Total: 24.3 ms | ANN: 11.8 ms | UserTower: 3.9 ms | UMAP: 0.4 ms`).

---

## 10. Evaluation & Benchmarking Suite (Portfolio Proof)

All benchmark scripts output reproducible JSON reports and publication-ready PNG/SVG charts saved under `artifacts/benchmarks/`:

1. **Offline Retrieval Quality (Temporal Holdout Split — Zero Leakage):**
   - Evaluates `Popularity Baseline` vs. `Zero-Shot Text Cosine` vs. `Two-Tower (InfoNCE)` vs. `Two-Tower (InfoNCE + LogQ)`.
   - Metrics: `Recall@10`, `Recall@50`, `NDCG@10`, `MRR@10`, and **Coverage / Tail-Item Ratio** (proving LogQ prevents popularity collapse).
2. **Online Exploration Regret Simulation:**
   - Simulates 1,000 unseen users with latent ground-truth preference vectors over 200 sequential interaction steps.
   - Plots **Cumulative Regret** and **Online CTR** curves comparing `Greedy (α=0)`, `ε-Greedy`, `LinUCB (α=0.5, 1.0)`, and `Thompson Sampling`.
3. **1-Million-Item ANN & Load Benchmark (Locust + Vector Bench):**
   - Compares `FAISS IndexFlatIP (Exact Baseline)` vs. `FAISS IVF4096,SQ8` vs. `FAISS HNSW32` vs. `Qdrant HNSW+INT8`.
   - Reports **P50 / P95 / P99 Latency**, **QPS (throughput)**, **Recall@100 vs. Exact Flat**, and **Resident RAM (MB)**.

---

## 11. Monorepo Directory Structure & Implementation Roadmap

```text
02-realtime-recommender-live-umap/
├── ARCHITECTURE.md
├── docker-compose.yml               # Redis + Qdrant + FastAPI Backend + React Frontend
├── Makefile / pyproject.toml        # Unified dev, test, train, benchmark commands
├── ml/
│   ├── adapters/                    # Domain adapters (music_1m.py, books_movies.py, arxiv.py)
│   ├── models/                      # Two-Tower PyTorch, InfoNCE+LogQ, Parametric UMAP, ONNX export
│   ├── indexing/                    # Build Qdrant collections, FAISS indexes, umap_points.bin, SQLite
│   └── eval/                        # Offline NDCG@10/Recall@50 + Online Bandit Regret simulator
├── backend/
│   ├── app/
│   │   ├── api/                     # FastAPI routes (/domains, /session/init, /interact, /metrics)
│   │   ├── core/                    # ONNX engine, BaseVectorRetriever (Qdrant/FAISS), LinUCB/TS
│   │   └── store/                   # Redis feature store + SQLite metadata hydration + DomainRegistry
│   └── tests/                       # Unit & integration tests (Sherman-Morrison, Redis, API contract)
├── frontend/
│   ├── src/
│   │   ├── components/              # FeedPane, UmapExplorer (Deck.gl), TelemetryHud, DomainSwitcher
│   │   ├── hooks/                   # Binary UMAP loader, session & interaction state
│   │   └── types/                   # Shared TypeScript API contracts
├── benchmarks/
│   ├── ann_benchmark.py             # 1M-item FAISS Flat vs IVF-SQ8 vs HNSW vs Qdrant
│   └── locustfile.py                # Concurrent load test verifying P99 <25ms retrieval
└── artifacts/                       # Compiled DomainPacks + benchmark plots for README
```

### Phased Build Plan
- **Phase 1 — Foundation & Infrastructure:** Scaffold monorepo, `docker-compose.yml` (Redis + Qdrant), verify Python + PyTorch CUDA 12.8 (`cu128`) on RTX 5070 Ti.
- **Phase 2 — Domain 1 (`music_1m`) Offline ML Pipeline:** Build `DatasetAdapter`, pre-encode 1M items on RTX 5070 Ti, train Two-Tower (InfoNCE + LogQ) + Parametric UMAP, export ONNX, build Qdrant + FAISS indexes + `umap_points.bin`.
- **Phase 3 — Real-Time Serving Backend:** Implement FastAPI, Redis store, ONNX runners, dual `QdrantRetriever` & `FAISSRetriever`, and `LinUCB`/`ThompsonSampling` re-ranker with full unit tests.
- **Phase 4 — Interactive WebGL2 Frontend:** Build React + Deck.gl 1M-point live UMAP explorer, Trajectory `PathLayer`, Exploit/Explore badges, $\alpha$ slider, and Latency HUD.
- **Phase 5 — Multi-Domain Expansion & Benchmarks:** Plug in `books_movies` and `arxiv_papers` `DomainPack`s; run offline NDCG, online Bandit Regret, and 1M-item Locust P99 benchmarks; generate plots for GitHub `README.md`.
- **Phase 6 — Polish & LinkedIn Launch:** 1-command `docker compose up` verification, architecture diagrams, and 30-second raw demo video recording.
