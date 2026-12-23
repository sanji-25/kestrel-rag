# Kestrel — Multimodal Semantic Search & Hybrid RAG Engine

Kestrel is a local-first, single-binary **Multimodal Semantic Search & Hybrid RAG Engine** written in **Rust** (`Axum 0.8` + `Tokio` + `Rayon` + `SQLite WAL / FTS5` + local ONNX inference via `fastembed`), paired with a **Python** model preparation and retrieval evaluation suite (`model_prep/`).

Zero external vector database containers required — embeddings, lexical indexes, and document metadata live cleanly inside a single SQLite database (`data/kestrel.db`).

> **Live Demo:** [https://kestrel-rag.cloud.run](https://kestrel-rag.cloud.run) *(Google Cloud Run Starter Tier — pre-indexed 8-file multimodal demo corpus using deterministic `MockEmbedder`; run locally via Docker or `make dev` for full ONNX `BGE-Small` + `CLIP-ViT-B-32` + `BGE-Reranker` inference and persistent disk.)*

## Architecture

```mermaid
flowchart LR
    FS["Local Files\n(.md .rs .py .ts .js .pdf .png/.jpg/.webp)"] --> Ingest["Parallel Walker + SHA-256 Diff\n(walkdir + rayon + notify)"]
    Ingest --> Chunker["Structure-Aware Chunker\n(Headings, Symbols, PDF Pages, Image Meta)"]
    Chunker --> Embed["Trait-Based ONNX Engine\n(BGE-Small 384-d + CLIP-ViT-B-32 512-d)"]
    Embed --> Store["SQLite (WAL)\nFTS5 BM25 + Binary f32 BLOBs"]

    Query["Query / Optional Image"] --> BM25["BM25 (FTS5)"]
    Query --> Dense["Dense Cosine (BGE-Small)"]
    Query --> CLIP["Cross-Modal Cosine (CLIP)"]
    Store --> BM25
    Store --> Dense
    Store --> CLIP
    BM25 --> RRF["Reciprocal Rank Fusion (k=60)"]
    Dense --> RRF
    CLIP --> RRF
    RRF --> Rerank["Cross-Encoder Reranker\n(BAAI/bge-reranker-base)"]
    Rerank --> API["Axum 0.8 REST + SSE API"]
    API --> UI["Kestrel Console UI\n(rust/static/)"]
    API --> LLM["Optional OpenAI-Compatible LLM\nor Offline Extractive Synthesis"]
```

## Repository Structure

```text
kestrel-rag/
├── Makefile
├── README.md
├── .gitignore
├── model_prep/
│   ├── requirements.txt
│   ├── export_onnx.py           # Exports + INT8-quantizes HF encoder to ONNX with parity check
│   ├── eval_retrieval.py        # Benchmarks Recall@5, MRR@5, nDCG@5 & p50/p95 latency
│   └── test_model_prep.py       # Python unit tests for metrics, parity helpers, & eval harness
└── rust/
    ├── Cargo.toml
    ├── src/
    │   ├── lib.rs               # Module exports for binary & integration tests
    │   ├── main.rs              # CLI/env config, startup validation, graceful shutdown
    │   ├── api.rs               # REST + SSE endpoints, path-traversal guards, strict 404 static serving
    │   ├── ingest.rs            # Parallel walker, SHA-256 content-hash diffing, debounced watcher
    │   ├── chunker.rs           # Markdown headings, code symbols, PDF pages, image metadata
    │   ├── embedder.rs          # Embedder trait: FastEmbedEngine (ONNX) + deterministic MockEmbedder
    │   ├── store.rs             # SQLite WAL + FTS5 BM25 triggers + compact LE f32 BLOB vectors
    │   ├── search.rs            # BM25 + Dense + CLIP -> RRF -> Cross-Encoder reranking
    │   └── rag.rs               # Citation-grounded prompt builder + SSE streaming LLM proxy
    └── static/
        ├── index.html           # Dark Kestrel Console UI
        ├── app.js               # Search, hybrid weights, citations, live watch status
        └── styles/
            ├── base.css
            └── console.css
```

## Quickstart

### 1. Run with Local ONNX Models (Default)

```bash
# Start server on http://127.0.0.1:8090 (models lazy-load on first ingest/query)
make dev

# Or eagerly download/warm models on startup:
cd rust && KESTREL_PRELOAD_MODELS=1 cargo run
```

### 2. Run Instantly Offline (Mock Embedder)

For CI, quick demos, or environments without Hugging Face model weights cached:

```bash
make dev EMBEDDER=mock
```

### 3. Release Build

```bash
make build
./rust/target/release/kestrel --port 8090 --db data/kestrel.db --static-dir rust/static
```

### 4. Streaming Grounded RAG with Ollama / Local LLM

By default, `POST /api/ask` works completely offline by streaming a deterministic extractive synthesis with inline citations and the exact prompt payload. To stream generative answers from an OpenAI-compatible server (e.g. Ollama):

```bash
LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=llama3.2 make dev
```

### 5. Single-Container Docker Deployment

The multi-stage [Dockerfile](Dockerfile) compiles the Rust binary once, runs as a non-root user (`kestrel`), persists SQLite WAL + ONNX model cache under `/data`, and copies `rust/static/` in the final layer so UI-only edits rebuild in seconds.

```bash
# Local Compose (binds 127.0.0.1:8090 by default with persistent kestrel_data volume)
docker compose up --build

# Lightweight offline demo (no ONNX model downloads)
KESTREL_EMBEDDER=mock docker compose up --build

# Standalone image build & run with a mounted host corpus (read-only)
docker build -t kestrel:local .
docker run --rm -p 127.0.0.1:8090:8090 \
  -v kestrel_data:/data \
  -v /path/to/docs:/corpus:ro \
  kestrel:local
```

**Cloud hosts (Fly.io, Railway, Render, VPS):**
- Mount a persistent volume at `/data` (holds `kestrel.db` and `models/` cache, `~1.8 GB` for real ONNX models).
- Size memory at **2–4 GB RAM** for `KESTREL_EMBEDDER=fastembed`, or **512 MB** for `KESTREL_EMBEDDER=mock`.
- **Optional API-key auth:** Set `KESTREL_API_KEY=<secret>` to protect all `/api/*` endpoints (except minimal liveness `/api/health`). CLI clients pass `Authorization: Bearer <key>` or `X-API-Key: <key>`; browsers unlock via `POST /api/auth/login` (`HttpOnly; SameSite=Strict` derived session cookie, `Secure` under HTTPS proxy).

## HTTP API Reference

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Status & liveness (returns redacted payload when `KESTREL_API_KEY` is enabled and unauthenticated; full stats, models, watcher, and LLM state when authorized) |
| `POST` | `/api/auth/login` | `{ "api_key": "..." }` → verifies `KESTREL_API_KEY` in constant time and sets derived `HttpOnly; SameSite=Strict` session cookie |
| `POST` | `/api/auth/logout` | Clears the session cookie |
| `POST` | `/api/ingest` | `{ "directory": "..." }` → incremental SHA-256 ingestion respecting built-in ignores and optional `.kestrelignore` globs (`added`, `updated`, `skipped`, `pruned`, `chunks_created`, `images_indexed`, `elapsed_ms`) |
| `POST` | `/api/ingest/stream` | SSE version of `/api/ingest` emitting `progress` (`phase`, `completed`, `total`, `message`), `done` (`IngestReport`), and `error` events |
| `POST` | `/api/watch` | `{ "directory": "..." }` → initial ingest + debounced recursive live watching (`notify`); supports multiple concurrent roots |
| `DELETE` | `/api/watch` | Stops all active watchers, or pass `?directory=...` to stop a single watched root while keeping others active |
| `POST` | `/api/search` | Hybrid retrieval with `modality` (`all\|text\|image`), `top_k`, `rerank`, `weights` (`bm25`, `dense`, `clip`), optional `image_path`, `path_prefix`, `extensions`, `max_per_file`, `mmr_lambda`, per-stage latency waterfall & per-channel scores |
| `POST` | `/api/ask` | SSE stream emitting `retrieval`, `prompt`, `token`..., and `done` events with grounded inline citations (`[1]`, `[2]`) and optional multi-turn `session_id` persistence & query contextualization |
| `GET` | `/api/file?path=...` | Safely serves indexed files/image thumbnails restricted strictly to canonicalized ingested root directories (`..` and symlink escapes return `403`, `25 MB` cap, `sandbox` CSP) |
| `GET` | `/api/files` | Corpus Explorer listing indexed files with chunk counts, size, short SHA-256, and `modality`/`ext`/`prefix`/`limit`/`offset` filters |
| `GET` | `/api/chunk/{id}` | Returns target chunk plus immediate previous and next sibling chunks from the same file |
| `GET` | `/api/analytics` | Modality/extension chunk breakdown plus total queries, zero-hit count, `p50`/`p95` latency, and recent query log |
| `GET` / `POST` | `/api/presets` | Lists or saves (upsert by name) reusable hybrid search filter/weight presets in SQLite |
| `DELETE` | `/api/presets/{id}` | Deletes a saved search preset |
| `GET` | `/api/sessions` | Lists persisted multi-turn RAG conversation threads |
| `GET` / `DELETE` | `/api/sessions/{id}` | Fetches full thread message history or deletes a thread |
| `GET` | `/api/sessions/{id}/export` | Downloads a thread as portable Markdown with numbered source citations |
| `DELETE` | `/api/index` | Stops watchers and clears SQLite file/chunk/FTS5 tables (preserves saved chat threads and presets) |

Missing static assets (`.css`, `.js`, `.woff2`, `/styles/*`) return true HTTP `404`.

## Testing & Evaluation

```bash
# Run both Rust and Python test suites (offline, zero model downloads)
make test

# Run individually
make test-rust
make test-python

# Benchmark Recall@5, MRR@5, nDCG@5, and p50/p95 latency against a running server
make eval

# Export & INT8-quantize BAAI/bge-small-en-v1.5 with FP32 vs INT8 cosine parity check
python3 model_prep/export_onnx.py \
  --model BAAI/bge-small-en-v1.5 \
  --output-dir model_prep/artifacts/bge-small-onnx
```

## Measured Benchmarks (CPU, Release Build)

Recorded on a 4-vCPU Linux box against the live `fastembed` ONNX backend (`BAAI/bge-small-en-v1.5`, `Qdrant/clip-ViT-B-32-text`, `Qdrant/clip-ViT-B-32-vision`, `BAAI/bge-reranker-base`; 10-file mixed corpus ingested in `675.2 ms`, `.fastembed_cache/` ≈ `1.8 GB`):

| Mode | Recall@5 | MRR@5 | nDCG@5 | p50 ms | p95 ms |
| :--- | :---: | :---: | :---: | :---: | :---: |
| BM25-only | `1.0000` | `1.0000` | `0.9920` | `0.47` | `0.64` |
| Dense-only | `1.0000` | `1.0000` | `1.0000` | `10.68` | `13.12` |
| Hybrid RRF | `1.0000` | `1.0000` | `1.0000` | `24.20` | `27.69` |
| Hybrid RRF + Rerank | `1.0000` | `1.0000` | `1.0000` | `785.40` | `819.22` |

- **CLIP text-to-image (`modality: "image"`)**: `"bright red square"` ranked `solid_crimson_square.png` #1 (`clip_score: 0.2897` vs `0.2437`, `12.54 ms`); `"deep blue square"` ranked `solid_blue_square.png` #1 (`clip_score: 0.2881` vs `0.2328`, `15.60 ms`).
- **Cross-encoder reranking lift**: on `"How are vectors stored in SQLite without external containers?"`, `BAAI/bge-reranker-base` promoted `store.rs:L1-L4` (`rrf_score: 0.0412` → `rerank_score: -1.237`) above `architecture.md:L6-L7` (`0.0424` → `-1.7224`) and `architecture.md:L3-L4` (`0.0416` → `-5.0765`).
- **Note**: `eval_retrieval.py`'s built-in 10-query corpus is compact (`8` text docs + `2` images); supply `--dataset` with a larger corpus for harder ranking differentiation.

### ONNX INT8 Quantization Parity (`model_prep/export_onnx.py`)

Tested on `BAAI/bge-small-en-v1.5` (CPUExecutionProvider, 5-sentence batch):

| Variant | Size | Reduction | Batch Latency | Mean Cosine Parity | Min Cosine Parity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| FP32 (`model_fp32.onnx`) | `126.88 MB` | — | `71.40 ms` | — | — |
| INT8 (`model_int8.onnx`) | `32.20 MB` | `74.6%` | `41.60 ms` (`1.72×`) | `0.972049` | `0.964984` |

## Security Notes

- **Canonicalized Root Containment**: `/api/file?path=...` and optional `image_path` queries in `/api/search` reject null bytes, `..` traversal components, outside-root absolute paths, and symlink escapes pointing outside indexed roots with HTTP `403`.
- **XSS-Safe UI Rendering**: Search snippets, citations, and streamed RAG tokens are HTML-escaped prior to adding `<mark>` query highlights or clickable `[N]` citation chips.
- **Zero External Databases**: No unauthenticated sidecar vector services exposed on the network; default bind host is `127.0.0.1:8090` (override with `HOST` / `PORT`).
