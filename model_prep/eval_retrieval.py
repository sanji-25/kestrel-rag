#!/usr/bin/env python3
"""Quantitative retrieval benchmark harness for Kestrel (/api/search).

Measures Recall@5, MRR@5, nDCG@5, and p50/p95 query latency across four modes:
  - BM25-only
  - Dense-only
  - Hybrid RRF
  - Hybrid RRF + Rerank

Run with --seed-corpus to materialize a compact multimodal benchmark corpus and
ingest it automatically before evaluating:
    python3 model_prep/eval_retrieval.py --base-url http://127.0.0.1:8090 --seed-corpus /tmp/kestrel_eval
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import requests  # type: ignore
except ImportError:  # pragma: no cover - stdlib fallback
    requests = None

# Default benchmark corpus files (relative path -> contents)
DEFAULT_CORPUS_FILES: Dict[str, str] = {
    "docs/architecture.md": (
        "# Architecture\n\n"
        "## Hybrid Retrieval Pipeline\n"
        "Kestrel executes three retrieval channels in parallel: BM25 lexical matching via SQLite FTS5, "
        "dense semantic vectors from BAAI/bge-small-en-v1.5 (384-d), and cross-modal CLIP-ViT-B-32 (512-d). "
        "Rankings are fused using Reciprocal Rank Fusion with k=60.\n\n"
        "## Zero-Container Deployment\n"
        "Everything ships as a single local Rust binary backed by SQLite in WAL mode with zero external vector databases.\n"
    ),
    "src/store.rs": (
        "/// SQLite WAL mode storage with compact little-endian f32 BLOB vector columns.\n"
        "pub fn f32_slice_to_bytes(vec: &[f32]) -> Vec<u8> {\n"
        "    vec.iter().flat_map(|v| v.to_le_bytes()).collect()\n"
        "}\n\n"
        "pub fn enable_wal_pragma() -> &'static str {\n"
        "    \"PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL;\"\n"
        "}\n"
    ),
    "src/security.rs": (
        "/// Canonicalize paths and reject dot-dot traversal or symlink escapes with HTTP 403.\n"
        "pub fn validate_path_in_roots(raw: &str, roots: &[String]) -> Result<(), String> {\n"
        "    if raw.contains(\"..\") { return Err(\"path traversal forbidden\".into()); }\n"
        "    Ok(())\n"
        "}\n"
    ),
    "src/watcher.rs": (
        "/// Debounced live filesystem watcher powered by notify-debouncer-mini.\n"
        "pub fn start_incremental_watch(directory: &str) {\n"
        "    // Computes SHA-256 content hashes to skip unchanged files and prune deleted paths.\n"
        "}\n"
    ),
    "src/rag.py": (
        "def build_grounded_prompt(query: str, passages: list[str]) -> str:\n"
        "    \"\"\"Attach numbered inline citations [1], [2] and stream Server-Sent Events (SSE).\"\"\"\n"
        "    return f\"Question: {query}\\nSources: {len(passages)}\"\n"
    ),
    "docs/quantization.md": (
        "# Model Preparation\n\n"
        "## INT8 Dynamic Quantization\n"
        "export_onnx.py exports Hugging Face encoders with dynamic batch and sequence axes, "
        "applies onnxruntime quantize_dynamic QInt8 weights, and verifies FP32 vs INT8 cosine similarity parity.\n"
    ),
    "src/rerank.ts": (
        "export function crossEncoderRerank(query: string, candidates: string[]): number[] {\n"
        "  // Re-scores top-N RRF text candidates using BAAI/bge-reranker-base.\n"
        "  return candidates.map(() => 0.5);\n"
        "}\n"
    ),
    "docs/pdf_extraction.md": (
        "# Document Chunking\n\n"
        "## Page-Level PDF Extraction\n"
        "PDF files are extracted page-by-page using lopdf so every citation preserves its exact page_number "
        "formatted as doc.pdf#p3.\n"
    ),
}

DEFAULT_QUERIES: List[Dict[str, object]] = [
    {
        "query": "f32_slice_to_bytes little-endian BLOB WAL",
        "relevant": ["src/store.rs"],
    },
    {
        "query": "how are vector embeddings persisted on disk without external database containers",
        "relevant": ["src/store.rs", "docs/architecture.md"],
    },
    {
        "query": "prevent symlink escapes and path traversal 403",
        "relevant": ["src/security.rs"],
    },
    {
        "query": "incremental SHA-256 live directory watcher debounce",
        "relevant": ["src/watcher.rs"],
    },
    {
        "query": "reciprocal rank fusion k=60 BM25 dense CLIP",
        "relevant": ["docs/architecture.md"],
    },
    {
        "query": "numbered inline citations SSE grounded prompt",
        "relevant": ["src/rag.py"],
    },
    {
        "query": "INT8 dynamic quantization FP32 cosine parity",
        "relevant": ["docs/quantization.md"],
    },
    {
        "query": "crossEncoderRerank BGE reranker top-N candidates",
        "relevant": ["src/rerank.ts"],
    },
    {
        "query": "lopdf page-by-page PDF page_number citation",
        "relevant": ["docs/pdf_extraction.md"],
    },
    {
        "query": "how does the engine handle modified and deleted files automatically",
        "relevant": ["src/watcher.rs"],
    },
]

MODES: List[Tuple[str, Dict[str, object]]] = [
    (
        "BM25-only",
        {"weights": {"bm25": 1.0, "dense": 0.0, "clip": 0.0}, "rerank": False},
    ),
    (
        "Dense-only",
        {"weights": {"bm25": 0.0, "dense": 1.0, "clip": 0.0}, "rerank": False},
    ),
    (
        "Hybrid RRF",
        {"weights": {"bm25": 1.0, "dense": 1.0, "clip": 0.6}, "rerank": False},
    ),
    (
        "Hybrid RRF + Rerank",
        {"weights": {"bm25": 1.0, "dense": 1.0, "clip": 0.6}, "rerank": True},
    ),
]


def _dedupe_files(file_paths: Sequence[str]) -> List[str]:
    seen = set()
    ordered: List[str] = []
    for p in file_paths:
        norm = p.replace("\\", "/")
        if norm not in seen:
            seen.add(norm)
            ordered.append(norm)
    return ordered


def _matches_relevant(retrieved_path: str, relevant_suffixes: Sequence[str]) -> bool:
    norm = retrieved_path.replace("\\", "/")
    return any(norm.endswith(rel.replace("\\", "/")) for rel in relevant_suffixes)


def recall_at_k(retrieved_paths: Sequence[str], relevant: Sequence[str], k: int = 5) -> float:
    if not relevant:
        return 0.0
    top = _dedupe_files(retrieved_paths)[:k]
    matched = sum(1 for rel in relevant if any(_matches_relevant(p, [rel]) for p in top))
    return matched / len(relevant)


def mrr_at_k(retrieved_paths: Sequence[str], relevant: Sequence[str], k: int = 5) -> float:
    top = _dedupe_files(retrieved_paths)[:k]
    for rank, path in enumerate(top, start=1):
        if _matches_relevant(path, relevant):
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_paths: Sequence[str], relevant: Sequence[str], k: int = 5) -> float:
    if not relevant:
        return 0.0
    top = _dedupe_files(retrieved_paths)[:k]
    dcg = 0.0
    used_rel = set()
    for rank, path in enumerate(top, start=1):
        hit = False
        for rel in relevant:
            if rel not in used_rel and _matches_relevant(path, [rel]):
                used_rel.add(rel)
                hit = True
                break
        if hit:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _post_json(url: str, payload: Dict[str, object], timeout: float = 30.0) -> Dict[str, object]:
    if requests is not None:
        resp = requests.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json()

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return json.loads(resp.read().decode("utf-8"))


def seed_corpus(corpus_dir: Path) -> Path:
    corpus_dir.mkdir(parents=True, exist_ok=True)
    for rel, content in DEFAULT_CORPUS_FILES.items():
        target = corpus_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return corpus_dir.resolve()


def evaluate_modes(
    base_url: str,
    queries: Sequence[Dict[str, object]],
    k: int = 5,
    modality: str = "text",
) -> List[Dict[str, object]]:
    endpoint = f"{base_url.rstrip('/')}/api/search"
    rows: List[Dict[str, object]] = []

    for mode_name, cfg in MODES:
        recalls: List[float] = []
        mrrs: List[float] = []
        ndcgs: List[float] = []
        latencies: List[float] = []

        for item in queries:
            query_text = str(item["query"])
            relevant = [str(x) for x in item["relevant"]]  # type: ignore[index]
            payload = {
                "query": query_text,
                "modality": modality,
                "top_k": max(k * 2, 10),
                "rerank": cfg["rerank"],
                "weights": cfg["weights"],
            }
            t0 = time.perf_counter()
            resp = _post_json(endpoint, payload)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            server_ms = float(resp.get("latency", {}).get("total_ms", wall_ms))  # type: ignore[union-attr]
            hits = resp.get("hits", [])
            retrieved_paths = [str(h.get("file_path", "")) for h in hits]  # type: ignore[union-attr]

            recalls.append(recall_at_k(retrieved_paths, relevant, k=k))
            mrrs.append(mrr_at_k(retrieved_paths, relevant, k=k))
            ndcgs.append(ndcg_at_k(retrieved_paths, relevant, k=k))
            latencies.append(server_ms)

        rows.append(
            {
                "mode": mode_name,
                f"recall@{k}": round(statistics.fmean(recalls), 4) if recalls else 0.0,
                f"mrr@{k}": round(statistics.fmean(mrrs), 4) if mrrs else 0.0,
                f"ndcg@{k}": round(statistics.fmean(ndcgs), 4) if ndcgs else 0.0,
                "p50_ms": round(percentile(latencies, 50), 2),
                "p95_ms": round(percentile(latencies, 95), 2),
                "queries": len(queries),
            }
        )
    return rows


def format_results_table(rows: Sequence[Dict[str, object]], k: int = 5) -> str:
    header = (
        f"{'Mode':<22} | {'Recall@' + str(k):>8} | {'MRR@' + str(k):>7} | "
        f"{'nDCG@' + str(k):>7} | {'p50 ms':>7} | {'p95 ms':>7}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"{str(r['mode']):<22} | "
            f"{float(r[f'recall@{k}']):>8.4f} | "
            f"{float(r[f'mrr@{k}']):>7.4f} | "
            f"{float(r[f'ndcg@{k}']):>7.4f} | "
            f"{float(r['p50_ms']):>7.2f} | "
            f"{float(r['p95_ms']):>7.2f}"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Kestrel hybrid retrieval modes.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8090", help="Running Kestrel URL")
    parser.add_argument("--k", type=int, default=5, help="Ranking cutoff K (default 5)")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional JSON file containing [{query, relevant: [...]}, ...]",
    )
    parser.add_argument(
        "--seed-corpus",
        type=Path,
        default=None,
        help="Optional directory to write & ingest the built-in benchmark corpus before evaluating",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save structured JSON benchmark results",
    )
    args = parser.parse_args()

    if args.seed_corpus is not None:
        corpus_path = seed_corpus(args.seed_corpus)
        print(f"Seeding & ingesting evaluation corpus at {corpus_path}...")
        report = _post_json(
            f"{args.base_url.rstrip('/')}/api/ingest",
            {"directory": str(corpus_path)},
            timeout=120.0,
        )
        print(
            f"Ingest complete: +{report.get('added')} ~{report.get('updated')} "
            f"={report.get('skipped')} -{report.get('pruned')} ({report.get('elapsed_ms')} ms)\n"
        )

    if args.dataset is not None:
        queries = json.loads(args.dataset.read_text(encoding="utf-8"))
    else:
        queries = DEFAULT_QUERIES

    rows = evaluate_modes(args.base_url, queries, k=args.k)
    print(format_results_table(rows, k=args.k))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
