#!/usr/bin/env python3
"""Unit tests for Kestrel model_prep helpers and eval_retrieval metrics."""

from __future__ import annotations

import json
import math
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from eval_retrieval import (
    DEFAULT_CORPUS_FILES,
    evaluate_modes,
    format_results_table,
    mrr_at_k,
    ndcg_at_k,
    percentile,
    recall_at_k,
    seed_corpus,
)
from export_onnx import (
    compute_parity_summary,
    cosine_similarity,
    format_parity_report,
    l2_normalize,
)


class RetrievalMetricsTests(unittest.TestCase):
    def test_recall_mrr_ndcg_exact_values(self) -> None:
        retrieved = [
            "/repo/noise.rs",
            "/repo/src/store.rs",
            "/repo/src/store.rs",  # duplicate chunk from same file must be deduped
            "/repo/docs/architecture.md",
            "/repo/other.py",
        ]
        relevant = ["src/store.rs", "docs/architecture.md"]

        self.assertAlmostEqual(recall_at_k(retrieved, relevant, k=5), 1.0)
        self.assertAlmostEqual(mrr_at_k(retrieved, relevant, k=5), 0.5)

        expected_dcg = (1.0 / math.log2(3)) + (1.0 / math.log2(4))
        expected_idcg = (1.0 / math.log2(2)) + (1.0 / math.log2(3))
        self.assertAlmostEqual(ndcg_at_k(retrieved, relevant, k=5), expected_dcg / expected_idcg)

    def test_percentile_interpolation(self) -> None:
        vals = [10.0, 20.0, 30.0, 40.0, 50.0]
        self.assertAlmostEqual(percentile(vals, 50), 30.0)
        self.assertAlmostEqual(percentile(vals, 95), 48.0)

    def test_seed_corpus_writes_all_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = seed_corpus(Path(tmp) / "corpus")
            for rel in DEFAULT_CORPUS_FILES:
                self.assertTrue((root / rel).is_file())


class ExportHelpersTests(unittest.TestCase):
    def test_cosine_and_parity_report(self) -> None:
        a = l2_normalize([3.0, 4.0])
        self.assertAlmostEqual(a[0], 0.6)
        self.assertAlmostEqual(a[1], 0.8)
        self.assertAlmostEqual(cosine_similarity(a, a), 1.0)
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0)

        sims, mean_sim, min_sim = compute_parity_summary([[1.0, 0.0], [0.6, 0.8]], [[1.0, 0.0], [0.8, 0.6]])
        self.assertEqual(len(sims), 2)
        self.assertAlmostEqual(min_sim, 0.96, places=4)
        self.assertAlmostEqual(mean_sim, 0.98, places=4)

        with tempfile.TemporaryDirectory() as tmp:
            fp32 = Path(tmp) / "fp32.onnx"
            int8 = Path(tmp) / "int8.onnx"
            fp32.write_bytes(b"x" * 2048)
            int8.write_bytes(b"x" * 512)
            report = format_parity_report(fp32, int8, ["s1", "s2"], sims, 12.4, 5.1)
            self.assertIn("75.0%", report)
            self.assertIn("0.980000", report)


class EvalHttpIntegrationTests(unittest.TestCase):
    def test_evaluate_modes_against_mock_search_endpoint(self) -> None:
        class MockHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                hits = (
                    [{"file_path": "/repo/src/store.rs"}]
                    if body.get("rerank")
                    else [{"file_path": "/repo/other.rs"}, {"file_path": "/repo/src/store.rs"}]
                )
                payload = json.dumps({"hits": hits, "latency": {"total_ms": 4.2}}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        server = HTTPServer(("127.0.0.1", 0), MockHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            rows = evaluate_modes(
                f"http://127.0.0.1:{port}",
                [{"query": "sqlite wal blob", "relevant": ["src/store.rs"]}],
                k=5,
            )
            self.assertEqual(len(rows), 4)
            by_mode = {r["mode"]: r for r in rows}
            self.assertAlmostEqual(by_mode["BM25-only"]["mrr@5"], 0.5)
            self.assertAlmostEqual(by_mode["Hybrid RRF + Rerank"]["mrr@5"], 1.0)
            table = format_results_table(rows, k=5)
            self.assertIn("Hybrid RRF + Rerank", table)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
