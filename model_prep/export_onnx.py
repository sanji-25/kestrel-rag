#!/usr/bin/env python3
"""Export a Hugging Face sentence encoder to ONNX with dynamic axes, apply
INT8 dynamic quantization, and verify FP32 vs INT8 size and cosine parity.

Example:
    python3 model_prep/export_onnx.py \
        --model BAAI/bge-small-en-v1.5 \
        --output-dir model_prep/artifacts/bge-small-onnx
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

DEFAULT_TEST_SENTENCES: List[str] = [
    "Hybrid BM25 and dense cosine similarity fused via Reciprocal Rank Fusion.",
    "SQLite WAL mode stores f32 embedding vectors as compact little-endian BLOBs.",
    "Cross-encoder reranking scores the top-N RRF candidate passages against the query.",
    "Live filesystem watching incrementally re-indexes modified source files with SHA-256 diffing.",
    "Path traversal guards reject dot-dot segments and symlink escapes with HTTP 403.",
]


def l2_normalize(vec: Sequence[float]) -> List[float]:
    norm = math.sqrt(sum(float(x) * float(x) for x in vec))
    if norm <= 1e-12:
        return [0.0 for _ in vec]
    return [float(x) / norm for x in vec]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    na = math.sqrt(sum(float(x) * float(x) for x in a))
    nb = math.sqrt(sum(float(y) * float(y) for y in b))
    denom = na * nb
    return 0.0 if denom <= 1e-12 else dot / denom


def compute_parity_summary(
    fp32_embeddings: Sequence[Sequence[float]],
    int8_embeddings: Sequence[Sequence[float]],
) -> Tuple[List[float], float, float]:
    """Return (per_sentence_cosines, mean_cosine, min_cosine)."""
    if len(fp32_embeddings) != len(int8_embeddings):
        raise ValueError("embedding counts must match for parity check")
    sims = [cosine_similarity(a, b) for a, b in zip(fp32_embeddings, int8_embeddings)]
    if not sims:
        return [], 0.0, 0.0
    return sims, sum(sims) / len(sims), min(sims)


def file_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024.0 * 1024.0)


def format_parity_report(
    fp32_path: Path,
    int8_path: Path,
    sentences: Sequence[str],
    cosines: Sequence[float],
    fp32_ms: float,
    int8_ms: float,
) -> str:
    fp32_mb = file_size_mb(fp32_path)
    int8_mb = file_size_mb(int8_path)
    reduction = ((fp32_mb - int8_mb) / fp32_mb * 100.0) if fp32_mb > 0 else 0.0
    mean_cos = sum(cosines) / len(cosines) if cosines else 0.0
    min_cos = min(cosines) if cosines else 0.0

    lines = [
        "=== ONNX FP32 vs INT8 Quantization Report ===",
        f"FP32 model size : {fp32_mb:.2f} MB ({fp32_path})",
        f"INT8 model size : {int8_mb:.2f} MB ({int8_path})",
        f"Size reduction  : {reduction:.1f}%",
        f"Batch latency   : FP32 {fp32_ms:.2f} ms | INT8 {int8_ms:.2f} ms",
        f"Cosine parity   : mean={mean_cos:.6f} | min={min_cos:.6f}",
        "",
        "Per-sentence cosine similarity:",
    ]
    for idx, (sent, sim) in enumerate(zip(sentences, cosines), start=1):
        preview = sent if len(sent) <= 68 else sent[:65] + "..."
        lines.append(f"  [{idx}] {sim:.6f}  {preview}")
    return "\n".join(lines)


def _mean_pool_np(last_hidden_state, attention_mask):
    import numpy as np

    mask = np.expand_dims(attention_mask, axis=-1).astype(np.float32)
    masked = last_hidden_state * mask
    summed = masked.sum(axis=1)
    denom = np.clip(mask.sum(axis=1), a_min=1e-9, a_max=None)
    pooled = summed / denom
    norms = np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), a_min=1e-12, a_max=None)
    return pooled / norms


def export_fp32_onnx(model_id: str, output_dir: Path, max_length: int = 512) -> Path:
    import torch
    from transformers import AutoModel, AutoTokenizer

    output_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = output_dir / "model_fp32.onnx"

    print(f"Loading Hugging Face model & tokenizer: {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    try:
        model = AutoModel.from_pretrained(model_id, attn_implementation="eager")
    except TypeError:
        model = AutoModel.from_pretrained(model_id)
    model.eval()
    tokenizer.save_pretrained(output_dir)

    dummy = tokenizer(
        ["Kestrel hybrid search export probe"],
        padding="max_length",
        truncation=True,
        max_length=min(max_length, 32),
        return_tensors="pt",
    )

    has_token_type_ids = "token_type_ids" in dummy

    class EncoderWrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids, attention_mask, token_type_ids=None):
            kwargs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "return_dict": True,
            }
            if has_token_type_ids and token_type_ids is not None:
                kwargs["token_type_ids"] = token_type_ids
            return self.inner(**kwargs).last_hidden_state

    wrapped = EncoderWrapper(model).eval()

    input_names = ["input_ids", "attention_mask"]
    dummy_inputs = [dummy["input_ids"], dummy["attention_mask"]]
    dynamic_axes = {
        "input_ids": {0: "batch_size", 1: "sequence_length"},
        "attention_mask": {0: "batch_size", 1: "sequence_length"},
        "last_hidden_state": {0: "batch_size", 1: "sequence_length"},
    }
    if has_token_type_ids:
        input_names.append("token_type_ids")
        dummy_inputs.append(dummy["token_type_ids"])
        dynamic_axes["token_type_ids"] = {0: "batch_size", 1: "sequence_length"}

    print(f"Exporting FP32 ONNX graph -> {fp32_path}")
    export_kwargs = dict(
        f=str(fp32_path),
        input_names=input_names,
        output_names=["last_hidden_state"],
        dynamic_axes=dynamic_axes,
        opset_version=17,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(wrapped, tuple(dummy_inputs), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapped, tuple(dummy_inputs), **export_kwargs)

    return fp32_path


def quantize_int8(fp32_path: Path, int8_path: Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    print(f"Applying INT8 dynamic quantization -> {int8_path}")
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )
    return int8_path


def run_onnx_embeddings(
    onnx_path: Path,
    tokenizer_dir: Path,
    sentences: Iterable[str],
    max_length: int,
) -> Tuple[List[List[float]], float]:
    import numpy as np
    import onnxruntime as ort
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    encoded = tokenizer(
        list(sentences),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="np",
    )

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    accepted = {inp.name for inp in session.get_inputs()}
    feed = {k: v.astype(np.int64) for k, v in encoded.items() if k in accepted}

    # Warmup
    _ = session.run(None, feed)

    start = time.perf_counter()
    outputs = session.run(None, feed)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    pooled = _mean_pool_np(outputs[0], encoded["attention_mask"])
    return pooled.tolist(), elapsed_ms


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export & INT8-quantize a Hugging Face encoder to ONNX with parity verification."
    )
    parser.add_argument("--model", default="BAAI/bge-small-en-v1.5", help="Hugging Face model id")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("model_prep/artifacts/bge-small-onnx"),
        help="Output directory for ONNX artifacts and tokenizer",
    )
    parser.add_argument("--max-length", type=int, default=512, help="Tokenizer max sequence length")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip export/quantization and verify existing FP32/INT8 ONNX artifacts",
    )
    parser.add_argument(
        "--min-cosine",
        type=float,
        default=0.95,
        help="Minimum acceptable mean cosine similarity between FP32 and INT8 embeddings",
    )
    args = parser.parse_args()

    fp32_path = args.output_dir / "model_fp32.onnx"
    int8_path = args.output_dir / "model_int8.onnx"

    if not args.verify_only:
        fp32_path = export_fp32_onnx(args.model, args.output_dir, max_length=args.max_length)
        int8_path = quantize_int8(fp32_path, int8_path)
    elif not (fp32_path.exists() and int8_path.exists()):
        raise FileNotFoundError(
            f"expected both {fp32_path} and {int8_path} to exist when using --verify-only"
        )

    fp32_embs, fp32_ms = run_onnx_embeddings(
        fp32_path, args.output_dir, DEFAULT_TEST_SENTENCES, args.max_length
    )
    int8_embs, int8_ms = run_onnx_embeddings(
        int8_path, args.output_dir, DEFAULT_TEST_SENTENCES, args.max_length
    )
    cosines, mean_cos, _ = compute_parity_summary(fp32_embs, int8_embs)
    print("")
    print(
        format_parity_report(
            fp32_path, int8_path, DEFAULT_TEST_SENTENCES, cosines, fp32_ms, int8_ms
        )
    )
    if mean_cos < args.min_cosine:
        print(f"\nWARNING: mean cosine parity {mean_cos:.4f} < threshold {args.min_cosine:.4f}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
