"""Reproducible v1 benchmark suite for PDF translation, Markdown chunking, and BM25F search."""

from __future__ import annotations

import json
import os
import platform
import shutil
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf as fitz

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from semantic_search.bm25 import StructureBM25Index
from semantic_search.chunker import load_markdown_chunks
from semantic_search.pdf_translator import translate_incoming_pdfs, translate_pdf
from semantic_search.search import search as legacy_bow_search

_QUERIES: tuple[str, ...] = (
    "matrix multiplication blocking",
    "cosine similarity",
    "newton raphson inverse square root",
    "branch misprediction",
    "euclidean algorithm gcd",
    "ieee 754 floating point rounding",
    "blocked_matmul",
    "compiler optimization contracts",
)


def _worker_sweep(max_cpu: int) -> list[int]:
    candidates = [1, 2, 4, 8, max_cpu]
    seen: list[int] = []
    for c in candidates:
        if 1 <= c <= max_cpu and c not in seen:
            seen.append(c)
    return seen


def _generate_pdf(path: Path, num_pages: int, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    doc.set_metadata({"title": title})
    body_block = (
        "Cache blocking splits dense matrices into tiles that fit within L1/L2 cache lines. "
        "By keeping inner loop operands resident in vector registers, arithmetic intensity rises "
        "and memory bandwidth saturation is avoided across multi-core workloads.\n\n"
        "For inner kernels, loop unrolling and prefetching hide DRAM latency while preserving "
        "deterministic IEEE-754 floating point accumulation order across blocked tiles.\n"
    )
    for page_idx in range(1, num_pages + 1):
        page = doc.new_page()
        text = f"Section {page_idx}: Blocked Matrix Kernel\n\n{body_block * 3}"
        page.insert_text((56, 56), text, fontsize=10)
    doc.save(path)
    doc.close()


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def benchmark_pdf_batch(worker_counts: list[int]) -> list[dict[str, Any]]:
    """Measure 20 PDFs x 5 pages (100 pages total) across worker counts and parser modes."""
    num_pdfs = 20
    pages_per_pdf = 5
    total_pages = num_pdfs * pages_per_pdf
    results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        template_dir = Path(td) / "templates"
        for idx in range(num_pdfs):
            _generate_pdf(
                template_dir / f"doc_{idx:02d}.pdf",
                num_pages=pages_per_pdf,
                title=f"Benchmark Document {idx}",
            )

        for fast_parser in (True, False):
            mode_label = "fast_parser" if fast_parser else "pymupdf_layout_onnx"
            baseline_time: float | None = None
            for w in worker_counts:
                run_dir = Path(td) / f"run_{mode_label}_w{w}"
                in_dir = run_dir / "in"
                out_pdf = run_dir / "out_pdf"
                out_md = run_dir / "out_md"
                shutil.copytree(template_dir, in_dir)

                t0 = time.perf_counter()
                translated = translate_incoming_pdfs(
                    in_dir=in_dir,
                    out_pdf_dir=out_pdf,
                    out_md_dir=out_md,
                    llm_mode="never",
                    workers=w,
                    fast_parser=fast_parser,
                )
                elapsed = time.perf_counter() - t0
                assert len(translated) == num_pdfs

                if baseline_time is None:
                    baseline_time = elapsed
                results.append(
                    {
                        "workload": "pdf_batch_20x5",
                        "parser_mode": mode_label,
                        "fast_parser": fast_parser,
                        "workers": w,
                        "pdfs": num_pdfs,
                        "total_pages": total_pages,
                        "elapsed_sec": round(elapsed, 4),
                        "pages_per_sec": round(total_pages / elapsed, 2),
                        "speedup_vs_1w": round(baseline_time / elapsed, 2),
                    }
                )
    return results


def benchmark_pdf_monolith(worker_counts: list[int]) -> list[dict[str, Any]]:
    """Measure single 240-page PDF translation for fast_parser scaling + 1w ONNX layout baseline."""
    total_pages = 240
    results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        template_pdf = Path(td) / "monolith_240p.pdf"
        _generate_pdf(template_pdf, num_pages=total_pages, title="Monolith 240p")

        # Measure fast_parser across worker counts (multi-process page splitting activates >= 48p)
        baseline_fast: float | None = None
        for w in worker_counts:
            run_dir = Path(td) / f"mono_fast_w{w}"
            in_pdf = run_dir / "monolith.pdf"
            in_pdf.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(template_pdf, in_pdf)

            t0 = time.perf_counter()
            res = translate_pdf(
                pdf_path=in_pdf,
                out_pdf_dir=run_dir / "out_pdf",
                out_md_dir=run_dir / "out_md",
                llm_mode="never",
                workers=w,
                fast_parser=True,
            )
            elapsed = time.perf_counter() - t0
            assert res.pages_total == total_pages
            if baseline_fast is None:
                baseline_fast = elapsed
            results.append(
                {
                    "workload": "pdf_monolith_240p",
                    "parser_mode": "fast_parser",
                    "fast_parser": True,
                    "workers": w,
                    "total_pages": total_pages,
                    "elapsed_sec": round(elapsed, 4),
                    "pages_per_sec": round(total_pages / elapsed, 2),
                    "speedup_vs_1w": round(baseline_fast / elapsed, 2),
                }
            )

        # Single-process ONNX layout baseline for direct comparison
        run_dir = Path(td) / "mono_layout_w1"
        in_pdf = run_dir / "monolith.pdf"
        in_pdf.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(template_pdf, in_pdf)
        t0 = time.perf_counter()
        res = translate_pdf(
            pdf_path=in_pdf,
            out_pdf_dir=run_dir / "out_pdf",
            out_md_dir=run_dir / "out_md",
            llm_mode="never",
            workers=1,
            fast_parser=False,
        )
        elapsed_layout = time.perf_counter() - t0
        assert res.pages_total == total_pages
        results.append(
            {
                "workload": "pdf_monolith_240p",
                "parser_mode": "pymupdf_layout_onnx",
                "fast_parser": False,
                "workers": 1,
                "total_pages": total_pages,
                "elapsed_sec": round(elapsed_layout, 4),
                "pages_per_sec": round(total_pages / elapsed_layout, 2),
                "speedup_vs_1w": 1.0,
            }
        )
    return results


def benchmark_chunking(worker_counts: list[int]) -> list[dict[str, Any]]:
    """Measure Markdown chunking across 210 files (~6x built-in corpus) for workers=1..N."""
    corpus_dir = _REPO_ROOT / "corpus"
    source_mds = sorted(corpus_dir.rglob("*.md"))
    if not source_mds:
        raise SystemExit("Put Markdown files in corpus/ before running this benchmark.")
    repeats = 6  # 35 * 6 = 210 files
    results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        bench_dir = Path(td) / "md_corpus"
        for r in range(repeats):
            for idx, src in enumerate(source_mds):
                rel = src.relative_to(corpus_dir)
                dst = bench_dir / f"copy_{r}" / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)

        total_files = len(source_mds) * repeats
        baseline_time: float | None = None
        for w in worker_counts:
            t0 = time.perf_counter()
            chunks = load_markdown_chunks([bench_dir], base_dir=Path(td), workers=w)
            elapsed = time.perf_counter() - t0
            if baseline_time is None:
                baseline_time = elapsed
            results.append(
                {
                    "workload": "markdown_chunking_210_files",
                    "workers": w,
                    "files": total_files,
                    "chunks": len(chunks),
                    "elapsed_sec": round(elapsed, 4),
                    "files_per_sec": round(total_files / elapsed, 2),
                    "chunks_per_sec": round(len(chunks) / elapsed, 2),
                    "speedup_vs_1w": round(baseline_time / elapsed, 2),
                }
            )
    return results


def benchmark_search() -> dict[str, Any]:
    """Measure BM25F build/save/load/query latency vs legacy BoW+Cosine across corpus scales."""
    corpus_dir = _REPO_ROOT / "corpus"
    source_mds = sorted(corpus_dir.rglob("*.md"))
    if not source_mds:
        raise SystemExit("Put Markdown files in corpus/ before running this benchmark.")
    scales = (1, 5, 15)
    bm25_scale_results: list[dict[str, Any]] = []
    legacy_scale_results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        for scale in scales:
            scale_dir = Path(td) / f"corpus_x{scale}"
            for r in range(scale):
                for src in source_mds:
                    # Keep unique leaf filenames for legacy search_dir (dict keyed by path.name)
                    dst = scale_dir / f"s{r}" / f"s{r}_{src.parent.name}_{src.name}"
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)

            chunks = load_markdown_chunks([scale_dir], base_dir=Path(td), workers=1)
            index_path = Path(td) / f"bm25_x{scale}.json"

            t0 = time.perf_counter()
            index = StructureBM25Index.build(chunks)
            build_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            index.save(index_path)
            save_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            loaded = StructureBM25Index.load(index_path)
            load_ms = (time.perf_counter() - t0) * 1000.0

            # Warmup
            for q in _QUERIES:
                loaded.search(q, top_k=10)

            latencies_ms: list[float] = []
            rounds = 15
            for _ in range(rounds):
                for q in _QUERIES:
                    tq0 = time.perf_counter()
                    hits = loaded.search(q, top_k=10)
                    latencies_ms.append((time.perf_counter() - tq0) * 1000.0)
                    assert isinstance(hits, list)

            lat_sorted = sorted(latencies_ms)
            mean_ms = statistics.mean(lat_sorted)
            p50_ms = _percentile(lat_sorted, 50)
            p95_ms = _percentile(lat_sorted, 95)

            stats = loaded.stats()
            bm25_scale_results.append(
                {
                    "engine": "bm25f_inverted",
                    "scale": f"{scale}x",
                    "scale_factor": scale,
                    "documents": stats["documents"],
                    "chunks": stats["chunks"],
                    "vocab_size": stats["vocab_size"],
                    "index_size_kb": round(index_path.stat().st_size / 1024.0, 1),
                    "build_ms": round(build_ms, 2),
                    "save_ms": round(save_ms, 2),
                    "load_ms": round(load_ms, 2),
                    "query_mean_ms": round(mean_ms, 3),
                    "query_p50_ms": round(p50_ms, 3),
                    "query_p95_ms": round(p95_ms, 3),
                    "qps": round(1000.0 / mean_ms, 1) if mean_ms > 0 else 0.0,
                }
            )

            # Benchmark legacy BoW+Cosine on 1x and 5x (rebuilds vocab/vectors per query)
            if scale <= 5:
                legacy_lat_ms: list[float] = []
                legacy_rounds = 2
                for _ in range(legacy_rounds):
                    for q in _QUERIES:
                        tq0 = time.perf_counter()
                        res = legacy_bow_search(q, str(scale_dir))
                        legacy_lat_ms.append((time.perf_counter() - tq0) * 1000.0)
                        assert isinstance(res, list)
                leg_sorted = sorted(legacy_lat_ms)
                leg_mean = statistics.mean(leg_sorted)
                legacy_scale_results.append(
                    {
                        "engine": "legacy_bow_cosine",
                        "scale": f"{scale}x",
                        "scale_factor": scale,
                        "documents": len(source_mds) * scale,
                        "query_mean_ms": round(leg_mean, 2),
                        "query_p50_ms": round(_percentile(leg_sorted, 50), 2),
                        "query_p95_ms": round(_percentile(leg_sorted, 95), 2),
                        "qps": round(1000.0 / leg_mean, 2) if leg_mean > 0 else 0.0,
                    }
                )

    return {
        "bm25f": bm25_scale_results,
        "legacy_bow": legacy_scale_results,
    }


def main() -> None:
    cpu_count = os.cpu_count() or 1
    worker_counts = _worker_sweep(min(cpu_count, 10))
    print(f"Running benchmarks/v1 on {platform.machine()} ({cpu_count} logical CPUs), sweep={worker_counts}")

    print("[1/4] Benchmarking multi-PDF batch (20 PDFs x 5 pages = 100 pages)...")
    pdf_batch = benchmark_pdf_batch(worker_counts)

    print("[2/4] Benchmarking 240-page monolith PDF translation...")
    pdf_monolith = benchmark_pdf_monolith(worker_counts)

    print("[3/4] Benchmarking Markdown chunking (210 files)...")
    chunking = benchmark_chunking(worker_counts)

    print("[4/4] Benchmarking BM25F vs legacy BoW+Cosine search...")
    search_data = benchmark_search()

    payload = {
        "benchmark_version": "v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "platform": platform.platform(),
            "system": platform.system(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "cpu_count": cpu_count,
            "worker_sweep": worker_counts,
            "pymupdf_version": getattr(fitz, "__version__", "unknown"),
            "numpy_version": np.__version__,
        },
        "pdf_batch": pdf_batch,
        "pdf_monolith": pdf_monolith,
        "chunking": chunking,
        "search": search_data,
    }

    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved benchmark results to {out_path}")


if __name__ == "__main__":
    main()
