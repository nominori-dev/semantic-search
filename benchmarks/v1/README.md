# Benchmarks v1 — Single-Worker vs Multi-Worker & Search Performance

Measured performance of **semantic-search** across deterministic PDF-to-Markdown translation, Markdown section chunking, and Structure-Aware BM25F search.

## Environment

| Parameter | Value |
| :--- | :--- |
| Platform | `macOS-26.7.3-arm64-arm-64bit-Mach-O` (Apple Silicon) |
| Logical CPUs | `10` |
| Python | `3.14.9` |
| PyMuPDF (`pymupdf`) | `2.3` |
| NumPy | `2.5.5` |
| Timestamp (UTC) | `2026-12-19T20:54:43Z` |

> Raw structured metrics live in [`results.json`](results.json). Interactive Plotly charts are in [`charts/`](charts/).

---

## 1. Multi-PDF Batch Translation (`20 PDFs × 5 pages = 100 pages`)

Compares single-worker (`workers=1`) vs multi-process (`workers=2, 4, 8, 10`) execution for both `--fast-parser` (`pymupdf_rag`) and the default ML layout parser (`pymupdf_layout` ONNX), with `--llm-mode never`.

![Multi-PDF Batch Scaling](charts/pdf_batch_scaling.png)

Interactive chart: [`charts/pdf_batch_scaling.html`](charts/pdf_batch_scaling.html)

| Parser Mode | Workers | Elapsed (s) | Throughput (pages/s) | Speedup vs 1w |
| :--- | :---: | :---: | :---: | :---: |
| `fast_parser` (`pymupdf_rag`) | 1 | 1.10 | 91.18 | 1.00x |
| `fast_parser` (`pymupdf_rag`) | 2 | 0.78 | 128.24 | 1.41x |
| `fast_parser` (`pymupdf_rag`) | **4** | **0.54** | **183.64** | **2.01x** |
| `fast_parser` (`pymupdf_rag`) | 8 | 0.57 | 176.69 | 1.94x |
| `fast_parser` (`pymupdf_rag`) | 10 | 0.64 | 156.63 | 1.72x |
| `pymupdf_layout` (ONNX) | 1 | 4.09 | 24.48 | 1.00x |
| `pymupdf_layout` (ONNX) | **2** | **3.14** | **31.85** | **1.30x** |
| `pymupdf_layout` (ONNX) | 4 | 4.60 | 21.72 | 0.89x |
| `pymupdf_layout` (ONNX) | 8 | 6.02 | 16.62 | 0.68x |
| `pymupdf_layout` (ONNX) | 10 | 6.37 | 15.70 | 0.64x |

**Takeaway:**
- With `--fast-parser`, multi-process batching scales cleanly up to **4 workers (`2.01x` speedup, `183.6 pages/s`)** before macOS `spawn` overhead and small batch size plateau around 8–10 workers.
- With `pymupdf_layout` (ONNX), each worker loads an ONNX runtime session that already uses multi-threaded CPU execution internally, so **2 workers (`1.30x`)** is the sweet spot while `4+` workers suffer from thread oversubscription.

---

## 2. Large Monolith PDF (`240 pages`) & Markdown Chunking (`216 files`)

![Monolith PDF and Markdown Chunking](charts/pdf_monolith_and_chunking.png)

Interactive chart: [`charts/pdf_monolith_and_chunking.html`](charts/pdf_monolith_and_chunking.html)

### 240-Page Monolith PDF Translation

| Parser Mode | Workers | Elapsed (s) | Throughput (pages/s) | Speedup vs 1w |
| :--- | :---: | :---: | :---: | :---: |
| `fast_parser` | 1 | 2.70 | 88.81 | 1.00x |
| `fast_parser` | 2 | 1.76 | 136.06 | 1.53x |
| `fast_parser` | **4** | **1.16** | **207.01** | **2.33x** |
| `fast_parser` | 8 | 1.18 | 203.54 | 2.29x |
| `fast_parser` | 10 | 1.22 | 196.04 | 2.21x |
| `pymupdf_layout` (ONNX) | 1 | 9.27 | 25.90 | — (`8.0x` slower than 4w fast) |

### Markdown Chunking (`216 files`, `1,812 chunks`)

| Workers | Elapsed (s) | Files / sec | Chunks / sec | Speedup vs 1w |
| :---: | :---: | :---: | :---: | :---: |
| **1** | **0.15** | **1,397.75** | **11,725.54** | **1.00x** |
| 2 | 0.26 | 833.59 | 6,992.87 | 0.60x |
| 4 | 0.26 | 830.99 | 6,971.06 | 0.59x |
| 8 | 0.35 | 613.73 | 5,148.48 | 0.44x |
| 10 | 0.43 | 502.04 | 4,211.53 | 0.36x |

**Takeaway:**
- Pure-Python Markdown chunking is already so fast (`154 ms` for `216` files / `1,812` chunks on 1 core) that spawning `ProcessPoolExecutor` workers on macOS adds more IPC/startup overhead than it saves at ~200 files.

---

## 3. Search Performance: BM25F (Inverted Postings) vs Legacy BoW+Cosine

Evaluated across `8` technical queries (single-term, multi-term, and `snake_case` identifier queries) on `1x` (`35` docs / `302` chunks), `5x` (`175` docs / `1,510` chunks), and `15x` (`525` docs / `4,530` chunks) corpora.

![Search Performance](charts/search_performance.png)

Interactive chart: [`charts/search_performance.html`](charts/search_performance.html)

| Engine | Scale | Docs | Chunks | Mean (ms) | p50 (ms) | p95 (ms) | QPS | Index Build / Save / Load (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BM25F (Inverted)** | 1x | 35 | 302 | **0.54** | 0.56 | 1.03 | **1,843.7** | 38.6 / 5.5 / 7.9 |
| Legacy BoW+Cosine | 1x | 36 | — | 14.41 | 14.42 | 14.99 | 69.4 | — (rebuilds per query) |
| **BM25F (Inverted)** | 5x | 175 | 1,510 | **2.78** | 2.62 | 5.32 | **359.9** | 188.6 / 23.2 / 33.4 |
| Legacy BoW+Cosine | 5x | 180 | — | 69.42 | 69.30 | 70.89 | 14.4 | — (rebuilds per query) |
| **BM25F (Inverted)** | 15x | 525 | 4,530 | **8.23** | 7.83 | 15.75 | **121.5** | 565.6 / 63.7 / 99.7 |

**Takeaway:**
- Pre-trained `StructureBM25Index` with inverted postings delivers **`0.54 ms` mean latency (`1,843.7 QPS`)** on the `1x` corpus — **`26.6x` faster** than the legacy BoW+Cosine pipeline (`14.41 ms`) — and stays under **`8.3 ms` mean (`15.7 ms` p95)** even at `4,530` chunks (`15x`).

---

## Reproducing

```bash
# Install benchmark plotting dependencies (if not already installed)
.venv/bin/pip install ".[benchmark]"

# Run all benchmarks -> writes benchmarks/v1/results.json
.venv/bin/python benchmarks/v1/run_benchmarks.py

# Regenerate Plotly HTML & PNG charts -> writes benchmarks/v1/charts/*
.venv/bin/python benchmarks/v1/plot_results.py
```
