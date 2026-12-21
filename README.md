# semantic-search

Two-stage local **PDF-to-Markdown** translation and **structure-aware BM25F** section search with a headless CLI and interactive Textual TUI.

## Architecture

1. **Stage 1 — PDF to Monolith Markdown (`train.py`):**
   - Reads incoming PDFs from `in/` and converts them page-by-page using deterministic extraction (`pymupdf` / `pymupdf4llm`).
   - Pages that fail deterministic quality heuristics (garbled characters, broken equations, unfenced code, fragmented multi-column layout) fall back **per page** to a strictly restricted **`Qwen3-4B`** model via a local OpenAI-compatible server (LM Studio / `llama.cpp`) or OpenRouter.
   - Writes versioned monolith `.md` files to `out_md/` with YAML frontmatter linking back to the archived versioned PDF in `out_pdf/` (`name.pdf`, `name_v2.pdf`, ...).
   - *Limitations:* Text inside images / scanned pages without embedded text and non-text figures are not OCR'd yet. Code snippets and LaTeX math are preserved within parser and `Qwen3-4B` bounds.
2. **Stage 2 — Structure-Aware BM25F Training (`train.py`):**
   - Splits Markdown documents from `out_md/` and `corpus/` into heading/section-level chunks (`src/semantic_search/chunker.py`).
   - Trains a multi-field **BM25F** index weighting headings (`3.0`), code/LaTeX math (`1.8`), and body prose (`1.0`) and persists it to `index/bm25_index.json`.
3. **Search (`run.py`):**
   - **Interactive TUI:** Launches a `Textual` terminal UI when invoked without a query.
   - **Headless CLI:** Runs one-shot queries (`--query` / `-q`, `--top-k`, `--source`, `--json`).

## Quickstart

```bash
# Drop PDFs into in/, then translate & build the search index
.venv/bin/python train.py

# Fast deterministic mode (no LLM calls, bypasses ML layout inference)
.venv/bin/python train.py --llm-mode never --fast-parser --workers 4

# Launch interactive Textual TUI
.venv/bin/python run.py

# Headless CLI search
.venv/bin/python run.py -q "matrix multiplication blocking" --top-k 5
```

## Your own documents

The repository ships without a text corpus. Put Markdown files in `corpus/` (ignored by git) or PDFs in `in/`, then run
`train.py`. The published benchmarks used sections of [Algorithms for Modern Hardware](https://en.algorithmica.org/hpc/)
by Sergey Slotin. The book is copyrighted, so its text is not included here; the search and chunking benchmarks need
your own files in `corpus/`.

## Benchmarks

- **[Benchmarks v1](benchmarks/v1/README.md)** — Single-worker vs multi-worker scaling for PDF translation & Markdown chunking, and BM25F vs legacy BoW+Cosine search latency with interactive Plotly visuals.

## Tests

```bash
.venv/bin/pytest -v
```
