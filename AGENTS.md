# AGENTS.md

This file defines the architecture, conventions, strict model policies, and execution workflows for coding agents working on **semantic-search**.

---

## 1. Project Mission & Core Architecture

**semantic-search** is a two-stage local document translation and search system:
1. **PDF-to-Markdown Translation (`train.py` stage 1):**
   - Incoming PDFs in `in/` are parsed into clean, monolithic Markdown files in `out_md/`, and the processed PDFs are moved to `out_pdf/` with unique versioned filenames if a collision exists.
   - **Primary parser:** Fast, deterministic structural PDF parsing (`pymupdf` / `pymupdf4llm`) converts PDFs page-by-page into Markdown.
   - **Per-page LLM fallback:** Only pages that fail deterministic quality/structure heuristics (garbled characters, broken multi-column layout, mangled LaTeX math, or unformatted code blocks) are sent to the strictly restricted **`Qwen3-4B`** model for page-level Markdown repair. Processing per page avoids overflowing the model's context window on large documents.
   - Every translated monolith `.md` file includes YAML frontmatter and a header reference linking back to its exact versioned original PDF in `out_pdf/`.
2. **Structure-Aware Search Training (`train.py` stage 2):**
   - Markdown files from `out_md/` (and `corpus/` when present/enabled) are parsed into **heading/section-level chunks** (preserving heading hierarchy, code fences, LaTeX math blocks, page hints, and source PDF metadata).
   - A **Structure-Aware BM25 (BM25F)** index weights headings, code/math tokens, and body text separately and persists the trained index to `index/bm25_index.json`.
3. **Search Execution (`run.py`):**
   - **Headless CLI mode:** Runs one-shot queries (`--query` / `-q` or positional query) with optional JSON output (`--json`), top-k limiting, and source filtering.
   - **Interactive TUI mode:** Launches a `Textual` terminal UI when invoked without a query, displaying ranked section hits, matched terms, original PDF references, and Markdown previews.

---

## 2. Folder Structure

```text
.
├── AGENTS.md                 # Agent instructions, architecture, and constraints
├── pyproject.toml            # Project metadata, dependencies, and entrypoints
├── train.py                  # Stage 1 (PDF -> MD) + Stage 2 (BM25F training)
├── run.py                    # Headless CLI + Textual TUI search entrypoint
├── main.py                   # Thin wrapper delegating to run.py
├── in/                       # Incoming PDFs awaiting translation
├── out_pdf/                  # Processed PDFs (versioned: name.pdf, name_v2.pdf, ...)
├── out_md/                   # Translated monolith Markdown files referencing out_pdf/
├── index/                    # Persisted trained BM25F index (bm25_index.json)
├── corpus/                   # Your own Markdown documents (git-ignored)
├── src/semantic_search/
│   ├── model_policy.py       # Strict Qwen3-4B allowlist & OpenAI-compatible client
│   ├── pdf_translator.py     # Deterministic parser, page heuristics, versioning, LLM fallback
│   ├── chunker.py            # Markdown frontmatter & section/chunk splitter
│   ├── bm25.py               # Structure-aware tokenizer and BM25F index
│   ├── cli_train.py          # train.py CLI orchestration
│   ├── cli_run.py            # run.py headless CLI & TUI dispatcher
│   ├── tui.py                # Textual interactive search UI
│   ├── tokenizer.py          # Legacy basic regex tokenizer (kept for compatibility)
│   ├── vocabulary.py         # Legacy vocabulary builder
│   ├── vectorizer.py         # Legacy BoW vectorizer
│   ├── similarity.py         # Legacy dot product / cosine similarity helpers
│   └── search.py             # Legacy basic search helper
└── tests/                    # Pytest suite
```

---

## 3. Strict Model Restriction Policy

- **Allowed Model Family & Size:** **ONLY `Qwen3-4B` (4B)** is permitted for LLM fallback translation.
- **Supported Backends:**
  - `local`: OpenAI-compatible local server (LM Studio or `llama.cpp`, default `http://localhost:1234/v1`).
  - `openrouter`: OpenRouter API (`https://openrouter.ai/api/v1`, authenticated via `OPENROUTER_API_KEY`).
- **Hard Enforcement (`src/semantic_search/model_policy.py`):**
  - Only exact allowlisted `Qwen3-4B` model identifiers are accepted:
    - OpenRouter: `qwen/qwen3-4b`, `qwen/qwen3-4b:free`
    - Local: `qwen3-4b`, `qwen/qwen3-4b`, `qwen3-4b-instruct`, `qwen3-4b-instruct-2507`, `qwen/qwen3-4b-instruct-2507`
  - Requests specifying any other model (e.g., 8B, 7B, 70B, GPT, Claude, Gemini, Llama, etc.) **MUST fail immediately** with `ModelRestrictionError` before any network request is made.
  - When querying a local server's `/v1/models` endpoint, if the server reports models and the requested model is not allowlisted, execution **MUST abort**.
  - Do **NOT** relax, wildcard, or bypass `ALLOWED_MODELS` without explicit user approval.

---

## 4. Document Versioning & Reference Rules

- When `doc.pdf` is processed from `in/`:
  - If `out_pdf/doc.pdf` and `out_md/doc.md` do not exist -> move PDF to `out_pdf/doc.pdf` and write `out_md/doc.md` (`version: 1`).
  - If `out_pdf/doc.pdf` or `out_md/doc.md` already exists -> assign the next free `_vN` suffix (`doc_v2.pdf` / `doc_v2.md`, `doc_v3.pdf` / `doc_v3.md`, etc.).
- Every file in `out_md/` **MUST** contain YAML frontmatter with:
  - `source_pdf`: relative path to the versioned PDF in `out_pdf/`
  - `original_filename`: original basename from `in/`
  - `version`: integer version (`1`, `2`, ...)
  - `pages_total`, `pages_llm_fallback`, `translated_at`, `limitations`
- Every page in the monolith Markdown file is annotated with `<!-- page: N -->` so section-level search results can report the approximate PDF page number alongside the `.md` line range.

---

## 5. Known Translation Limitations

- **Text inside images / scanned-only pages without embedded text:** Not OCR'd yet (future work).
- **Non-text visual figures (diagrams, charts, custom graphics):** Not translated into text; preserved only as structural notes if text captions exist.
- **Code snippets & Math equations:** Supported via standard fenced Markdown code blocks and LaTeX (`$...$`, `$$...$$`), bounded by PDF text extraction quality and `Qwen3-4B` page repair capability.

---

## 6. Execution Order & Commands

1. **Translate PDFs & Train Search Index:**
   ```bash
   python train.py
   ```
   Useful flags: `--backend local|openrouter`, `--llm-mode fallback|never|always`, `--workers N`, `--fast-parser`, `--skip-translate`, `--no-corpus`, `--force-retrain`.
   Multi-core CPU execution (`ProcessPoolExecutor`) automatically scales PDF page extraction, multi-PDF batches, and large Markdown chunking across Apple Silicon / multi-core CPUs; use `--workers 1` for sequential execution or `--fast-parser` to bypass `pymupdf_layout` ONNX inference on simple text PDFs.
2. **Search (Interactive TUI or Headless CLI):**
   ```bash
   # Launch Textual TUI
   python run.py

   # Headless CLI search
   python run.py --query "matrix multiplication blocking" --top-k 5
   python run.py -q "cosine similarity" --json
   ```
3. **Run Tests:**
   ```bash
   .venv/bin/pytest -v
   ```

---

## 7. Agent Coding Guidelines

- Keep `src/semantic_search/` modules small, typed (Python 3.12+ annotations), and decoupled.
- Never load entire large PDFs into a single LLM prompt; always translate/repair **per page** and assemble into one monolith `.md` file.
- Never commit generated PDFs (`in/`, `out_pdf/`), generated Markdown (`out_md/`), trained index artifacts (`index/*.json`), `.env`, `__pycache__/`, or `.DS_Store`.
- Preserve existing unit tests in `tests/` and add unit tests for any new parsing, model policy, BM25, or CLI behavior.
