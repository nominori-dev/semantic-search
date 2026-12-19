from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from semantic_search.bm25 import StructureBM25Index
from semantic_search.chunker import MarkdownChunk, load_markdown_chunks
from semantic_search.model_policy import (
    DEFAULT_LOCAL_BASE_URL,
    DEFAULT_LOCAL_MODEL,
    DEFAULT_OPENROUTER_MODEL,
    ModelRestrictionError,
    RestrictedLLMClient,
)
from semantic_search.pdf_translator import TranslationResult, translate_incoming_pdfs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="train.py",
        description="Translate incoming PDFs to Markdown and train the structure-aware BM25F index.",
    )
    parser.add_argument(
        "--in-dir",
        type=Path,
        default=Path("in"),
        help="Directory containing incoming PDFs (default: in)",
    )
    parser.add_argument(
        "--out-pdf-dir",
        type=Path,
        default=Path("out_pdf"),
        help="Directory for processed versioned PDFs (default: out_pdf)",
    )
    parser.add_argument(
        "--out-md-dir",
        type=Path,
        default=Path("out_md"),
        help="Directory for translated Markdown files (default: out_md)",
    )
    parser.add_argument(
        "--index-path",
        type=Path,
        default=Path("index/bm25_index.json"),
        help="Output path for trained BM25F JSON index (default: index/bm25_index.json)",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        type=Path,
        default=None,
        help="Custom Markdown source directories (overrides out_md + corpus)",
    )
    parser.add_argument(
        "--backend",
        choices=("local", "openrouter"),
        default="local",
        help="LLM backend for page fallback repair (default: local)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Allowlisted Qwen3-4B model identifier",
    )
    parser.add_argument(
        "--local-url",
        type=str,
        default=None,
        help="Override base URL for local OpenAI-compatible server",
    )
    parser.add_argument(
        "--llm-mode",
        choices=("fallback", "never", "always"),
        default="fallback",
        help="When to invoke Qwen3-4B page repair (default: fallback)",
    )
    parser.add_argument(
        "--skip-translate",
        action="store_true",
        help="Skip Stage 1 PDF-to-Markdown translation",
    )
    parser.add_argument(
        "--no-corpus",
        action="store_true",
        help="Exclude built-in corpus/ directory when training index",
    )
    parser.add_argument(
        "--force-retrain",
        action="store_true",
        help="Rebuild the BM25F index even if an existing index file is present",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=1200,
        help="Maximum character target per Markdown chunk (default: 1200)",
    )
    parser.add_argument(
        "-w",
        "--workers",
        type=int,
        default=0,
        help="Worker processes for parallel PDF parsing & chunking (default: 0 = auto)",
    )
    parser.add_argument(
        "--fast-parser",
        action="store_true",
        help="Bypass ML layout detection (pymupdf_layout) for ~10x faster deterministic PDF extraction",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show detailed translation and indexing output",
    )
    return parser


def _render_translation_summary(
    console: Console,
    results: list[TranslationResult],
    verbose: bool = False,
) -> None:
    if not results:
        console.print("[dim]Stage 1: No incoming PDFs translated.[/dim]")
        return

    table = Table(title="Stage 1: PDF-to-Markdown Translation Summary")
    table.add_column("Document", style="cyan")
    table.add_column("Version", justify="right")
    table.add_column("Pages", justify="right")
    table.add_column("LLM Fallback Pages", justify="right")
    table.add_column("Warnings", style="yellow")

    for res in results:
        doc_ref = (
            getattr(res, "out_md", None)
            or getattr(res, "md_path", None)
            or getattr(res, "original_pdf", None)
            or getattr(res, "original_filename", None)
            or str(res)
        )
        doc_name = doc_ref.name if isinstance(doc_ref, Path) else Path(str(doc_ref)).name
        version = getattr(res, "version", "?")
        pages_total = getattr(res, "pages_total", "?")
        fallback = getattr(res, "pages_fallback", None)
        if fallback is None:
            fallback = getattr(res, "pages_llm_fallback", 0)
        fallback_count = len(fallback) if isinstance(fallback, (list, tuple, set)) else fallback

        fallback_errors = getattr(res, "fallback_errors", None)
        warnings = getattr(res, "warnings", None)
        if isinstance(fallback_errors, dict) and fallback_errors:
            warnings_str = "; ".join(
                f"p{page}: {msg}" for page, msg in sorted(fallback_errors.items())
            )
        elif warnings:
            warnings_str = "; ".join(str(w) for w in warnings)
        else:
            warnings_str = "none"

        table.add_row(
            str(doc_name),
            f"v{version}",
            str(pages_total),
            str(fallback_count),
            warnings_str,
        )

    console.print(table)
    if verbose:
        for res in results:
            pdf_ref = (
                getattr(res, "out_pdf", None)
                or getattr(res, "pdf_path", None)
                or getattr(res, "source_pdf", None)
            )
            if pdf_ref:
                console.print(f"  [dim]Archived PDF:[/dim] {pdf_ref}")


def _render_index_summary(
    console: Console,
    index_path: Path,
    stats: dict[str, int],
    source_dirs: list[Path],
    verbose: bool = False,
) -> None:
    table = Table(title="Stage 2: BM25F Index Training Summary")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right", style="green")

    table.add_row("Documents", str(stats.get("documents", 0)))
    table.add_row("Chunks", str(stats.get("chunks", 0)))
    table.add_row("Vocabulary Size", str(stats.get("vocab_size", 0)))
    table.add_row("Index Path", str(index_path))
    console.print(table)

    if verbose:
        joined = ", ".join(str(p) for p in source_dirs) if source_dirs else "(none)"
        console.print(f"  [dim]Source directories:[/dim] {joined}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    console = Console()
    err_console = Console(stderr=True)

    selected_model = (
        args.model
        if args.model is not None
        else (
            DEFAULT_OPENROUTER_MODEL
            if args.backend == "openrouter"
            else DEFAULT_LOCAL_MODEL
        )
    )
    selected_base_url = (
        args.local_url
        if args.local_url is not None
        else (DEFAULT_LOCAL_BASE_URL if args.backend == "local" else None)
    )

    llm_client: RestrictedLLMClient | None = None
    if args.model is not None or (not args.skip_translate and args.llm_mode != "never"):
        try:
            client_kwargs: dict[str, Any] = {
                "backend": args.backend,
                "model": selected_model,
            }
            if selected_base_url is not None:
                client_kwargs["base_url"] = selected_base_url
            llm_client = RestrictedLLMClient(**client_kwargs)
        except ModelRestrictionError as exc:
            err_console.print(f"[bold red]Model restriction error:[/bold red] {exc}")
            return 2
        except (ValueError, RuntimeError) as exc:
            err_console.print(f"[bold red]LLM client configuration error:[/bold red] {exc}")
            return 1

    if args.llm_mode == "never":
        llm_client = None

    # Stage 1: PDF -> Markdown translation
    workers_arg = args.workers if args.workers and args.workers > 0 else None
    t_stage1 = time.perf_counter()
    if not args.skip_translate:
        args.out_pdf_dir.mkdir(parents=True, exist_ok=True)
        args.out_md_dir.mkdir(parents=True, exist_ok=True)
        if args.in_dir.exists():
            translate_kwargs: dict[str, Any] = {
                "in_dir": args.in_dir,
                "out_pdf_dir": args.out_pdf_dir,
                "out_md_dir": args.out_md_dir,
                "llm_client": llm_client,
                "llm_mode": args.llm_mode,
            }
            if workers_arg is not None:
                translate_kwargs["workers"] = workers_arg
            if args.fast_parser:
                translate_kwargs["fast_parser"] = True
            results = translate_incoming_pdfs(**translate_kwargs)
        else:
            results = []
            if args.verbose:
                console.print(f"[yellow]Input directory does not exist:[/yellow] {args.in_dir}")
        _render_translation_summary(console, results, verbose=args.verbose)
        if args.verbose:
            console.print(f"  [dim]Stage 1 elapsed:[/dim] {time.perf_counter() - t_stage1:.2f}s")
    elif args.verbose:
        console.print("[dim]Stage 1 skipped (--skip-translate).[/dim]")

    # Stage 2: Markdown chunking & BM25F index training
    t_stage2 = time.perf_counter()
    if args.sources:
        source_dirs = list(args.sources)
    else:
        source_dirs = []
        if args.out_md_dir.exists():
            source_dirs.append(args.out_md_dir)
        if not args.no_corpus:
            corpus_dir = Path("corpus")
            if corpus_dir.exists():
                source_dirs.append(corpus_dir)

    if source_dirs:
        chunk_kwargs: dict[str, Any] = {"max_chars": args.max_chars}
        if workers_arg is not None:
            chunk_kwargs["workers"] = workers_arg
        chunks = load_markdown_chunks(source_dirs, **chunk_kwargs)
    else:
        chunks = []
    if not chunks:
        console.print(
            "[yellow]Warning: No Markdown chunks found in configured source directories.[/yellow]"
        )

    index = StructureBM25Index.build(chunks)
    args.index_path.parent.mkdir(parents=True, exist_ok=True)
    index.save(args.index_path)

    stats = index.stats()
    _render_index_summary(
        console,
        index_path=args.index_path,
        stats=stats,
        source_dirs=source_dirs,
        verbose=args.verbose,
    )
    if args.verbose:
        console.print(f"  [dim]Stage 2 elapsed:[/dim] {time.perf_counter() - t_stage2:.2f}s")
    return 0
