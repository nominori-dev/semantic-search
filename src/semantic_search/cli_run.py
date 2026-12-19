from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from semantic_search.bm25 import SearchHit, StructureBM25Index


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="Search indexed Markdown sections via headless CLI or Textual TUI.",
    )
    parser.add_argument(
        "query",
        nargs="?",
        default=None,
        help="Optional search query (runs headless search when provided)",
    )
    parser.add_argument(
        "-q",
        "--query",
        dest="query_flag",
        default=None,
        help="Search query string (runs headless search)",
    )
    parser.add_argument(
        "--index-path",
        type=Path,
        default=Path("index/bm25_index.json"),
        help="Path to trained BM25F index JSON (default: index/bm25_index.json)",
    )
    parser.add_argument(
        "-k",
        "--top-k",
        type=int,
        default=10,
        help="Maximum number of search results to display (default: 10)",
    )
    parser.add_argument(
        "-s",
        "--source",
        type=str,
        default=None,
        help="Optional source filter (e.g., out_md, corpus, or filename substring)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit search results as a JSON array (headless mode)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Force headless CLI mode even when no query argument is provided",
    )
    parser.add_argument(
        "--tui",
        action="store_true",
        help="Force interactive Textual TUI mode (optionally pre-populated with query)",
    )
    return parser


def _chunk_path(chunk: Any) -> str:
    for attr in ("doc_path", "source_path", "file_path", "md_path", "document"):
        val = getattr(chunk, attr, None)
        if val:
            return str(val)
    return "(unknown)"


def _chunk_lines(chunk: Any) -> tuple[int | None, int | None]:
    start_line = getattr(chunk, "line_start", None)
    if start_line is None:
        start_line = getattr(chunk, "start_line", None)
    end_line = getattr(chunk, "line_end", None)
    if end_line is None:
        end_line = getattr(chunk, "end_line", None)
    return start_line, end_line


def _chunk_heading_path(chunk: Any) -> list[str]:
    heading_path = getattr(chunk, "heading_path", None)
    if isinstance(heading_path, (list, tuple)):
        return [str(p).strip() for p in heading_path if str(p).strip()]
    if isinstance(heading_path, str) and heading_path.strip():
        return [heading_path.strip()]
    for attr in ("heading", "title", "section"):
        val = getattr(chunk, attr, None)
        if val:
            return [str(val)]
    return []


def _chunk_snippet(hit: SearchHit, max_len: int = 240) -> str:
    snippet = getattr(hit, "snippet", None)
    if isinstance(snippet, str) and snippet.strip():
        return snippet.strip()
    raw_text = getattr(hit.chunk, "raw_text", "") or ""
    collapsed = " ".join(raw_text.split())
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[: max_len - 3].rstrip() + "..."


def hit_to_dict(hit: SearchHit, rank: int) -> dict[str, Any]:
    chunk = hit.chunk
    matched_terms = [str(t) for t in (getattr(hit, "matched_terms", None) or [])]
    source_pdf = getattr(chunk, "source_pdf", None)
    page_hint = getattr(chunk, "page_hint", None)
    start_line, end_line = _chunk_lines(chunk)
    return {
        "rank": rank,
        "score": float(hit.score),
        "document": _chunk_path(chunk),
        "heading_path": _chunk_heading_path(chunk),
        "line_start": start_line,
        "line_end": end_line,
        "source_pdf": str(source_pdf) if source_pdf is not None else None,
        "page_hint": page_hint,
        "matched_terms": matched_terms,
        "snippet": _chunk_snippet(hit),
        "raw_text": getattr(chunk, "raw_text", "") or "",
    }


def _render_rich_hits(console: Console, query: str, hits: list[SearchHit]) -> None:
    if not hits:
        console.print(f"[yellow]No matching sections found for:[/yellow] {query}")
        return

    console.print(f"[bold]Search results for:[/bold] [cyan]{query}[/cyan] ({len(hits)} hits)\n")
    for rank, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        heading_parts = _chunk_heading_path(chunk)
        heading_str = " > ".join(heading_parts) if heading_parts else "(root)"
        doc_path = _chunk_path(chunk)
        start_line, end_line = _chunk_lines(chunk)
        if start_line is not None and end_line is not None:
            location = f"{doc_path}:L{start_line}-L{end_line}"
        elif start_line is not None:
            location = f"{doc_path}:L{start_line}"
        else:
            location = doc_path

        source_pdf = getattr(chunk, "source_pdf", None)
        page_hint = getattr(chunk, "page_hint", None)
        matched_terms = getattr(hit, "matched_terms", None) or []
        snippet = _chunk_snippet(hit)

        body = Text()
        body.append("Heading: ", style="bold")
        body.append(f"{heading_str}\n")
        body.append("Markdown: ", style="bold")
        body.append(f"{location}\n", style="cyan")
        if source_pdf:
            pdf_info = str(source_pdf)
            if page_hint is not None:
                pdf_info += f" (page {page_hint})"
            body.append("Source PDF: ", style="bold")
            body.append(f"{pdf_info}\n", style="green")
        elif page_hint is not None:
            body.append("Page Hint: ", style="bold")
            body.append(f"{page_hint}\n")
        if matched_terms:
            body.append("Matched Terms: ", style="bold")
            body.append(", ".join(str(t) for t in matched_terms) + "\n", style="magenta")
        if snippet:
            body.append("Snippet: ", style="bold")
            body.append(snippet)

        title = f"#{rank}  Score: {hit.score:.4f}"
        console.print(Panel(body, title=title, title_align="left", border_style="blue"))


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    err_console = Console(stderr=True)
    effective_query = args.query_flag if args.query_flag is not None else args.query

    if not args.index_path.exists():
        err_console.print(
            f"[bold red]Index not found:[/bold red] {args.index_path}. "
            "Run [bold]python train.py[/bold] first to build the search index."
        )
        return 1

    index = StructureBM25Index.load(args.index_path)

    launch_tui = args.tui or (
        effective_query is None and not args.headless and not args.json
    )
    if launch_tui:
        from semantic_search.tui import SearchTUIApp

        app = SearchTUIApp(
            index=index,
            initial_query=effective_query or "",
            top_k=args.top_k,
            source_filter=args.source,
        )
        app.run()
        return 0

    if effective_query is None or not effective_query.strip():
        if sys.stdin.isatty() and not args.json:
            try:
                effective_query = input("Search: ").strip()
            except (EOFError, KeyboardInterrupt):
                err_console.print("\nSearch cancelled.")
                return 1
        if not effective_query or not effective_query.strip():
            err_console.print("[bold red]Error:[/bold red] A non-empty search query is required.")
            return 2

    hits = index.search(
        effective_query,
        top_k=args.top_k,
        source_filter=args.source,
    )

    if args.json:
        payload = [hit_to_dict(hit, rank) for rank, hit in enumerate(hits, start=1)]
        print(json.dumps(payload, indent=2))
        return 0

    console = Console()
    _render_rich_hits(console, effective_query, hits)
    return 0
