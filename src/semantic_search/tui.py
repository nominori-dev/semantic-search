from __future__ import annotations

from typing import Any

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import DataTable, Footer, Header, Input, Markdown, Static

from semantic_search.bm25 import SearchHit, StructureBM25Index


def _get_chunk_doc(chunk: Any) -> str:
    for attr in ("doc_path", "source_path", "file_path", "md_path", "document"):
        val = getattr(chunk, attr, None)
        if val:
            return str(val)
    return "(unknown)"


def _get_heading_display(chunk: Any) -> str:
    heading_path = getattr(chunk, "heading_path", None)
    if isinstance(heading_path, (list, tuple)):
        parts = [str(p).strip() for p in heading_path if str(p).strip()]
        if parts:
            return " > ".join(parts)
    elif isinstance(heading_path, str) and heading_path.strip():
        return heading_path.strip()

    for attr in ("heading", "title", "section"):
        val = getattr(chunk, attr, None)
        if val:
            return str(val)
    return "(root)"


def _get_line_range_display(chunk: Any) -> str:
    start_line = getattr(chunk, "line_start", None)
    if start_line is None:
        start_line = getattr(chunk, "start_line", None)
    end_line = getattr(chunk, "line_end", None)
    if end_line is None:
        end_line = getattr(chunk, "end_line", None)
    if start_line is not None and end_line is not None:
        return f"L{start_line}-L{end_line}"
    if start_line is not None:
        return f"L{start_line}"
    return "n/a"


class SearchTUIApp(App[None]):
    """Interactive Textual search UI over a trained StructureBM25Index."""

    TITLE = "semantic-search"
    SUB_TITLE = "Structure-Aware Section & Document Search"

    CSS = """
    Screen {
        layout: vertical;
    }

    #top-bar {
        height: auto;
        padding: 1 1 0 1;
    }

    #search-input {
        width: 1fr;
    }

    #status-bar {
        padding: 0 1 1 1;
        color: $text-muted;
        height: auto;
    }

    #main-split {
        height: 1fr;
        padding: 0 1 1 1;
    }

    #results-pane {
        width: 48%;
        height: 1fr;
        border: solid $primary-darken-2;
        margin-right: 1;
    }

    #results-table {
        height: 1fr;
        width: 1fr;
    }

    #preview-scroll {
        width: 52%;
        height: 1fr;
        border: solid $secondary-darken-2;
        padding: 1;
    }

    #preview-meta {
        background: $panel;
        padding: 1;
        margin-bottom: 1;
        border-bottom: solid $primary-darken-3;
        height: auto;
    }

    #preview-markdown {
        height: auto;
    }
    """

    BINDINGS = [
        Binding("/", "focus_search", "Focus Search"),
        Binding("enter", "run_search", "Search"),
        Binding("f", "cycle_filter", "Filter Source"),
        Binding("q", "quit", "Quit"),
    ]

    _FILTER_CYCLE: tuple[str | None, ...] = (None, "out_md", "corpus")

    def __init__(
        self,
        index: StructureBM25Index,
        initial_query: str = "",
        top_k: int = 15,
        source_filter: str | None = None,
    ) -> None:
        super().__init__()
        self.index = index
        self.initial_query = initial_query
        self.top_k = top_k
        self.source_filter = source_filter
        self._hits: list[SearchHit] = []

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        with Vertical(id="top-bar"):
            yield Input(
                value=self.initial_query,
                placeholder="Type search query (press / to focus, Enter to search)...",
                id="search-input",
            )
            yield Static("", id="status-bar")
        with Horizontal(id="main-split"):
            with Vertical(id="results-pane"):
                yield DataTable(id="results-table", cursor_type="row")
            with VerticalScroll(id="preview-scroll"):
                yield Static("", id="preview-meta")
                yield Markdown("", id="preview-markdown")
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#results-table", DataTable)
        table.add_columns("Rank", "Score", "Document / PDF", "Section Heading")
        self._update_status(hit_count=0)

        if self.initial_query.strip():
            self._perform_search(self.initial_query)
            if self._hits:
                table.focus()
        else:
            self._clear_preview(
                "Enter a query above and press Enter to search indexed Markdown sections."
            )
            self.query_one("#search-input", Input).focus()

    def action_focus_search(self) -> None:
        self.query_one("#search-input", Input).focus()

    def action_run_search(self) -> None:
        query = self.query_one("#search-input", Input).value
        self._perform_search(query)

    def action_cycle_filter(self) -> None:
        if self.source_filter in self._FILTER_CYCLE:
            idx = self._FILTER_CYCLE.index(self.source_filter)
            self.source_filter = self._FILTER_CYCLE[(idx + 1) % len(self._FILTER_CYCLE)]
        else:
            self.source_filter = self._FILTER_CYCLE[0]

        query = self.query_one("#search-input", Input).value
        if query.strip():
            self._perform_search(query)
        else:
            self._update_status(hit_count=len(self._hits))

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self._perform_search(event.value)

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        self._show_hit_at_row(event.cursor_row)

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        self._show_hit_at_row(event.cursor_row)

    def _update_status(self, hit_count: int) -> None:
        stats = self.index.stats()
        docs = stats.get("documents", 0)
        chunks = stats.get("chunks", 0)
        active_filter = self.source_filter or "all"
        status = (
            f"Docs: {docs}  |  Chunks: {chunks}  |  "
            f"Filter: {active_filter}  |  Hits: {hit_count}"
        )
        self.query_one("#status-bar", Static).update(status)

    def _perform_search(self, query: str) -> None:
        table = self.query_one("#results-table", DataTable)
        table.clear()
        cleaned = query.strip()
        if not cleaned:
            self._hits = []
            self._update_status(hit_count=0)
            self._clear_preview("Enter a query above to search.")
            return

        self._hits = self.index.search(
            cleaned,
            top_k=self.top_k,
            source_filter=self.source_filter,
        )
        for rank, hit in enumerate(self._hits, start=1):
            chunk = hit.chunk
            doc_label = getattr(chunk, "source_pdf", None) or _get_chunk_doc(chunk)
            heading = _get_heading_display(chunk)
            table.add_row(
                str(rank),
                f"{hit.score:.3f}",
                str(doc_label),
                heading,
                key=str(rank),
            )

        self._update_status(hit_count=len(self._hits))
        if self._hits:
            table.move_cursor(row=0, column=0)
            self._show_hit_at_row(0)
        else:
            self._clear_preview(f"No matches found for '{cleaned}'.")

    def _show_hit_at_row(self, row_index: int) -> None:
        if row_index < 0 or row_index >= len(self._hits):
            return
        hit = self._hits[row_index]
        chunk = hit.chunk
        doc = _get_chunk_doc(chunk)
        source_pdf = getattr(chunk, "source_pdf", None) or "n/a"
        page_hint = getattr(chunk, "page_hint", None)
        page_display = str(page_hint) if page_hint is not None else "n/a"
        lines_display = _get_line_range_display(chunk)
        matched_terms = getattr(hit, "matched_terms", None) or []
        terms_display = ", ".join(str(t) for t in matched_terms) if matched_terms else "n/a"

        meta_text = (
            f"[b]Document:[/b] {doc}\n"
            f"[b]Source PDF:[/b] {source_pdf}   [b]Page:[/b] {page_display}   "
            f"[b]Lines:[/b] {lines_display}\n"
            f"[b]Matched Terms:[/b] {terms_display}"
        )
        self.query_one("#preview-meta", Static).update(meta_text)
        raw_text = getattr(chunk, "raw_text", "") or ""
        self.query_one("#preview-markdown", Markdown).update(raw_text)
        self.query_one("#preview-scroll", VerticalScroll).scroll_home(animate=False)

    def _clear_preview(self, message: str) -> None:
        self.query_one("#preview-meta", Static).update(message)
        self.query_one("#preview-markdown", Markdown).update("")
