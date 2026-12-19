"""Generate Plotly interactive HTML and static PNG visuals from benchmarks/v1/results.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
from plotly.subplots import make_subplots

_HERE = Path(__file__).resolve().parent
_RESULTS_PATH = _HERE / "results.json"
_CHARTS_DIR = _HERE / "charts"

_PALETTE = {
    "fast": "#2563EB",
    "onnx": "#F59E0B",
    "chunk": "#10B981",
    "bm25": "#2563EB",
    "legacy": "#EF4444",
    "build": "#8B5CF6",
    "load": "#06B6D4",
}


def _save_chart(fig: go.Figure, stem: str, width: int = 1100, height: int = 520) -> None:
    _CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    html_path = _CHARTS_DIR / f"{stem}.html"
    png_path = _CHARTS_DIR / f"{stem}.png"
    fig.write_html(html_path, include_plotlyjs="cdn")
    fig.write_image(png_path, width=width, height=height, scale=2)
    print(f"Wrote {html_path.name} and {png_path.name}")


def plot_pdf_batch(data: dict[str, Any]) -> go.Figure:
    rows = data["pdf_batch"]
    fast_rows = [r for r in rows if r["fast_parser"]]
    onnx_rows = [r for r in rows if not r["fast_parser"]]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Execution Time (Lower is Better)",
            "Throughput in Pages/sec (Higher is Better)",
        ),
        horizontal_spacing=0.12,
    )

    for label, subset, color in (
        ("Fast Parser (pymupdf_rag)", fast_rows, _PALETTE["fast"]),
        ("Layout Parser (pymupdf_layout ONNX)", onnx_rows, _PALETTE["onnx"]),
    ):
        workers = [str(r["workers"]) for r in subset]
        elapsed = [r["elapsed_sec"] for r in subset]
        pps = [r["pages_per_sec"] for r in subset]
        speedups = [f"{r['speedup_vs_1w']:.2f}x" for r in subset]

        fig.add_trace(
            go.Bar(
                name=label,
                x=workers,
                y=elapsed,
                marker_color=color,
                text=[f"{v:.2f}s<br>({s})" for v, s in zip(elapsed, speedups)],
                textposition="outside",
                legendgroup=label,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                name=label,
                x=workers,
                y=pps,
                mode="lines+markers+text",
                line={"color": color, "width": 3},
                marker={"size": 9},
                text=[f"{v:.0f}" for v in pps],
                textposition="top center",
                legendgroup=label,
                showlegend=False,
            ),
            row=1,
            col=2,
        )

    fig.update_layout(
        title="Multi-PDF Batch Translation: 20 PDFs x 5 Pages (100 Pages Total)",
        template="plotly_white",
        barmode="group",
        legend={"orientation": "h", "y": -0.18, "x": 0.5, "xanchor": "center"},
        margin={"t": 80, "b": 90, "l": 60, "r": 40},
    )
    fig.update_xaxes(title_text="Worker Processes", row=1, col=1)
    fig.update_xaxes(title_text="Worker Processes", row=1, col=2)
    fig.update_yaxes(title_text="Elapsed Time (seconds)", row=1, col=1)
    fig.update_yaxes(title_text="Throughput (pages / sec)", row=1, col=2)
    return fig


def plot_monolith_and_chunking(data: dict[str, Any]) -> go.Figure:
    mono_rows = data["pdf_monolith"]
    fast_mono = [r for r in mono_rows if r["fast_parser"]]
    onnx_mono = [r for r in mono_rows if not r["fast_parser"]]
    chunk_rows = data["chunking"]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "240-Page Monolith PDF Translation (pages/sec)",
            f"{chunk_rows[0]['files']} Markdown Files Chunking (files/sec)",
        ),
        horizontal_spacing=0.12,
    )

    mono_labels = [f"{r['workers']}w fast" for r in fast_mono] + [
        f"{r['workers']}w ONNX" for r in onnx_mono
    ]
    mono_pps = [r["pages_per_sec"] for r in fast_mono] + [
        r["pages_per_sec"] for r in onnx_mono
    ]
    mono_colors = [_PALETTE["fast"]] * len(fast_mono) + [_PALETTE["onnx"]] * len(onnx_mono)
    mono_text = [
        f"{r['pages_per_sec']:.0f} p/s<br>({r['elapsed_sec']:.2f}s)"
        for r in [*fast_mono, *onnx_mono]
    ]

    fig.add_trace(
        go.Bar(
            x=mono_labels,
            y=mono_pps,
            marker_color=mono_colors,
            text=mono_text,
            textposition="outside",
            name="Monolith PDF",
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    chunk_workers = [f"{r['workers']}w" for r in chunk_rows]
    chunk_fps = [r["files_per_sec"] for r in chunk_rows]
    chunk_text = [
        f"{r['files_per_sec']:.0f} f/s<br>({r['speedup_vs_1w']:.2f}x)"
        for r in chunk_rows
    ]
    fig.add_trace(
        go.Bar(
            x=chunk_workers,
            y=chunk_fps,
            marker_color=_PALETTE["chunk"],
            text=chunk_text,
            textposition="outside",
            name="Markdown Chunking",
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        title="Single-Worker vs Multi-Worker Scaling: Monolith PDF & Markdown Chunking",
        template="plotly_white",
        margin={"t": 80, "b": 70, "l": 60, "r": 40},
    )
    fig.update_yaxes(title_text="Throughput (pages / sec)", row=1, col=1)
    fig.update_yaxes(title_text="Throughput (files / sec)", row=1, col=2)
    fig.update_xaxes(title_text="Configuration", row=1, col=1)
    fig.update_xaxes(title_text="Worker Processes", row=1, col=2)
    return fig


def plot_search_performance(data: dict[str, Any]) -> go.Figure:
    bm25_rows = data["search"]["bm25f"]
    legacy_rows = data["search"]["legacy_bow"]
    legacy_by_scale = {r["scale"]: r for r in legacy_rows}

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Query Latency: BM25F vs Legacy BoW (log ms, Lower is Better)",
            "BM25F Index Build, Save & Load Time (ms)",
        ),
        horizontal_spacing=0.14,
    )

    scales = [f"{r['scale']} ({r['chunks']} chunks)" for r in bm25_rows]
    bm25_mean = [r["query_mean_ms"] for r in bm25_rows]
    bm25_p95 = [r["query_p95_ms"] for r in bm25_rows]
    legacy_mean = [
        legacy_by_scale[r["scale"]]["query_mean_ms"]
        if r["scale"] in legacy_by_scale
        else None
        for r in bm25_rows
    ]

    fig.add_trace(
        go.Bar(
            name="BM25F Mean (ms)",
            x=scales,
            y=bm25_mean,
            marker_color=_PALETTE["bm25"],
            text=[f"{v:.2f} ms" for v in bm25_mean],
            textposition="outside",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            name="BM25F p95 (ms)",
            x=scales,
            y=bm25_p95,
            marker_color="#60A5FA",
            text=[f"{v:.2f} ms" for v in bm25_p95],
            textposition="outside",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            name="Legacy BoW+Cosine Mean (ms)",
            x=scales,
            y=legacy_mean,
            marker_color=_PALETTE["legacy"],
            text=[f"{v:.1f} ms" if v is not None else "n/a" for v in legacy_mean],
            textposition="outside",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            name="Index Build (ms)",
            x=scales,
            y=[r["build_ms"] for r in bm25_rows],
            marker_color=_PALETTE["build"],
            text=[f"{r['build_ms']:.0f}" for r in bm25_rows],
            textposition="outside",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(
            name="Index Save (ms)",
            x=scales,
            y=[r["save_ms"] for r in bm25_rows],
            marker_color=_PALETTE["chunk"],
            text=[f"{r['save_ms']:.0f}" for r in bm25_rows],
            textposition="outside",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(
            name="Index Load (ms)",
            x=scales,
            y=[r["load_ms"] for r in bm25_rows],
            marker_color=_PALETTE["load"],
            text=[f"{r['load_ms']:.0f}" for r in bm25_rows],
            textposition="outside",
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        title="Search Performance: Pre-Trained BM25F (Inverted Postings) vs Legacy BoW+Cosine",
        template="plotly_white",
        barmode="group",
        legend={"orientation": "h", "y": -0.22, "x": 0.5, "xanchor": "center"},
        margin={"t": 80, "b": 100, "l": 65, "r": 40},
    )
    fig.update_yaxes(type="log", title_text="Query Latency (ms, log scale)", row=1, col=1)
    fig.update_yaxes(title_text="Duration (ms)", row=1, col=2)
    fig.update_xaxes(title_text="Corpus Scale", row=1, col=1)
    fig.update_xaxes(title_text="Corpus Scale", row=1, col=2)
    return fig


def main() -> None:
    data = json.loads(_RESULTS_PATH.read_text(encoding="utf-8"))
    _save_chart(plot_pdf_batch(data), "pdf_batch_scaling")
    _save_chart(plot_monolith_and_chunking(data), "pdf_monolith_and_chunking")
    _save_chart(plot_search_performance(data), "search_performance")


if __name__ == "__main__":
    main()
