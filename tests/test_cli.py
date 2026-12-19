from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from semantic_search import (
    ModelRestrictionError,
    RestrictedLLMClient,
    StructureBM25Index,
    main as package_main,
)
from semantic_search import cli_run, cli_train
from semantic_search.pdf_translator import TranslationResult
from semantic_search.tui import SearchTUIApp

SAMPLE_MD = """---
title: Matrix Multiplication Optimization
source_pdf: out_pdf/matmul.pdf
version: 1
---

<!-- page: 1 -->

# Matrix Multiplication Blocking

Cache-blocked matrix multiplication improves spatial and temporal locality.

```python
def blocked_matmul(a, b, block_size=64):
    return block_size
```

<!-- page: 2 -->

## Roofline Analysis

Arithmetic intensity is bounded by memory bandwidth and peak FLOPs:

$$I = \\frac{2N^3}{3N^2 \\cdot 8}$$
"""


def _write_sample_md(out_md_dir: Path, filename: str = "matmul.md") -> Path:
    out_md_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_md_dir / filename
    md_path.write_text(SAMPLE_MD, encoding="utf-8")
    return md_path


def test_package_exports() -> None:
    assert package_main is cli_run.main
    assert StructureBM25Index is not None
    assert RestrictedLLMClient is not None
    assert issubclass(ModelRestrictionError, Exception)


def test_cli_train_skip_translate_no_corpus(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_md_dir = tmp_path / "out_md"
    _write_sample_md(out_md_dir)
    index_path = tmp_path / "index" / "bm25_index.json"

    exit_code = cli_train.main(
        [
            "--skip-translate",
            "--no-corpus",
            "--out-md-dir",
            str(out_md_dir),
            "--index-path",
            str(index_path),
            "--verbose",
        ]
    )

    assert exit_code == 0
    assert index_path.exists()
    loaded = StructureBM25Index.load(index_path)
    stats = loaded.stats()
    assert stats["documents"] == 1
    assert stats["chunks"] >= 2

    out = capsys.readouterr().out
    assert "BM25F Index Training Summary" in out


def test_cli_train_with_mocked_pdf_translation(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    (in_dir / "sample.pdf").write_bytes(b"%PDF-1.4\n")
    out_pdf_dir = tmp_path / "out_pdf"
    out_md_dir = tmp_path / "out_md"
    index_path = tmp_path / "index" / "bm25_index.json"

    def fake_translate(
        in_dir: Path,
        out_pdf_dir: Path,
        out_md_dir: Path,
        llm_client: RestrictedLLMClient | None = None,
        llm_mode: str = "fallback",
        base_dir: Path | None = None,
    ) -> list[TranslationResult]:
        md_file = _write_sample_md(out_md_dir, "sample.md")
        pdf_file = out_pdf_dir / "sample.pdf"
        pdf_file.write_bytes(b"%PDF-1.4\n")
        return [
            TranslationResult(
                original_pdf=in_dir / "sample.pdf",
                out_pdf=pdf_file,
                out_md=md_file,
                version=1,
                pages_total=2,
                pages_fallback=[2],
                fallback_errors={},
            )
        ]

    with patch("semantic_search.cli_train.translate_incoming_pdfs", side_effect=fake_translate):
        exit_code = cli_train.main(
            [
                "--in-dir",
                str(in_dir),
                "--out-pdf-dir",
                str(out_pdf_dir),
                "--out-md-dir",
                str(out_md_dir),
                "--index-path",
                str(index_path),
                "--no-corpus",
            ]
        )

    assert exit_code == 0
    assert index_path.exists()
    out = capsys.readouterr().out
    assert "v1" in out
    assert "sample.md" in out


@pytest.mark.parametrize(
    ("backend", "model"),
    [
        ("local", "gpt-4o"),
        ("local", "qwen3-8b"),
        ("openrouter", "anthropic/claude-3.5-sonnet"),
    ],
)
def test_cli_train_rejects_disallowed_model(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    backend: str,
    model: str,
) -> None:
    index_path = tmp_path / "index" / "bm25_index.json"
    exit_code = cli_train.main(
        [
            "--skip-translate",
            "--no-corpus",
            "--backend",
            backend,
            "--model",
            model,
            "--index-path",
            str(index_path),
        ]
    )

    assert exit_code == 2
    assert not index_path.exists()
    err = capsys.readouterr().err
    assert "Model restriction error" in err


def test_cli_run_missing_index(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    missing_index = tmp_path / "missing" / "bm25_index.json"
    exit_code = cli_run.main(["--index-path", str(missing_index), "--query", "blocking"])

    assert exit_code == 1
    err = " ".join(capsys.readouterr().err.split())
    assert "python train.py" in err


def test_cli_run_headless_and_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_md_dir = tmp_path / "out_md"
    _write_sample_md(out_md_dir)
    index_path = tmp_path / "index" / "bm25_index.json"

    assert (
        cli_train.main(
            [
                "--skip-translate",
                "--no-corpus",
                "--out-md-dir",
                str(out_md_dir),
                "--index-path",
                str(index_path),
            ]
        )
        == 0
    )
    capsys.readouterr()

    # Headless Rich output with positional query
    exit_code = cli_run.main(
        ["blocked_matmul", "--index-path", str(index_path), "--top-k", "3"]
    )
    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert "Matrix Multiplication Blocking" in stdout
    assert "out_pdf/matmul.pdf" in stdout

    # Headless JSON output with --query
    exit_code = cli_run.main(
        ["--query", "roofline", "--index-path", str(index_path), "--json"]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert isinstance(payload, list)
    assert len(payload) >= 1
    top = payload[0]
    assert top["rank"] == 1
    assert top["score"] > 0
    assert top["source_pdf"] == "out_pdf/matmul.pdf"
    assert top["page_hint"] == 2
    assert "roofline" in top["matched_terms"]
    assert "Roofline Analysis" in top["raw_text"]


def test_cli_run_headless_empty_query_errors_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out_md_dir = tmp_path / "out_md"
    _write_sample_md(out_md_dir)
    index_path = tmp_path / "index" / "bm25_index.json"
    cli_train.main(
        [
            "--skip-translate",
            "--no-corpus",
            "--out-md-dir",
            str(out_md_dir),
            "--index-path",
            str(index_path),
        ]
    )
    capsys.readouterr()

    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    exit_code = cli_run.main(["--index-path", str(index_path), "--headless"])
    assert exit_code == 2
    err = capsys.readouterr().err
    assert "non-empty search query" in err


def test_tui_app_search_and_filter_cycle(tmp_path: Path) -> None:
    out_md_dir = tmp_path / "out_md"
    _write_sample_md(out_md_dir)
    index_path = tmp_path / "index" / "bm25_index.json"
    cli_train.main(
        [
            "--skip-translate",
            "--no-corpus",
            "--out-md-dir",
            str(out_md_dir),
            "--index-path",
            str(index_path),
        ]
    )
    index = StructureBM25Index.load(index_path)

    async def _exercise_tui() -> None:
        app = SearchTUIApp(index=index, initial_query="blocking", top_k=10)
        async with app.run_test() as pilot:
            await pilot.pause()
            table = app.query_one("#results-table")
            assert table.row_count >= 1
            status = str(app.query_one("#status-bar").render())
            assert "Filter: all" in status

            # Cycle filter: all -> out_md -> corpus
            await pilot.press("f")
            await pilot.pause()
            assert app.source_filter == "out_md"
            assert table.row_count >= 1

            await pilot.press("f")
            await pilot.pause()
            assert app.source_filter == "corpus"
            assert table.row_count == 0

            await pilot.press("f")
            await pilot.pause()
            assert app.source_filter is None
            assert table.row_count >= 1

            # Focus search input and run a new search
            await pilot.press("/")
            search_input = app.query_one("#search-input")
            search_input.value = "roofline"
            await pilot.press("enter")
            await pilot.pause()
            assert table.row_count >= 1
            meta_text = str(app.query_one("#preview-meta").render())
            assert "out_pdf/matmul.pdf" in meta_text

    asyncio.run(_exercise_tui())


def test_root_cli_wrappers_help() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    for script in ("train.py", "run.py", "main.py"):
        proc = subprocess.run(
            [sys.executable, str(repo_root / script), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{script} --help failed: {proc.stderr}"


def test_cli_train_workers_and_fast_parser_flags(tmp_path: Path) -> None:
    import pymupdf as fitz

    in_dir = tmp_path / "in"
    out_pdf_dir = tmp_path / "out_pdf"
    out_md_dir = tmp_path / "out_md"
    index_path = tmp_path / "index" / "bm25_index.json"
    in_dir.mkdir()

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Fast Parser Heading\n\nContent processed with fast parser.")
    doc.save(in_dir / "sample.pdf")
    doc.close()

    exit_code = cli_train.main(
        [
            "--in-dir",
            str(in_dir),
            "--out-pdf-dir",
            str(out_pdf_dir),
            "--out-md-dir",
            str(out_md_dir),
            "--index-path",
            str(index_path),
            "--llm-mode",
            "never",
            "--no-corpus",
            "--workers",
            "2",
            "--fast-parser",
            "--verbose",
        ]
    )
    assert exit_code == 0
    assert (out_pdf_dir / "sample.pdf").exists()
    assert (out_md_dir / "sample.md").exists()
    idx = StructureBM25Index.load(index_path)
    hits = idx.search("fast parser", top_k=3)
    assert hits and hits[0].chunk.doc_path.endswith("sample.md")
