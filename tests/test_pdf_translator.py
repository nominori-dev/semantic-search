"""Unit tests for deterministic PDF-to-Markdown translation and versioning."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pymupdf as fitz
import pytest

from semantic_search.model_policy import ModelRestrictionError, RestrictedLLMClient
from semantic_search.pdf_translator import (
    TranslationResult,
    assess_page_quality,
    next_versioned_paths,
    translate_incoming_pdfs,
    translate_pdf,
)


def _create_pdf(path: Path, pages: list[str], title: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    if title is not None:
        doc.set_metadata({"title": title})
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()
    return path


def test_next_versioned_paths_increments_on_collisions(tmp_path: Path) -> None:
    out_pdf = tmp_path / "out_pdf"
    out_md = tmp_path / "out_md"
    out_pdf.mkdir()
    out_md.mkdir()

    p1, m1, v1 = next_versioned_paths("paper.pdf", out_pdf, out_md)
    assert (p1, m1, v1) == (out_pdf / "paper.pdf", out_md / "paper.md", 1)

    p1.write_bytes(b"pdf1")
    p2, m2, v2 = next_versioned_paths("paper.pdf", out_pdf, out_md)
    assert (p2, m2, v2) == (out_pdf / "paper_v2.pdf", out_md / "paper_v2.md", 2)

    m2.write_text("md2", encoding="utf-8")
    p3, m3, v3 = next_versioned_paths("paper.pdf", out_pdf, out_md)
    assert (p3, m3, v3) == (out_pdf / "paper_v3.pdf", out_md / "paper_v3.md", 3)


def test_assess_page_quality_heuristics() -> None:
    clean_raw = "Section 1\n\nThis is a clean paragraph explaining matrix blocking in cache lines."
    clean_md = "# Section 1\n\nThis is a clean paragraph explaining matrix blocking in cache lines."
    assert assess_page_quality(clean_raw, clean_md) == (False, [])

    needs_garbled, reasons_garbled = assess_page_quality("Hello \ufffd world", "Hello \ufffd world")
    assert needs_garbled is True
    assert "garbled_characters" in reasons_garbled

    needs_cid, reasons_cid = assess_page_quality("Glyph (cid:42) missing", "Glyph (cid:42) missing")
    assert needs_cid is True
    assert "garbled_characters" in reasons_cid

    needs_empty, reasons_empty = assess_page_quality("Non-empty raw text", "   ")
    assert needs_empty is True
    assert "empty_markdown" in reasons_empty

    needs_math, reasons_math = assess_page_quality(
        "Compute ∑ x_i ≈ ∫ f(x) dx", "Compute ∑ x_i ≈ ∫ f(x) dx"
    )
    assert needs_math is True
    assert "broken_math_without_latex" in reasons_math
    assert assess_page_quality(
        "Compute $$\\sum x_i \\approx \\int f(x) dx$$",
        "Compute $$\\sum x_i \\approx \\int f(x) dx$$",
    ) == (False, [])

    code_raw = "def dot(a, b):\n    return sum(x * y for x, y in zip(a, b))"
    needs_code, reasons_code = assess_page_quality(code_raw, code_raw)
    assert needs_code is True
    assert "unfenced_code_block" in reasons_code
    assert assess_page_quality(code_raw, f"```python\n{code_raw}\n```") == (False, [])

    fragmented_raw = "\n".join([f"column_{i} value_{i}" for i in range(18)])
    assert len(fragmented_raw) >= 200
    needs_frag, reasons_frag = assess_page_quality(fragmented_raw, fragmented_raw)
    assert needs_frag is True
    assert "fragmented_layout" in reasons_frag


def test_translate_pdf_creates_versioned_monolith_and_moves_pdf(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_pdf_dir = tmp_path / "out_pdf"
    out_md_dir = tmp_path / "out_md"

    pdf_1 = _create_pdf(
        in_dir / "notes.pdf",
        [
            "Introduction to Semantic Search\n\nBM25F ranks structured documents by field.",
            "Second Page\n\nTokens from headings carry higher weight than body text.",
        ],
        title="Semantic Search Notes",
    )

    res1 = translate_pdf(
        pdf_path=pdf_1,
        out_pdf_dir=out_pdf_dir,
        out_md_dir=out_md_dir,
        llm_mode="never",
        base_dir=tmp_path,
    )

    assert isinstance(res1, TranslationResult)
    assert res1.version == 1
    assert res1.pages_total == 2
    assert res1.pages_fallback == []
    assert res1.fallback_errors == {}
    assert not pdf_1.exists()
    assert res1.out_pdf == out_pdf_dir / "notes.pdf"
    assert res1.out_md == out_md_dir / "notes.md"
    assert res1.out_pdf.exists()

    md_content = res1.out_md.read_text(encoding="utf-8")
    assert 'title: "Semantic Search Notes"' in md_content
    assert 'source_pdf: "out_pdf/notes.pdf"' in md_content
    assert 'original_filename: "notes.pdf"' in md_content
    assert "version: 1" in md_content
    assert "pages_total: 2" in md_content
    assert "pages_llm_fallback: []" in md_content
    assert "translated_at:" in md_content
    assert "limitations:" in md_content
    assert "> **Source PDF:** [notes.pdf](out_pdf/notes.pdf)" in md_content
    assert "<!-- page: 1 -->" in md_content
    assert "<!-- page: 2 -->" in md_content

    # Version 2 and Version 3 collisions
    pdf_2 = _create_pdf(in_dir / "notes.pdf", ["Updated edition v2"])
    res2 = translate_pdf(pdf_2, out_pdf_dir, out_md_dir, llm_mode="never", base_dir=tmp_path)
    assert res2.version == 2
    assert res2.out_pdf == out_pdf_dir / "notes_v2.pdf"
    assert res2.out_md == out_md_dir / "notes_v2.md"
    assert 'source_pdf: "out_pdf/notes_v2.pdf"' in res2.out_md.read_text(encoding="utf-8")

    pdf_3 = _create_pdf(in_dir / "notes.pdf", ["Updated edition v3"])
    res3 = translate_pdf(pdf_3, out_pdf_dir, out_md_dir, llm_mode="never", base_dir=tmp_path)
    assert res3.version == 3
    assert res3.out_pdf == out_pdf_dir / "notes_v3.pdf"
    assert res3.out_md == out_md_dir / "notes_v3.md"


def test_translate_pdf_per_page_llm_fallback_only_repairs_failing_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    in_dir = tmp_path / "in"
    out_pdf_dir = tmp_path / "out_pdf"
    out_md_dir = tmp_path / "out_md"

    pdf_path = _create_pdf(
        in_dir / "algo.pdf",
        [
            "Clean Overview\n\nThis page contains straightforward prose with no issues.",
            "def binary_search(arr, target):\n    return 0",
        ],
    )

    repaired_calls: list[int] = []
    client = RestrictedLLMClient(backend="local", model="qwen3-4b")

    def fake_repair(
        raw_page_text: str,
        parser_markdown: str,
        page_number: int,
        total_pages: int,
        source_pdf_rel: str,
    ) -> str:
        repaired_calls.append(page_number)
        assert total_pages == 2
        assert source_pdf_rel == "out_pdf/algo.pdf"
        return "```python\ndef binary_search(arr, target):\n    return 0\n```"

    monkeypatch.setattr(client, "repair_page_to_markdown", fake_repair)

    res = translate_pdf(
        pdf_path=pdf_path,
        out_pdf_dir=out_pdf_dir,
        out_md_dir=out_md_dir,
        llm_client=client,
        llm_mode="fallback",
        base_dir=tmp_path,
    )

    assert repaired_calls == [2]
    assert res.pages_fallback == [2]
    assert res.fallback_errors == {}
    md_text = res.out_md.read_text(encoding="utf-8")
    assert "pages_llm_fallback: [2]" in md_text
    assert "```python" in md_text


def test_translate_pdf_fallback_records_missing_client_and_transient_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    in_dir = tmp_path / "in"
    out_pdf_dir = tmp_path / "out_pdf"
    out_md_dir = tmp_path / "out_md"

    pdf_1 = _create_pdf(
        in_dir / "broken_no_client.pdf",
        ["def foo():\n    return 42"],
    )
    res_no_client = translate_pdf(
        pdf_path=pdf_1,
        out_pdf_dir=out_pdf_dir,
        out_md_dir=out_md_dir,
        llm_client=None,
        llm_mode="fallback",
    )
    assert res_no_client.pages_fallback == []
    assert res_no_client.fallback_errors == {1: "No LLM client configured"}

    pdf_2 = _create_pdf(
        in_dir / "broken_transient.pdf",
        ["def bar():\n    return 99"],
    )
    client = RestrictedLLMClient(backend="local", model="qwen3-4b")

    def failing_repair(*args: Any, **kwargs: Any) -> str:
        raise RuntimeError("connection refused")

    monkeypatch.setattr(client, "repair_page_to_markdown", failing_repair)
    res_err = translate_pdf(
        pdf_path=pdf_2,
        out_pdf_dir=out_pdf_dir,
        out_md_dir=out_md_dir,
        llm_client=client,
        llm_mode="fallback",
    )
    assert res_err.pages_fallback == []
    assert res_err.fallback_errors == {1: "connection refused"}
    assert res_err.out_md.exists()


def test_translate_pdf_never_swallows_model_restriction_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    in_dir = tmp_path / "in"
    out_pdf_dir = tmp_path / "out_pdf"
    out_md_dir = tmp_path / "out_md"

    pdf_path = _create_pdf(in_dir / "restricted.pdf", ["def baz():\n    return 1"])
    client = RestrictedLLMClient(backend="local", model="qwen3-4b")

    def raise_restriction(*args: Any, **kwargs: Any) -> str:
        raise ModelRestrictionError("disallowed model")

    monkeypatch.setattr(client, "repair_page_to_markdown", raise_restriction)

    with pytest.raises(ModelRestrictionError):
        translate_pdf(
            pdf_path=pdf_path,
            out_pdf_dir=out_pdf_dir,
            out_md_dir=out_md_dir,
            llm_client=client,
            llm_mode="fallback",
        )
    assert pdf_path.exists()


def test_translate_pdf_always_mode_and_parser_exception_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    in_dir = tmp_path / "in"
    out_pdf_dir = tmp_path / "out_pdf"
    out_md_dir = tmp_path / "out_md"

    pdf_path = _create_pdf(in_dir / "always.pdf", ["Page one text", "Page two text"])

    with pytest.raises(ValueError, match="llm_client"):
        translate_pdf(pdf_path, out_pdf_dir, out_md_dir, llm_client=None, llm_mode="always")

    import semantic_search.pdf_translator as pt

    monkeypatch.setattr(
        pt.pymupdf4llm,
        "to_markdown",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("parser crash")),
    )

    client = RestrictedLLMClient(backend="local", model="qwen3-4b")
    seen_pages: list[tuple[int, str]] = []

    def repair_all(
        raw_page_text: str,
        parser_markdown: str,
        page_number: int,
        total_pages: int,
        source_pdf_rel: str,
    ) -> str:
        seen_pages.append((page_number, parser_markdown))
        return f"Repaired {page_number}: {raw_page_text.strip()}"

    monkeypatch.setattr(client, "repair_page_to_markdown", repair_all)

    res = translate_pdf(
        pdf_path=pdf_path,
        out_pdf_dir=out_pdf_dir,
        out_md_dir=out_md_dir,
        llm_client=client,
        llm_mode="always",
        base_dir=tmp_path,
    )
    assert res.pages_fallback == [1, 2]
    assert [p for p, _ in seen_pages] == [1, 2]
    assert "Page one text" in seen_pages[0][1]


def test_translate_incoming_pdfs_processes_sorted_case_insensitive(
    tmp_path: Path,
) -> None:
    in_dir = tmp_path / "in"
    out_pdf_dir = tmp_path / "out_pdf"
    out_md_dir = tmp_path / "out_md"

    assert translate_incoming_pdfs(in_dir, out_pdf_dir, out_md_dir) == []

    _create_pdf(in_dir / "b_doc.PDF", ["Beta content"])
    _create_pdf(in_dir / "a_doc.pdf", ["Alpha content"])
    (in_dir / "ignore.txt").write_text("not a pdf", encoding="utf-8")

    results = translate_incoming_pdfs(
        in_dir=in_dir,
        out_pdf_dir=out_pdf_dir,
        out_md_dir=out_md_dir,
        llm_mode="never",
        base_dir=tmp_path,
    )

    assert [r.out_pdf.name for r in results] == ["a_doc.pdf", "b_doc.pdf"]
    assert [r.out_md.name for r in results] == ["a_doc.md", "b_doc.md"]
    assert (in_dir / "ignore.txt").exists()


def test_translate_pdf_disables_rapidocr_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    in_dir = tmp_path / "in"
    out_pdf_dir = tmp_path / "out_pdf"
    out_md_dir = tmp_path / "out_md"
    pdf_path = _create_pdf(in_dir / "clean.pdf", ["Hello OCR-free world"])

    translate_pdf(
        pdf_path=pdf_path,
        out_pdf_dir=out_pdf_dir,
        out_md_dir=out_md_dir,
        llm_mode="never",
        base_dir=tmp_path,
    )

    captured = capsys.readouterr()
    assert "RapidOCR is missing" not in captured.out
    assert "RapidOCR is missing" not in captured.err


def test_translate_pdf_parallel_pages_and_fast_parser(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    in_dir = tmp_path / "in"
    out_pdf_dir = tmp_path / "out_pdf"
    out_md_dir = tmp_path / "out_md"

    pages = [f"Page {i} heading\n\nDetailed technical notes for section {i}." for i in range(1, 51)]
    pdf_path = _create_pdf(in_dir / "multi_page.pdf", pages, title="Multi Page Doc")

    res = translate_pdf(
        pdf_path=pdf_path,
        out_pdf_dir=out_pdf_dir,
        out_md_dir=out_md_dir,
        llm_mode="never",
        base_dir=tmp_path,
        workers=3,
        fast_parser=True,
    )
    assert res.pages_total == 50
    md_text = res.out_md.read_text(encoding="utf-8")
    for i in range(1, 51):
        assert f"<!-- page: {i} -->" in md_text
        assert f"Page {i} heading" in md_text
    positions = [md_text.index(f"<!-- page: {i} -->") for i in range(1, 51)]
    assert positions == sorted(positions)
    captured = capsys.readouterr()
    assert "arguments ignored in legacy mode" not in captured.out
    assert "arguments ignored in legacy mode" not in captured.err


def test_translate_incoming_pdfs_parallel_and_fail_fast_on_unreachable_local_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    in_dir = tmp_path / "in"
    out_pdf_dir = tmp_path / "out_pdf"
    out_md_dir = tmp_path / "out_md"

    _create_pdf(in_dir / "alpha.pdf", ["Alpha content page"])
    _create_pdf(in_dir / "beta.pdf", ["Beta content page"])

    results = translate_incoming_pdfs(
        in_dir=in_dir,
        out_pdf_dir=out_pdf_dir,
        out_md_dir=out_md_dir,
        llm_mode="never",
        base_dir=tmp_path,
        workers=2,
        fast_parser=True,
    )
    assert [r.out_pdf.name for r in results] == ["alpha.pdf", "beta.pdf"]
    assert all(r.out_md.exists() for r in results)

    # Verify local unreachable LLM fails fast after 1st page instead of retrying every flagged page
    pdf_fail = _create_pdf(
        in_dir / "unreachable.pdf",
        [
            "def f1():\n    return 1",
            "def f2():\n    return 2",
            "def f3():\n    return 3",
        ],
    )
    client = RestrictedLLMClient(backend="local", model="qwen3-4b")
    call_count = 0

    def connect_fail(*args: Any, **kwargs: Any) -> str:
        nonlocal call_count
        call_count += 1
        cause = httpx.ConnectError("Connection refused")
        raise RuntimeError(f"LLM chat completion request failed: {cause}") from cause

    monkeypatch.setattr(client, "repair_page_to_markdown", connect_fail)
    res_fail = translate_pdf(
        pdf_path=pdf_fail,
        out_pdf_dir=out_pdf_dir,
        out_md_dir=out_md_dir,
        llm_client=client,
        llm_mode="fallback",
        workers=1,
    )
    assert call_count == 1
    assert set(res_fail.fallback_errors.keys()) == {1, 2, 3}
    assert "unreachable" in res_fail.fallback_errors[2].lower()
