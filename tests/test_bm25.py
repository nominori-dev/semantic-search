"""Tests for structured tokenization and BM25F indexing & search."""

from pathlib import Path

import pytest

from semantic_search.bm25 import (
    SearchHit,
    StructureBM25Index,
    tokenize_structured,
)
from semantic_search.chunker import MarkdownChunk, load_markdown_chunks


def test_tokenize_structured_snake_and_camel_case():
    assert tokenize_structured("cosine_similarity") == [
        "cosine_similarity",
        "cosine",
        "similarity",
    ]
    assert tokenize_structured("dotProduct") == [
        "dotproduct",
        "dot",
        "product",
    ]
    assert tokenize_structured("HTMLParser") == [
        "htmlparser",
        "html",
        "parser",
    ]
    assert tokenize_structured("getHTTPResponseCode") == [
        "gethttpresponsecode",
        "get",
        "http",
        "response",
        "code",
    ]
    assert tokenize_structured("get_dotProduct") == [
        "get_dotproduct",
        "get",
        "dot",
        "product",
    ]


def test_tokenize_structured_dedup_and_tf_preservation():
    # Redundant sub-tokens within a single identifier are deduplicated.
    assert tokenize_structured("foo_foo") == ["foo_foo", "foo"]
    assert tokenize_structured("__init__") == ["__init__", "init"]
    assert tokenize_structured("___") == []

    # Repeated occurrences preserve term frequency across the document.
    tokens = tokenize_structured("cosine_similarity and cosine_similarity")
    assert tokens == [
        "cosine_similarity",
        "cosine",
        "similarity",
        "and",
        "cosine_similarity",
        "cosine",
        "similarity",
    ]


def _make_chunk(
    chunk_id: str,
    doc_path: str,
    heading_text: str,
    code_text: str,
    body_text: str,
    source_pdf: str | None = None,
    line_start: int = 1,
    line_end: int = 10,
) -> MarkdownChunk:
    return MarkdownChunk(
        chunk_id=chunk_id,
        doc_path=doc_path,
        source_pdf=source_pdf,
        heading_path=heading_text.split(" > ") if heading_text else [],
        heading_text=heading_text,
        code_text=code_text,
        body_text=body_text,
        raw_text=f"# {heading_text}\n{body_text}\n{code_text}",
        line_start=line_start,
        line_end=line_end,
        page_hint=1,
    )


def test_bm25f_heading_and_code_boosting():
    # Same single occurrence of "blocking", placed in different fields of equal length.
    c_body = _make_chunk(
        "1",
        "a.md",
        heading_text="Cache Optimization",
        code_text="int x = 0;",
        body_text="Using blocking improves cache reuse in loops.",
    )
    c_code = _make_chunk(
        "2",
        "b.md",
        heading_text="Cache Optimization",
        code_text="int blocking = 0;",
        body_text="Using tiling improves cache reuse in loops.",
    )
    c_heading = _make_chunk(
        "3",
        "c.md",
        heading_text="Cache Blocking",
        code_text="int x = 0;",
        body_text="Using tiling improves cache reuse in loops.",
    )
    # Extra filler doc so IDF > 0 cleanly.
    c_other = _make_chunk(
        "4",
        "d.md",
        heading_text="Sorting Algorithms",
        code_text="std::sort(v.begin(), v.end());",
        body_text="Quicksort partitions an array recursively.",
    )

    index = StructureBM25Index.build([c_body, c_code, c_heading, c_other])
    hits = index.search("blocking", top_k=10)
    assert [h.chunk.chunk_id for h in hits] == ["3", "2", "1"]
    assert hits[0].score > hits[1].score > hits[2].score
    assert all("blocking" in h.matched_terms for h in hits)
    assert all(isinstance(h, SearchHit) and h.snippet for h in hits)


def test_bm25f_identifier_matching_and_snippet():
    c1 = _make_chunk(
        "1",
        "sim.md",
        heading_text="Vector Similarity",
        code_text="float cosine_similarity(const float* a, const float* b);",
        body_text="Compute the normalized inner product between two embeddings.",
    )
    c2 = _make_chunk(
        "2",
        "other.md",
        heading_text="Unrelated",
        code_text="int helper() { return 42; }",
        body_text="Nothing about vectors here.",
    )
    index = StructureBM25Index.build([c1, c2])

    hits = index.search("cosineSimilarity")
    assert len(hits) == 1
    assert hits[0].chunk.chunk_id == "1"
    assert hits[0].matched_terms == ["cosine", "similarity"]
    hit_dict = hits[0].to_dict()
    assert hit_dict["chunk"]["chunk_id"] == "1"
    assert hit_dict["matched_terms"] == ["cosine", "similarity"]


def test_bm25f_source_filter_and_top_k():
    chunks = [
        _make_chunk(
            "1",
            "out_md/paper_a.md",
            heading_text="Matrix Kernel",
            code_text="",
            body_text="Kernel optimization for matrix multiplication.",
            source_pdf="../out_pdf/paper_a_v2.pdf",
        ),
        _make_chunk(
            "2",
            "corpus/matmul.md",
            heading_text="Matrix Kernel",
            code_text="",
            body_text="Kernel optimization for matrix multiplication.",
            source_pdf=None,
        ),
        _make_chunk(
            "3",
            "out_md/paper_b.md",
            heading_text="Matrix Kernel",
            code_text="",
            body_text="Kernel optimization for matrix multiplication.",
            source_pdf="../out_pdf/paper_b.pdf",
        ),
    ]
    index = StructureBM25Index.build(chunks)

    filtered_doc = index.search("matrix kernel", source_filter="CORPUS")
    assert [h.chunk.chunk_id for h in filtered_doc] == ["2"]

    filtered_pdf = index.search("matrix kernel", source_filter="paper_a_v2.pdf")
    assert [h.chunk.chunk_id for h in filtered_pdf] == ["1"]

    limited = index.search("matrix kernel", top_k=2)
    assert len(limited) == 2


def test_bm25f_save_load_roundtrip_and_empty_index(tmp_path: Path):
    empty_idx = StructureBM25Index.build([])
    assert empty_idx.stats() == {"chunks": 0, "documents": 0, "vocab_size": 0}
    assert empty_idx.search("anything") == []

    empty_path = tmp_path / "empty.json"
    empty_idx.save(empty_path)
    loaded_empty = StructureBM25Index.load(empty_path)
    assert loaded_empty.stats() == {"chunks": 0, "documents": 0, "vocab_size": 0}
    assert loaded_empty.search("anything") == []

    # Corpus with empty code_math across all chunks must not divide by zero.
    chunks = [
        _make_chunk("1", "a.md", "Alpha", "", "First alpha document."),
        _make_chunk("2", "b.md", "Beta", "", "Second beta document."),
    ]
    idx = StructureBM25Index.build(chunks)
    assert idx.stats() == {"chunks": 2, "documents": 2, "vocab_size": 5}

    idx_path = tmp_path / "nested" / "bm25_index.json"
    idx.save(idx_path)
    reloaded = StructureBM25Index.load(idx_path)

    assert reloaded.stats() == idx.stats()
    orig_hits = idx.search("alpha")
    reloaded_hits = reloaded.search("alpha")
    assert len(orig_hits) == len(reloaded_hits) == 1
    assert reloaded_hits[0].score == orig_hits[0].score
    assert reloaded_hits[0].chunk == orig_hits[0].chunk
    assert reloaded_hits[0].matched_terms == orig_hits[0].matched_terms


def test_bm25f_against_real_corpus():
    corpus_dir = Path(__file__).resolve().parent.parent / "corpus"
    if not (corpus_dir / "algorithms" / "matmul.md").exists():
        pytest.skip("local corpus/ is not present")

    chunks = load_markdown_chunks([corpus_dir], base_dir=corpus_dir.parent)
    index = StructureBM25Index.build(chunks)
    stats = index.stats()
    assert stats["chunks"] > 50
    assert stats["documents"] >= 20
    assert stats["vocab_size"] > 500

    matmul_hits = index.search("matrix multiplication blocking", top_k=5)
    assert matmul_hits
    assert any(h.chunk.doc_path == "corpus/algorithms/matmul.md" for h in matmul_hits)

    ieee_hits = index.search("IEEE 754 floating point NaN", top_k=5)
    assert ieee_hits
    assert ieee_hits[0].chunk.doc_path == "corpus/arithmetic/ieee-754.md"
