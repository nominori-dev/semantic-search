"""Tests for Markdown frontmatter parsing and section/block chunking."""

from pathlib import Path

from semantic_search.chunker import (
    MarkdownChunk,
    chunk_markdown,
    load_markdown_chunks,
    parse_frontmatter,
)


def test_parse_frontmatter_valid_and_quotes():
    text = (
        "---\n"
        'title: "Matrix Multiplication"\n'
        "source_pdf: '../out_pdf/matmul_v2.pdf'\n"
        "version: 2\n"
        "translated_at: 2026-12-19T20:00:00Z\n"
        "# comment inside frontmatter\n"
        "limitations:\n"
        "  - images not OCRd\n"
        "---\n"
        "# Heading\n"
        "Body text.\n"
    )
    meta, body, start_line = parse_frontmatter(text)
    assert meta["title"] == "Matrix Multiplication"
    assert meta["source_pdf"] == "../out_pdf/matmul_v2.pdf"
    assert meta["version"] == "2"
    assert meta["translated_at"] == "2026-12-19T20:00:00Z"
    assert start_line == 10
    assert body == "# Heading\nBody text.\n"


def test_parse_frontmatter_missing_or_unclosed():
    no_fm = "# Title\n\n---\n\nBody after rule.\n"
    assert parse_frontmatter(no_fm) == ({}, no_fm, 1)

    unclosed = "---\ntitle: Broken\n# Never closed\n"
    assert parse_frontmatter(unclosed) == ({}, unclosed, 1)

    assert parse_frontmatter("") == ({}, "", 1)


def test_markdown_chunk_dict_roundtrip():
    chunk = MarkdownChunk(
        chunk_id="doc.md#chunk-0",
        doc_path="out_md/doc.md",
        source_pdf="out_pdf/doc.pdf",
        heading_path=["Algorithms", "Blocking"],
        heading_text="Algorithms > Blocking",
        code_text="for (int i = 0; i < n; i++) {}",
        body_text="Cache blocking improves locality.",
        raw_text="## Blocking\nCache blocking improves locality.",
        line_start=12,
        line_end=15,
        page_hint=3,
    )
    restored = MarkdownChunk.from_dict(chunk.to_dict())
    assert restored == chunk


def test_heading_hierarchy_and_h5_ignored():
    md = (
        "Preamble text before headings.\n\n"
        "# Algorithms\n"
        "Overview of algorithms.\n\n"
        "## Matrix Multiplication\n"
        "Naive multiplication.\n\n"
        "### Blocking\n"
        "Cache-friendly tiling.\n\n"
        "##### Implementation Detail\n"
        "H5 stays inside Blocking.\n\n"
        "## Vectorization\n"
        "SIMD instructions.\n"
    )
    chunks = chunk_markdown(md, doc_path="notes/algo.md")
    assert [c.heading_path for c in chunks] == [
        [],
        ["Algorithms"],
        ["Algorithms", "Matrix Multiplication"],
        ["Algorithms", "Matrix Multiplication", "Blocking"],
        ["Algorithms", "Vectorization"],
    ]
    assert chunks[0].heading_text == "algo"
    assert chunks[3].heading_text == "Algorithms > Matrix Multiplication > Blocking"
    assert "H5 stays inside Blocking." in chunks[3].body_text
    assert chunks[4].heading_text == "Algorithms > Vectorization"


def test_headings_inside_code_fences_and_display_math_do_not_split():
    md = (
        "# Parser Rules\n"
        "Intro prose.\n\n"
        "```python\n"
        "# This is a python comment, not a heading\n"
        "## Also not a heading\n"
        "def f():\n"
        "    return 1\n"
        "```\n\n"
        "~~~markdown\n"
        "# Tilde fenced heading\n"
        "~~~\n\n"
        "$$\n"
        "## Not a heading in math\n"
        "x = \\sum_{i=1}^{n} a_i\n"
        "$$\n\n"
        "$$a = b$$\n\n"
        "#### Nested Fence\n"
        "````markdown\n"
        "```python\n"
        "# Inside 4-backtick fence\n"
        "```\n"
        "````\n"
    )
    chunks = chunk_markdown(md, doc_path="test.md")
    assert [c.heading_path for c in chunks] == [
        ["Parser Rules"],
        ["Parser Rules", "Nested Fence"],
    ]
    assert "# This is a python comment, not a heading" in chunks[0].code_text
    assert "# Tilde fenced heading" in chunks[0].code_text
    assert "## Not a heading in math" in chunks[0].code_text
    assert "a = b" in chunks[0].code_text
    assert "# Inside 4-backtick fence" in chunks[1].code_text


def test_page_hints_and_frontmatter_line_numbers():
    md = (
        "---\n"
        'source_pdf: "../out_pdf/paper_v2.pdf"\n'
        "version: 2\n"
        "---\n"
        "<!-- page: 1 -->\n"
        "# Introduction\n"
        "Opening paragraph on page one.\n\n"
        "<!-- page: 2 -->\n"
        "## Methods\n"
        "Methods on page two.\n\n"
        "### Experiments\n"
        "<!-- page: 3 -->\n"
        "Experiments on page three.\n"
    )
    lines = md.splitlines()
    chunks = chunk_markdown(md, doc_path="out_md/paper_v2.md")
    assert len(chunks) == 3

    assert chunks[0].source_pdf == "../out_pdf/paper_v2.pdf"
    assert chunks[0].page_hint == 1
    assert chunks[0].line_start == 6
    assert chunks[0].line_end == 7
    assert chunks[0].raw_text == "\n".join(lines[chunks[0].line_start - 1 : chunks[0].line_end])

    assert chunks[1].page_hint == 2
    assert chunks[1].line_start == 10
    assert chunks[1].line_end == 11

    assert chunks[2].page_hint == 3
    assert chunks[2].line_start == 13
    assert chunks[2].line_end == 15


def test_code_and_math_extraction_with_currency_safety():
    md = (
        "## Cost and Math\n"
        "A rocket worth $200M crashed; items cost $5 and $10.\n"
        "Use `dot_product` for vectors with $E = mc^2$ and $$a^2 + b^2 = c^2$$.\n\n"
        "```c++\n"
        "int add(int a, int b) { return a + b; }\n"
        "```\n"
    )
    chunks = chunk_markdown(md, doc_path="math.md")
    assert len(chunks) == 1
    c = chunks[0]
    assert "dot_product" in c.code_text
    assert "E = mc^2" in c.code_text
    assert "a^2 + b^2 = c^2" in c.code_text
    assert "int add(int a, int b) { return a + b; }" in c.code_text
    assert "$200M" in c.body_text
    assert "200M" not in c.code_text


def test_max_chars_splitting_preserves_code_and_math_blocks():
    para1 = "Alpha paragraph " + ("word " * 30).strip()
    para2 = "Beta paragraph " + ("term " * 30).strip()
    code_block = "```python\n" + "\n".join(f"x_{i} = {i} * 2" for i in range(20)) + "\n```"
    math_block = "$$\n" + "\n".join(f"a_{i} = b_{i} + c_{i}" for i in range(15)) + "\n$$"

    md = (
        "# Long Section\n\n"
        f"{para1}\n\n"
        "<!-- page: 4 -->\n"
        f"{code_block}\n\n"
        f"{math_block}\n\n"
        f"{para2}\n"
    )
    all_lines = md.splitlines()
    chunks = chunk_markdown(md, doc_path="long.md", max_chars=220)
    assert len(chunks) >= 3
    for chunk in chunks:
        assert chunk.heading_path == ["Long Section"]
        assert chunk.heading_text == "Long Section"
        assert chunk.raw_text == "\n".join(
            all_lines[chunk.line_start - 1 : chunk.line_end]
        )

    code_chunks = [c for c in chunks if "x_19 = 19 * 2" in c.code_text]
    assert len(code_chunks) == 1
    assert "x_0 = 0 * 2" in code_chunks[0].code_text
    assert code_chunks[0].page_hint == 4

    math_chunks = [c for c in chunks if "a_14 = b_14 + c_14" in c.code_text]
    assert len(math_chunks) == 1
    assert "a_0 = b_0 + c_0" in math_chunks[0].code_text


def test_skips_empty_sections_and_keeps_code_only_sections():
    md = (
        "# Empty Container\n\n"
        "   \n"
        "## Code Only\n"
        "```python\n"
        "print('ok')\n"
        "```\n\n"
        "## Trailing Empty\n\n"
    )
    chunks = chunk_markdown(md, doc_path="empty.md")
    assert len(chunks) == 1
    assert chunks[0].heading_path == ["Empty Container", "Code Only"]
    assert chunks[0].code_text == "print('ok')"
    assert chunks[0].body_text == ""


def test_load_markdown_chunks_dirs_and_real_corpus(tmp_path: Path):
    dir_a = tmp_path / "docs"
    dir_a.mkdir()
    (dir_a / "b.md").write_text("# B\nSecond alphabetically.\n", encoding="utf-8")
    (dir_a / "a.md").write_text("# A\nFirst alphabetically.\n", encoding="utf-8")
    missing = tmp_path / "does_not_exist"

    loaded = load_markdown_chunks([dir_a, missing], base_dir=tmp_path)
    assert [c.doc_path for c in loaded] == ["docs/a.md", "docs/b.md"]

    loaded_default_base = load_markdown_chunks([dir_a])
    assert [c.doc_path for c in loaded_default_base] == ["docs/a.md", "docs/b.md"]

    corpus_dir = Path(__file__).resolve().parent.parent / "corpus"
    if corpus_dir.exists():
        corpus_chunks = load_markdown_chunks([corpus_dir], base_dir=corpus_dir.parent)
        assert len(corpus_chunks) > 50
        matmul_chunks = [
            c for c in corpus_chunks if c.doc_path == "corpus/algorithms/matmul.md"
        ]
        assert len(matmul_chunks) >= 3
        assert any("Baseline" in c.heading_text for c in matmul_chunks)
        assert any("void matmul" in c.code_text for c in matmul_chunks)


def test_load_markdown_chunks_parallel_preserves_order(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    for i in range(55):
        (docs_dir / f"doc_{i:03d}.md").write_text(
            f"# Heading {i}\n\nParagraph content for document {i}.\n",
            encoding="utf-8",
        )

    seq = load_markdown_chunks([docs_dir], base_dir=tmp_path, workers=1)
    par = load_markdown_chunks([docs_dir], base_dir=tmp_path, workers=4)

    assert len(seq) == 55
    assert [c.doc_path for c in par] == [c.doc_path for c in seq]
    assert [c.raw_text for c in par] == [c.raw_text for c in seq]
