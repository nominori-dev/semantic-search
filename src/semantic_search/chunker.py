"""Markdown frontmatter, page-hint, and heading/section-level chunker."""

from __future__ import annotations

import concurrent.futures
import multiprocessing as mp
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_PARALLEL_FILE_THRESHOLD = 48
_MAX_DEFAULT_WORKERS = 10

_HEADING_RE = re.compile(r"^\s{0,3}(#{1,4})[ \t]+(.+?)\s*$")
_FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})(.*)$")
_PAGE_MARKER_RE = re.compile(r"<!--\s*page:\s*(\d+)\s*-->", re.IGNORECASE)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)")
_DISPLAY_MATH_INLINE_RE = re.compile(r"(?<!\\)\$\$(.+?)(?<!\\)\$\$", re.DOTALL)
_INLINE_MATH_RE = re.compile(r"(?<!\\)\$(?!\s)([^$\n]+?)(?<!\s)(?<!\\)\$")


@dataclass
class MarkdownChunk:
    """A section- or block-level chunk extracted from a Markdown document."""

    chunk_id: str
    doc_path: str
    source_pdf: str | None
    heading_path: list[str]
    heading_text: str
    code_text: str
    body_text: str
    raw_text: str
    line_start: int
    line_end: int
    page_hint: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this chunk to a JSON-compatible dictionary."""
        return {
            "chunk_id": self.chunk_id,
            "doc_path": self.doc_path,
            "source_pdf": self.source_pdf,
            "heading_path": list(self.heading_path),
            "heading_text": self.heading_text,
            "code_text": self.code_text,
            "body_text": self.body_text,
            "raw_text": self.raw_text,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "page_hint": self.page_hint,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MarkdownChunk:
        """Reconstruct a MarkdownChunk from a dictionary."""
        page_raw = data.get("page_hint")
        return cls(
            chunk_id=str(data["chunk_id"]),
            doc_path=str(data["doc_path"]),
            source_pdf=data.get("source_pdf"),
            heading_path=[str(h) for h in data.get("heading_path", [])],
            heading_text=str(data.get("heading_text", "")),
            code_text=str(data.get("code_text", "")),
            body_text=str(data.get("body_text", "")),
            raw_text=str(data.get("raw_text", "")),
            line_start=int(data["line_start"]),
            line_end=int(data["line_end"]),
            page_hint=int(page_raw) if page_raw is not None else None,
        )


def _strip_matching_quotes(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
        return value[1:-1]
    return value


def parse_frontmatter(text: str) -> tuple[dict[str, str], str, int]:
    """Parse leading YAML-like ``--- ... ---`` frontmatter.

    Returns ``(metadata_dict, remaining_body, start_line_1indexed)``.
    If no valid leading frontmatter exists, returns ``({}, text, 1)``.
    """
    if not text:
        return {}, text, 1

    lines_with_ends = text.splitlines(keepends=True)
    if not lines_with_ends:
        return {}, text, 1

    first_line = lines_with_ends[0].rstrip("\r\n")
    if first_line.strip() != "---":
        return {}, text, 1

    closing_idx: int | None = None
    for idx in range(1, len(lines_with_ends)):
        stripped = lines_with_ends[idx].rstrip("\r\n").strip()
        if stripped in ("---", "..."):
            closing_idx = idx
            break

    if closing_idx is None:
        return {}, text, 1

    metadata: dict[str, str] = {}
    for idx in range(1, closing_idx):
        raw_line = lines_with_ends[idx].rstrip("\r\n")
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("-"):
            continue
        key, sep, val = raw_line.partition(":")
        if not sep:
            continue
        key_clean = key.strip()
        if not key_clean:
            continue
        metadata[key_clean] = _strip_matching_quotes(val)

    remaining_body = "".join(lines_with_ends[closing_idx + 1 :])
    start_line_1indexed = closing_idx + 2
    return metadata, remaining_body, start_line_1indexed


def _count_unescaped_double_dollar(line: str) -> int:
    count = 0
    i = 0
    n = len(line)
    while i < n - 1:
        if line[i] == "\\":
            i += 2
            continue
        if line[i] == "$" and line[i + 1] == "$":
            count += 1
            i += 2
            continue
        i += 1
    return count


def _is_closing_fence(line: str, fence_char: str, fence_len: int) -> bool:
    stripped = line.lstrip(" ")
    if len(line) - len(stripped) > 3:
        return False
    stripped = stripped.rstrip(" \t")
    return len(stripped) >= fence_len and set(stripped) == {fence_char}


def _clean_heading_title(raw_title: str) -> str:
    return re.sub(r"[ \t]+#+$", "", raw_title).strip()


@dataclass
class _LineEntry:
    line_no: int
    text: str
    page_before: int | None
    page_after: int | None


@dataclass
class _Section:
    heading_path: list[str]
    heading_line: tuple[int, str] | None
    lines: list[_LineEntry]
    start_page: int | None


@dataclass
class _Block:
    kind: str  # "code" | "math" | "prose"
    lines: list[tuple[int, str]]
    page_hint: int | None


def _split_into_sections(
    body: str, start_line: int
) -> list[_Section]:
    raw_lines = body.splitlines()
    sections: list[_Section] = []
    heading_stack: list[tuple[int, str]] = []

    current_section = _Section(
        heading_path=[],
        heading_line=None,
        lines=[],
        start_page=None,
    )

    fence_char: str | None = None
    fence_len = 0
    in_math_block = False
    in_html_comment = False
    active_page: int | None = None

    for offset, line in enumerate(raw_lines):
        line_no = start_line + offset

        if fence_char is not None:
            current_section.lines.append(
                _LineEntry(line_no, line, active_page, active_page)
            )
            if _is_closing_fence(line, fence_char, fence_len):
                fence_char = None
                fence_len = 0
            continue

        if in_math_block:
            current_section.lines.append(
                _LineEntry(line_no, line, active_page, active_page)
            )
            if _count_unescaped_double_dollar(line) % 2 == 1:
                in_math_block = False
            continue

        # Track page markers outside fenced code and display math blocks.
        page_before = active_page
        page_matches = _PAGE_MARKER_RE.findall(line)
        if page_matches:
            active_page = int(page_matches[-1])

        # Track multi-line HTML comments so headings inside comments are ignored.
        if in_html_comment:
            current_section.lines.append(
                _LineEntry(line_no, line, page_before, active_page)
            )
            if "-->" in line:
                in_html_comment = False
            continue

        if "<!--" in line and "-->" not in line[line.index("<!--") + 4 :]:
            in_html_comment = True
            current_section.lines.append(
                _LineEntry(line_no, line, page_before, active_page)
            )
            continue

        # Check fenced code block opening.
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            fence_token = fence_match.group(1)
            info = fence_match.group(2)
            # CommonMark: backtick fence info string cannot contain backticks.
            if not (fence_token[0] == "`" and "`" in info):
                fence_char = fence_token[0]
                fence_len = len(fence_token)
                current_section.lines.append(
                    _LineEntry(line_no, line, page_before, active_page)
                )
                continue

        # Check display math block opening.
        if _count_unescaped_double_dollar(line) % 2 == 1:
            in_math_block = True
            current_section.lines.append(
                _LineEntry(line_no, line, page_before, active_page)
            )
            continue

        # Check ATX heading (# through ####).
        heading_match = _HEADING_RE.match(line)
        if heading_match:
            sections.append(current_section)
            level = len(heading_match.group(1))
            title = _clean_heading_title(heading_match.group(2))
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            current_section = _Section(
                heading_path=[h[1] for h in heading_stack],
                heading_line=(line_no, line),
                lines=[],
                start_page=active_page,
            )
            continue

        current_section.lines.append(
            _LineEntry(line_no, line, page_before, active_page)
        )

    sections.append(current_section)
    return sections


def _strip_html_comments_outside_blocks(text: str) -> str:
    return _HTML_COMMENT_RE.sub("", text)


def _group_section_into_blocks(section: _Section) -> list[_Block]:
    """Group a section's lines into indivisible code, math, and prose blocks."""
    blocks: list[_Block] = []
    entries = section.lines
    n = len(entries)
    i = 0

    while i < n:
        entry = entries[i]
        line = entry.text

        # Skip blank lines between blocks.
        if not line.strip():
            i += 1
            continue

        # Fenced code block.
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            fence_token = fence_match.group(1)
            info = fence_match.group(2)
            if not (fence_token[0] == "`" and "`" in info):
                f_char = fence_token[0]
                f_len = len(fence_token)
                block_page = entry.page_after
                block_lines: list[tuple[int, str]] = [(entry.line_no, line)]
                i += 1
                while i < n:
                    cur = entries[i]
                    block_lines.append((cur.line_no, cur.text))
                    i += 1
                    if _is_closing_fence(cur.text, f_char, f_len):
                        break
                blocks.append(_Block("code", block_lines, block_page))
                continue

        # Display math block (multi-line $$ ... $$).
        if _count_unescaped_double_dollar(line) % 2 == 1:
            block_page = entry.page_after
            block_lines = [(entry.line_no, line)]
            i += 1
            while i < n:
                cur = entries[i]
                block_lines.append((cur.line_no, cur.text))
                i += 1
                if _count_unescaped_double_dollar(cur.text) % 2 == 1:
                    break
            blocks.append(_Block("math", block_lines, block_page))
            continue

        # Multi-line HTML comment block.
        if "<!--" in line and "-->" not in line[line.index("<!--") + 4 :]:
            block_page = entry.page_after
            block_lines = [(entry.line_no, line)]
            i += 1
            while i < n:
                cur = entries[i]
                block_lines.append((cur.line_no, cur.text))
                i += 1
                if "-->" in cur.text:
                    break
            blocks.append(_Block("prose", block_lines, block_page))
            continue

        # Prose/content block: contiguous non-blank lines up to next blank,
        # code fence, or multi-line math block.
        block_page = entry.page_after
        block_lines = [(entry.line_no, line)]
        i += 1
        while i < n:
            cur = entries[i]
            cur_line = cur.text
            if not cur_line.strip():
                break
            fm = _FENCE_RE.match(cur_line)
            if fm and not (fm.group(1)[0] == "`" and "`" in fm.group(2)):
                break
            if _count_unescaped_double_dollar(cur_line) % 2 == 1:
                break
            if "<!--" in cur_line and "-->" not in cur_line[cur_line.index("<!--") + 4 :]:
                break
            # If the previous lines in this block were only page/comment markers,
            # update block_page when real content begins.
            prev_text = "\n".join(t for _, t in block_lines)
            if not _strip_html_comments_outside_blocks(prev_text).strip():
                block_page = cur.page_after
            block_lines.append((cur.line_no, cur_line))
            i += 1
        blocks.append(_Block("prose", block_lines, block_page))

    return blocks


def _extract_code_and_body(blocks: list[_Block]) -> tuple[str, str]:
    """Extract ``code_text`` and ``body_text`` from a list of blocks."""
    code_parts: list[str] = []
    body_parts: list[str] = []

    for block in blocks:
        if block.kind == "code":
            # Strip opening and closing fence lines when present.
            inner = block.lines[1:]
            if inner and _FENCE_RE.match(block.lines[0][1]):
                fence_token = _FENCE_RE.match(block.lines[0][1]).group(1)  # type: ignore[union-attr]
                if _is_closing_fence(inner[-1][1], fence_token[0], len(fence_token)):
                    inner = inner[:-1]
            code_body = "\n".join(t for _, t in inner).strip()
            if code_body:
                code_parts.append(code_body)
        elif block.kind == "math":
            raw_math = "\n".join(t for _, t in block.lines)
            stripped_math = re.sub(r"^\s*\$\$|\$\$\s*$", "", raw_math).strip()
            if stripped_math:
                code_parts.append(stripped_math)
        else:
            prose_raw = "\n".join(t for _, t in block.lines)
            prose_clean = _strip_html_comments_outside_blocks(prose_raw).strip()
            if prose_clean:
                body_parts.append(prose_clean)
                # Extract inline code, single-line $$...$$, and inline $...$
                # without double-extracting inline code as math or vice versa.
                for match in _INLINE_CODE_RE.finditer(prose_clean):
                    snippet = match.group(2).strip()
                    if snippet:
                        code_parts.append(snippet)
                without_inline_code = _INLINE_CODE_RE.sub(" ", prose_clean)
                for match in _DISPLAY_MATH_INLINE_RE.finditer(without_inline_code):
                    snippet = match.group(1).strip()
                    if snippet:
                        code_parts.append(snippet)
                without_display_math = _DISPLAY_MATH_INLINE_RE.sub(
                    " ", without_inline_code
                )
                for match in _INLINE_MATH_RE.finditer(without_display_math):
                    snippet = match.group(1).strip()
                    if snippet:
                        code_parts.append(snippet)

    return "\n".join(code_parts).strip(), "\n\n".join(body_parts).strip()


def _block_has_meaningful_content(block: _Block) -> bool:
    if block.kind in ("code", "math"):
        return True
    prose_raw = "\n".join(t for _, t in block.lines)
    return bool(_strip_html_comments_outside_blocks(prose_raw).strip())


def _build_raw_text(
    all_doc_lines: list[str], line_start: int, line_end: int
) -> str:
    return "\n".join(all_doc_lines[line_start - 1 : line_end])


def chunk_markdown(
    text: str, doc_path: str, max_chars: int = 1200
) -> list[MarkdownChunk]:
    """Split a Markdown document into heading/section-level chunks.

    Parses YAML frontmatter, tracks ``<!-- page: N -->`` markers, preserves
    fenced code blocks and ``$$...$$`` display math blocks, and splits large
    sections on block boundaries to stay within ``max_chars`` when possible.
    """
    if not text or not text.strip():
        return []

    metadata, body, body_start_line = parse_frontmatter(text)
    source_pdf = metadata.get("source_pdf") or None
    all_doc_lines = text.splitlines()

    if not body.strip():
        return []

    sections = _split_into_sections(body, body_start_line)
    chunks: list[MarkdownChunk] = []
    fallback_heading = Path(doc_path).stem

    for section in sections:
        blocks = _group_section_into_blocks(section)
        # Skip sections that have no meaningful body or code/math content.
        if not any(_block_has_meaningful_content(b) for b in blocks):
            continue

        heading_text = (
            " > ".join(section.heading_path)
            if section.heading_path
            else fallback_heading
        )

        # Pack blocks into sub-chunks <= max_chars.
        groups: list[list[_Block]] = []
        current_group: list[_Block] = []
        current_chars = 0

        for block in blocks:
            block_text = "\n".join(t for _, t in block.lines)
            block_len = len(block_text)
            separator_len = 2 if current_group else 0

            if (
                current_group
                and any(_block_has_meaningful_content(b) for b in current_group)
                and (current_chars + separator_len + block_len > max_chars)
            ):
                groups.append(current_group)
                current_group = [block]
                current_chars = block_len
            else:
                current_group.append(block)
                current_chars += separator_len + block_len

        if current_group:
            groups.append(current_group)

        for group_idx, group in enumerate(groups):
            # Drop groups that only contain HTML comments (e.g., trailing page markers).
            if not any(_block_has_meaningful_content(b) for b in group):
                continue

            code_text, body_text = _extract_code_and_body(group)
            if not code_text.strip() and not body_text.strip():
                continue

            first_meaningful = next(
                (b for b in group if _block_has_meaningful_content(b)), group[0]
            )

            if group_idx == 0 and section.heading_line is not None:
                line_start = section.heading_line[0]
                # If a page marker sat right after the heading before first content,
                # use the page active at the first meaningful block; otherwise keep
                # the page active at the heading.
                page_hint = (
                    first_meaningful.page_hint
                    if section.start_page is None
                    or (
                        group[0] is not first_meaningful
                        and first_meaningful.page_hint is not None
                    )
                    or (
                        group[0] is first_meaningful
                        and group[0].lines[0][0] == section.heading_line[0] + 1
                        and first_meaningful.page_hint is not None
                        and _PAGE_MARKER_RE.search(group[0].lines[0][1]) is not None
                    )
                    else section.start_page
                )
            else:
                line_start = first_meaningful.lines[0][0]
                page_hint = first_meaningful.page_hint

            # Also check if a page marker appeared immediately between heading and
            # first content block (even with blank lines between them).
            if (
                group_idx == 0
                and section.heading_line is not None
                and first_meaningful.page_hint is not None
            ):
                # Check if any line between heading and first_meaningful's first non-comment line
                # had a page marker.
                heading_no = section.heading_line[0]
                first_content_no = first_meaningful.lines[0][0]
                for entry in section.lines:
                    if heading_no < entry.line_no <= first_content_no:
                        if _PAGE_MARKER_RE.search(entry.text):
                            page_hint = first_meaningful.page_hint
                            break

            last_meaningful = next(
                (b for b in reversed(group) if _block_has_meaningful_content(b)),
                group[-1],
            )
            line_end = last_meaningful.lines[-1][0]
            raw_text = _build_raw_text(all_doc_lines, line_start, line_end)
            chunk_idx = len(chunks)
            chunks.append(
                MarkdownChunk(
                    chunk_id=f"{doc_path}#chunk-{chunk_idx}",
                    doc_path=doc_path,
                    source_pdf=source_pdf,
                    heading_path=list(section.heading_path),
                    heading_text=heading_text,
                    code_text=code_text,
                    body_text=body_text,
                    raw_text=raw_text,
                    line_start=line_start,
                    line_end=line_end,
                    page_hint=page_hint,
                )
            )

    return chunks


def _ensure_src_on_pythonpath() -> None:
    src_dir = str(Path(__file__).resolve().parent.parent)
    current = os.environ.get("PYTHONPATH", "")
    parts = [p for p in current.split(os.pathsep) if p] if current else []
    if src_dir not in parts:
        os.environ["PYTHONPATH"] = (
            os.pathsep.join([src_dir, *parts]) if parts else src_dir
        )


def _chunk_file_worker(args: tuple[str, str, int]) -> list[MarkdownChunk]:
    md_path_str, doc_path, max_chars = args
    content = Path(md_path_str).read_text(encoding="utf-8")
    return chunk_markdown(content, doc_path=doc_path, max_chars=max_chars)


def load_markdown_chunks(
    source_dirs: list[Path],
    base_dir: Path | None = None,
    max_chars: int = 1200,
    workers: int | None = None,
) -> list[MarkdownChunk]:
    """Recursively load and chunk all ``*.md`` files from ``source_dirs``."""
    tasks: list[tuple[str, str, int]] = []

    for source_dir in source_dirs:
        if not source_dir.exists() or not source_dir.is_dir():
            continue

        rel_root = base_dir if base_dir is not None else source_dir.parent
        md_files = sorted(source_dir.rglob("*.md"))
        for md_path in md_files:
            if not md_path.is_file():
                continue
            try:
                doc_path = md_path.relative_to(rel_root).as_posix()
            except ValueError:
                doc_path = Path(os.path.relpath(md_path, rel_root)).as_posix()
            tasks.append((str(md_path), doc_path, max_chars))

    if not tasks:
        return []

    worker_count = (
        max(1, min(os.cpu_count() or 1, _MAX_DEFAULT_WORKERS))
        if workers is None or workers <= 0
        else max(1, int(workers))
    )

    if worker_count > 1 and len(tasks) >= _PARALLEL_FILE_THRESHOLD:
        _ensure_src_on_pythonpath()
        ctx = mp.get_context("spawn")
        all_chunks: list[MarkdownChunk] = []
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(worker_count, len(tasks)), mp_context=ctx
        ) as executor:
            chunk_size = max(1, len(tasks) // (worker_count * 2))
            for file_chunks in executor.map(
                _chunk_file_worker, tasks, chunksize=chunk_size
            ):
                all_chunks.extend(file_chunks)
        return all_chunks

    all_chunks = []
    for task in tasks:
        all_chunks.extend(_chunk_file_worker(task))
    return all_chunks
