"""Deterministic PDF-to-Markdown translator with per-page Qwen3-4B fallback."""

from __future__ import annotations

import concurrent.futures
import json
import multiprocessing as mp
import os
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import httpx
import pymupdf as fitz
import pymupdf4llm

from semantic_search.model_policy import ModelRestrictionError, RestrictedLLMClient

_PARALLEL_PAGE_THRESHOLD = 48
_MIN_PAGES_PER_WORKER = 16
_MAX_DEFAULT_WORKERS = 10
_OPENROUTER_CONCURRENCY = 4

LLMMode = Literal["fallback", "never", "always"]

DEFAULT_LIMITATIONS: tuple[str, ...] = (
    "Text inside images or scanned-only pages without embedded text is not OCR'd.",
    "Non-text visual figures (diagrams, charts, custom graphics) are not translated into text.",
    "Code snippets and LaTeX equations depend on PDF text extraction quality and Qwen3-4B per-page repair.",
)

_CID_RE = re.compile(r"\(cid:\d+\)")
_UNICODE_MATH_RE = re.compile(r"[∑∏∫∬∭∮√∂∇∆≈≠≤≥≡≅∝∞∈∉⊂⊃⊆⊇∪∩∀∃∧∨¬⇒⇔↦±×÷·]")
_EQUATION_FRAGMENT_RE = re.compile(
    r"^\s*(?:"
    r"[a-zA-Z0-9_]+\s*[=≈≠≤≥]\s*"
    r"|[=≈≠≤≥+\-*/^]\s*[a-zA-Z0-9_().]+"
    r"|[a-zA-Z0-9_]+\s*\^\s*[a-zA-Z0-9_{}()+-]+"
    r")\s*$"
)
_CODE_KEYWORD_LINE_RE = re.compile(
    r"^\s*(?:"
    r"(?:async\s+)?def\s+\w+\s*\("
    r"|class\s+\w+[\s:(]"
    r"|return\b"
    r"|#include\s*[<\"']"
    r"|import\s+[\w.]+"
    r"|from\s+[\w.]+\s+import\s+"
    r"|(?:int|float|double|void|const|let|var|fn|func|pub\s+fn)\s+\w+"
    r"|(?:for|while|if)\s*\(.*\)\s*\{?\s*$"
    r")"
)
_CODE_SYNTAX_LINE_RE = re.compile(
    r"(?:"
    r"(?:=>|->).*[(){};]"
    r"|^\s*[{}]\s*$"
    r"|[{]\s*$"
    r"|(?:=|return|\(|\))\s*.*;\s*$"
    r")"
)


@dataclass
class TranslationResult:
    """Summary of translating a single PDF into a versioned Markdown monolith."""

    original_pdf: Path
    out_pdf: Path
    out_md: Path
    version: int
    pages_total: int
    pages_fallback: list[int] = field(default_factory=list)
    fallback_errors: dict[int, str] = field(default_factory=dict)


def resolve_worker_count(workers: int | None = None) -> int:
    """Resolve worker process count, defaulting to available CPU cores (capped)."""
    if workers is None or workers <= 0:
        return max(1, min(os.cpu_count() or 1, _MAX_DEFAULT_WORKERS))
    return max(1, int(workers))


def _ensure_src_on_pythonpath() -> None:
    """Ensure package root (`src/`) is visible to spawned worker processes."""
    src_dir = str(Path(__file__).resolve().parent.parent)
    current = os.environ.get("PYTHONPATH", "")
    parts = [p for p in current.split(os.pathsep) if p] if current else []
    if src_dir not in parts:
        os.environ["PYTHONPATH"] = (
            os.pathsep.join([src_dir, *parts]) if parts else src_dir
        )


def _is_pymupdf4llm_patched() -> bool:
    """Return True if pymupdf4llm.to_markdown appears monkeypatched in tests."""
    mod = getattr(pymupdf4llm.to_markdown, "__module__", "")
    return not str(mod).startswith("pymupdf4llm")


def _configure_layout_mode(fast_parser: bool) -> bool | None:
    """Configure pymupdf4llm layout engine and return previous state if known."""
    prev = getattr(pymupdf4llm, "_use_layout", None)
    use_layout_fn = getattr(pymupdf4llm, "use_layout", None)
    if callable(use_layout_fn):
        if fast_parser:
            use_layout_fn(False)
        elif prev is False:
            use_layout_fn(True)
    return prev if isinstance(prev, bool) else None


def _restore_layout_mode(prev: bool | None) -> None:
    use_layout_fn = getattr(pymupdf4llm, "use_layout", None)
    if prev is not None and callable(use_layout_fn):
        use_layout_fn(prev)


def _to_markdown_batch(
    doc: fitz.Document,
    page_indices: list[int],
    allow_page_chunks: bool,
) -> dict[int, str]:
    """Extract deterministic markdown for `page_indices`, using batch mode when available."""
    if not page_indices:
        return {}

    if allow_page_chunks and len(page_indices) > 1:
        try:
            kwargs: dict[str, object] = {
                "pages": page_indices,
                "page_chunks": True,
            }
            if getattr(pymupdf4llm, "_use_layout", False):
                kwargs["use_ocr"] = False
            chunks = pymupdf4llm.to_markdown(doc, **kwargs)
            if isinstance(chunks, list) and len(chunks) == len(page_indices):
                mapped: dict[int, str] = {}
                for pos, item in enumerate(chunks):
                    if isinstance(item, dict) and "text" in item:
                        meta = item.get("metadata") or {}
                        page_num = meta.get("page")
                        if isinstance(page_num, int) and 1 <= page_num <= len(doc):
                            target_idx = page_num - 1
                        else:
                            target_idx = page_indices[pos]
                        mapped[target_idx] = str(item["text"])
                if len(mapped) == len(page_indices):
                    return mapped
        except Exception:
            pass

    results: dict[int, str] = {}
    use_layout_active = bool(getattr(pymupdf4llm, "_use_layout", False))
    for page_idx in page_indices:
        try:
            if use_layout_active:
                try:
                    md_text = pymupdf4llm.to_markdown(
                        doc, pages=[page_idx], use_ocr=False
                    )
                except TypeError:
                    md_text = pymupdf4llm.to_markdown(doc, pages=[page_idx])
            else:
                md_text = pymupdf4llm.to_markdown(doc, pages=[page_idx])
            results[page_idx] = md_text if isinstance(md_text, str) else str(md_text)
        except Exception:
            results[page_idx] = doc[page_idx].get_text("text") or ""
    return results


def _extract_page_batch_worker(
    args: tuple[str, list[int], bool],
) -> list[tuple[int, str, str]]:
    """Top-level worker for parallel multi-core PDF page extraction."""
    pdf_path_str, page_indices, fast_parser = args
    prev_layout = _configure_layout_mode(fast_parser)
    try:
        with fitz.open(pdf_path_str) as doc:
            raw_by_idx = {
                idx: (doc[idx].get_text("text") or "") for idx in page_indices
            }
            md_by_idx = _to_markdown_batch(doc, page_indices, allow_page_chunks=True)
            return [
                (idx, raw_by_idx[idx], md_by_idx[idx]) for idx in page_indices
            ]
    finally:
        _restore_layout_mode(prev_layout)


def _is_connection_error(exc: Exception) -> bool:
    cause = exc.__cause__
    if isinstance(cause, (httpx.ConnectError, httpx.ConnectTimeout)):
        return True
    msg = str(exc).lower()
    return "connection refused" in msg or "connecterror" in msg or "failed to establish" in msg


def next_versioned_paths(
    pdf_filename: str,
    out_pdf_dir: Path,
    out_md_dir: Path,
    reserved_paths: set[Path] | None = None,
) -> tuple[Path, Path, int]:
    """Return non-colliding (out_pdf, out_md, version) paths for a PDF filename."""
    reserved = reserved_paths if reserved_paths is not None else set()
    stem = Path(pdf_filename).stem
    pdf_v1 = out_pdf_dir / f"{stem}.pdf"
    md_v1 = out_md_dir / f"{stem}.md"
    if (
        not pdf_v1.exists()
        and not md_v1.exists()
        and pdf_v1 not in reserved
        and md_v1 not in reserved
    ):
        return pdf_v1, md_v1, 1

    version = 2
    while True:
        pdf_vn = out_pdf_dir / f"{stem}_v{version}.pdf"
        md_vn = out_md_dir / f"{stem}_v{version}.md"
        if (
            not pdf_vn.exists()
            and not md_vn.exists()
            and pdf_vn not in reserved
            and md_vn not in reserved
        ):
            return pdf_vn, md_vn, version
        version += 1


def _looks_like_code_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    return bool(_CODE_KEYWORD_LINE_RE.search(stripped) or _CODE_SYNTAX_LINE_RE.search(stripped))


def assess_page_quality(raw_text: str, md_text: str) -> tuple[bool, list[str]]:
    """Run deterministic heuristics to determine if a page needs LLM repair."""
    reasons: list[str] = []

    if (
        "\ufffd" in raw_text
        or "\ufffd" in md_text
        or _CID_RE.search(raw_text)
        or _CID_RE.search(md_text)
    ):
        reasons.append("garbled_characters")

    if raw_text.strip() and not md_text.strip():
        reasons.append("empty_markdown")

    if "$" not in md_text:
        math_matches = _UNICODE_MATH_RE.findall(md_text)
        isolated_math_lines = [
            ln.strip()
            for ln in md_text.splitlines()
            if ln.strip()
            and (
                (len(ln.strip()) <= 24 and _UNICODE_MATH_RE.search(ln))
                or _EQUATION_FRAGMENT_RE.match(ln)
            )
        ]
        if len(math_matches) >= 2 or len(isolated_math_lines) >= 2 or (
            len(math_matches) == 1 and len(isolated_math_lines) == 1
        ):
            reasons.append("broken_math_without_latex")

    if "```" not in md_text:
        candidate_lines = raw_text.splitlines() or md_text.splitlines()
        code_lines = sum(1 for ln in candidate_lines if _looks_like_code_line(ln))
        if code_lines < 2 and md_text != raw_text:
            code_lines = max(
                code_lines,
                sum(1 for ln in md_text.splitlines() if _looks_like_code_line(ln)),
            )
        if code_lines >= 2:
            reasons.append("unfenced_code_block")

    stripped_raw = raw_text.strip()
    if len(stripped_raw) >= 200:
        non_empty_lines = [ln.strip() for ln in stripped_raw.splitlines() if ln.strip()]
        if len(non_empty_lines) >= 12:
            total_words = sum(len(ln.split()) for ln in non_empty_lines)
            avg_words = total_words / len(non_empty_lines)
            if avg_words < 2.5:
                reasons.append("fragmented_layout")

    return (bool(reasons), reasons)


def _compute_source_pdf_rel(out_pdf: Path, base_dir: Path | None) -> str:
    if base_dir is None:
        return f"out_pdf/{out_pdf.name}"
    try:
        return out_pdf.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        return os.path.relpath(out_pdf.resolve(), base_dir.resolve()).replace("\\", "/")


def _format_frontmatter(
    title: str,
    source_pdf_rel: str,
    original_filename: str,
    version: int,
    pages_total: int,
    pages_llm_fallback: list[int],
    translated_at: str,
) -> str:
    lines = [
        "---",
        f"title: {json.dumps(title)}",
        f"source_pdf: {json.dumps(source_pdf_rel)}",
        f"original_filename: {json.dumps(original_filename)}",
        f"version: {version}",
        f"pages_total: {pages_total}",
        f"pages_llm_fallback: {json.dumps(pages_llm_fallback)}",
        f"translated_at: {json.dumps(translated_at)}",
        "limitations:",
    ]
    for item in DEFAULT_LIMITATIONS:
        lines.append(f"  - {json.dumps(item)}")
    lines.append("---")
    return "\n".join(lines)


def translate_pdf(
    pdf_path: Path,
    out_pdf_dir: Path,
    out_md_dir: Path,
    llm_client: RestrictedLLMClient | None = None,
    llm_mode: Literal["fallback", "never", "always"] = "fallback",
    base_dir: Path | None = None,
    workers: int | None = None,
    fast_parser: bool = False,
    _reserved_targets: tuple[Path, Path, int] | None = None,
) -> TranslationResult:
    """Translate a single PDF page-by-page into a monolith Markdown file and archive the PDF."""
    if llm_mode not in ("fallback", "never", "always"):
        raise ValueError(f"Unsupported llm_mode: {llm_mode!r}")
    if llm_mode == "always" and llm_client is None:
        raise ValueError("llm_client must be provided when llm_mode='always'.")
    if not pdf_path.exists():
        raise FileNotFoundError(f"Input PDF does not exist: {pdf_path}")

    if _reserved_targets is not None:
        out_pdf, out_md, version = _reserved_targets
    else:
        out_pdf, out_md, version = next_versioned_paths(
            pdf_path.name, out_pdf_dir, out_md_dir
        )
    source_pdf_rel = _compute_source_pdf_rel(out_pdf, base_dir)

    worker_count = resolve_worker_count(workers)
    patched_parser = _is_pymupdf4llm_patched()

    with fitz.open(pdf_path) as doc:
        pages_total = len(doc)
        doc_title = ""
        if isinstance(doc.metadata, dict):
            doc_title = str(doc.metadata.get("title") or "").strip()
        title = doc_title or pdf_path.stem

    extracted_pages: list[tuple[int, str, str]] = []
    if (
        fast_parser
        and worker_count > 1
        and pages_total >= _PARALLEL_PAGE_THRESHOLD
        and not patched_parser
    ):
        _ensure_src_on_pythonpath()
        effective_workers = min(
            worker_count, max(1, pages_total // _MIN_PAGES_PER_WORKER)
        )
        batch_size = max(1, (pages_total + effective_workers - 1) // effective_workers)
        batches = [
            (str(pdf_path), list(range(start, min(pages_total, start + batch_size))), fast_parser)
            for start in range(0, pages_total, batch_size)
        ]
        ctx = mp.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=effective_workers, mp_context=ctx
        ) as executor:
            for batch_result in executor.map(_extract_page_batch_worker, batches):
                extracted_pages.extend(batch_result)
        extracted_pages.sort(key=lambda item: item[0])
    else:
        prev_layout = _configure_layout_mode(fast_parser) if fast_parser else None
        try:
            with fitz.open(pdf_path) as doc:
                page_indices = list(range(pages_total))
                md_by_idx = _to_markdown_batch(
                    doc, page_indices, allow_page_chunks=not patched_parser
                )
                for page_idx in page_indices:
                    raw_text = doc[page_idx].get_text("text") or ""
                    extracted_pages.append((page_idx, raw_text, md_by_idx[page_idx]))
        finally:
            if fast_parser:
                _restore_layout_mode(prev_layout)

    page_md_map: dict[int, str] = {}
    flagged_pages: list[tuple[int, str, str]] = []
    for page_idx, raw_text, md_text in extracted_pages:
        page_num = page_idx + 1
        page_md_map[page_num] = md_text
        if llm_mode == "never":
            needs_llm = False
        elif llm_mode == "always":
            needs_llm = True
        else:
            needs_llm, _reasons = assess_page_quality(raw_text, md_text)
        if needs_llm:
            flagged_pages.append((page_num, raw_text, md_text))

    pages_fallback: list[int] = []
    fallback_errors: dict[int, str] = {}

    if flagged_pages:
        if llm_client is None:
            for page_num, _raw, _md in flagged_pages:
                fallback_errors[page_num] = "No LLM client configured"
        elif llm_client.backend == "openrouter" and len(flagged_pages) > 1:
            def _repair_one(item: tuple[int, str, str]) -> tuple[int, str]:
                p_num, r_text, m_text = item
                repaired = llm_client.repair_page_to_markdown(
                    raw_page_text=r_text,
                    parser_markdown=m_text,
                    page_number=p_num,
                    total_pages=pages_total,
                    source_pdf_rel=source_pdf_rel,
                )
                return p_num, repaired

            with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(_OPENROUTER_CONCURRENCY, len(flagged_pages))
            ) as executor:
                future_map = {
                    executor.submit(_repair_one, item): item[0]
                    for item in flagged_pages
                }
                for future in concurrent.futures.as_completed(future_map):
                    p_num = future_map[future]
                    try:
                        _, repaired = future.result()
                        if repaired.strip():
                            page_md_map[p_num] = repaired.strip()
                            pages_fallback.append(p_num)
                    except ModelRestrictionError:
                        raise
                    except Exception as exc:
                        if llm_mode == "always":
                            raise
                        fallback_errors[p_num] = str(exc)
            pages_fallback.sort()
        else:
            server_unreachable_reason: str | None = None
            for page_num, raw_text, md_text in flagged_pages:
                if server_unreachable_reason is not None:
                    fallback_errors[page_num] = server_unreachable_reason
                    continue
                try:
                    repaired = llm_client.repair_page_to_markdown(
                        raw_page_text=raw_text,
                        parser_markdown=md_text,
                        page_number=page_num,
                        total_pages=pages_total,
                        source_pdf_rel=source_pdf_rel,
                    )
                    if repaired.strip():
                        page_md_map[page_num] = repaired.strip()
                        pages_fallback.append(page_num)
                except ModelRestrictionError:
                    raise
                except Exception as exc:
                    if llm_mode == "always":
                        raise
                    fallback_errors[page_num] = str(exc)
                    if _is_connection_error(exc):
                        server_unreachable_reason = (
                            "LLM server unreachable (skipped after initial failure)"
                        )

    rendered_pages: list[str] = []
    for page_idx in range(pages_total):
        page_num = page_idx + 1
        page_body = page_md_map.get(page_num, "").strip()
        rendered_pages.append(
            f"<!-- page: {page_num} -->\n\n{page_body}"
            if page_body
            else f"<!-- page: {page_num} -->"
        )

    translated_at = datetime.now(timezone.utc).isoformat()
    frontmatter = _format_frontmatter(
        title=title,
        source_pdf_rel=source_pdf_rel,
        original_filename=pdf_path.name,
        version=version,
        pages_total=pages_total,
        pages_llm_fallback=pages_fallback,
        translated_at=translated_at,
    )
    header_link = f"> **Source PDF:** [{out_pdf.name}]({source_pdf_rel})"
    sections = [frontmatter, header_link, *rendered_pages]
    monolith_markdown = "\n\n".join(sections).rstrip() + "\n"

    out_pdf_dir.mkdir(parents=True, exist_ok=True)
    out_md_dir.mkdir(parents=True, exist_ok=True)

    out_md.write_text(monolith_markdown, encoding="utf-8")
    shutil.move(str(pdf_path), str(out_pdf))

    return TranslationResult(
        original_pdf=pdf_path,
        out_pdf=out_pdf,
        out_md=out_md,
        version=version,
        pages_total=pages_total,
        pages_fallback=pages_fallback,
        fallback_errors=fallback_errors,
    )


def _translate_single_pdf_worker(
    args: tuple[
        Path,
        Path,
        Path,
        tuple[Path, Path, int],
        tuple[Literal["local", "openrouter"], str | None, str | None, str | None, float] | None,
        Literal["fallback", "never", "always"],
        Path | None,
        bool,
    ],
) -> TranslationResult:
    (
        pdf_path,
        out_pdf_dir,
        out_md_dir,
        reserved_targets,
        llm_config,
        llm_mode,
        base_dir,
        fast_parser,
    ) = args
    client: RestrictedLLMClient | None = None
    if llm_config is not None:
        backend, model, base_url, api_key, timeout = llm_config
        client = RestrictedLLMClient(
            backend=backend,
            model=model,
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
        )
    return translate_pdf(
        pdf_path=pdf_path,
        out_pdf_dir=out_pdf_dir,
        out_md_dir=out_md_dir,
        llm_client=client,
        llm_mode=llm_mode,
        base_dir=base_dir,
        workers=1,
        fast_parser=fast_parser,
        _reserved_targets=reserved_targets,
    )


def translate_incoming_pdfs(
    in_dir: Path,
    out_pdf_dir: Path,
    out_md_dir: Path,
    llm_client: RestrictedLLMClient | None = None,
    llm_mode: Literal["fallback", "never", "always"] = "fallback",
    base_dir: Path | None = None,
    workers: int | None = None,
    fast_parser: bool = False,
) -> list[TranslationResult]:
    """Translate all incoming PDFs in `in_dir` sorted by filename."""
    if not in_dir.exists():
        return []

    pdf_files = sorted(
        (p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"),
        key=lambda p: p.name,
    )
    if not pdf_files:
        return []

    worker_count = resolve_worker_count(workers)
    if (
        len(pdf_files) > 1
        and worker_count > 1
        and not _is_pymupdf4llm_patched()
    ):
        _ensure_src_on_pythonpath()
        reserved_paths: set[Path] = set()
        reserved_targets: list[tuple[Path, Path, int]] = []
        for pdf_path in pdf_files:
            out_pdf, out_md, version = next_versioned_paths(
                pdf_path.name, out_pdf_dir, out_md_dir, reserved_paths=reserved_paths
            )
            reserved_paths.add(out_pdf)
            reserved_paths.add(out_md)
            reserved_targets.append((out_pdf, out_md, version))

        llm_config = (
            (
                llm_client.backend,
                llm_client.model,
                llm_client.base_url,
                llm_client.api_key,
                llm_client.timeout,
            )
            if llm_client is not None
            else None
        )
        worker_args = [
            (
                pdf_path,
                out_pdf_dir,
                out_md_dir,
                target,
                llm_config,
                llm_mode,
                base_dir,
                fast_parser,
            )
            for pdf_path, target in zip(pdf_files, reserved_targets)
        ]
        ctx = mp.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(worker_count, len(pdf_files)), mp_context=ctx
        ) as executor:
            return list(executor.map(_translate_single_pdf_worker, worker_args))

    results: list[TranslationResult] = []
    for pdf_path in pdf_files:
        results.append(
            translate_pdf(
                pdf_path=pdf_path,
                out_pdf_dir=out_pdf_dir,
                out_md_dir=out_md_dir,
                llm_client=llm_client,
                llm_mode=llm_mode,
                base_dir=base_dir,
                workers=worker_count,
                fast_parser=fast_parser,
            )
        )
    return results
