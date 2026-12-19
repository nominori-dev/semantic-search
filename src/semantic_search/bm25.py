"""Structure-aware tokenizer and BM25F multi-field search index."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from semantic_search.chunker import MarkdownChunk

DEFAULT_WEIGHTS: dict[str, float] = {
    "heading": 3.0,
    "code_math": 1.8,
    "body": 1.0,
}

DEFAULT_B_VALUES: dict[str, float] = {
    "heading": 0.5,
    "code_math": 0.4,
    "body": 0.75,
}

FIELDS: tuple[str, ...] = ("heading", "code_math", "body")

_RAW_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_CAMEL_ACRONYM_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")


def _split_identifier(raw_token: str) -> list[str]:
    """Split a single identifier into its full lowercase form and distinct sub-tokens."""
    if not raw_token or not raw_token.strip("_"):
        return []

    full = raw_token.lower()
    sub_tokens: list[str] = []

    for underscore_part in raw_token.split("_"):
        if not underscore_part:
            continue
        expanded = _CAMEL_ACRONYM_RE.sub(r"\1 \2", underscore_part)
        expanded = _CAMEL_BOUNDARY_RE.sub(r"\1 \2", expanded)
        for piece in expanded.split():
            lowered = piece.lower()
            if lowered:
                sub_tokens.append(lowered)

    result: list[str] = [full]
    seen: set[str] = {full}
    for sub in sub_tokens:
        if sub not in seen:
            seen.add(sub)
            result.append(sub)
    return result


def tokenize_structured(text: str) -> list[str]:
    """Tokenize text while splitting ``snake_case`` and ``camelCase`` identifiers.

    Emits the full lowercased identifier followed by any distinct sub-tokens for
    each occurrence, preserving document-level term frequency semantics.
    """
    if not text:
        return []

    tokens: list[str] = []
    for raw_token in _RAW_TOKEN_RE.findall(text):
        tokens.extend(_split_identifier(raw_token))
    return tokens


@dataclass
class SearchHit:
    """A single ranked search result returned by ``StructureBM25Index.search``."""

    score: float
    chunk: MarkdownChunk
    matched_terms: list[str]
    snippet: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize this search hit to a JSON-compatible dictionary."""
        return {
            "score": self.score,
            "chunk": self.chunk.to_dict(),
            "matched_terms": list(self.matched_terms),
            "snippet": self.snippet,
        }


def _find_first_match_pos(text_lower: str, terms: list[str]) -> int:
    best_pos = -1
    for term in terms:
        if not term:
            continue
        pos = text_lower.find(term)
        if pos != -1 and (best_pos == -1 or pos < best_pos):
            best_pos = pos
    return best_pos


def _build_snippet(
    chunk: MarkdownChunk, matched_terms: list[str], max_len: int = 200
) -> str:
    """Extract a concise single-line snippet centered near the first matched term."""
    candidates = [chunk.body_text, chunk.code_text, chunk.raw_text, chunk.heading_text]
    chosen_text = ""
    match_pos = -1

    for candidate in candidates:
        normalized = re.sub(r"\s+", " ", candidate).strip()
        if not normalized:
            continue
        pos = _find_first_match_pos(normalized.lower(), matched_terms)
        if pos != -1:
            chosen_text = normalized
            match_pos = pos
            break
        if not chosen_text:
            chosen_text = normalized

    if not chosen_text:
        return ""

    if len(chosen_text) <= max_len:
        return chosen_text

    if match_pos == -1:
        end = chosen_text.rfind(" ", 0, max_len)
        if end <= 0:
            end = max_len
        return chosen_text[:end].rstrip() + "..."

    lead = max_len // 3
    start = max(0, match_pos - lead)
    if start > 0:
        space_after = chosen_text.find(" ", start)
        if space_after != -1 and space_after < match_pos:
            start = space_after + 1

    end = min(len(chosen_text), start + max_len)
    if end < len(chosen_text):
        space_before = chosen_text.rfind(" ", match_pos, end)
        if space_before > start:
            end = space_before

    excerpt = chosen_text[start:end].strip()
    if start > 0:
        excerpt = "..." + excerpt
    if end < len(chosen_text):
        excerpt = excerpt + "..."
    return excerpt


class StructureBM25Index:
    """BM25F multi-field search index over ``heading``, ``code_math``, and ``body``."""

    def __init__(
        self,
        chunks: list[MarkdownChunk],
        k1: float = 1.5,
        weights: dict[str, float] | None = None,
        b_values: dict[str, float] | None = None,
        idf: dict[str, float] | None = None,
        avgdl: dict[str, float] | None = None,
        doc_tf: list[dict[str, dict[str, int]]] | None = None,
        doc_dl: list[dict[str, int]] | None = None,
    ) -> None:
        self.chunks = chunks
        self.k1 = float(k1)
        self.weights = dict(DEFAULT_WEIGHTS)
        if weights is not None:
            self.weights.update(weights)
        self.b_values = dict(DEFAULT_B_VALUES)
        if b_values is not None:
            self.b_values.update(b_values)
        self.idf: dict[str, float] = dict(idf) if idf is not None else {}
        self.avgdl: dict[str, float] = (
            dict(avgdl)
            if avgdl is not None
            else {field: 0.0 for field in FIELDS}
        )
        self._doc_tf: list[dict[str, dict[str, int]]] = (
            doc_tf if doc_tf is not None else []
        )
        self._doc_dl: list[dict[str, int]] = doc_dl if doc_dl is not None else []
        self._postings: dict[str, list[int]] = self._build_postings(self._doc_tf)

    @staticmethod
    def _build_postings(
        doc_tf: list[dict[str, dict[str, int]]],
    ) -> dict[str, list[int]]:
        postings: dict[str, list[int]] = {}
        for idx, tf_entry in enumerate(doc_tf):
            seen_terms: set[str] = set()
            for field in FIELDS:
                seen_terms.update(tf_entry.get(field, {}).keys())
            for term in seen_terms:
                postings.setdefault(term, []).append(idx)
        return postings

    @classmethod
    def build(
        cls,
        chunks: list[MarkdownChunk],
        k1: float = 1.5,
        weights: dict[str, float] | None = None,
        b_values: dict[str, float] | None = None,
    ) -> StructureBM25Index:
        """Build a ``StructureBM25Index`` from a list of ``MarkdownChunk`` objects."""
        n_docs = len(chunks)
        doc_tf: list[dict[str, dict[str, int]]] = []
        doc_dl: list[dict[str, int]] = []
        df: Counter[str] = Counter()
        total_dl: dict[str, int] = {field: 0 for field in FIELDS}

        for chunk in chunks:
            heading_tokens = tokenize_structured(chunk.heading_text)
            code_tokens = tokenize_structured(chunk.code_text)
            body_tokens = tokenize_structured(chunk.body_text)

            field_tokens = {
                "heading": heading_tokens,
                "code_math": code_tokens,
                "body": body_tokens,
            }

            tf_entry: dict[str, dict[str, int]] = {}
            dl_entry: dict[str, int] = {}
            chunk_terms: set[str] = set()

            for field in FIELDS:
                tokens = field_tokens[field]
                counts = dict(Counter(tokens))
                tf_entry[field] = counts
                length = len(tokens)
                dl_entry[field] = length
                total_dl[field] += length
                chunk_terms.update(counts.keys())

            for term in chunk_terms:
                df[term] += 1

            doc_tf.append(tf_entry)
            doc_dl.append(dl_entry)

        avgdl = {
            field: (total_dl[field] / n_docs if n_docs > 0 else 0.0)
            for field in FIELDS
        }
        idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

        return cls(
            chunks=list(chunks),
            k1=k1,
            weights=weights,
            b_values=b_values,
            idf=idf,
            avgdl=avgdl,
            doc_tf=doc_tf,
            doc_dl=doc_dl,
        )

    def _matches_source_filter(
        self, chunk: MarkdownChunk, filter_lower: str
    ) -> bool:
        if filter_lower in chunk.doc_path.lower():
            return True
        if chunk.source_pdf is not None and filter_lower in chunk.source_pdf.lower():
            return True
        return False

    def search(
        self,
        query: str,
        top_k: int = 10,
        source_filter: str | None = None,
    ) -> list[SearchHit]:
        """Search indexed chunks with BM25F scoring."""
        if top_k <= 0 or not self.chunks:
            return []

        query_tokens = tokenize_structured(query)
        if not query_tokens:
            return []

        # Deduplicate query terms while preserving order.
        query_terms = list(dict.fromkeys(query_tokens))
        filter_lower = source_filter.lower() if source_filter else None

        candidate_indices: set[int] = set()
        for term in query_terms:
            posting_list = self._postings.get(term)
            if posting_list:
                candidate_indices.update(posting_list)

        if not candidate_indices:
            return []

        hits: list[SearchHit] = []
        for idx in sorted(candidate_indices):
            chunk = self.chunks[idx]
            if filter_lower is not None and not self._matches_source_filter(
                chunk, filter_lower
            ):
                continue

            tf_entry = self._doc_tf[idx]
            dl_entry = self._doc_dl[idx]
            score = 0.0
            matched: set[str] = set()

            for term in query_terms:
                term_idf = self.idf.get(term)
                if term_idf is None:
                    continue

                pseudo_tf = 0.0
                for field in FIELDS:
                    tf_val = tf_entry[field].get(term, 0)
                    if tf_val == 0:
                        continue
                    avg_len = self.avgdl.get(field, 0.0)
                    if avg_len <= 0.0:
                        continue
                    b_f = self.b_values[field]
                    w_f = self.weights[field]
                    norm = (1.0 - b_f) + b_f * (dl_entry[field] / avg_len)
                    if norm > 0.0:
                        pseudo_tf += w_f * (tf_val / norm)

                if pseudo_tf > 0.0:
                    matched.add(term)
                    score += term_idf * (pseudo_tf * (self.k1 + 1.0)) / (
                        pseudo_tf + self.k1
                    )

            if score > 0.0:
                matched_sorted = sorted(matched)
                snippet = _build_snippet(chunk, matched_sorted)
                hits.append(
                    SearchHit(
                        score=score,
                        chunk=chunk,
                        matched_terms=matched_sorted,
                        snippet=snippet,
                    )
                )

        hits.sort(
            key=lambda h: (
                -h.score,
                h.chunk.doc_path,
                h.chunk.line_start,
                h.chunk.chunk_id,
            )
        )
        return hits[:top_k]

    def stats(self) -> dict[str, int]:
        """Return basic index statistics."""
        return {
            "chunks": len(self.chunks),
            "documents": len({chunk.doc_path for chunk in self.chunks}),
            "vocab_size": len(self.idf),
        }

    def save(self, path: Path) -> None:
        """Persist the index to a JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "k1": self.k1,
            "weights": self.weights,
            "b_values": self.b_values,
            "avgdl": self.avgdl,
            "idf": self.idf,
            "chunks": [chunk.to_dict() for chunk in self.chunks],
            "doc_tf": self._doc_tf,
            "doc_dl": self._doc_dl,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> StructureBM25Index:
        """Load a previously saved index from a JSON file."""
        payload = json.loads(path.read_text(encoding="utf-8"))
        chunks = [MarkdownChunk.from_dict(item) for item in payload.get("chunks", [])]
        return cls(
            chunks=chunks,
            k1=float(payload.get("k1", 1.5)),
            weights={k: float(v) for k, v in payload.get("weights", {}).items()},
            b_values={k: float(v) for k, v in payload.get("b_values", {}).items()},
            idf={k: float(v) for k, v in payload.get("idf", {}).items()},
            avgdl={k: float(v) for k, v in payload.get("avgdl", {}).items()},
            doc_tf=payload.get("doc_tf", []),
            doc_dl=payload.get("doc_dl", []),
        )
