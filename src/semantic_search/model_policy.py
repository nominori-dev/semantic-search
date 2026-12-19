"""Strict Qwen3-4B model restriction policy and OpenAI-compatible client."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Literal

import httpx

BackendType = Literal["local", "openrouter"]


class ModelRestrictionError(ValueError):
    """Raised when a model outside the strict Qwen3-4B allowlist is requested."""


ALLOWED_LOCAL_MODELS: frozenset[str] = frozenset(
    {
        "qwen3-4b",
        "qwen/qwen3-4b",
        "qwen3-4b-instruct",
        "qwen3-4b-instruct-2507",
        "qwen/qwen3-4b-instruct-2507",
    }
)

ALLOWED_OPENROUTER_MODELS: frozenset[str] = frozenset(
    {
        "qwen/qwen3-4b",
        "qwen/qwen3-4b:free",
    }
)

DEFAULT_LOCAL_MODEL = "qwen3-4b"
DEFAULT_OPENROUTER_MODEL = "qwen/qwen3-4b"
DEFAULT_LOCAL_BASE_URL = "http://localhost:1234/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

_PAGE_REPAIR_SYSTEM_PROMPT = """You are a precise technical document formatter converting a single PDF page into clean Markdown.
Rules:
1. Convert and repair ONLY the provided single PDF page into clean, faithful Markdown.
2. Preserve all factual content, headings, lists, and tables. Do NOT invent missing text, and do NOT attempt to OCR missing images or describe non-text figures that are absent from the extracted text.
3. Wrap code snippets in fenced Markdown code blocks (```lang ... ```) with appropriate language hints when clear.
4. Format inline math with $...$ and display equations with $$...$$ using valid LaTeX.
5. Output ONLY the repaired Markdown for this page without preamble, commentary, or wrapper fences around the entire response."""


def _allowed_models_for_backend(backend: BackendType) -> frozenset[str]:
    if backend == "local":
        return ALLOWED_LOCAL_MODELS
    if backend == "openrouter":
        return ALLOWED_OPENROUTER_MODELS
    raise ValueError(f"Unsupported LLM backend: {backend!r}")


def validate_model_id(model_id: str, backend: Literal["local", "openrouter"]) -> str:
    """Validate and normalize a model ID against the strict Qwen3-4B allowlist."""
    allowed = _allowed_models_for_backend(backend)
    if not isinstance(model_id, str):
        raise ModelRestrictionError(
            f"Model ID must be a string in {sorted(allowed)}, got {type(model_id).__name__}."
        )
    normalized = model_id.strip().lower()
    if not normalized or normalized not in allowed:
        raise ModelRestrictionError(
            f"Model {model_id!r} is forbidden for backend {backend!r}. "
            f"Only Qwen3-4B (4B) models are permitted: {sorted(allowed)}."
        )
    return normalized


@dataclass
class RestrictedLLMClient:
    """OpenAI-compatible client strictly restricted to Qwen3-4B (4B)."""

    backend: Literal["local", "openrouter"] = "local"
    model: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    timeout: float = 60.0

    def __post_init__(self) -> None:
        if self.backend not in ("local", "openrouter"):
            raise ValueError(f"Unsupported LLM backend: {self.backend!r}")

        if self.model is None:
            self.model = (
                DEFAULT_LOCAL_MODEL
                if self.backend == "local"
                else DEFAULT_OPENROUTER_MODEL
            )

        self.model = validate_model_id(self.model, self.backend)

        if self.base_url is None:
            if self.backend == "local":
                self.base_url = (
                    os.environ.get("LOCAL_LLM_BASE_URL") or DEFAULT_LOCAL_BASE_URL
                )
            else:
                self.base_url = OPENROUTER_BASE_URL

        if self.api_key is None and self.backend == "openrouter":
            self.api_key = os.environ.get("OPENROUTER_API_KEY")

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def verify_server_model(self) -> None:
        """Verify that the server reports an allowlisted model matching self.model."""
        validated_model = validate_model_id(self.model or "", self.backend)
        base = (self.base_url or "").rstrip("/")
        url = f"{base}/models"

        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.get(url, headers=self._headers())
                response.raise_for_status()
                payload: Any = response.json()
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Failed to query models endpoint {url}: {exc}") from exc
        except ValueError as exc:
            raise RuntimeError(f"Invalid JSON from models endpoint {url}: {exc}") from exc

        if not isinstance(payload, dict):
            raise RuntimeError(f"Unexpected payload from models endpoint {url}: {type(payload).__name__}")

        data = payload.get("data")
        if isinstance(data, list):
            server_ids = [
                str(entry["id"]).strip().lower()
                for entry in data
                if isinstance(entry, dict) and entry.get("id") is not None
            ]
            if not server_ids:
                raise ModelRestrictionError(
                    f"Server at {url} reported no loaded models; expected {validated_model!r}."
                )
            if validated_model not in server_ids:
                raise ModelRestrictionError(
                    f"Server at {url} does not expose allowlisted model {validated_model!r} "
                    f"(reported: {server_ids})."
                )
            # Re-verify matched server model ID against the allowlist.
            validate_model_id(validated_model, self.backend)

    def repair_page_to_markdown(
        self,
        raw_page_text: str,
        parser_markdown: str,
        page_number: int,
        total_pages: int,
        source_pdf_rel: str,
    ) -> str:
        """Send a single PDF page to Qwen3-4B to repair broken Markdown formatting."""
        validated_model = validate_model_id(self.model or "", self.backend)
        base = (self.base_url or "").rstrip("/")
        url = f"{base}/chat/completions"

        user_prompt = (
            f"Source PDF: {source_pdf_rel}\n"
            f"Page: {page_number} of {total_pages}\n\n"
            f"--- RAW EXTRACTED PAGE TEXT ---\n{raw_page_text}\n\n"
            f"--- DETERMINISTIC PARSER MARKDOWN ---\n{parser_markdown}\n"
        )

        body = {
            "model": validated_model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": _PAGE_REPAIR_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }

        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(url, json=body, headers=self._headers())
                response.raise_for_status()
                payload: Any = response.json()
        except httpx.HTTPError as exc:
            raise RuntimeError(f"LLM chat completion request failed at {url}: {exc}") from exc
        except ValueError as exc:
            raise RuntimeError(f"Invalid JSON from LLM chat completion at {url}: {exc}") from exc

        if not isinstance(payload, dict):
            raise RuntimeError("Malformed LLM response: expected JSON object.")

        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError("Malformed LLM response: missing 'choices'.")

        first_choice = choices[0]
        if not isinstance(first_choice, dict):
            raise RuntimeError("Malformed LLM response: invalid choice entry.")

        message = first_choice.get("message")
        if not isinstance(message, dict):
            raise RuntimeError("Malformed LLM response: missing 'message'.")

        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("Malformed LLM response: empty 'message.content'.")

        return content.strip()
