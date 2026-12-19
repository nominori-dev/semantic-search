"""Unit tests for strict Qwen3-4B model restriction policy."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from semantic_search.model_policy import (
    ALLOWED_LOCAL_MODELS,
    ALLOWED_OPENROUTER_MODELS,
    DEFAULT_LOCAL_BASE_URL,
    DEFAULT_LOCAL_MODEL,
    DEFAULT_OPENROUTER_MODEL,
    OPENROUTER_BASE_URL,
    ModelRestrictionError,
    RestrictedLLMClient,
    validate_model_id,
)


def _mock_httpx_client(monkeypatch: pytest.MonkeyPatch, handler: Any) -> None:
    transport = httpx.MockTransport(handler)
    real_client = httpx.Client

    def factory(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", factory)


def test_constants_match_strict_qwen3_4b_policy() -> None:
    assert ALLOWED_LOCAL_MODELS == frozenset(
        {
            "qwen3-4b",
            "qwen/qwen3-4b",
            "qwen3-4b-instruct",
            "qwen3-4b-instruct-2507",
            "qwen/qwen3-4b-instruct-2507",
        }
    )
    assert ALLOWED_OPENROUTER_MODELS == frozenset(
        {
            "qwen/qwen3-4b",
            "qwen/qwen3-4b:free",
        }
    )
    assert DEFAULT_LOCAL_MODEL == "qwen3-4b"
    assert DEFAULT_OPENROUTER_MODEL == "qwen/qwen3-4b"
    assert DEFAULT_LOCAL_BASE_URL == "http://localhost:1234/v1"
    assert OPENROUTER_BASE_URL == "https://openrouter.ai/api/v1"


@pytest.mark.parametrize(
    ("raw_id", "backend", "expected"),
    [
        ("qwen3-4b", "local", "qwen3-4b"),
        ("  Qwen3-4B  ", "local", "qwen3-4b"),
        ("qwen/qwen3-4b", "local", "qwen/qwen3-4b"),
        ("QWEN3-4B-INSTRUCT", "local", "qwen3-4b-instruct"),
        ("qwen3-4b-instruct-2507", "local", "qwen3-4b-instruct-2507"),
        ("qwen/qwen3-4b-instruct-2507", "local", "qwen/qwen3-4b-instruct-2507"),
        ("qwen/qwen3-4b", "openrouter", "qwen/qwen3-4b"),
        ("  QWEN/QWEN3-4B:FREE ", "openrouter", "qwen/qwen3-4b:free"),
    ],
)
def test_validate_model_id_accepts_allowlisted(
    raw_id: str, backend: str, expected: str
) -> None:
    assert validate_model_id(raw_id, backend) == expected  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("bad_id", "backend"),
    [
        ("qwen/qwen3-8b", "local"),
        ("qwen/qwen3-8b", "openrouter"),
        ("qwen3-8b", "local"),
        ("qwen3-14b", "local"),
        ("qwen3-32b", "openrouter"),
        ("gpt-4o", "local"),
        ("gpt-4o", "openrouter"),
        ("llama3-8b", "local"),
        ("llama3-8b", "openrouter"),
        ("claude-3.5-sonnet", "openrouter"),
        ("qwen3-4b", "openrouter"),
        ("qwen3-4b-instruct", "openrouter"),
        ("", "local"),
        ("   ", "openrouter"),
    ],
)
def test_validate_model_id_rejects_disallowed_models(
    bad_id: str, backend: str
) -> None:
    with pytest.raises(ModelRestrictionError):
        validate_model_id(bad_id, backend)  # type: ignore[arg-type]


def test_validate_model_id_rejects_unknown_backend() -> None:
    with pytest.raises(ValueError, match="Unsupported LLM backend"):
        validate_model_id("qwen3-4b", "openai")  # type: ignore[arg-type]


def test_client_defaults_and_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:8080/v1")
    local_client = RestrictedLLMClient(backend="local")
    assert local_client.model == DEFAULT_LOCAL_MODEL
    assert local_client.base_url == "http://127.0.0.1:8080/v1"
    assert local_client.api_key is None

    monkeypatch.delenv("LOCAL_LLM_BASE_URL", raising=False)
    local_default = RestrictedLLMClient()
    assert local_default.base_url == DEFAULT_LOCAL_BASE_URL

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")
    or_client = RestrictedLLMClient(backend="openrouter")
    assert or_client.model == DEFAULT_OPENROUTER_MODEL
    assert or_client.base_url == OPENROUTER_BASE_URL
    assert or_client.api_key == "sk-or-test-key"


@pytest.mark.parametrize(
    ("backend", "bad_model"),
    [
        ("local", "qwen/qwen3-8b"),
        ("local", "gpt-4o"),
        ("local", "llama3-8b"),
        ("local", ""),
        ("openrouter", "qwen/qwen3-8b"),
        ("openrouter", "gpt-4o"),
        ("openrouter", "qwen3-4b"),
    ],
)
def test_client_init_blocks_disallowed_models_immediately(
    backend: str, bad_model: str
) -> None:
    with pytest.raises(ModelRestrictionError):
        RestrictedLLMClient(backend=backend, model=bad_model)  # type: ignore[arg-type]


def test_verify_server_model_accepts_matching_allowlisted_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert str(request.url) == "http://localhost:1234/v1/models"
        return httpx.Response(
            200,
            json={"data": [{"id": "qwen3-4b"}, {"id": "other-model"}]},
        )

    _mock_httpx_client(monkeypatch, handler)
    client = RestrictedLLMClient(backend="local", model="qwen3-4b")
    client.verify_server_model()


@pytest.mark.parametrize(
    "server_payload",
    [
        {"data": [{"id": "qwen/qwen3-8b"}]},
        {"data": [{"id": "llama3-8b"}]},
        {"data": []},
    ],
)
def test_verify_server_model_rejects_mismatched_or_missing_models(
    monkeypatch: pytest.MonkeyPatch, server_payload: dict[str, Any]
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=server_payload)

    _mock_httpx_client(monkeypatch, handler)
    client = RestrictedLLMClient(backend="local", model="qwen3-4b")
    with pytest.raises(ModelRestrictionError):
        client.verify_server_model()


def test_verify_server_model_raises_runtime_error_on_http_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="Service Unavailable")

    _mock_httpx_client(monkeypatch, handler)
    client = RestrictedLLMClient(backend="local")
    with pytest.raises(RuntimeError):
        client.verify_server_model()


def test_repair_page_to_markdown_success(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "\n# Repaired Page\n\n```python\ndef f():\n    return 1\n```\n",
                        }
                    }
                ]
            },
        )

    _mock_httpx_client(monkeypatch, handler)
    client = RestrictedLLMClient(
        backend="openrouter",
        model="qwen/qwen3-4b:free",
        api_key="test-secret-key",
    )
    output = client.repair_page_to_markdown(
        raw_page_text="def f(): return 1",
        parser_markdown="def f(): return 1",
        page_number=2,
        total_pages=5,
        source_pdf_rel="out_pdf/paper.pdf",
    )

    assert output == "# Repaired Page\n\n```python\ndef f():\n    return 1\n```"
    assert captured["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert captured["auth"] == "Bearer test-secret-key"
    assert captured["body"]["model"] == "qwen/qwen3-4b:free"
    user_msg = captured["body"]["messages"][1]["content"]
    assert "Page: 2 of 5" in user_msg
    assert "out_pdf/paper.pdf" in user_msg


def test_repair_page_to_markdown_revalidates_before_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={})

    _mock_httpx_client(monkeypatch, handler)
    client = RestrictedLLMClient(backend="local", model="qwen3-4b")
    client.model = "gpt-4o"

    with pytest.raises(ModelRestrictionError):
        client.repair_page_to_markdown("raw", "md", 1, 1, "out_pdf/doc.pdf")
    assert called is False


@pytest.mark.parametrize(
    ("status_code", "payload"),
    [
        (500, {"error": "internal"}),
        (200, {"choices": []}),
        (200, {"choices": [{"message": {"content": "   "}}]}),
        (200, "not-a-dict"),
    ],
)
def test_repair_page_to_markdown_raises_runtime_error_on_malformed_or_http_error(
    monkeypatch: pytest.MonkeyPatch, status_code: int, payload: Any
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json=payload)

    _mock_httpx_client(monkeypatch, handler)
    client = RestrictedLLMClient(backend="local")
    with pytest.raises(RuntimeError):
        client.repair_page_to_markdown("raw", "md", 1, 1, "out_pdf/doc.pdf")
