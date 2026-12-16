"""Caller-supplied API keys: one request answered with the caller's own OpenAI or Gemini key.

Threat model: a shared deployment (a Space) where a visitor pastes their own key. That key must
be sent only to the provider it belongs to, never replaced by the deployment's own key, never
appear in an error message, and be used only for that visitor's query. All HTTP is mocked.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from filing_qa.components.base import BaseGenerator, GeneratedAnswer, RetrievedChunk
from filing_qa.components.generator import GeminiGenerator, OpenAIGenerator
from filing_qa.config import LLMConfig, reset_config
from filing_qa.utils.exceptions import (
    AuthenticationError,
    AuthorizationError,
    QuotaExceededError,
)

VISITOR_KEY = "sk-visitor-key-for-this-request-only"
OWNER_OPENAI_KEY = "sk-owner-key-must-never-be-sent"
VISITOR_GOOGLE_KEY = "AIza-visitor-gemini-key"
OWNER_GOOGLE_KEY = "AIza-owner-key-must-never-be-sent"

OPENAI_OK = {
    "choices": [{"message": {"content": "Operating cash flow was $3,308 million [1]."}}],
    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
}
GEMINI_OK = {
    "candidates": [{"content": {"parts": [{"text": "It was $3,308 million [1]."}]}}],
    "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5},
}


def _chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="c1",
        text="Operating cash flow was 3,308 million dollars.",
        source_document="q3.pdf",
        page_number=2,
        score=1.0,
        tenant_id="t",
    )


@pytest.fixture
def owner_keys(monkeypatch):
    """The deployment's own keys are configured; a visitor's request must not use them."""
    monkeypatch.setenv("OPENAI_API_KEY", OWNER_OPENAI_KEY)
    monkeypatch.setenv("GOOGLE_API_KEY", OWNER_GOOGLE_KEY)
    reset_config()
    yield
    reset_config()


@pytest.fixture
def mock_http(monkeypatch):
    """Route every httpx.AsyncClient to a handler; record each request."""
    requests: list[httpx.Request] = []
    responses: list[httpx.Response] = []
    real_client = httpx.AsyncClient

    def respond_with(*items):
        responses.extend(items)

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return responses.pop(0)

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *a, **k: real_client(*a, **k, transport=httpx.MockTransport(handler)),
    )
    return requests, respond_with


def _openai(**overrides) -> OpenAIGenerator:
    cfg = LLMConfig(provider="openai", fallback_model=None, enable_model_routing=False)
    return OpenAIGenerator(llm_config=cfg.model_copy(update=overrides), api_key=VISITOR_KEY)


# ── The key goes where it belongs ────────────────────────────────────────────


async def test_openai_sends_the_visitors_key_not_the_owners(owner_keys, mock_http):
    requests, respond_with = mock_http
    respond_with(httpx.Response(200, json=OPENAI_OK))

    answer = await _openai().generate("Operating cash flow?", [_chunk()])

    assert answer.answer.startswith("Operating cash flow")
    (request,) = requests
    assert request.url.host == "api.openai.com"
    assert request.headers["Authorization"] == f"Bearer {VISITOR_KEY}"
    assert OWNER_OPENAI_KEY not in str(request.headers) + request.content.decode()


async def test_gemini_sends_the_visitors_key_in_a_header_only(owner_keys, mock_http):
    requests, respond_with = mock_http
    respond_with(httpx.Response(200, json=GEMINI_OK))
    gen = GeminiGenerator(
        llm_config=LLMConfig(provider="gemini", enable_model_routing=False),
        api_key=VISITOR_GOOGLE_KEY,
    )

    await gen.generate("Operating cash flow?", [_chunk()])

    (request,) = requests
    assert request.url.host == "generativelanguage.googleapis.com"
    assert request.headers["x-goog-api-key"] == VISITOR_GOOGLE_KEY
    assert VISITOR_GOOGLE_KEY not in str(request.url)
    assert OWNER_GOOGLE_KEY not in str(request.headers)


async def test_explicit_key_works_without_any_configured_key(monkeypatch, mock_http):
    """A Space has no OPENAI_API_KEY and HF_TOKEN_SOURCE=request: the visitor's key suffices."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("FILING_QA_PROFILE", "hf")
    monkeypatch.setenv("HF_TOKEN_SOURCE", "request")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    reset_config()
    requests, respond_with = mock_http
    respond_with(httpx.Response(200, json=OPENAI_OK))

    await _openai().generate("q", [_chunk()])

    assert requests[0].headers["Authorization"] == f"Bearer {VISITOR_KEY}"
    reset_config()


@pytest.mark.parametrize("bad", ["", "   "])
def test_empty_key_is_rejected_not_replaced_by_the_configured_one(owner_keys, bad):
    with pytest.raises(ValueError):
        OpenAIGenerator(api_key=bad)
    with pytest.raises(ValueError):
        GeminiGenerator(api_key=bad)


def test_default_construction_is_unchanged(owner_keys):
    """No arguments: the configured provider settings and key, as before."""
    gen = OpenAIGenerator()
    _, headers, _ = gen._prepare("q", [_chunk()], None)
    assert headers["Authorization"] == f"Bearer {OWNER_OPENAI_KEY}"


# ── Clear errors, without the key ────────────────────────────────────────────


@pytest.mark.parametrize(
    ("status", "body", "error"),
    [
        (401, {"error": {"code": "invalid_api_key"}}, AuthenticationError),
        (403, {"error": {"code": "model_not_found"}}, AuthorizationError),
        (429, {"error": {"code": "insufficient_quota"}}, QuotaExceededError),
    ],
)
async def test_openai_key_problems_are_clear_and_never_echo_the_key(
    owner_keys, mock_http, status, body, error
):
    _, respond_with = mock_http
    respond_with(httpx.Response(status, json=body))
    with pytest.raises(error) as caught:
        await _openai().generate("q", [_chunk()])
    assert VISITOR_KEY not in str(caught.value)


async def test_openai_quota_error_in_streaming_is_clear(owner_keys, mock_http):
    _, respond_with = mock_http
    respond_with(httpx.Response(429, json={"error": {"code": "insufficient_quota"}}))
    with pytest.raises(QuotaExceededError):
        async for _ in _openai(fallback_model="gpt-fallback").generate_stream("q", [_chunk()]):
            pass


async def test_openai_rate_limit_still_retries_on_the_fallback_model(owner_keys, mock_http):
    requests, respond_with = mock_http
    respond_with(
        httpx.Response(429, json={"error": {"code": "rate_limit_exceeded"}}),
        httpx.Response(200, json=OPENAI_OK),
    )
    answer = await _openai(fallback_model="gpt-fallback").generate("q", [_chunk()])
    assert answer.model_used == "gpt-fallback"
    assert json.loads(requests[1].content)["model"] == "gpt-fallback"


@pytest.mark.parametrize(
    ("status", "body", "error"),
    [
        (
            400,
            {"error": {"status": "INVALID_ARGUMENT", "details": [{"reason": "API_KEY_INVALID"}]}},
            AuthenticationError,
        ),
        (403, {"error": {"status": "PERMISSION_DENIED"}}, AuthorizationError),
        (429, {"error": {"status": "RESOURCE_EXHAUSTED"}}, QuotaExceededError),
    ],
)
async def test_gemini_key_problems_are_clear_and_never_echo_the_key(
    owner_keys, mock_http, status, body, error
):
    _, respond_with = mock_http
    respond_with(httpx.Response(status, json=body))
    gen = GeminiGenerator(api_key=VISITOR_GOOGLE_KEY)
    with pytest.raises(error) as caught:
        await gen.generate("q", [_chunk()])
    assert VISITOR_GOOGLE_KEY not in str(caught.value)


async def test_gemini_other_bad_requests_stay_http_errors(owner_keys, mock_http):
    _, respond_with = mock_http
    respond_with(httpx.Response(400, json={"error": {"status": "INVALID_ARGUMENT"}}))
    with pytest.raises(httpx.HTTPStatusError) as caught:
        await GeminiGenerator(api_key=VISITOR_GOOGLE_KEY).generate("q", [_chunk()])
    assert VISITOR_GOOGLE_KEY not in str(caught.value)


# ── The pipeline uses the per-query generator, and only for that query ───────


class _Recording(BaseGenerator):
    def __init__(self, label: str) -> None:
        self.label = label
        self.calls = 0

    @property
    def name(self) -> str:
        return self.label

    async def generate(self, query, context, tenant_id=None, system_prompt=None):
        self.calls += 1
        return GeneratedAnswer(
            answer=f"{self.label} answer [1]",
            citations=context,
            model_used=self.label,
            prompt_tokens=1,
            completion_tokens=1,
            estimated_cost_usd=0.0,
            latency_ms=1.0,
            tenant_id=tenant_id,
        )


def _pipeline(owner: BaseGenerator):
    from filing_qa.pipeline import RAGPipeline

    retriever = MagicMock()
    retriever.retrieve = AsyncMock(return_value=[_chunk()])
    return RAGPipeline(
        embedder=MagicMock(), vector_store=MagicMock(), retriever=retriever, generator=owner
    )


@pytest.mark.parametrize(
    "question",
    [
        "What was operating cash flow?",
        # Numeric: runs Program-of-Thought, which must use the same per-query generator.
        "What was the percentage change in operating cash flow from 2022 to 2023?",
    ],
)
async def test_query_uses_the_per_query_generator_only(question):
    owner, visitor = _Recording("owner"), _Recording("visitor")
    pipeline = _pipeline(owner)

    result = await pipeline.query(question, tenant_id="t", generator=visitor)

    assert result["answer"].startswith("visitor answer")
    assert visitor.calls >= 1
    assert owner.calls == 0

    # The next query without an override is answered by the pipeline's own generator.
    result = await pipeline.query(question + " Again.", tenant_id="t")
    assert result["answer"].startswith("owner answer")


async def test_query_stream_uses_the_per_query_generator():
    owner, visitor = _Recording("owner"), _Recording("visitor")
    pipeline = _pipeline(owner)

    events = [
        e
        async for e in pipeline.query_stream(
            "Operating cash flow?", tenant_id="t", generator=visitor
        )
    ]

    assert events[-1]["result"]["answer"].startswith("visitor answer")
    assert owner.calls == 0
