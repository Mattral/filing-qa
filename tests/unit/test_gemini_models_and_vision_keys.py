"""Gemini model names come from config, and vision describers accept a caller's own key.

Google retires dated model ids (gemini-2.5-flash stopped working in December 2026), so
the package must not fall back to model names written in code. All HTTP is mocked.
"""

from __future__ import annotations

import json

import httpx
import pytest

from filing_qa.components.generator import GeminiGenerator
from filing_qa.components.vision import OpenAIVisionDescriber, build_vision_describer
from filing_qa.components.vision.gemini_adapter import GeminiVisionDescriber
from filing_qa.config import LLMConfig, VisionConfig, reset_config
from filing_qa.utils.exceptions import AuthenticationError, QuotaExceededError

VISITOR_GOOGLE_KEY = "AIza-visitor-gemini-key"
OWNER_GOOGLE_KEY = "AIza-owner-key-must-never-be-sent"
VISITOR_OPENAI_KEY = "sk-visitor-key-for-this-request-only"
OWNER_OPENAI_KEY = "sk-owner-key-must-never-be-sent"

GEMINI_OK = {
    "candidates": [{"content": {"parts": [{"text": "Bar chart: revenue $28.2B in Q2."}]}}],
    "usageMetadata": {"promptTokenCount": 300, "candidatesTokenCount": 20},
}
OPENAI_OK = {
    "choices": [{"message": {"content": "Bar chart: revenue $28.2B in Q2."}}],
    "usage": {"prompt_tokens": 300, "completion_tokens": 20},
}


@pytest.fixture
def owner_keys(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", OWNER_OPENAI_KEY)
    monkeypatch.setenv("GOOGLE_API_KEY", OWNER_GOOGLE_KEY)
    reset_config()
    yield
    reset_config()


@pytest.fixture
def mock_http(monkeypatch):
    requests: list[httpx.Request] = []
    responses: list[httpx.Response] = []
    real_client = httpx.AsyncClient

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return responses.pop(0)

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *a, **k: real_client(*a, **k, transport=httpx.MockTransport(handler)),
    )
    return requests, responses.extend


@pytest.fixture
def chart(tmp_path):
    path = tmp_path / "chart.png"
    path.write_bytes(b"\x89PNG fake")
    return str(path)


# ── Generator model names ────────────────────────────────────────────────────


def test_gemini_generator_uses_the_configured_gemini_models_by_default():
    gen = GeminiGenerator(llm_config=LLMConfig(provider="gemini"), api_key=VISITOR_GOOGLE_KEY)
    assert gen._default_model == "gemini-flash-latest"
    assert gen._complex_model == "gemini-pro-latest"
    assert gen.name == "gemini/gemini-flash-latest"


def test_gemini_generator_model_fields_can_be_changed():
    cfg = LLMConfig(
        provider="gemini",
        gemini_model="gemini-3.6-flash",
        gemini_complex_query_model="gemini-3.6-pro",
    )
    gen = GeminiGenerator(llm_config=cfg, api_key=VISITOR_GOOGLE_KEY)
    assert (gen._default_model, gen._complex_model) == ("gemini-3.6-flash", "gemini-3.6-pro")


def test_a_gemini_model_in_the_generic_field_still_wins():
    cfg = LLMConfig(provider="gemini", model="gemini-3.7-flash")
    assert GeminiGenerator(llm_config=cfg, api_key=VISITOR_GOOGLE_KEY).name.endswith("3.7-flash")


def test_gemini_model_env_variables(monkeypatch):
    monkeypatch.setenv("LLM_CONFIG__GEMINI_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("VISION_CONFIG__GEMINI_MODEL", "gemini-3.8-flash")
    reset_config()
    try:
        assert GeminiGenerator(api_key=VISITOR_GOOGLE_KEY).name == "gemini/gemini-3.8-flash"
        assert GeminiVisionDescriber().name == "gemini/gemini-3.8-flash"
    finally:
        reset_config()


# ── Gemini vision ────────────────────────────────────────────────────────────


async def test_gemini_vision_sends_the_visitors_key_to_the_configured_model(
    owner_keys, mock_http, chart
):
    requests, respond_with = mock_http
    respond_with([httpx.Response(200, json=GEMINI_OK)])

    element = await GeminiVisionDescriber(api_key=VISITOR_GOOGLE_KEY).describe(chart, "tsla.pdf")

    assert element is not None and "28.2B" in element.text
    (request,) = requests
    assert request.url.path.endswith("/models/gemini-flash-latest:generateContent")
    assert request.headers["x-goog-api-key"] == VISITOR_GOOGLE_KEY
    assert VISITOR_GOOGLE_KEY not in str(request.url)


async def test_gemini_vision_bad_key_is_raised_not_skipped(owner_keys, mock_http, chart):
    _, respond_with = mock_http
    body = {"error": {"status": "INVALID_ARGUMENT", "details": [{"reason": "API_KEY_INVALID"}]}}
    respond_with([httpx.Response(400, json=body)])

    with pytest.raises(AuthenticationError) as info:
        await GeminiVisionDescriber(api_key=VISITOR_GOOGLE_KEY).describe(chart, "tsla.pdf")
    assert VISITOR_GOOGLE_KEY not in str(info.value)


async def test_gemini_vision_other_errors_skip_the_image(owner_keys, mock_http, chart):
    _, respond_with = mock_http
    respond_with([httpx.Response(500, json={"error": {"status": "INTERNAL"}})])

    assert await GeminiVisionDescriber(api_key=VISITOR_GOOGLE_KEY).describe(chart, "x") is None


def test_gemini_vision_rejects_an_empty_key():
    with pytest.raises(ValueError):
        GeminiVisionDescriber(api_key="  ")


# ── OpenAI vision ────────────────────────────────────────────────────────────


async def test_openai_vision_sends_the_visitors_key_to_the_given_api(
    owner_keys, mock_http, chart, monkeypatch
):
    # The deployment's vision goes through the Hugging Face router; a visitor's OpenAI
    # key must go to OpenAI instead, never to the router.
    monkeypatch.setenv("VISION_CONFIG__BASE_URL", "https://router.huggingface.co/v1")
    reset_config()
    requests, respond_with = mock_http
    respond_with([httpx.Response(200, json=OPENAI_OK)])

    describer = OpenAIVisionDescriber(
        vision_config=VisionConfig(model="gpt-4o-mini"), api_key=VISITOR_OPENAI_KEY
    )
    element = await describer.describe(chart, "tsla.pdf")

    assert element is not None
    (request,) = requests
    assert request.url.host == "api.openai.com"
    assert request.headers["Authorization"] == f"Bearer {VISITOR_OPENAI_KEY}"


async def test_openai_vision_out_of_credit_is_raised(owner_keys, mock_http, chart):
    _, respond_with = mock_http
    body = {"error": {"code": "insufficient_quota", "message": "You exceeded your quota."}}
    respond_with([httpx.Response(429, json=body)])

    describer = OpenAIVisionDescriber(vision_config=VisionConfig(), api_key=VISITOR_OPENAI_KEY)
    with pytest.raises(QuotaExceededError):
        await describer.describe(chart, "tsla.pdf")


# ── Config values build ──────────────────────────────────────────────────────


def test_gemini_is_a_configurable_vision_provider(monkeypatch):
    monkeypatch.setenv("VISION_CONFIG__PROVIDER", "gemini")
    reset_config()
    try:
        describer = build_vision_describer(use_fallback_chain=False)
        assert isinstance(describer, GeminiVisionDescriber)
        assert describer.name == "gemini/gemini-flash-latest"
    finally:
        reset_config()


async def test_gemini_vision_keeps_model_defaults_and_leaves_room_for_thinking(
    owner_keys, mock_http, chart
):
    requests, respond_with = mock_http
    respond_with([httpx.Response(200, json=GEMINI_OK)])

    await GeminiVisionDescriber(api_key=VISITOR_GOOGLE_KEY).describe(chart, "tsla.pdf")

    body = json.loads(requests[0].content)["generationConfig"]
    # Google advises keeping Gemini 3's default temperature; thinkingBudget is the old setting.
    assert "temperature" not in body and "thinkingConfig" not in body
    assert body["maxOutputTokens"] == 1500 + 4096


async def test_gemini_vision_skips_thought_parts_and_flags_truncation(owner_keys, mock_http, chart):
    _, respond_with = mock_http
    reply = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "Let me look at the axes first.", "thought": True},
                        {"text": "Vehicle Deliveries: 4Q-2024 about 0.50 million; "},
                        {"text": "1Q-2025 about 0.34 million"},
                    ]
                },
                "finishReason": "MAX_TOKENS",
            }
        ]
    }
    respond_with([httpx.Response(200, json=reply)])

    element = await GeminiVisionDescriber(api_key=VISITOR_GOOGLE_KEY).describe(chart, "tsla.pdf")

    assert element.text == (
        "Vehicle Deliveries: 4Q-2024 about 0.50 million; 1Q-2025 about 0.34 million"
    )
    assert element.metadata["truncated"] is True


async def test_gemini_vision_with_only_thoughts_is_not_a_description(owner_keys, mock_http, chart):
    _, respond_with = mock_http
    reply = {"candidates": [{"content": {"parts": [{"text": "Hmm.", "thought": True}]}}]}
    respond_with([httpx.Response(200, json=reply), httpx.Response(200, json=reply)])

    assert await GeminiVisionDescriber(api_key=VISITOR_GOOGLE_KEY).describe(chart, "x") is None


async def test_gemini_vision_asks_once_more_after_an_empty_reply(owner_keys, mock_http, chart):
    requests, respond_with = mock_http
    empty = {"candidates": [{"content": {"parts": []}, "finishReason": "STOP"}]}
    respond_with([httpx.Response(200, json=empty), httpx.Response(200, json=GEMINI_OK)])

    element = await GeminiVisionDescriber(api_key=VISITOR_GOOGLE_KEY).describe(chart, "x")

    assert element is not None and element.text
    assert len(requests) == 2


async def test_gemini_vision_gives_up_after_two_empty_replies(owner_keys, mock_http, chart):
    requests, respond_with = mock_http
    empty = {"candidates": [{"finishReason": "STOP"}]}
    respond_with([httpx.Response(200, json=empty)] * 3)

    assert await GeminiVisionDescriber(api_key=VISITOR_GOOGLE_KEY).describe(chart, "x") is None
    assert len(requests) == 2


@pytest.fixture
def no_wait(monkeypatch):
    import filing_qa.components.vision.gemini_adapter as adapter

    waits = []

    async def sleep(seconds):
        waits.append(seconds)

    monkeypatch.setattr(adapter.asyncio, "sleep", sleep)
    return waits


async def test_gemini_vision_waits_and_retries_when_google_is_overloaded(
    owner_keys, mock_http, chart, no_wait
):
    requests, respond_with = mock_http
    overloaded = httpx.Response(503, json={"error": {"status": "UNAVAILABLE"}})
    respond_with([overloaded, overloaded, httpx.Response(200, json=GEMINI_OK)])

    element = await GeminiVisionDescriber(api_key=VISITOR_GOOGLE_KEY).describe(chart, "x")

    assert element is not None and element.text
    assert len(requests) == 3 and no_wait == [2.0, 5.0]


async def test_gemini_vision_gives_up_after_three_overloaded_replies(
    owner_keys, mock_http, chart, no_wait
):
    requests, respond_with = mock_http
    respond_with([httpx.Response(503, json={})] * 4)

    assert await GeminiVisionDescriber(api_key=VISITOR_GOOGLE_KEY).describe(chart, "x") is None
    assert len(requests) == 3


async def test_gemini_vision_does_not_retry_a_bad_request(owner_keys, mock_http, chart, no_wait):
    requests, respond_with = mock_http
    respond_with([httpx.Response(400, json={"error": {"status": "INVALID_ARGUMENT"}})] * 2)

    assert await GeminiVisionDescriber(api_key=VISITOR_GOOGLE_KEY).describe(chart, "x") is None
    assert len(requests) == 1 and no_wait == []


async def test_gemini_vision_does_not_pay_twice_for_a_recitation_refusal(
    owner_keys, mock_http, chart
):
    requests, respond_with = mock_http
    refused = {"candidates": [{"finishReason": "RECITATION"}]}
    respond_with([httpx.Response(200, json=refused)] * 2)

    assert await GeminiVisionDescriber(api_key=VISITOR_GOOGLE_KEY).describe(chart, "x") is None
    assert len(requests) == 1
