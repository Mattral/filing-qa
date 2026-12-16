"""Hugging Face Inference Providers: the `hf` profile, HF_TOKEN handling, and the HF
embedder. All HTTP is mocked; nothing here calls Hugging Face.
"""

from __future__ import annotations

import base64
import json

import httpx
import pytest

from filing_qa.config import HF_ROUTER, PROFILE_PRESETS, Config, get_config, reset_config
from filing_qa.utils.exceptions import ConfigurationError

HF_TEST_TOKEN = "hf_test_token_for_unit_tests"
OPENAI_TEST_KEY = "sk-test-key-for-unit-tests"

# Set by conftest.py for the rest of the suite; the profile has to apply here.
_SUITE_OVERRIDES = (
    "VECTOR_STORE_CONFIG__PROVIDER",
    "CACHE_CONFIG__BACKEND",
    "RERANKER_CONFIG__PROVIDER",
)


@pytest.fixture
def hf_env(monkeypatch, tmp_path):
    """Config for the `hf` profile; pass token=None for no HF_TOKEN."""

    def apply(token: str | None = HF_TEST_TOKEN, **env: str) -> Config:
        for key in _SUITE_OVERRIDES:
            monkeypatch.delenv(key, raising=False)
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.setenv("FILING_QA_PROFILE", "hf")
        monkeypatch.setenv("VECTOR_STORE_CONFIG__QDRANT_PATH", str(tmp_path / "qdrant"))
        if token is not None:
            monkeypatch.setenv("HF_TOKEN", token)
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        reset_config()
        return get_config()

    yield apply
    reset_config()


@pytest.fixture
def http(monkeypatch):
    """Route every httpx.AsyncClient through a handler; returns the recorded requests."""
    requests: list[httpx.Request] = []
    responses: dict[str, object] = {}
    real_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        body = responses.get("body")
        if callable(body):
            body = body(request)
        return httpx.Response(200, json=body)

    def client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", client)
    requests_box = type("Http", (), {})()
    requests_box.requests = requests
    requests_box.respond = lambda body: responses.__setitem__("body", body)
    return requests_box


# ── Profile ───────────────────────────────────────────────────────────────────


def test_hf_profile_uses_the_router_and_the_hf_embedder(hf_env):
    cfg = hf_env()
    assert cfg.llm_config.base_url == HF_ROUTER
    assert cfg.llm_config.model == "openai/gpt-oss-120b"
    assert cfg.vector_store_config.embedding_provider == "hf"
    assert cfg.vector_store_config.embedding_dim == 384
    assert cfg.vision_config.enabled is False  # one call per image: opt in
    assert cfg.vision_config.base_url == HF_ROUTER


def test_explicit_settings_override_the_hf_profile(hf_env):
    cfg = hf_env(LLM_CONFIG__MODEL="meta-llama/Llama-3.3-70B-Instruct")
    assert cfg.llm_config.model == "meta-llama/Llama-3.3-70B-Instruct"
    assert cfg.llm_config.base_url == HF_ROUTER


def test_hf_preset_names_only_existing_settings():
    cfg = Config(FILING_QA_PROFILE="hf", HF_TOKEN=HF_TEST_TOKEN)
    for section, values in PROFILE_PRESETS["hf"].items():
        model = getattr(cfg, section)
        for key in values:
            assert key in type(model).model_fields, f"{section}.{key}"


# ── HF_TOKEN goes to the HF router and nowhere else ──────────────────────────


def test_router_gets_hf_token_not_openai_key():
    cfg = Config(HF_TOKEN=HF_TEST_TOKEN, OPENAI_API_KEY=OPENAI_TEST_KEY)
    assert cfg.openai_auth_headers(HF_ROUTER) == {"Authorization": f"Bearer {HF_TEST_TOKEN}"}


@pytest.mark.parametrize(
    "url",
    [
        "https://router.huggingface.co.attacker.example/v1",
        "https://attacker.example/router.huggingface.co/v1",
        "http://localhost:11434/v1",
    ],
)
def test_hf_token_is_never_sent_to_another_host(url):
    cfg = Config(HF_TOKEN=HF_TEST_TOKEN, OPENAI_API_KEY=OPENAI_TEST_KEY)
    assert HF_TEST_TOKEN not in json.dumps(cfg.openai_auth_headers(url))


@pytest.mark.parametrize("token", [None, "", "   "])  # "" is what `HF_TOKEN=` in .env gives
def test_router_without_hf_token_explains(monkeypatch, token):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    if token is not None:
        monkeypatch.setenv("HF_TOKEN", token)
    with pytest.raises(ConfigurationError, match="HF_TOKEN"):
        Config().openai_auth_headers(HF_ROUTER)


@pytest.mark.parametrize("component", ["generator", "embedder", "vision"])
def test_missing_hf_token_fails_at_construction(hf_env, component):
    hf_env(token=None)
    with pytest.raises(ConfigurationError, match="HF_TOKEN"):
        if component == "generator":
            from filing_qa.components.generator import OpenAIGenerator

            OpenAIGenerator()
        elif component == "embedder":
            from filing_qa.components.embedder import build_embedder

            build_embedder("hf")
        else:
            from filing_qa.components.vision import OpenAIVisionDescriber

            OpenAIVisionDescriber()


# ── Requests ─────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_hf_embedder_calls_feature_extraction_with_the_token(hf_env, http):
    from filing_qa.components.embedder import build_embedder

    hf_env()
    http.respond(lambda req: [[0.1] * 384 for _ in json.loads(req.content)["inputs"]])
    embedder = build_embedder("hf")
    texts = [f"text {i}" for i in range(40)]  # two batches

    vectors = await embedder.embed(texts)

    assert len(vectors) == 40 and all(len(v) == 384 for v in vectors)
    assert [len(json.loads(r.content)["inputs"]) for r in http.requests] == [32, 8]
    first = http.requests[0]
    assert str(first.url) == (
        "https://router.huggingface.co/hf-inference/models/BAAI/bge-small-en-v1.5"
        "/pipeline/feature-extraction"
    )
    assert first.headers["Authorization"] == f"Bearer {HF_TEST_TOKEN}"


@pytest.mark.asyncio
async def test_hf_embedder_rejects_wrong_dimension(hf_env, http):
    from filing_qa.components.embedder import build_embedder

    hf_env()
    http.respond([[0.1] * 768])
    with pytest.raises(ConfigurationError, match="768-dimensional"):
        await build_embedder("hf").embed(["text"])


@pytest.mark.asyncio
async def test_hf_embedder_rejects_token_level_output(hf_env, http):
    from filing_qa.components.embedder import build_embedder

    hf_env()
    http.respond([[[0.1] * 384, [0.2] * 384]])  # one vector per token, not per text
    with pytest.raises(ConfigurationError, match="one vector per text"):
        await build_embedder("hf").embed(["text"])


@pytest.mark.asyncio
async def test_generator_sends_hf_token_to_the_router(hf_env, http):
    from filing_qa.components.base import RetrievedChunk
    from filing_qa.components.generator import OpenAIGenerator

    hf_env()
    http.respond(
        {
            "choices": [{"message": {"content": "Revenue was 10 [Source: f.pdf, Page 1]."}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 5},
        }
    )
    chunk = RetrievedChunk(
        text="Revenue was 10.", source_document="f.pdf", page_number=1, score=1.0, chunk_id="c"
    )
    await OpenAIGenerator().generate("What was revenue?", [chunk])

    request = http.requests[0]
    assert str(request.url) == f"{HF_ROUTER}/chat/completions"
    assert request.headers["Authorization"] == f"Bearer {HF_TEST_TOKEN}"
    assert json.loads(request.content)["model"] == "openai/gpt-oss-120b"


@pytest.mark.asyncio
async def test_vision_uses_the_configured_base_url(hf_env, http, tmp_path):
    from filing_qa.components.vision import OpenAIVisionDescriber

    hf_env(VISION_CONFIG__ENABLED="true")
    image = tmp_path / "chart.png"
    image.write_bytes(base64.b64decode("iVBORw0KGgo="))
    http.respond({"choices": [{"message": {"content": "A bar chart."}}], "usage": {}})

    element = await OpenAIVisionDescriber().describe(str(image), "f.pdf")

    assert element is not None and element.text == "A bar chart."
    request = http.requests[0]
    assert str(request.url) == f"{HF_ROUTER}/chat/completions"
    assert request.headers["Authorization"] == f"Bearer {HF_TEST_TOKEN}"
    assert json.loads(request.content)["model"] == "Qwen/Qwen3-VL-30B-A3B-Instruct"


# ── Token and credit problems are reported clearly ───────────────────────────


@pytest.mark.parametrize(
    ("status", "code", "hint"),
    [
        (401, "AUTHENTICATION_ERROR", "rejected HF_TOKEN"),
        (402, "QUOTA_EXCEEDED", "credits"),
        (403, "AUTHORIZATION_ERROR", "Inference Providers"),
    ],
)
@pytest.mark.parametrize("component", ["embedder", "generator"])
@pytest.mark.asyncio
async def test_account_problems_raise_clear_errors(
    hf_env, monkeypatch, status, code, hint, component
):
    from filing_qa.components.base import RetrievedChunk
    from filing_qa.components.embedder import build_embedder
    from filing_qa.components.generator import OpenAIGenerator
    from filing_qa.utils.exceptions import RAGError

    hf_env()
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *a, **k: real_client(
            *a, **k, transport=httpx.MockTransport(lambda r: httpx.Response(status, json={}))
        ),
    )
    chunk = RetrievedChunk(
        text="t", source_document="f.pdf", page_number=1, score=1.0, chunk_id="c"
    )

    with pytest.raises(RAGError) as info:
        if component == "embedder":
            await build_embedder("hf").embed(["text"])
        else:
            await OpenAIGenerator().generate("q", [chunk])

    assert info.value.code == code
    assert hint in str(info.value)
    assert HF_TEST_TOKEN not in str(info.value)
