"""Request-scoped Hugging Face tokens: each user's calls carry that user's token only.

Threat model: a shared deployment (a Space) where visitors sign in. A call must never carry
another visitor's token or the deployment owner's HF_TOKEN. All HTTP is mocked.
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from filing_qa.config import get_config, reset_config
from filing_qa.utils.credentials import request_hf_token, use_hf_token
from filing_qa.utils.exceptions import AuthenticationError

OWNER_TOKEN = "hf_owner_token_must_never_be_sent"
ALICE = "hf_alice_visitor_token"
BOB = "hf_bob_visitor_token"


@pytest.fixture
def hf_request_env(monkeypatch, tmp_path):
    def apply(source: str = "request", owner_token: str | None = OWNER_TOKEN):
        for key in ("VECTOR_STORE_CONFIG__PROVIDER", "CACHE_CONFIG__BACKEND"):
            monkeypatch.delenv(key, raising=False)
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.setenv("FILING_QA_PROFILE", "hf")
        monkeypatch.setenv("HF_TOKEN_SOURCE", source)
        monkeypatch.setenv("VECTOR_STORE_CONFIG__QDRANT_PATH", str(tmp_path / "qdrant"))
        if owner_token:
            monkeypatch.setenv("HF_TOKEN", owner_token)
        reset_config()
        return get_config()

    yield apply
    reset_config()


@pytest.fixture
def sent_tokens(monkeypatch):
    """Mock HF; record the bearer token of every request, in order."""
    tokens: list[str] = []
    real_client = httpx.AsyncClient

    async def handler(request: httpx.Request) -> httpx.Response:
        tokens.append(request.headers.get("Authorization", "").removeprefix("Bearer "))
        await asyncio.sleep(0.01)  # let concurrent requests interleave
        inputs = json.loads(request.content).get("inputs", [])
        return httpx.Response(200, json=[[0.1] * 384 for _ in inputs])

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *a, **k: real_client(*a, **k, transport=httpx.MockTransport(handler)),
    )
    return tokens


def _embedder():
    from filing_qa.components.embedder import build_embedder

    return build_embedder("hf")


# ── The owner's HF_TOKEN is never used in request mode ───────────────────────


def test_request_mode_starts_without_any_configured_token(hf_request_env):
    hf_request_env(owner_token=None)
    _embedder()  # no startup error: tokens come per request


@pytest.mark.asyncio
async def test_request_mode_never_falls_back_to_the_owner_token(hf_request_env, sent_tokens):
    hf_request_env()
    with pytest.raises(AuthenticationError, match="Sign in"):
        await _embedder().embed(["text"])
    assert OWNER_TOKEN not in sent_tokens
    assert sent_tokens == []


@pytest.mark.asyncio
async def test_request_token_replaces_the_owner_token(hf_request_env, sent_tokens):
    hf_request_env()
    with use_hf_token(ALICE):
        await _embedder().embed(["text"])
    assert sent_tokens == [ALICE]


# ── Visitors never see each other's tokens ───────────────────────────────────


@pytest.mark.asyncio
async def test_concurrent_requests_each_carry_their_own_token(hf_request_env, sent_tokens):
    hf_request_env()
    embedder = _embedder()

    async def visit(token: str) -> None:
        with use_hf_token(token):
            for _ in range(3):
                await embedder.embed(["text"])
                assert request_hf_token() == token

    await asyncio.gather(visit(ALICE), visit(BOB))
    assert sorted(sent_tokens) == sorted([ALICE] * 3 + [BOB] * 3)


@pytest.mark.asyncio
async def test_token_is_gone_after_the_block(hf_request_env, sent_tokens):
    hf_request_env()
    embedder = _embedder()
    with use_hf_token(ALICE):
        await embedder.embed(["text"])
    assert request_hf_token() is None
    with pytest.raises(AuthenticationError):
        await embedder.embed(["text"])
    assert sent_tokens == [ALICE]


@pytest.mark.asyncio
async def test_token_is_reset_when_the_block_raises(hf_request_env):
    hf_request_env()
    with pytest.raises(RuntimeError), use_hf_token(ALICE):
        raise RuntimeError("handler failed")
    assert request_hf_token() is None


@pytest.mark.asyncio
async def test_threads_started_inside_the_block_inherit_only_that_token(hf_request_env):
    hf_request_env()
    with use_hf_token(ALICE):
        seen = await asyncio.to_thread(request_hf_token)
    assert seen == ALICE
    assert await asyncio.to_thread(request_hf_token) is None


@pytest.mark.parametrize("token", ["", "   "])
def test_empty_request_token_is_rejected(token):
    with pytest.raises(ValueError), use_hf_token(token):
        pass


# ── env mode keeps working, and a request token still wins there ─────────────


@pytest.mark.asyncio
async def test_env_mode_uses_hf_token_and_request_token_wins(hf_request_env, sent_tokens):
    hf_request_env(source="env")
    embedder = _embedder()
    await embedder.embed(["text"])
    with use_hf_token(ALICE):
        await embedder.embed(["text"])
    assert sent_tokens == [OWNER_TOKEN, ALICE]


def test_doctor_reports_request_mode(hf_request_env):
    from filing_qa.doctor import run_checks

    cfg = hf_request_env(owner_token=None)
    checks = {c.component: c for c in run_checks(cfg, probe=False)}
    assert checks["llm"].status == "ok"
    assert "per request" in checks["llm"].detail
    assert checks["embeddings"].status == "ok"
