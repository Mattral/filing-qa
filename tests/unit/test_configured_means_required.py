"""A feature that is configured but cannot run must stop startup with a clear message.

Covers the rule in utils/deps.py: disabled in config is fine; configured but
unavailable fails at construction (or at pipeline creation) instead of logging a
warning and degrading.
"""

from __future__ import annotations

import socket
from typing import get_args
from unittest.mock import AsyncMock, MagicMock

import pytest

from filing_qa.config import PDFParsingConfig, RerankerConfig, VectorStoreConfig, reset_config
from filing_qa.utils.exceptions import ConfigurationError


def _literal_values(model, field: str) -> tuple:
    return get_args(model.model_fields[field].annotation)


def _assert_builds_or_explains(build) -> None:
    """Constructs, or fails with a ConfigurationError saying what is missing."""
    try:
        build()
    except ConfigurationError as exc:
        message = str(exc)
        assert any(hint in message for hint in ("needs", "Install", "not set")), message


@pytest.mark.parametrize("provider", _literal_values(VectorStoreConfig, "provider"))
def test_every_vector_store_value_builds_or_explains(provider):
    from filing_qa.components.vector_store import build_vector_store

    _assert_builds_or_explains(lambda: build_vector_store(provider))


@pytest.mark.parametrize("provider", _literal_values(VectorStoreConfig, "embedding_provider"))
def test_every_embedding_provider_value_builds_or_explains(monkeypatch, provider):
    from filing_qa.components.embedder import build_embedder

    for key in ("HF_TOKEN", "VOYAGE_API_KEY", "COHERE_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    reset_config()
    _assert_builds_or_explains(lambda: build_embedder(provider))


@pytest.mark.parametrize("parser", _literal_values(PDFParsingConfig, "primary_parser"))
def test_every_parser_value_builds_or_explains(parser):
    from filing_qa.components.parser import build_parser

    _assert_builds_or_explains(lambda: build_parser(parser))


@pytest.mark.parametrize("provider", _literal_values(RerankerConfig, "provider"))
def test_every_reranker_value_builds_or_explains(provider):
    from filing_qa.components.reranker import build_reranker

    _assert_builds_or_explains(lambda: build_reranker(provider))


def test_removed_values_are_not_offered():
    # milvus/chroma silently became DeepLake; bge silently became the cross-encoder.
    assert "milvus" not in _literal_values(VectorStoreConfig, "provider")
    assert "chroma" not in _literal_values(VectorStoreConfig, "provider")
    assert "bge" not in _literal_values(RerankerConfig, "provider")


def test_unknown_vector_store_is_rejected():
    from filing_qa.components.vector_store import build_vector_store

    with pytest.raises(ConfigurationError, match="Unknown vector store provider"):
        build_vector_store("chroma")


async def _create():
    from filing_qa.pipeline import RAGPipeline

    store = MagicMock()
    store.initialize = AsyncMock()
    return await RAGPipeline.create(
        embedder=MagicMock(),
        vector_store=store,
        parser=MagicMock(),
        vision_describer=MagicMock(),
        generator=MagicMock(),
    )


@pytest.mark.asyncio
async def test_colpali_enabled_stops_startup(monkeypatch):
    monkeypatch.setenv("ENABLE_COLPALI", "true")
    reset_config()
    with pytest.raises(ConfigurationError, match="ENABLE_COLPALI"):
        await _create()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.asyncio
async def test_unreachable_redis_stops_startup_without_leaking_credentials(monkeypatch):
    port = _free_port()  # nothing listens here
    monkeypatch.setenv("CACHE_CONFIG__ENABLED", "true")
    monkeypatch.setenv("CACHE_CONFIG__BACKEND", "redis")
    monkeypatch.setenv("CACHE_CONFIG__REDIS_URL", f"redis://:s3cret-pw@127.0.0.1:{port}/0")
    reset_config()
    with pytest.raises(ConfigurationError) as info:
        await _create()
    message = str(info.value)
    assert f"127.0.0.1:{port}" in message
    assert "s3cret-pw" not in message
    assert "CACHE_CONFIG__BACKEND=memory" in message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "env",
    [
        {"CACHE_CONFIG__ENABLED": "false", "CACHE_CONFIG__BACKEND": "redis"},
        {"CACHE_CONFIG__ENABLED": "true", "CACHE_CONFIG__BACKEND": "memory"},
    ],
)
async def test_redis_not_required_when_not_configured(monkeypatch, env):
    monkeypatch.setenv("CACHE_CONFIG__REDIS_URL", f"redis://127.0.0.1:{_free_port()}/0")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    reset_config()
    pipeline = await _create()
    assert pipeline is not None


@pytest.mark.asyncio
async def test_query_only_startup_does_not_need_the_parser(monkeypatch, tmp_path):
    """The configured parser is built on first ingest, not at startup."""
    import sys
    from unittest.mock import patch

    from filing_qa.pipeline import RAGPipeline

    monkeypatch.setitem(sys.modules, "unstructured.partition.pdf", None)
    reset_config()
    store = MagicMock()
    store.initialize = AsyncMock()
    pipeline = await RAGPipeline.create(
        embedder=MagicMock(),
        vector_store=store,
        vision_describer=MagicMock(),
        generator=MagicMock(),
    )
    assert pipeline._parser is None  # startup succeeded without unstructured

    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    with pytest.raises(ConfigurationError, match="unstructured"):
        await pipeline.ingest([str(pdf)], tenant_id="t", process_vision=False)

    fake_parser = MagicMock()
    fake_parser.parse_batch = AsyncMock(return_value=[])
    with patch.object(pipeline, "_parser_factory", return_value=fake_parser) as factory:
        (tmp_path / "b.pdf").write_bytes(b"%PDF-1.4 b")
        await pipeline.ingest([str(tmp_path / "b.pdf")], tenant_id="t", process_vision=False)
    factory.assert_called_once()
    fake_parser.parse_batch.assert_awaited_once()
