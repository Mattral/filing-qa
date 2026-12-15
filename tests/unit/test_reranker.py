"""Tests for reranker/.

A configured reranker whose package (or API key) is missing must fail at
construction. It used to log a warning and return the chunks unreranked.
"""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock, patch

import pytest

from filing_qa.components.base import RetrievedChunk
from filing_qa.components.reranker import (
    CohereReranker,
    CrossEncoderReranker,
    NoOpReranker,
    build_reranker,
)
from filing_qa.config import reset_config
from filing_qa.utils.exceptions import ConfigurationError


def _c(text, score=0.5, doc="f.pdf"):
    return RetrievedChunk(text=text, score=score, source_document=doc, page_number=1)


@pytest.fixture
def sentence_transformers_installed(monkeypatch):
    """Stand-in for sentence-transformers (an optional, heavy package)."""
    module = types.ModuleType("sentence_transformers")
    module.CrossEncoder = MagicMock()
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    return module


@pytest.fixture
def cohere_installed(monkeypatch):
    module = types.ModuleType("cohere")
    module.Client = MagicMock()
    monkeypatch.setitem(sys.modules, "cohere", module)
    monkeypatch.setenv("COHERE_API_KEY", "test-key")
    reset_config()
    yield module
    reset_config()


class TestNoOpReranker:
    def test_name(self):
        assert NoOpReranker().name == "noop"

    @pytest.mark.asyncio
    async def test_top_n(self):
        cs = [_c("a"), _c("b"), _c("c")]
        assert await NoOpReranker().rerank("q", cs, top_n=2) == cs[:2]

    @pytest.mark.asyncio
    async def test_empty(self):
        assert await NoOpReranker().rerank("q", [], top_n=5) == []

    @pytest.mark.asyncio
    async def test_top_n_larger(self):
        cs = [_c("a"), _c("b")]
        assert await NoOpReranker().rerank("q", cs, top_n=10) == cs


class TestCrossEncoderReranker:
    def test_missing_package_fails_at_construction(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "sentence_transformers", None)
        with pytest.raises(ConfigurationError, match="filing-qa\\[local-models\\]"):
            CrossEncoderReranker()

    def test_name(self, sentence_transformers_installed):
        r = CrossEncoderReranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
        assert "cross_encoder" in r.name and "ms-marco" in r.name

    def test_default_model(self, sentence_transformers_installed):
        assert "ms-marco" in CrossEncoderReranker()._model_name

    @pytest.mark.asyncio
    async def test_empty_no_model_load(self, sentence_transformers_installed):
        r = CrossEncoderReranker()
        with patch.object(r, "_get_model") as m:
            assert await r.rerank("q", [], top_n=5) == []
            m.assert_not_called()

    def test_model_load_error_is_raised(self, sentence_transformers_installed):
        sentence_transformers_installed.CrossEncoder.side_effect = OSError("no such model")
        with pytest.raises(OSError, match="no such model"):
            CrossEncoderReranker()._get_model()

    @pytest.mark.asyncio
    async def test_reorders_by_score(self, sentence_transformers_installed):
        r = CrossEncoderReranker()
        cs = [_c("low", 0.9), _c("high", 0.1)]
        m = MagicMock()
        m.predict = MagicMock(return_value=[0.2, 0.95])
        with patch.object(r, "_get_model", return_value=m):
            result = await r.rerank("q", cs, top_n=2)
        assert result[0].text == "high" and result[0].score == pytest.approx(0.95)

    @pytest.mark.asyncio
    async def test_respects_top_n(self, sentence_transformers_installed):
        r = CrossEncoderReranker()
        cs = [_c(f"c{i}") for i in range(5)]
        m = MagicMock()
        m.predict = MagicMock(return_value=[0.1, 0.2, 0.3, 0.4, 0.5])
        with patch.object(r, "_get_model", return_value=m):
            assert len(await r.rerank("q", cs, top_n=2)) == 2

    @pytest.mark.asyncio
    async def test_preserves_fields(self, sentence_transformers_installed):
        r = CrossEncoderReranker()
        cs = [_c("text", doc="tesla.pdf")]
        m = MagicMock()
        m.predict = MagicMock(return_value=[0.7])
        with patch.object(r, "_get_model", return_value=m):
            result = await r.rerank("q", cs, top_n=1)
        assert result[0].source_document == "tesla.pdf"


class TestCohereReranker:
    def test_missing_package_fails_at_construction(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "cohere", None)
        with pytest.raises(ConfigurationError, match="filing-qa\\[cohere\\]"):
            CohereReranker()

    def test_missing_api_key_fails_at_construction(self, cohere_installed, monkeypatch):
        monkeypatch.delenv("COHERE_API_KEY", raising=False)
        reset_config()
        with pytest.raises(ConfigurationError, match="COHERE_API_KEY"):
            CohereReranker()

    def test_name(self, cohere_installed):
        assert CohereReranker(model="rerank-english-v3.0").name == "cohere/rerank-english-v3.0"

    def test_default_model(self, cohere_installed):
        assert CohereReranker()._model == "rerank-english-v3.0"

    def test_client_error_is_raised(self, cohere_installed):
        cohere_installed.Client.side_effect = RuntimeError("boom")
        with pytest.raises(RuntimeError, match="boom"):
            CohereReranker()._get_client()

    @pytest.mark.asyncio
    async def test_maps_response(self, cohere_installed):
        r = CohereReranker()
        cs = [_c("first"), _c("second"), _c("third")]
        r0 = MagicMock(index=2, relevance_score=0.95)
        r1 = MagicMock(index=0, relevance_score=0.42)
        mc = MagicMock()
        mc.rerank = MagicMock(return_value=MagicMock(results=[r0, r1]))
        with patch.object(r, "_get_client", return_value=mc):
            result = await r.rerank("q", cs, top_n=2)
        assert result[0].text == "third" and result[0].score == pytest.approx(0.95)


class TestBuildRerankerFactory:
    def test_cross_encoder(self, sentence_transformers_installed):
        assert isinstance(build_reranker("cross_encoder"), CrossEncoderReranker)

    def test_cohere(self, cohere_installed):
        assert isinstance(build_reranker("cohere"), CohereReranker)

    def test_none_noop(self):
        assert isinstance(build_reranker("none"), NoOpReranker)

    def test_unknown_is_rejected(self):
        # Used to fall back to the cross-encoder silently.
        with pytest.raises(ConfigurationError, match="Unknown reranker provider"):
            build_reranker("xyz")


@pytest.mark.asyncio
async def test_disabled_reranker_does_not_require_its_package(monkeypatch):
    from unittest.mock import AsyncMock

    from filing_qa.pipeline import RAGPipeline

    monkeypatch.setenv("RERANKER_CONFIG__PROVIDER", "cross_encoder")
    monkeypatch.setenv("RETRIEVER_CONFIG__ENABLE_RERANKER", "false")
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    reset_config()
    store = MagicMock()
    store.initialize = AsyncMock()
    pipeline = await RAGPipeline.create(
        embedder=MagicMock(),
        vector_store=store,
        parser=MagicMock(),
        vision_describer=MagicMock(),
        generator=MagicMock(),
    )
    assert pipeline._retriever._reranker.name == "noop"
    reset_config()
