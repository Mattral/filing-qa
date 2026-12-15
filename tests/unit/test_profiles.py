"""FILING_QA_PROFILE presets: coherent defaults that explicit settings override."""

from __future__ import annotations

import importlib.util

import pytest

from filing_qa.config import PROFILE_PRESETS, Config, reset_config

# conftest.py sets these for the rest of the suite; profile tests need the presets to apply.
_SUITE_OVERRIDES = (
    "VECTOR_STORE_CONFIG__PROVIDER",
    "CACHE_CONFIG__BACKEND",
    "RERANKER_CONFIG__PROVIDER",
    "SECURITY_CONFIG__ENABLE_PII_REDACTION",
    "SECURITY_CONFIG__ENABLE_GUARDRAILS",
)


@pytest.fixture
def profile_env(monkeypatch):
    def apply(**env):
        for key in _SUITE_OVERRIDES:
            monkeypatch.delenv(key, raising=False)
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        reset_config()
        return Config()

    yield apply
    reset_config()


def test_local_profile_needs_no_server_no_api_and_no_heavy_extras(profile_env):
    cfg = profile_env(FILING_QA_PROFILE="local")
    assert cfg.profile == "local"
    assert cfg.pdf_parsing_config.primary_parser == "pypdf"
    assert cfg.vector_store_config.provider == "qdrant"
    assert cfg.vector_store_config.qdrant_path == "./data/qdrant"
    assert cfg.vector_store_config.embedding_base_url == "http://localhost:11434/v1"
    assert cfg.llm_config.base_url == "http://localhost:11434/v1"
    assert cfg.retriever_config.enable_reranker is False
    assert cfg.cache_config.backend == "memory"
    assert cfg.vision_config.enabled is False


def test_quality_profile_uses_hi_res_and_local_models(profile_env):
    cfg = profile_env(FILING_QA_PROFILE="quality")
    assert cfg.pdf_parsing_config.primary_parser == "unstructured"
    assert cfg.pdf_parsing_config.unstructured_strategy == "hi_res"
    assert cfg.vector_store_config.embedding_provider == "local"
    assert cfg.reranker_config.provider == "cross_encoder"
    assert cfg.vision_config.enabled is False


def test_explicit_settings_override_the_preset(profile_env):
    cfg = profile_env(
        FILING_QA_PROFILE="local",
        VECTOR_STORE_CONFIG__EMBEDDING_MODEL="mxbai-embed-large",
        VECTOR_STORE_CONFIG__EMBEDDING_DIM="1024",
        LLM_CONFIG__MODEL="qwen2.5:7b",
    )
    assert cfg.vector_store_config.embedding_model == "mxbai-embed-large"
    assert cfg.vector_store_config.embedding_dim == 1024
    assert cfg.llm_config.model == "qwen2.5:7b"
    # untouched preset values still apply
    assert cfg.vector_store_config.qdrant_path == "./data/qdrant"
    assert cfg.llm_config.base_url == "http://localhost:11434/v1"


def test_server_profile_is_the_default_configuration(profile_env):
    with_profile = profile_env(FILING_QA_PROFILE="server").model_dump(exclude={"profile"})
    without = profile_env().model_dump(exclude={"profile"})
    assert with_profile == without
    assert PROFILE_PRESETS["server"] == {}


def test_unknown_profile_is_rejected(profile_env):
    with pytest.raises(Exception, match="FILING_QA_PROFILE|profile"):
        profile_env(FILING_QA_PROFILE="tiny")


@pytest.mark.asyncio
@pytest.mark.skipif(
    importlib.util.find_spec("qdrant_client") is None, reason="qdrant-client not installed"
)
async def test_local_profile_pipeline_starts_without_services(profile_env, tmp_path, monkeypatch):
    """No Redis, no reranker package, no parser stack, no vision, no API key."""
    from filing_qa.components.vector_store import qdrant_adapter
    from filing_qa.pipeline import RAGPipeline

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(qdrant_adapter, "_LOCAL_CLIENTS", {})
    profile_env(
        FILING_QA_PROFILE="local",
        VECTOR_STORE_CONFIG__QDRANT_PATH=str(tmp_path / "qdrant"),
    )
    pipeline = await RAGPipeline.create()
    assert pipeline._vision is None
    assert pipeline._semantic_cache is None or pipeline._semantic_cache._url is None
    assert pipeline._retriever._reranker.name == "noop"
    assert pipeline._parser_factory is not None
    assert pipeline._parser_factory().name == "pypdf"
    await pipeline._vector_store._get_async_client().close()


def test_preset_applies_to_sections_passed_as_models(profile_env):
    from filing_qa.config import LLMConfig

    profile_env()
    cfg = Config(FILING_QA_PROFILE="local", llm_config=LLMConfig(model="qwen2.5:7b"))
    assert cfg.llm_config.model == "qwen2.5:7b"
    assert cfg.llm_config.base_url == "http://localhost:11434/v1"
