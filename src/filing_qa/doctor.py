"""`filing-qa doctor`: what each component resolves to, and whether it can run.

Builds each configured component the same way the pipeline does (so the same
"configured means required" checks apply) and probes the services the
configuration points at. Nothing is ingested or written.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional

import httpx

from filing_qa.config import Config, get_config, is_hf_router
from filing_qa.utils.exceptions import ConfigurationError

OK, PROBLEM, SKIPPED = "ok", "problem", "off"


@dataclass
class Check:
    component: str
    setting: str
    status: str  # ok | problem | off
    detail: str = ""


def _construct(component: str, setting: str, build: Callable[[], object]) -> Check:
    try:
        built = build()
    except ConfigurationError as exc:
        return Check(component, setting, PROBLEM, str(exc))
    name = getattr(built, "name", type(built).__name__)
    return Check(component, setting, OK, f"built {name}")


def _probe_openai_compatible(component: str, base_url: str) -> Check:
    """GET {base_url}/models: is the local model server running?"""
    url = f"{base_url.rstrip('/')}/models"
    try:
        response = httpx.get(url, timeout=3)
    except httpx.HTTPError as exc:
        return Check(
            component,
            base_url,
            PROBLEM,
            f"not reachable ({type(exc).__name__}); is the model server (e.g. Ollama) running?",
        )
    if response.status_code >= 400:
        return Check(component, base_url, PROBLEM, f"GET /models returned {response.status_code}")
    return Check(component, base_url, OK, "reachable")


def _probe_redis(url: str) -> Check:
    import asyncio

    from filing_qa.pipeline import _require_redis

    try:
        asyncio.run(_require_redis(url))
    except ConfigurationError as exc:
        return Check("cache", "redis", PROBLEM, str(exc))
    return Check("cache", "redis", OK, "reachable")


def run_checks(cfg: Optional[Config] = None, probe: bool = True) -> List[Check]:
    """All checks for the active configuration. probe=False skips network probes."""
    cfg = cfg or get_config()
    vs, llm = cfg.vector_store_config, cfg.llm_config
    checks: List[Check] = [Check("profile", cfg.profile or "(none)", OK, "")]

    from filing_qa.components.embedder import build_embedder
    from filing_qa.components.parser import build_parser
    from filing_qa.components.reranker import build_reranker
    from filing_qa.components.vector_store import build_vector_store

    parser_setting = cfg.pdf_parsing_config.primary_parser
    if parser_setting == "unstructured":
        parser_setting += f"/{cfg.pdf_parsing_config.unstructured_strategy}"
    checks.append(_construct("parser", parser_setting, build_parser))

    store_setting = vs.provider
    if vs.provider == "qdrant":
        store_setting += f" ({'folder ' + vs.qdrant_path if vs.qdrant_path else vs.qdrant_url})"
    checks.append(_construct("vector store", store_setting, build_vector_store))
    if probe and vs.provider == "qdrant" and not vs.qdrant_path:
        checks.append(_probe_qdrant(vs.qdrant_url))

    checks.append(
        _construct(
            "embeddings",
            f"{vs.embedding_provider} {vs.embedding_model} ({vs.embedding_dim} dims)",
            lambda: build_embedder(vs.embedding_provider),
        )
    )
    probed: set = set()
    if probe and vs.embedding_provider == "openai" and vs.embedding_base_url:
        shared = llm.provider == "openai" and llm.base_url == vs.embedding_base_url
        label = "model server (embeddings + llm)" if shared else "embeddings server"
        checks.append(_probe_openai_compatible(label, vs.embedding_base_url))
        probed.add(vs.embedding_base_url)

    llm_setting = f"{llm.provider} {llm.model}"
    if llm.provider == "openai" and is_hf_router(llm.base_url) and cfg.hf_token_source == "request":
        checks.append(Check("llm", llm_setting, OK, "Hugging Face token set per request"))
        if probe and llm.base_url not in probed:
            checks.append(_probe_openai_compatible("llm server", llm.base_url))
    elif llm.provider == "openai":
        try:
            cfg.openai_auth_headers(llm.base_url)
            checks.append(Check("llm", llm_setting, OK, llm.base_url or "api.openai.com"))
        except ConfigurationError as exc:
            checks.append(Check("llm", llm_setting, PROBLEM, str(exc)))
        if probe and llm.base_url and llm.base_url not in probed:
            checks.append(_probe_openai_compatible("llm server", llm.base_url))
    else:
        checks.append(Check("llm", llm_setting, OK, "not checked here"))

    if cfg.retriever_config.enable_reranker:
        provider = cfg.reranker_config.provider
        checks.append(_construct("reranker", provider, lambda: build_reranker(provider)))
    else:
        checks.append(Check("reranker", "disabled", SKIPPED))

    cache = cfg.cache_config
    if not cache.enabled:
        checks.append(Check("cache", "disabled", SKIPPED))
    elif cache.backend == "memory":
        checks.append(Check("cache", "memory", OK))
    elif probe:
        checks.append(_probe_redis(cache.redis_url))
    else:
        checks.append(Check("cache", "redis", OK, "not probed"))

    vision = cfg.vision_config
    if vision.enabled:
        from filing_qa.components.vision import build_vision_describer

        setting = f"{vision.provider} {vision.model}"
        checks.append(_construct("vision", setting, build_vision_describer))
    else:
        checks.append(Check("vision", "disabled", SKIPPED))
    if cfg.enable_colpali:
        checks.append(Check("colpali", "ENABLE_COLPALI=true", PROBLEM, "not wired into retrieval"))
    return checks


def _probe_qdrant(url: str) -> Check:
    """GET {qdrant_url}/readyz."""
    try:
        response = httpx.get(f"{url.rstrip('/')}/readyz", timeout=3)
    except httpx.HTTPError as exc:
        return Check("qdrant server", url, PROBLEM, f"not reachable ({type(exc).__name__})")
    if response.status_code >= 400:
        return Check("qdrant server", url, PROBLEM, f"/readyz returned {response.status_code}")
    return Check("qdrant server", url, OK, "reachable")
