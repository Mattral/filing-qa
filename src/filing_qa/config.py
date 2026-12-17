"""Centralized configuration using Pydantic v2 BaseSettings.

Supports environment variables, .env files, multi-tenancy,
secrets management, and all optional features.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from urllib.parse import urlparse

from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class VisionConfig(BaseModel):
    # Describe charts and images found in PDFs with a vision model. Off means no vision
    # calls at all (the `local` and `quality` profiles turn it off: no paid API by default).
    enabled: bool = True
    provider: Literal["openai", "gemini", "qwen2-vl", "pixtral", "internvl"] = "openai"
    model: str = "gpt-4o"
    # Gemini vision model, used by the gemini provider when `model` is not a Gemini model.
    gemini_model: str = "gemini-flash-latest"
    # Extra output tokens on top of max_tokens for a thinking model's hidden reasoning
    # (Gemini counts reasoning against maxOutputTokens). Not sent as a thinking budget:
    # the model's own thinking defaults are kept, as Google recommends for Gemini 3.
    thinking_headroom_tokens: int = Field(4096, ge=0)
    # Also render whole pages that contain many vector drawings (charts, diagrams, ruled
    # tables) and describe them, one vision call per page. Charts drawn as vectors are
    # not embedded images, so image extraction misses them. Needs the `charts` extra.
    page_images: bool = False
    page_min_drawings: int = Field(30, ge=1)
    max_pages: int = Field(20, ge=0)
    # OpenAI-compatible API root for the `openai` provider, e.g. the Hugging Face router
    # (https://router.huggingface.co/v1). None means https://api.openai.com/v1.
    base_url: Optional[str] = None
    fallback_model: Optional[str] = "gpt-4-vision-preview"
    max_tokens: int = 1500
    temperature: float = Field(0.2, ge=0.0, le=2.0)
    timeout_seconds: int = 120
    retry_max_attempts: int = 3
    retry_backoff_factor: float = 2.0
    detail_level: Literal["low", "high", "auto"] = "auto"
    model_config = {"frozen": True}

    @field_validator("base_url")
    @classmethod
    def _base_url_is_http(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and not value.startswith(("http://", "https://")):
            raise ValueError(f"VISION_CONFIG__BASE_URL must be an http(s) URL, got {value!r}")
        return value


class PDFParsingConfig(BaseModel):
    # unstructured: layout model + OCR (tables; needs the `parsing` extra and tesseract).
    # pypdf: text layer only, no extra dependencies. Keep in sync with build_parser().
    primary_parser: Literal["unstructured", "pypdf", "docling", "marker"] = "unstructured"
    # How the unstructured parser partitions PDFs. hi_res runs the layout model and OCR
    # (needed for tables); fast reads the text layer only.
    unstructured_strategy: Literal["hi_res", "fast", "auto"] = "hi_res"
    # Parser used for a document when the primary parser fails on it. Each fallback logs a
    # `pdf_parser_fallback` warning and is recorded per document. "none": the document fails.
    fallback_parser: Literal["pypdf", "none"] = "pypdf"
    max_characters: int = 4000
    new_after_n_chars: int = 3800
    combine_text_under_n_chars: int = 2000
    infer_table_structure: bool = True
    extract_images: bool = True
    extract_page_numbers: bool = True
    preserve_layout: bool = True
    model_config = {"frozen": True}


class VectorStoreConfig(BaseModel):
    # Keep in sync with build_vector_store() in components/vector_store.
    provider: Literal["qdrant", "pgvector", "deeplake", "memory"] = "qdrant"
    dataset_path: Optional[str] = None
    connection_string: Optional[str] = None
    # Qdrant (the default provider). Deployments must point this at their own Qdrant.
    qdrant_url: str = "http://localhost:6333"
    # Qdrant local mode: a folder on disk instead of a server (one process only). When set,
    # qdrant_url is not used.
    qdrant_path: Optional[str] = None
    qdrant_api_key: Optional[SecretStr] = None
    collection_name: str = "rag_financial"
    embedding_model: str = "text-embedding-3-small"
    # Keep in sync with build_embedder(). `hf`: Hugging Face Inference Providers
    # (feature extraction through the HF router, billed to the HF_TOKEN's account).
    embedding_provider: Literal["openai", "local", "voyage", "cohere", "hf"] = "openai"
    embedding_dim: int = 1536
    # OpenAI-compatible API root for the `openai` embedding provider, e.g. Ollama
    # (http://localhost:11434/v1), llama.cpp or vLLM. None means https://api.openai.com/v1.
    # With a base URL set, OPENAI_API_KEY is optional (local servers do not need one).
    embedding_base_url: Optional[str] = None
    enable_hybrid_search: bool = True
    enable_deep_memory: bool = False
    index_type: str = "hnsw"
    model_config = {"frozen": True}

    @field_validator("embedding_base_url")
    @classmethod
    def _embedding_base_url_is_http(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and not value.startswith(("http://", "https://")):
            raise ValueError(
                f"VECTOR_STORE_CONFIG__EMBEDDING_BASE_URL must be an http(s) URL, got {value!r}"
            )
        return value

    @field_validator("qdrant_url")
    @classmethod
    def _qdrant_url_is_http(cls, value: str) -> str:
        if not value.startswith(("http://", "https://")):
            raise ValueError(
                "VECTOR_STORE_CONFIG__QDRANT_URL must be an http(s) URL of a Qdrant server, "
                f"got {value!r}"
            )
        return value


class RetrieverConfig(BaseModel):
    strategy: Literal["dense", "hybrid", "graph_augmented"] = "hybrid"
    top_k_dense: int = 20
    top_k_bm25: int = 20
    top_k_final: int = 10
    rrf_k: int = 60
    # Graph-augmented retrieval (used when ENABLE_KNOWLEDGE_GRAPH=true)
    graph_max_hops: int = Field(1, ge=0, le=3)
    graph_max_chunks: int = Field(10, ge=1)
    graph_weight: float = Field(0.5, ge=0.0)  # RRF weight of graph results vs. base
    enable_metadata_filters: bool = True
    enable_reranker: bool = True
    model_config = {"frozen": True}


class RerankerConfig(BaseModel):
    # Keep in sync with build_reranker() in components/reranker.
    provider: Literal["cross_encoder", "cohere", "none"] = "cross_encoder"
    model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_n: int = 5
    batch_size: int = 32
    model_config = {"frozen": True}


class RateLimitConfig(BaseModel):
    enabled: bool = True
    requests_per_second: float = Field(10.0, ge=0.1)
    burst_size: int = 20
    retry_on_429: bool = True
    retry_max_attempts: int = 5
    retry_backoff_factor: float = 2.0
    model_config = {"frozen": True}


class CacheConfig(BaseModel):
    enabled: bool = True
    backend: Literal["redis", "memory"] = "redis"
    redis_url: str = "redis://localhost:6379/0"
    embedding_cache_ttl_seconds: int = 86400
    query_cache_ttl_seconds: int = 3600
    semantic_cache_enabled: bool = True
    semantic_cache_threshold: float = 0.92
    model_config = {"frozen": True}


class ObservabilityConfig(BaseModel):
    otlp_endpoint: Optional[str] = None
    prometheus_port: int = 8001
    service_name: str = "rag-financial-multimodal"
    service_version: str = "2.0.0"
    trace_sampling_rate: float = Field(1.0, ge=0.0, le=1.0)
    enable_cost_metrics: bool = True
    enable_quality_metrics: bool = True
    slo_p99_latency_ms: float = 8000.0
    shutdown_drain_timeout_seconds: float = Field(
        30.0,
        ge=0.0,
        le=300.0,
        description="Max seconds to wait for in-flight requests to drain on SIGTERM "
        "before the process exits. Should be set lower than the K8s "
        "terminationGracePeriodSeconds to leave headroom for cleanup.",
    )
    model_config = {"frozen": True}


class SecurityConfig(BaseModel):
    # Redaction of ingested document text. Off by default: public filings are full of
    # names and numbers that are the answer. Enabling either flag requires Presidio
    # (`filing-qa[pii]`); startup fails without it.
    enable_pii_redaction: bool = False
    pii_entities: List[str] = [
        "PERSON",
        "EMAIL_ADDRESS",
        "PHONE_NUMBER",
        "US_SSN",
        "CREDIT_CARD",
        "IBAN_CODE",
        # Not US_BANK_NUMBER: Presidio matches any 8-17 digit number with it (revenue
        # figures). Labelled account numbers are covered by financial redaction.
    ]
    enable_financial_redaction: bool = False
    enable_audit_log: bool = True
    audit_log_backend: Literal["postgres", "s3", "file"] = "file"
    audit_log_path: str = "./audit_logs"
    enable_guardrails: bool = True
    guardrail_numeric_check: bool = True
    api_key_hash_algorithm: str = "bcrypt"
    model_config = {"frozen": True}


class MultiTenancyConfig(BaseModel):
    enabled: bool = True
    isolation_level: Literal["namespace", "collection", "filter"] = "filter"
    default_tenant: str = "default"
    enable_rbac: bool = True
    enable_quotas: bool = True
    default_queries_per_day: int = 1000
    default_tokens_per_month: int = 10_000_000
    model_config = {"frozen": True}


class LLMConfig(BaseModel):
    # Keep in sync with the provider map in components/generator/build_generator().
    provider: Literal[
        "openai",
        "azure_openai",
        "gemini",
        "google",
        "anthropic",
        "claude",
        "local",
        "local_vllm",
        "together",
    ] = "openai"
    model: str = "gpt-4o-mini"
    fallback_model: Optional[str] = "gpt-3.5-turbo"
    # OpenAI-compatible API root for the `openai` provider (e.g. a proxy or a local stub).
    # None means https://api.openai.com/v1.
    base_url: Optional[str] = None
    temperature: float = Field(0.1, ge=0.0, le=2.0)
    max_tokens: int = 2048
    # Reasoning budget for thinking models (Gemini), granted on top of max_tokens so
    # hidden reasoning cannot use up the answer's tokens. None = provider default.
    thinking_budget_tokens: Optional[int] = Field(1024, ge=0)
    timeout_seconds: int = 60
    complex_query_model: str = "gpt-4o"
    # Gemini models, used by the gemini provider when `model` / `complex_query_model`
    # name a model of another provider (the defaults above are OpenAI's). Google's
    # "-latest" aliases follow its current Flash and Pro models; dated ids such as
    # gemini-2.5-flash are retired over time.
    gemini_model: str = "gemini-flash-latest"
    gemini_complex_query_model: str = "gemini-pro-latest"
    enable_model_routing: bool = True
    model_config = {"frozen": True}


class LoggingConfig(BaseModel):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    format: Literal["json", "text"] = "json"
    include_trace_id: bool = True
    include_span_id: bool = True
    include_memory_metrics: bool = True
    log_file: Optional[str] = None
    model_config = {"frozen": True}


# Settings presets per FILING_QA_PROFILE. A preset only fills settings that are not set
# explicitly (environment or .env), so any single setting can still be overridden.
#   local   - pip install 'filing-qa[local]' (~20-40 MB): pypdf text parser, Qdrant local mode
#             (a folder, no server), embeddings and LLM from an OpenAI-compatible local
#             server such as Ollama. No reranker, no Redis, no vision, no API key.
#   quality - pip install 'filing-qa[quality]' (~500 MB): unstructured hi_res (tables, OCR;
#             needs tesseract), local sentence-transformers embeddings, cross-encoder
#             reranker, Qdrant local mode, LLM from a local OpenAI-compatible server.
#   hf      - pip install 'filing-qa[local]' (~33 MB): like `local`, but the models run on
#             Hugging Face Inference Providers, billed to the account of HF_TOKEN (free
#             accounts get monthly credits). No local model server or GPU needed.
#   server  - the Docker image / docker compose defaults: Qdrant server, Redis, hi_res,
#             cross-encoder. Same as no profile.
_OLLAMA = "http://localhost:11434/v1"
# Hugging Face Inference Providers: OpenAI-compatible chat (text and images).
HF_ROUTER = "https://router.huggingface.co/v1"
PROFILE_PRESETS: Dict[str, Dict[str, Dict[str, Any]]] = {
    "local": {
        "pdf_parsing_config": {"primary_parser": "pypdf"},
        "vector_store_config": {
            "provider": "qdrant",
            "qdrant_path": "./data/qdrant",
            "embedding_provider": "openai",
            "embedding_base_url": _OLLAMA,
            "embedding_model": "nomic-embed-text",
            "embedding_dim": 768,
        },
        "llm_config": {
            "provider": "openai",
            "base_url": _OLLAMA,
            "model": "llama3.1:8b",
            "complex_query_model": "llama3.1:8b",
            "fallback_model": None,
            "enable_model_routing": False,
        },
        "retriever_config": {"enable_reranker": False},
        "reranker_config": {"provider": "none"},
        "cache_config": {"backend": "memory"},
        "vision_config": {"enabled": False},
    },
    "quality": {
        "pdf_parsing_config": {"primary_parser": "unstructured", "unstructured_strategy": "hi_res"},
        "vector_store_config": {
            "provider": "qdrant",
            "qdrant_path": "./data/qdrant",
            "embedding_provider": "local",
            "embedding_model": "BAAI/bge-small-en-v1.5",
            "embedding_dim": 384,
        },
        "llm_config": {
            "provider": "openai",
            "base_url": _OLLAMA,
            "model": "llama3.1:8b",
            "complex_query_model": "llama3.1:8b",
            "fallback_model": None,
            "enable_model_routing": False,
        },
        "reranker_config": {"provider": "cross_encoder"},
        "cache_config": {"backend": "memory"},
        "vision_config": {"enabled": False},
    },
    "hf": {
        "pdf_parsing_config": {"primary_parser": "pypdf"},
        "vector_store_config": {
            "provider": "qdrant",
            "qdrant_path": "./data/qdrant",
            "embedding_provider": "hf",
            "embedding_model": "BAAI/bge-small-en-v1.5",
            "embedding_dim": 384,
        },
        "llm_config": {
            "provider": "openai",
            "base_url": HF_ROUTER,
            "model": "openai/gpt-oss-120b",
            "complex_query_model": "openai/gpt-oss-120b",
            "fallback_model": None,
            "enable_model_routing": False,
        },
        "retriever_config": {"enable_reranker": False},
        "reranker_config": {"provider": "none"},
        "cache_config": {"backend": "memory"},
        # Off by default: one call per image. VISION_CONFIG__ENABLED=true turns it on with
        # this model.
        "vision_config": {
            "enabled": False,
            "provider": "openai",
            "base_url": HF_ROUTER,
            "model": "Qwen/Qwen3-VL-30B-A3B-Instruct",
            "fallback_model": None,
        },
    },
    "server": {},
}


def is_hf_router(base_url: Optional[str]) -> bool:
    """True for a URL on the Hugging Face Inference Providers router."""
    return bool(base_url) and urlparse(base_url).hostname == "router.huggingface.co"


class Config(BaseSettings):
    """Main configuration for filing-qa."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        env_nested_delimiter="__",
        extra="allow",
    )

    @model_validator(mode="before")
    @classmethod
    def _apply_profile(cls, data: Any) -> Any:
        """Fill settings from the profile preset; explicit settings win."""
        if not isinstance(data, dict):
            return data
        name = data.get("FILING_QA_PROFILE", data.get("profile"))
        if not name or name not in PROFILE_PRESETS:
            return data  # unknown names are rejected by the Literal on `profile`
        merged = dict(data)
        for section, preset in PROFILE_PRESETS[name].items():
            given = merged.get(section)
            if isinstance(given, BaseModel):
                given = given.model_dump(exclude_unset=True)
            if given is None:
                merged[section] = dict(preset)
            elif isinstance(given, dict):
                merged[section] = {**preset, **given}
        return merged

    # Settings preset; see PROFILE_PRESETS above.
    profile: Optional[Literal["local", "quality", "hf", "server"]] = Field(
        None, alias="FILING_QA_PROFILE"
    )

    # API Keys
    openai_api_key: Optional[SecretStr] = Field(None, alias="OPENAI_API_KEY")
    anthropic_api_key: Optional[SecretStr] = Field(None, alias="ANTHROPIC_API_KEY")
    google_api_key: Optional[SecretStr] = Field(None, alias="GOOGLE_API_KEY")
    # Hugging Face Inference Providers (the `hf` profile and embedding provider). Usage is
    # billed to this token's account.
    hf_token: Optional[SecretStr] = Field(None, alias="HF_TOKEN")
    # Where Hugging Face calls get their token. env: HF_TOKEN (or a request token, if one is
    # set). request: only the token set per request with
    # filing_qa.utils.credentials.use_hf_token(); HF_TOKEN is never used, so a multi-user
    # front end bills each user and never falls back to the deployment's account.
    hf_token_source: Literal["env", "request"] = Field("env", alias="HF_TOKEN_SOURCE")
    cohere_api_key: Optional[SecretStr] = Field(None, alias="COHERE_API_KEY")
    activeloop_token: Optional[SecretStr] = Field(None, alias="ACTIVELOOP_TOKEN")
    voyage_api_key: Optional[SecretStr] = Field(None, alias="VOYAGE_API_KEY")

    # Sub-configs
    vision_config: VisionConfig = Field(default_factory=VisionConfig)
    pdf_parsing_config: PDFParsingConfig = Field(default_factory=PDFParsingConfig)
    vector_store_config: VectorStoreConfig = Field(default_factory=VectorStoreConfig)
    retriever_config: RetrieverConfig = Field(default_factory=RetrieverConfig)
    reranker_config: RerankerConfig = Field(default_factory=RerankerConfig)
    rate_limit_config: RateLimitConfig = Field(default_factory=RateLimitConfig)
    cache_config: CacheConfig = Field(default_factory=CacheConfig)
    observability_config: ObservabilityConfig = Field(default_factory=ObservabilityConfig)
    security_config: SecurityConfig = Field(default_factory=SecurityConfig)
    multi_tenancy_config: MultiTenancyConfig = Field(default_factory=MultiTenancyConfig)
    llm_config: LLMConfig = Field(default_factory=LLMConfig)
    logging_config: LoggingConfig = Field(default_factory=LoggingConfig)

    # Pipeline
    batch_size: int = Field(10, ge=1)
    num_workers: int = Field(4, ge=1)
    query_mode: Literal["simple", "hybrid", "agentic"] = "hybrid"
    # Document version registry (delta re-ingest). In the image this is /app/data/...
    doc_registry_path: str = "./data/doc_versions.json"

    # Environment
    environment: Literal["development", "testing", "staging", "production"] = "development"
    debug_mode: bool = False

    # Feature flags
    enable_langgraph_agentic: bool = False
    enable_knowledge_graph: bool = False
    enable_colpali: bool = False

    @field_validator("llm_config", mode="before")
    @classmethod
    def coerce_llm_config(cls, v: Any) -> LLMConfig:
        return LLMConfig(**v) if isinstance(v, dict) else v

    @field_validator("vision_config", mode="before")
    @classmethod
    def coerce_vision_config(cls, v: Any) -> VisionConfig:
        return VisionConfig(**v) if isinstance(v, dict) else v

    @field_validator("pdf_parsing_config", mode="before")
    @classmethod
    def coerce_pdf_config(cls, v: Any) -> PDFParsingConfig:
        return PDFParsingConfig(**v) if isinstance(v, dict) else v

    @field_validator("vector_store_config", mode="before")
    @classmethod
    def coerce_vector_config(cls, v: Any) -> VectorStoreConfig:
        return VectorStoreConfig(**v) if isinstance(v, dict) else v

    @field_validator("cache_config", mode="before")
    @classmethod
    def coerce_cache_config(cls, v: Any) -> CacheConfig:
        return CacheConfig(**v) if isinstance(v, dict) else v

    @field_validator("security_config", mode="before")
    @classmethod
    def coerce_security_config(cls, v: Any) -> SecurityConfig:
        return SecurityConfig(**v) if isinstance(v, dict) else v

    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    @property
    def is_debug(self) -> bool:
        return self.debug_mode or self.environment == "development"

    def get_openai_key(self) -> str:
        from filing_qa.utils.exceptions import ConfigurationError

        if not self.openai_api_key:
            raise ConfigurationError("OPENAI_API_KEY not set", config_key="openai_api_key")
        return self.openai_api_key.get_secret_value()

    def openai_auth_headers(self, base_url: Optional[str]) -> Dict[str, str]:
        """Authorization header for an OpenAI-compatible endpoint.

        api.openai.com requires OPENAI_API_KEY and the Hugging Face router requires
        HF_TOKEN. Another base URL (Ollama, llama.cpp, vLLM, a gateway) may not need a
        key: send OPENAI_API_KEY only if set.
        """
        if is_hf_router(base_url):
            return {"Authorization": f"Bearer {self.get_hf_token()}"}
        if base_url is None or "api.openai.com" in base_url:
            return {"Authorization": f"Bearer {self.get_openai_key()}"}
        if self.openai_api_key:
            return {"Authorization": f"Bearer {self.openai_api_key.get_secret_value()}"}
        return {}

    def get_hf_token(self) -> str:
        """The Hugging Face token for this call: the request's own, else HF_TOKEN (env mode)."""
        from filing_qa.utils.credentials import request_hf_token
        from filing_qa.utils.exceptions import AuthenticationError, ConfigurationError

        per_request = request_hf_token()
        if per_request:
            return per_request
        if self.hf_token_source == "request":
            raise AuthenticationError(
                "This call needs the user's own Hugging Face token (HF_TOKEN_SOURCE=request); "
                "none was set for this request. Sign in with Hugging Face first."
            )
        token = self.hf_token.get_secret_value().strip() if self.hf_token else ""
        if not token:
            raise ConfigurationError(
                "HF_TOKEN not set: required for Hugging Face Inference Providers "
                "(https://huggingface.co/settings/tokens, with the 'Make calls to Inference "
                "Providers' permission)",
                config_key="HF_TOKEN",
            )
        return token

    def check_hf_token(self) -> None:
        """Startup check: Hugging Face calls will have a token (in env mode, HF_TOKEN)."""
        if self.hf_token_source == "env":
            self.get_hf_token()

    def get_google_key(self) -> str:
        """GOOGLE_API_KEY from .env or the process environment (Gemini text + vision)."""
        import os

        from filing_qa.utils.exceptions import ConfigurationError

        if self.google_api_key:
            return self.google_api_key.get_secret_value()
        if os.environ.get("GOOGLE_API_KEY"):
            return os.environ["GOOGLE_API_KEY"]
        raise ConfigurationError("GOOGLE_API_KEY not set", config_key="google_api_key")


_config: Optional[Config] = None


def get_config() -> Config:
    global _config
    if _config is None:
        _config = Config()
    return _config


def reset_config() -> None:
    global _config
    _config = None
