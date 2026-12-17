# Configuration Reference

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | — | **Required** for OpenAI models; optional with a non-OpenAI `LLM_CONFIG__BASE_URL` |
| `HF_TOKEN` | — | Hugging Face token for Inference Providers (the `hf` profile, `hf` embedding provider, or a base URL on `router.huggingface.co`). Usage is billed to its account. Sent only to `router.huggingface.co` |
| `HF_TOKEN_SOURCE` | `env` | `env`: Hugging Face calls use `HF_TOKEN`. `request`: they use only the token set for the current request with `filing_qa.utils.credentials.use_hf_token(token)`, and `HF_TOKEN` is never used, so a multi-user front end bills each signed-in user and never the deployment's account. A call without a request token fails |
| `ENVIRONMENT` | `development` | `development\|staging\|production` |
| `FILING_QA_PROFILE` | — | Settings preset: `local` (install `filing-qa[local]`, ~33 MB: pypdf parser, Qdrant local mode, embeddings and LLM from Ollama at `http://localhost:11434/v1`, no reranker, no Redis, no vision, no API key), `quality` (install `filing-qa[quality]`, ~500 MB: hi_res parsing with tesseract, local embeddings, cross-encoder, Qdrant local mode, Ollama LLM, no vision), `hf` (install `filing-qa[local]`: like `local`, but embeddings and LLM from Hugging Face Inference Providers with `HF_TOKEN`; vision off), `server` (the Docker image defaults). Any setting below overrides its preset value |
| `LLM_CONFIG__PROVIDER` | `openai` | `openai`\|`gemini`\|`anthropic`\|`local_vllm` — pick any text generation backend |
| `LLM_CONFIG__MODEL` | `gpt-4o-mini` | Default generation model |
| `LOCAL_VLLM_GENERATOR_BASE_URL` | `http://localhost:8090/v1` | Used only when `LLM_CONFIG__PROVIDER=local_vllm` |
| `VECTOR_STORE_CONFIG__EMBEDDING_PROVIDER` | `openai` | `openai`\|`local`\|`voyage`\|`cohere`\|`hf` — `local` requires no API key; `hf` uses Hugging Face Inference Providers (feature extraction) with `HF_TOKEN` |
| `LLM_CONFIG__COMPLEX_QUERY_MODEL` | `gpt-4o` | Numerical/complex queries |
| `LLM_CONFIG__GEMINI_MODEL` | `gemini-flash-latest` | `gemini` provider: model used when `LLM_CONFIG__MODEL` is not a Gemini model. Google's `-latest` aliases follow its current models; dated ids are retired over time |
| `LLM_CONFIG__GEMINI_COMPLEX_QUERY_MODEL` | `gemini-pro-latest` | `gemini` provider: complex-query model used when `LLM_CONFIG__COMPLEX_QUERY_MODEL` is not a Gemini model |
| `VISION_CONFIG__PROVIDER` | `openai` | `openai\|gemini\|qwen2-vl` (`gemini` uses `GOOGLE_API_KEY`) |
| `VISION_CONFIG__GEMINI_MODEL` | `gemini-flash-latest` | `gemini` vision provider: model used when `VISION_CONFIG__MODEL` is not a Gemini model |
| `VISION_CONFIG__THINKING_HEADROOM_TOKENS` | `4096` | `gemini` vision provider: output tokens added to `VISION_CONFIG__MAX_TOKENS` for a thinking model's hidden reasoning, which Gemini counts against the same limit. The model's own temperature and thinking defaults are kept |
| `VISION_CONFIG__PAGE_IMAGES` | `false` | Also render whole pages that contain many vector drawings (charts drawn as vectors, diagrams, ruled tables) and describe each with the vision model, one call per page. Image extraction misses charts drawn as vectors. Needs `pip install 'filing-qa[charts]'` (pypdfium2); startup fails with a clear error if it is missing |
| `VISION_CONFIG__PAGE_MIN_DRAWINGS` | `30` | A page is rendered when it has at least this many vector path objects. Pages of text or photos have few |
| `VISION_CONFIG__MAX_PAGES` | `20` | Most pages rendered per ingest call; when more qualify, the pages with the most drawings are kept |
| `VECTOR_STORE_CONFIG__PROVIDER` | `qdrant` | `qdrant\|pgvector\|deeplake\|memory` |
| `VECTOR_STORE_CONFIG__QDRANT_URL` | `http://localhost:6333` | Qdrant server URL; must be http(s). Helm requires `config.qdrantUrl` (the chart does not deploy Qdrant) |
| `VECTOR_STORE_CONFIG__QDRANT_PATH` | — | Qdrant local mode: store data in this folder with no Qdrant server. One process only (the folder is locked); use the server for several processes or replicas. When set, `QDRANT_URL` is not used |
| `VECTOR_STORE_CONFIG__QDRANT_API_KEY` | — | Qdrant API key, if the server requires one |
| `VISION_CONFIG__BASE_URL` | — | `openai` vision provider only: OpenAI-compatible API root, e.g. `https://router.huggingface.co/v1`. Default `https://api.openai.com/v1` |
| `VISION_CONFIG__ENABLED` | `true` | Describe charts and images found in PDFs with the vision model. `false` makes no vision calls |
| `PDF_PARSING_CONFIG__PRIMARY_PARSER` | `unstructured` | `unstructured` (layout model + OCR, reads tables; needs the `parsing` extra and `tesseract`) \| `pypdf` (text layer only, no extra dependencies; fast, page-accurate, no table structure or OCR) \| `docling` \| `marker` |
| `PDF_PARSING_CONFIG__UNSTRUCTURED_STRATEGY` | `hi_res` | `hi_res` (layout model + OCR, needed for tables) \| `fast` (text layer only) \| `auto` |
| `PDF_PARSING_CONFIG__FALLBACK_PARSER` | `pypdf` | Parser used when the primary parser fails on a document: `pypdf` (text layer, one element per page) or `none` (the document fails). Each fallback logs `pdf_parser_fallback` (warning, with the exception) and is recorded in the ingest result's `parsers` map and in `rag_documents_parsed_total{parser,fallback_from}` |
| `DOC_REGISTRY_PATH` | `./data/doc_versions.json` | Document version registry used to skip unchanged documents on re-ingest |
| `RETRIEVER_CONFIG__STRATEGY` | `hybrid` | `dense\|hybrid\|graph_augmented` (`graph_augmented` needs `ENABLE_KNOWLEDGE_GRAPH=true`) |
| `ENABLE_KNOWLEDGE_GRAPH` | `false` | LLM entity extraction at ingest + graph-augmented retrieval (in-memory graph) |
| `RETRIEVER_CONFIG__GRAPH_MAX_HOPS` | `1` | Graph traversal depth from query entities (0–3) |
| `RETRIEVER_CONFIG__GRAPH_MAX_CHUNKS` | `10` | Graph-found chunks fused with hybrid results |
| `RETRIEVER_CONFIG__GRAPH_WEIGHT` | `0.5` | RRF weight of graph-found chunks relative to hybrid results |
| `LLM_CONFIG__THINKING_BUDGET_TOKENS` | `1024` | Reasoning-token budget for Gemini thinking models, added on top of `max_tokens` |
| `LLM_CONFIG__BASE_URL` | — | `openai` provider only: OpenAI-compatible API root (proxy, gateway, Ollama, llama.cpp, vLLM). Default `https://api.openai.com/v1`. With a base URL set, `OPENAI_API_KEY` is optional |
| `VECTOR_STORE_CONFIG__EMBEDDING_BASE_URL` | — | `openai` embedding provider only: OpenAI-compatible API root for embeddings, e.g. Ollama `http://localhost:11434/v1`. Default `https://api.openai.com/v1`. With a base URL set, `OPENAI_API_KEY` is optional. `VECTOR_STORE_CONFIG__EMBEDDING_DIM` must match the model; a mismatch stops ingest with an error |
| `RERANKER_CONFIG__PROVIDER` | `cross_encoder` | `cross_encoder` (needs the `local-models` extra) \| `cohere` (needs the `cohere` extra and `COHERE_API_KEY`) \| `none`. Not built when `RETRIEVER_CONFIG__ENABLE_RERANKER=false` |
| `CACHE_CONFIG__BACKEND` | `redis` | `redis\|memory`. With `redis` and `CACHE_CONFIG__ENABLED=true`, startup fails if Redis is unreachable; `memory` never contacts Redis |
| `RAG_API_MASTER_KEY` | — | The operator's API key: may act as any tenant, chosen with `X-Tenant-ID` (default `default`). If neither this nor `RAG_API_KEYS` is set, API requests get `401` unless `ENVIRONMENT=development` is set explicitly or `AUTH_DISABLED=true` |
| `RAG_API_KEYS` | — | Per-tenant API keys as JSON: `{"<sha256 hex of the key>": "<tenant>"}`. A request with such a key always acts as its tenant; naming another tenant (header, body, query or form `tenant_id`) gets `403` with code `tenant_mismatch`. Hash a key with `printf %s "$KEY" \| sha256sum`. A malformed value stops startup |
| `AUTH_DISABLED` | `false` | Accept requests without a key when `RAG_API_MASTER_KEY` is unset (local use only; logs a warning at startup). Ignored when a key is set |
| `SECURITY_CONFIG__ENABLE_PII_REDACTION` | `false` | Redact personal data (Presidio entities in `SECURITY_CONFIG__PII_ENTITIES`) from ingested document text. Needs `filing-qa[pii]` and a spaCy model; startup fails without them |
| `SECURITY_CONFIG__ENABLE_FINANCIAL_REDACTION` | `false` | Redact account and routing numbers (only next to a label such as "account" or "routing"), CUSIPs and ISINs with valid check digits, and `$TICKER`s from ingested text. Same Presidio requirement |
| `OBSERVABILITY_CONFIG__OTLP_ENDPOINT` | — | OTel gRPC endpoint |
| `MULTI_TENANCY_CONFIG__ENABLED` | `true` | Multi-tenant isolation |

## Configured means required

A component that is configured but cannot run stops startup with a message naming the setting
and the install command. Nothing falls back silently to another component. Examples: a parser,
reranker, vector store or connector whose package is missing; `PDF_PARSING_CONFIG__UNSTRUCTURED_STRATEGY=hi_res`
without the `tesseract` binary; `ENABLE_COLPALI=true` (not wired into retrieval); caching on Redis
with Redis unreachable. Turn a feature off in config to run without it.
