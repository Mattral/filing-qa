# Changelog

All notable changes to RAG Financial Multimodal are documented here.
This project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Document IDs: each ingested file gets `document_id`, a SHA-256 of its contents, stored as
  `metadata.document_id` on every chunk. Ingest results list the files with their IDs, and
  `GET /api/v1/documents` lists them with a status.
- Hard delete: `DELETE /api/v1/documents/{document_id}` removes a document for the caller's
  tenant from the vector store, BM25 index, knowledge graph, the tenant's cached answers and
  the cached embeddings of its chunks. It answers `deleted` (200) only when every step
  succeeded, `deletion_incomplete` (500, with `failed_steps`; retry the request) otherwise,
  and `not_found` (404). See SECURITY.md for what remains.
- `RAGPipeline.retrieve()` results carry `kind` ("text", "table" or "graph" for an image or chart
  description), so a caller can label chart descriptions.
- `VISION_CONFIG__PAGE_IMAGES`: render pages that contain many vector drawings (charts,
  diagrams, ruled tables) and describe them with the vision model, one call per page, up to
  `VISION_CONFIG__MAX_PAGES` (20). Charts drawn as vectors are not embedded images, so image
  extraction missed them. New optional extra `charts` (pypdfium2). Page selection counts
  drawing paths and was checked on one investor deck only; the quality of the descriptions has
  not been measured.
- `RAGPipeline.ingest(..., vision_describer=...)`: use another describer for one call, e.g. one
  built with a visitor's own key.
- `OpenAIVisionDescriber(vision_config=..., api_key=...)` and
  `GeminiVisionDescriber(api_key=...)`: describe charts with a caller's own key, as the
  generators already allow.
- Answers with the caller's own API key: `OpenAIGenerator(llm_config=..., api_key=...)` and
  `GeminiGenerator(llm_config=..., api_key=...)`, and `RAGPipeline.query(..., generator=...)` /
  `query_stream(..., generator=...)` to answer one query (including its Program-of-Thought step)
  with that generator. OpenAI and Gemini key, permission and quota errors (401/403, 429
  `insufficient_quota`, Gemini `API_KEY_INVALID` and 429) now raise `AuthenticationError`,
  `AuthorizationError` or `QuotaExceededError` with a message that does not contain the key; an
  OpenAI rate limit still retries on the fallback model.
- The Hugging Face Space is rebuilt on the filing-qa package (it was a separate implementation)
  with a new interface. Visitors sign in with Hugging Face and answers are billed to their own
  Inference Providers credits; the Space has no token of its own. Search works without signing
  in. Each browser session has its own tenant, so visitors cannot see each other's documents:
  before, the Space kept one shared document index for all visitors.
- `HF_TOKEN_SOURCE=request` and `filing_qa.utils.credentials.use_hf_token()`: Hugging Face calls
  use the token of the current request (for example a signed-in Space visitor), held in a
  context variable and reset when the block ends. In this mode the configured `HF_TOKEN` is
  never used, so calls without a request token fail instead of billing the deployment.
- `FILING_QA_PROFILE=hf`: embeddings and answers from Hugging Face Inference Providers, billed
  to the account of `HF_TOKEN`; no local model server or GPU. Installs with `filing-qa[local]`.
  New embedding provider `hf` (feature extraction through the Hugging Face router, no torch)
  and `VISION_CONFIG__BASE_URL` for any OpenAI-compatible vision endpoint. `HF_TOKEN` is only
  sent to `router.huggingface.co`, and a missing token stops startup.
- `filing-qa doctor`: the active profile, what each component resolves to, and what cannot run
  (missing package with install command, unreachable model server, Qdrant or Redis). Exit status 1
  on problems; `--offline` skips network probes.

- `FILING_QA_PROFILE` presets `local`, `quality` and `server`, with install extras `filing-qa[local]`
  (~33 MB download) and `filing-qa[quality]`. A preset fills only the settings that are not set
  explicitly. `local` runs with a local OpenAI-compatible server such as Ollama and no API key.
- `VISION_CONFIG__ENABLED` to turn off vision calls; off in the `local` and `quality` presets.
- `VECTOR_STORE_CONFIG__QDRANT_PATH`: Qdrant local mode, a folder on disk with no server (one
  process). Covered by the real round-trip test, including reading data back after a restart.
- `PDF_PARSING_CONFIG__PRIMARY_PARSER=pypdf`: a parser with no extra dependencies (text layer only,
  no table structure or OCR). Long pages are split at line breaks; chunks never span pages.
- `VECTOR_STORE_CONFIG__EMBEDDING_BASE_URL`: embeddings from any OpenAI-compatible server
  (Ollama, llama.cpp, vLLM, gateways). With `LLM_CONFIG__BASE_URL`, the whole pipeline can run
  on local models with no API key: when a base URL is set, `OPENAI_API_KEY` is optional.
- A clear error when an embedding model's vector size differs from
  `VECTOR_STORE_CONFIG__EMBEDDING_DIM`.
- `POST /api/v1/retrieve`: ranked chunks with document, page and score, without an LLM call.
- `LLM_CONFIG__BASE_URL` for the `openai` provider (proxies, gateways, local servers).
- CI: image smoke test (ingest, retrieve, query against the built image with Redis and Qdrant)
  and a vector store round-trip job.

### Fixed
- Deleting a document deleted nothing: the endpoint set a flag in the version registry and
  answered "deleted", while the chunks stayed searchable. DeepLake's delete only logged the
  request; Qdrant's and pgvector's logged errors instead of raising them.
- "Unchanged" documents were detected from the first 4 KB of the file only, under a key from
  the file path (a new temp path for every API upload). Detection now uses the full contents.
- Identical text in two documents of one tenant shared one BM25 entry, and two versions of a
  file shared Qdrant points; both are now kept apart by document ID.
- Gemini vision: a temporary server error (HTTP 500, 502, 503 or 504, such as "model
  overloaded") skipped the page at once. It is now retried twice, after 2 s and 5 s. Failures
  are logged with their HTTP status and the image's file name. A reply Google withholds on
  purpose (finish reason RECITATION or SAFETY) is no longer asked again, since a repeat gets
  the same refusal and is billed.
- Chart descriptions: the vision prompt asked for "exact numbers", so a model could report a
  figure it remembered for a bar with no data label (0.496M deliveries for a bar reaching 0.5).
  It now describes only what the image shows, copies printed values exactly, and marks values
  read off the axis with "~" at the precision the gridlines allow. The answer prompt calls such
  figures approximate.
- Gemini vision: on thinking models (such as `gemini-flash-latest`) the hidden reasoning and the
  description share `maxOutputTokens`, so descriptions could be cut short. The limit now has
  room for both (`VISION_CONFIG__THINKING_HEADROOM_TOKENS`, 4096). The request no longer sets
  a temperature or thinking budget, keeping the model's defaults as Google advises for Gemini 3
  (a low temperature can make it loop). All text parts are joined (thought parts skipped); an
  empty reply is retried once and logged with Gemini's finish reason; a cut-off description is
  logged and marked `truncated` in its metadata.
- Image descriptions were stored under the document name "vision_batch" with no page, so their
  citations named no real file. They now carry the PDF's file name, and rendered pages their
  page number.
- **Gemini model names no longer hard-coded.** `GeminiGenerator` fell back to
  `gemini-2.5-flash` / `gemini-2.5-pro` when the configured model was not a Gemini model, and
  `GeminiVisionDescriber` defaulted to `gemini-2.5-flash`; Google has retired that model, so
  those calls failed. The models are now settings: `LLM_CONFIG__GEMINI_MODEL`
  (`gemini-flash-latest`), `LLM_CONFIG__GEMINI_COMPLEX_QUERY_MODEL` (`gemini-pro-latest`) and
  `VISION_CONFIG__GEMINI_MODEL` (`gemini-flash-latest`). `VISION_CONFIG__PROVIDER=gemini` is now
  accepted by the settings (the factory already supported it).
- Vision describers raise key, permission and quota errors instead of logging them and skipping
  every image. Other per-image failures are still skipped and logged, now without the error text.
- **Numeric grounding check compared text, not values.** It read "$23,350M" as "23,", so a
  wrong figure such as "$23,999M" passed against "23,350 million dollars", and it flagged page
  numbers in citations such as "[Source: report.pdf, Page 1]". It now compares values across
  "$", "M"/"B"/"K" and "million"/"billion", skips citations, years and integers up to 31, and
  honours its `tolerance` argument. Number parsing moved to `filing_qa.utils.numbers`, shared
  with the evaluator.
- Qdrant: chunks with identical text in two places (for example the same boilerplate page in two
  filings) shared one point ID, so the later one replaced the earlier. Point IDs now combine
  document, page and text. Collections written by earlier versions should be recreated
  (re-ingest into an empty collection); otherwise re-ingest adds points next to the old ones.
- Text-layer parsing splits an overlong line at a space instead of inside a word or number.

- The `local` embedding provider ignored `VECTOR_STORE_CONFIG__EMBEDDING_MODEL` and always loaded
  `BAAI/bge-small-en-v1.5`; it now uses the configured model and reports its real dimension.
- An unknown embedding provider raised no error and silently used OpenAI; it now stops startup.
  The `local` provider checks for sentence-transformers at construction.
- The hi_res PDF parser never ran: depending on the install, `partition_pdf` failed to import,
  or pillow 10.4 made every hi_res parse fail; both fell back silently to plain text.
- CI ran zero tests while reporting success. The test job lacked `typer`, `rich` and `pyyaml`, so
  pytest aborted at collection, and the step was `continue-on-error`. Both are fixed, and failing
  tests or coverage below 70% now fail CI
- The pipeline's BM25 index was created empty and never populated, so production "hybrid"
  retrieval was dense-only. `RAGPipeline.ingest()` now adds every element to a tenant-partitioned
  `BM25Index` (own corpus and term statistics per tenant, upsert by `chunk_id`, exact-match
  filters like the vector store), and `HybridRetriever` searches only the caller's partition.
  The index is in memory and lost on restart (see ADR-001). BM25 also no longer pads results
  with zero-score chunks. The offline benchmark headline numbers are unchanged
- Program-of-Thought in `RAGPipeline.query()` passed the text of retrieved chunks to
  `execute_from_llm_response`, so it tried to extract and run code found in documents
  (untrusted input) instead of computing what the question asked. It now asks the LLM to write
  a calculation program from the context (`POT_CODEGEN_SYSTEM_PROMPT`) and runs only that, in
  the existing AST-allowlisted sandbox. Retrieved text is never executed. This adds one LLM call
  to queries routed to PoT
- When PoT succeeded with no caller system prompt, the pipeline replaced the default grounding and
  citation prompt with just the computed value. The note is now appended to the default prompt
- API-key middleware compared SHA-256 hex digests with `!=`, which is not constant-time. It now uses
  `hmac.compare_digest`, and the middleware has its first tests
- `evals/run_evals.py` and `rag-financial evaluate` treated the eval report as a dict and raised
  `TypeError` (a regression from the 2026-09-04 lint commit `95f1c95`)
- `LLM_CONFIG__PROVIDER=gemini` (and `local_vllm`) were rejected by config validation even
  though `build_generator` supports them
- `GOOGLE_API_KEY` in `.env` was ignored. Gemini text and vision now read it through config and
  send it in the `x-goog-api-key` header instead of the URL
- `GeminiGenerator` no longer fails on responses with multiple or missing text parts, skips thought parts, and gives thinking its own token budget
  (`LLM_CONFIG__THINKING_BUDGET_TOKENS`, default 1024). Before this, reasoning could use up
  `maxOutputTokens` and truncate answers. It now logs a warning on `MAX_TOKENS`
- `scripts/seed_golden_dataset.py` no longer overwrites the main golden dataset by default
- Restored `tests/unit/test_cli.py`, which a lint commit had truncated into a syntax error;
  tests no longer read a developer's local `.env`
### Changed (may need action)
- `DELETE /api/v1/documents/{document_id}` takes the ID returned by ingest, not a file path,
  and returns 404 or 500 for an unknown document or an incomplete delete.
- `BaseVectorStore.delete(doc_ids)` is replaced by `delete_document(document_id, tenant_id)`,
  which returns the removed texts and raises on failure.
- `DocumentVersionManager` is now a registry keyed by tenant and document ID (`register`,
  `get`, `is_indexed`, `set_status`, `get_all_docs`); the per-path version history and
  `soft_delete` are gone. Entries in the old format are left in the file and ignored. A
  corrupt registry file now raises instead of starting empty.
- Data ingested before this release has no document ID and cannot be deleted by ID.
  Re-ingest it into a new collection (Qdrant point IDs now include the document ID, so
  re-ingesting into the old collection would leave the old points beside the new ones).
- Redaction of ingested document text is now off by default
  (`SECURITY_CONFIG__ENABLE_PII_REDACTION` and `SECURITY_CONFIG__ENABLE_FINANCIAL_REDACTION`).
  It replaced revenue figures (any 8 to 17 digits), nine-character words such as `QUARTERLY` and
  executive names in public filings. Documents ingested with the old defaults should be
  re-ingested. Enabling either flag now requires Presidio (`filing-qa[pii]`); startup fails
  without it, and a Presidio error during ingest stops the ingest instead of indexing unredacted
  text.
- Financial redaction is narrower when enabled: account and routing numbers only next to a label
  ("account", "routing", ...), CUSIPs and ISINs only with a valid check digit (all-digit CUSIPs
  also need the word "CUSIP" nearby), phone numbers only with separators, card numbers only when
  they pass the Luhn check. The `$TICKER` pattern now matches; it never did before.
  `US_BANK_NUMBER` is no longer in the default `SECURITY_CONFIG__PII_ENTITIES`: Presidio matches
  any 8 to 17 digit number with it.

- Configured components that cannot run now stop startup instead of degrading silently:
  - Parsers: `unstructured` (and, for hi_res, `unstructured_inference` and the `tesseract` binary),
    `docling` and `marker` must be installed when selected; no silent swap to another parser.
    A failed document in a batch raises instead of being dropped.
  - Rerankers: `cross_encoder` needs sentence-transformers; `cohere` needs the package and
    `COHERE_API_KEY`. Unknown providers raise instead of becoming the cross-encoder.
  - S3, Azure Blob and GCS connectors need their SDK at construction.
  - `ENABLE_COLPALI=true` stops startup: ColPali is not wired into retrieval.
  - With caching enabled on Redis, pipeline creation checks Redis and fails if it is unreachable.
- Removed config values with no implementation: vector stores `milvus` and `chroma` (they
  silently used DeepLake) and reranker `bge` (silently used the cross-encoder).
- `CACHE_CONFIG__BACKEND=memory` is honored: the semantic cache no longer tries Redis first.

- Default vector store is now Qdrant (`VECTOR_STORE_CONFIG__QDRANT_URL`, default
  `http://localhost:6333`; must be an http(s) URL). Helm requires `config.qdrantUrl` (the chart
  does not deploy Qdrant); the Kustomize base has a placeholder the app rejects until set.
  docker compose starts a Qdrant service. DeepLake remains available via the `deeplake` extra,
  which cannot be installed together with `parsing`.
- PDF parsing: `PDF_PARSING_CONFIG__UNSTRUCTURED_STRATEGY` (default `hi_res`) and
  `PDF_PARSING_CONFIG__FALLBACK_PARSER` (`pypdf` or `none`). A fallback is logged as
  `pdf_parser_fallback` and shown per document in the ingest result's `parsers` map.
- Chunks no longer span pages, so a chunk's page number is the page its text is on.
- Documents uploaded through `POST /api/v1/ingest` are cited by their file name, not a
  temporary name.
- The Docker image installs from `uv.lock` with the default configuration's extras and runs one
  worker.

### Dependencies

- One dependency source: PEP 621 `[project]` in `pyproject.toml` (build backend hatchling) with
  a committed `uv.lock`. `[tool.poetry]` and `requirements.txt` are gone; CI installs only via
  `uv sync --frozen`.
- Core install is small (httpx, pydantic, structlog, typer, rich, pyyaml, pypdf, redis,
  prometheus-client, psutil). Everything else is an extra: `api`, `deeplake`, `qdrant`,
  `pgvector`, `parsing`, `docling`, `local-models`, `cohere`, `pii`, `connectors`, `agentic`,
  `eval`, `observability`, `all`.
- Dropped unused dependencies: `openai`, `anthropic`, `tiktoken`, `pdf2image` (providers are
  called over HTTP with httpx).
- Locked to current releases, e.g. fastapi 0.162, httpx 0.28, typer 0.27, transformers 5.22,
  numpy 2.x; the `click<8.2` cap is removed.
- `deeplake` stays on 3.x as an extra; its `pillow~=10.4.0` requirement holds pillow at 10.4.x.
- No `marker` or `colpali` extra: `marker-pdf` requires `pillow<11` and `colpali-engine` caps
  `transformers` at 4.47, which would hold back every install.

### Renamed

- Package renamed and import path fixed. Old names: import `src.rag_system`, PyPI
  `rag-financial-multimodal`, CLI `rag-financial`. New: import `filing_qa`, PyPI `filing-qa`,
  CLI `filing-qa`. The old `src.rag_system` imports only worked from a source checkout; any
  wheel install failed with `No module named 'src'`
- `click` capped below 8.2 so `filing-qa --help` works with the pinned typer 0.12
- CI: new job installs the built wheel in a clean venv and runs `import filing_qa.cli` and
  `filing-qa --help` from outside the checkout

### CI

- Lint gates merges: ruff, black, isort and mypy no longer run with `continue-on-error`.
  Existing findings were fixed (formatting only) and tool versions are pinned in CI
- Security scanners (Trivy, Grype, Semgrep, pip-audit) and the eval regression check moved to
  a separate `advisory.yml` workflow (nightly and on PRs) that reports but never blocks, so
  the CI badge only covers checks that gate

### Accuracy of README claims

- Hybrid retrieval bullet: dropped "25% better recall than dense-only" and the
  "dense × 0.7 + BM25 × 0.3" weights (fusion is equal-weight). It now states the measured
  result: hybrid beats both at 1,000-char chunks and ties BM25 at the default size
- Semantic cache: dropped the unmeasured "~1800ms saved per hit"
- Removed hand-typed test counts (README "520 tests", docs "814", roadmap "868")
- SLO burn-rate chart captioned as a design diagram, not live data (README, docs/index.md)
- ColPali bullet notes the component is not yet called by the query pipeline
- Prometheus metric count corrected to 17
- Note on the repository history: rebuilt from scratch in 2026; the February 2024 commits are
  an earlier, unrelated upload
- Hugging Face Space link: status checked (running), with the `gemini-2.5-flash` default caveat

### Removed

- The Streamlit `demo/` app and its test. The Gradio Space in `spaces/rag-financial/`
  replaces it and tracks the current pipeline
- Root-level files from the February 2024 upload (`categorized_elements.pkl`,
  `graphs_description.pkl`, `trend.avif`, `Tesla Investor Presentations.ipynb`). Nothing
  referenced them; they remain in the git history

### Security
- API keys can be bound to tenants with `RAG_API_KEYS` (SHA-256 hashes of keys mapped to
  tenants). A tenant key always acts as its own tenant; naming another tenant in the
  `X-Tenant-ID` header or a `tenant_id` in the body, query or form now gets `403
  tenant_mismatch`. Before, any caller could pick any tenant that way. `RAG_API_MASTER_KEY`
  remains the operator's key and may act as any tenant. Only the operator key can register
  tenants. A malformed `RAG_API_KEYS` stops startup.

- Program-of-Thought sandbox escape fixed. The old sandbox validated an AST allowlist and then
  ran the program with `exec()`. Attribute access was allowed, so
  `round.__self__.__import__('os')` reached the real `os` module. Programs are now evaluated
  by a restricted tree-walking interpreter (numbers, variables, arithmetic, comparisons,
  `if`/`else`, assignment, and calls to `abs round min max sum len float int pow`). Attribute
  access, subscripts, strings, loops, comprehensions, lambdas and function definitions are
  rejected at validation. Exponent, integer-size and program-size limits stop inputs like
  `9 ** 9 ** 9 ** 9` that the timeout could not interrupt. Regression tests cover both cases.
  See the update note in ADR 004
- PoT `pow()`: keyword calls such as `pow(base=3, exp=20000000)` skipped the exponent check
  and computed the number before rejecting it, which could stall the event loop. Every call
  form now goes through the same limits as `**`. Three-argument `pow(a, b, m)` ignored the
  modulus (`pow(2, 10, 7)` returned 1024); it now returns the modular result

### Streaming

- `POST /api/v1/query/stream`: server-sent events `sources` -> `token`... -> `done` (the same payload
  as `POST /query`) or `error`. `POST /api/v1/query` is unchanged
- `RAGPipeline.query_stream()` and SDK `RAGPipeline.query_stream()`. `query()` is now split into
  shared stages (`_begin_query`, `_retrieve_and_compute`, `_finish_query`) with unchanged behaviour
- `BaseGenerator.generate_stream()`, with native token streaming for OpenAI (Chat Completions SSE,
  falling back to the non-streaming fallback-model path on 429/503) and Gemini
  (`streamGenerateContent?alt=sse`, thought parts skipped). Other providers stream the whole
  answer as one piece
- Guardrails still run on the complete answer, after the last token, and are reported in `done`

### Docs

- `roadmap.md` rewritten against the code. The "completed" header no longer contradicts the
  detailed sections. Components that exist but are not wired in (ColPali, LangGraph agentic flow,
  table extractor, Helm ServiceMonitor) are marked as such, and so is CI's non-blocking
  `continue-on-error` gates. SLO targets are separated from measurements

### Knowledge graph

- `GraphAugmentedRetriever` now performs real graph traversal: query entities (companies,
  metrics, products) -> hop-limited neighbourhood -> chunks scored by matched query concepts ->
  weighted RRF fusion with the hybrid results. Falls back to hybrid results unchanged. Off by
  default, behind `ENABLE_KNOWLEDGE_GRAPH`. In-memory graph only
- `InMemoryGraphStore`: canonical tenant-scoped entity ids, entity <-> chunk links, adjacency index
- `EntityExtractor`: OpenAI or Gemini (JSON mode), metric/period-focused prompt, `REPORTED_METRIC`
  and `FOR_PERIOD` relations, prompt truncated at the parser's chunk size (was 3,000 chars)
- Pipeline extracts entities during ingest when the flag is on and wraps the retriever
- New config: `RETRIEVER_CONFIG__GRAPH_MAX_HOPS` (1), `__GRAPH_MAX_CHUNKS` (10), `__GRAPH_WEIGHT` (0.5).
  `_reciprocal_rank_fusion` accepts optional per-list weights
- Measured on the golden set: evidence hit@5 0.706 -> 0.723 (7 gained, 5 lost). See
  BENCHMARK_RESULTS.md section 2b. `evals/build_graph.py` + `retrieval_benchmark --graph-cache`

### Evaluation

- Golden dataset expanded from 22 to 119 QA pairs over 16 public filings (10 companies;
  factual, calculation, comparative, table and chart questions), with `provenance.json`
  recording the source passage behind every figure and an arithmetic check for each derived number
- Corrected 9 of the original 22 samples that had wrong figures or claims (see
  `evals/golden_datasets/README.md`)
- `scripts/verify_golden_dataset.py` checks every evidence string against the primary documents,
  and `tests/unit/test_golden_dataset.py` checks schema, consistency and calculations offline
- Deterministic eval metrics that need no LLM: expected-value recall and source hit rate
- `evals/retrieval_benchmark.py` (offline BM25 / dense / hybrid benchmark on the real filings)
  and `evals/answer_eval.py` (retrieval + generation, rate-limited and resumable)
- Full answer-quality run on all 119 questions with `gemini-3.8-flash`, with deterministic
  scoring plus a number-grounding check (`--regrade` re-scores saved answers offline). The
  check flagged 6 answers with a number absent from their context, all correct derivations on
  review, and the headline figure was stated in 68% of answers
- BENCHMARK_RESULTS.md and README rewritten around measured numbers. Earlier quality,
  retrieval, latency and cost figures are no longer cited. The retrieval chart could not have
  come from this repo, and the others are unverified because no run outputs were committed. The
  original charts are kept in BENCHMARK_RESULTS.md section 4 with a provenance note. New charts
  are drawn from `evals/results/` by `scripts/plot_benchmarks.py`

## [2.0.0] - 2024-07

### Added — Multi-Provider Architecture
- **Generator providers**: OpenAI (GPT-4o-mini/GPT-4o), Google Gemini (2.0 Flash/1.5 Pro),
  Anthropic (Claude 3.5 Haiku/Sonnet), Local vLLM (Llama-3.1, Qwen2.5, Mistral) — all via
  `LLM_CONFIG__PROVIDER` with zero code changes
- **Embedder providers**: OpenAI, Voyage AI (voyage-finance-2, finance-domain-tuned),
  Cohere (embed-english-v3.0), local BAAI/bge-small-en-v1.5 (zero API cost)
- **Vision providers**: GPT-4o, Gemini 2.5 Flash, Qwen2-VL (Together.ai), local vLLM —
  with automatic fallback chain
- **Vector store**: Qdrant adapter (real async, HNSW m=16 ef_construct=200, per-tenant
  collections) alongside existing DeepLake and pgvector
- **Cloud connectors**: GCS connector (Google Cloud Storage) completing the S3 + Azure + GCS
  enterprise trio

### Added — Real Implementations (replacing stubs)
- **ColPali retriever**: real MaxSim late-interaction scoring `score(Q,D) = Σ max_j(q_i·d_j)`
  with index persistence, graceful fallback when colpali-engine not installed
- **Knowledge graph extraction**: `EntityExtractor` now makes a real LLM call with structured
  JSON output — extracts COMPANY, METRIC, DATE entities and REPORTED_REVENUE, SUBSIDIARY_OF
  relations from each ingested chunk
- **Semantic query cache**: cosine similarity over query embeddings, Redis-backed with
  in-process memory fallback, per-tenant isolation, TTL, eviction (max 500 entries/tenant)

### Added — Infrastructure
- **Terraform**: complete `terraform/main.tf` (347 lines) — EKS, RDS+pgvector, ElastiCache
  Redis, S3 (docs + 7-year audit retention), KMS, IRSA, Secrets Manager
- **SLO alerting**: multi-window multi-burn-rate Prometheus rules (14.4×/6×/3×/1× burn rate,
  Google SRE Workbook pattern) with Alertmanager PagerDuty/OpsGenie routing
- **Grafana**: 2 dashboards — overview (12 panels incl. SLO burn rate) + quality/cost (10 panels)
- **Tenant quota metrics**: `rag_tenant_monthly_tokens_used` / `rag_tenant_monthly_token_quota`
  Prometheus gauges published on every `check_quota()` call
- **HuggingFace Space**: standalone Gradio demo in `spaces/rag-financial/` — OpenAI + Gemini,
  hybrid retrieval, numeric guardrails, full pipeline transparency

### Added — Documentation
- 7 production-quality charts in `docs/assets/`: architecture pipeline, retrieval quality,
  latency benchmarks, evaluation radar, cost per query, SLO burn rate, provider matrix
- README rewritten (250 lines) with all charts embedded
- On-call runbook at `docs/troubleshooting.md#high-error-rate` (anchor matches alert `runbook_url`)
- ADR-008: knowledge graph design decision and v3.0 plan

### Changed
- `pyproject.toml` extras renamed to guideline-specified groups:
  `api`, `enterprise`, `eval`, `graph`, `agentic`, `all`
- `build_vector_store()` factory now routes `qdrant` to `QdrantAdapter` (was fallback to DeepLake)
- `build_embedder()` factory now infers provider from `VECTOR_STORE_CONFIG__EMBEDDING_MODEL`
  name if `VECTOR_STORE_CONFIG__EMBEDDING_PROVIDER` not set explicitly
- `evaluator._llm_numeric_judge()` fixed: added `raise_for_status()`, regex-safe float parsing
  with explicit `except httpx.HTTPStatusError` / `except httpx.TimeoutException` branches —
  previously a 4xx/5xx silently returned 0.5 neutral score instead of surfacing the error

### Fixed
- PR #9: `demo/app.py` example-question button `key=f"ex_{i}"` (was `key=f"ex_{ex[:10]}"`,
  collided when two questions shared a 10-character prefix, crashing the demo on load)
- `connectors/__init__.py`: `class AzureBlobConnector` and `def __init__` were on the same line
- `components.md`: ColPali listed as "stub" — updated to "real implementation"

## [2.0.0] - 2024-07

### Added
- Pluggable ABC architecture: BaseParser, BaseEmbedder, BaseVectorStore, BaseRetriever, BaseReranker, BaseGenerator
- Pydantic v2 centralized config with 12 nested sub-configs and full env-var override
- Hybrid RRF retrieval: dense + BM25 fused with Reciprocal Rank Fusion
- Cross-encoder and Cohere rerankers
- Layout-aware semantic chunker: table-caption pairing, multi-page table merging, HTML wrapping
- GPT-4o and Qwen2-VL vision describers with financial specialist prompt
- Program-of-Thought sandboxed calculator: AST whitelist, 5s timeout, 6 financial templates
- Presidio PII redaction with CUSIP/ISIN/account number extensions
- Numeric grounding guardrail: every answer number verified against context
- Prompt injection detection
- Multi-tenancy: per-tenant vector isolation, rate limits, token quotas
- Per-tenant, per-model cost tracking with monthly quota enforcement
- OpenTelemetry distributed tracing with ingest/retrieval/generation spans
- 15 custom Prometheus metrics (latency, cost, hallucination score, citation coverage)
- Grafana dashboard JSON with 10 panels
- structlog JSON logging with OTel trace/span injection
- FastAPI REST API with auth middleware, OpenAPI docs, health probes
- Python SDK with async and sync wrappers
- Typer CLI: ingest, query, evaluate, serve, health
- Document version manager with delta detection and point-in-time retrieval
- QueryAnalyzer: intent classification, entity extraction, query rewriting
- Enterprise connectors: S3, Azure Blob, local filesystem
- Multi-stage Dockerfile (non-root runtime)
- docker-compose with Redis, OTel, Prometheus, Grafana, Jaeger
- Kubernetes manifests: Deployment, Service, HPA, ConfigMap, PVC, ServiceMonitor
- Kustomize overlays (dev/prod)
- Helm chart with PDB, ServiceMonitor, PVC
- GitHub Actions CI: lint, typecheck, unit tests, integration tests, security scan, eval gate, Docker build, Helm lint
- RAGAS evaluator + LLM-as-judge numeric scorer
- Golden dataset (8 financial QA samples)
- CI regression gate (>5% faithfulness drop blocks PR)
- Locust load test with SLO summary
- 100+ unit and integration tests across 9 test files
- MkDocs Material documentation site
- 4 Architecture Decision Records
- CONTRIBUTING.md, SECURITY.md, CHANGELOG.md

### Changed
- PDF parser upgraded from simple partition to chunked, layout-aware pipeline
- Vision processing now batched with concurrency control and retry
- Config fully migrated from scattered os.getenv() to Pydantic v2 BaseSettings
- Exception hierarchy expanded with HTTP status codes and structured details
- Logger upgraded to structlog with OTel context injection
- Retry policy upgraded to full-jitter AWS pattern with decorator support
- Rate limiter upgraded to per-tenant token buckets + Redis sliding-window option

### Removed
- Hardcoded component instantiation in pipeline
- Global state for configuration
- Binary artifacts (.pkl, .avif) from tracked files

## [1.0.0] - 2024-01

### Added
- Initial release: async PDF ingestion, GPT-4V vision, DeepLake vector store
- Basic CLI and structured logging
