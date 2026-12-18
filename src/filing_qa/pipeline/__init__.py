"""RAG pipeline orchestrator.

Orchestrates pluggable components end-to-end:
  Parser → LayoutParser → PIIRedactor → Vision → Embedder → VectorStore
  Query → QueryAnalyzer → HybridRetriever → Reranker → Generator → Guardrails

Integrates: multi-tenancy, versioning, cost tracking, OTel tracing, audit log.
"""

from __future__ import annotations

import asyncio
import hashlib
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from filing_qa.components.base import GeneratedAnswer, RetrievedChunk
from filing_qa.components.guardrails import FinancialGuardrails, PIIRedactor
from filing_qa.components.query_analyzer import QueryAnalyzer
from filing_qa.components.query_analyzer import QueryIntent as QueryIntent
from filing_qa.components.version_manager import DocumentVersionManager, file_document_id
from filing_qa.config import get_config
from filing_qa.utils.audit import AuditLogger
from filing_qa.utils.cost_tracker import get_cost_tracker
from filing_qa.utils.exceptions import IngestionError
from filing_qa.utils.logger import get_logger, setup_logging
from filing_qa.utils.semantic_cache import build_semantic_cache
from filing_qa.utils.telemetry import (
    async_trace_span,
    record_cache_hit,
    record_ingest,
    record_query,
    setup_telemetry,
)

logger = get_logger(__name__)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


async def _forget(embedder: Any, text_hashes: set) -> bool:
    await embedder.forget(sorted(text_hashes))
    return True


def _document_entries(
    file_paths: List[str], document_ids: Dict[str, str], skipped: List[str]
) -> List[Dict[str, Any]]:
    """Per file: its document ID, and whether it was indexed now or already."""
    return [
        {
            "filename": Path(fp).name,
            "document_id": document_ids[Path(fp).name],
            "status": "unchanged" if fp in skipped else "indexed",
        }
        for fp in file_paths
    ]


def _with_document_id(element: Any, document_ids: Dict[str, str]) -> Any:
    """The element with its document's ID in ``metadata["document_id"]``."""
    document_id = document_ids.get(element.source_document)
    if document_id is None:
        # A chunk without an ID could never be deleted by ID: refuse to index it.
        raise IngestionError(
            f"A chunk names a document that was not ingested: {element.source_document!r}",
            document=element.source_document,
        )
    return element.model_copy(
        update={"metadata": {**(element.metadata or {}), "document_id": document_id}}
    )


def _element_to_chunk(element: Any, tenant_id: str) -> RetrievedChunk:
    """Convert an ingested DocumentElement into a BM25-indexable chunk.

    ``chunk_id`` matches what the vector stores report (``content_hash``) so
    re-ingesting a document upserts rather than duplicates.
    """
    chunk_id = element.content_hash or _sha256(
        f"{element.source_document}:{element.page_number}:{element.text}"
    )
    metadata: Dict[str, Any] = {
        **(element.metadata or {}),
        "tenant_id": tenant_id,
        "chunk_type": element.type,
    }
    if element.doc_version:
        metadata["doc_version"] = element.doc_version
    return RetrievedChunk(
        text=element.text,
        score=0.0,
        source_document=element.source_document,
        page_number=element.page_number,
        chunk_id=chunk_id,
        metadata=metadata,
    )


@dataclass
class _QueryState:
    """What one query carries between its stages (see RAGPipeline.query)."""

    query_text: str
    tenant_id: str
    start: float
    analysis: Any
    effective_filters: Dict[str, Any]
    effective_top_k: int
    effective_query: str
    system_prompt: Optional[str] = None
    query_embedding: Optional[List[float]] = None
    chunks: List[Any] = field(default_factory=list)
    retrieval_latency_s: float = 0.0
    pot_result: Any = None
    # Generator for this query only (e.g. built with the caller's own API key).
    generator: Any = None

    def trace_attributes(self) -> Dict[str, str]:
        return {
            "tenant_id": self.tenant_id,
            "intent": self.analysis.intent.value,
            "complexity": self.analysis.complexity.value,
        }

    def analysis_summary(self) -> Dict[str, Any]:
        return {
            "intent": self.analysis.intent.value,
            "complexity": self.analysis.complexity.value,
            "rewritten_query": self.analysis.rewritten_query,
            "filters_applied": self.effective_filters,
            "use_pot": self.analysis.use_pot,
        }


async def _require_redis(url: str) -> None:
    """Fail startup if caching is configured on Redis and Redis is unreachable."""
    from filing_qa.utils.exceptions import ConfigurationError

    parsed = urlparse(url)
    # Never echo credentials: host and port, or the socket path for unix:// URLs.
    where = f"{parsed.hostname}:{parsed.port or 6379}" if parsed.hostname else parsed.path or "?"
    try:
        import redis.asyncio as aioredis

        client = aioredis.from_url(url, socket_connect_timeout=3, socket_timeout=3)
        try:
            await client.ping()
        finally:
            await client.aclose()
    except Exception as exc:
        raise ConfigurationError(
            f"CACHE_CONFIG__ENABLED=true with backend redis, but Redis at {where} is "
            f"unreachable ({type(exc).__name__}). Start Redis, or set "
            "CACHE_CONFIG__BACKEND=memory or CACHE_CONFIG__ENABLED=false.",
            config_key="CACHE_CONFIG__REDIS_URL",
        ) from exc


def _source_entries(chunks: List[Any]) -> List[Dict[str, Any]]:
    return [
        {
            "document": c.source_document,
            "page": c.page_number,
            "score": c.score,
            "text_preview": c.text[:200],
        }
        for c in chunks
    ]


def _public_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Response payload without the in-process GeneratedAnswer object."""
    return {k: v for k, v in payload.items() if k != "answer_obj"}


class RAGPipeline:
    """Multimodal RAG pipeline with pluggable components.

    All components are injected (dependency injection pattern), so any
    parser, vector store, LLM, etc. can be swapped by config with zero
    changes to this class.

    Usage::

        pipeline = await RAGPipeline.create()
        await pipeline.ingest(["report.pdf"], tenant_id="acme")
        result = await pipeline.query("What was Q3 revenue?", tenant_id="acme")
    """

    def __init__(
        self,
        parser=None,
        vision_describer=None,
        embedder=None,
        vector_store=None,
        retriever=None,
        reranker=None,
        generator=None,
        pii_redactor=None,
        guardrails=None,
        audit_logger=None,
        query_analyzer=None,
        version_manager=None,
        semantic_cache=None,
        graph_store=None,
        entity_extractor=None,
        bm25_index=None,
        config=None,
    ) -> None:
        self._config = config or get_config()
        self._parser = parser
        # Set by create(): build the configured parser on first ingest, so query-only
        # deployments do not need the parsing stack installed.
        self._parser_factory: Optional[Any] = None
        self._vision = vision_describer
        self._embedder = embedder
        self._vector_store = vector_store
        self._retriever = retriever
        # Keyword index populated at ingest time; defaults to the one the
        # retriever searches so callers only have to wire it once.
        self._bm25_index = (
            bm25_index if bm25_index is not None else getattr(retriever, "bm25_index", None)
        )
        self._reranker = reranker
        self._generator = generator
        sec = self._config.security_config
        self._redact_documents = sec.enable_pii_redaction or sec.enable_financial_redaction
        self._pii_redactor = pii_redactor
        if self._pii_redactor is None and self._redact_documents:
            self._pii_redactor = PIIRedactor(
                pii_entities=sec.pii_entities,
                enable_financial_patterns=sec.enable_financial_redaction,
                enable_pii=sec.enable_pii_redaction,
                require_presidio=True,
            )
        self._guardrails = guardrails or FinancialGuardrails()
        self._audit = audit_logger or AuditLogger(
            backend=self._config.security_config.audit_log_backend,
            log_path=self._config.security_config.audit_log_path,
        )
        self._query_analyzer = query_analyzer or QueryAnalyzer()
        self._version_manager = version_manager or DocumentVersionManager()
        # Knowledge graph (ENABLE_KNOWLEDGE_GRAPH): built at ingest, used by the
        # GraphAugmentedRetriever that wraps the hybrid retriever.
        self._graph_store = graph_store
        self._entity_extractor = entity_extractor
        self._cost_tracker = get_cost_tracker()
        self._semantic_cache = (
            semantic_cache
            if semantic_cache is not None
            else build_semantic_cache(self._config.cache_config)
        )

        obs = self._config.observability_config
        setup_telemetry(
            service_name=obs.service_name,
            service_version=obs.service_version,
            otlp_endpoint=obs.otlp_endpoint,
            prometheus_port=obs.prometheus_port,
            sampling_rate=obs.trace_sampling_rate,
        )
        setup_logging(
            level=self._config.logging_config.level,
            format_type=self._config.logging_config.format,
        )
        logger.info("RAGPipeline initialised", environment=self._config.environment)

    @classmethod
    async def create(cls, config=None, **kwargs) -> RAGPipeline:
        """Factory that wires default components from config."""
        cfg = config or get_config()
        # Configured features must be available at startup (see utils/deps.py).
        if cfg.enable_colpali:
            from filing_qa.utils.exceptions import ConfigurationError

            raise ConfigurationError(
                "ENABLE_COLPALI=true, but ColPali is not wired into retrieval and has no "
                "installable extra. Unset ENABLE_COLPALI.",
                config_key="ENABLE_COLPALI",
            )
        if cfg.cache_config.enabled and cfg.cache_config.backend == "redis":
            await _require_redis(cfg.cache_config.redis_url)
        try:
            from filing_qa.components.embedder import build_embedder
            from filing_qa.components.generator import build_generator
            from filing_qa.components.parser import build_parser
            from filing_qa.components.reranker import build_reranker
            from filing_qa.components.retriever import BM25Index, HybridRetriever
            from filing_qa.components.vector_store import build_vector_store
            from filing_qa.components.vision import build_vision_describer

            embedder = kwargs.get("embedder") or build_embedder(
                cfg.vector_store_config.embedding_provider
            )
            vector_store = kwargs.get("vector_store") or build_vector_store(
                cfg.vector_store_config.provider
            )
            # A disabled reranker is not built, so its package is not required.
            reranker = kwargs.get("reranker") or (
                build_reranker(cfg.reranker_config.provider)
                if cfg.retriever_config.enable_reranker
                else build_reranker("none")
            )
            # Explicit None checks: an empty BM25Index is falsy (it defines __len__).
            bm25_index = kwargs.get("bm25_index")
            if bm25_index is None:
                bm25_index = BM25Index()
            retriever = kwargs.get("retriever") or HybridRetriever(
                vector_store=vector_store,
                embedder=embedder,
                reranker=reranker,
                bm25_index=bm25_index,
            )
            graph_store = entity_extractor = None
            if cfg.enable_knowledge_graph:
                from filing_qa.components.knowledge_graph import (
                    EntityExtractor,
                    GraphAugmentedRetriever,
                    InMemoryGraphStore,
                )

                graph_store = kwargs.get("graph_store") or InMemoryGraphStore()
                entity_extractor = kwargs.get("entity_extractor") or EntityExtractor()
                retriever = GraphAugmentedRetriever(
                    graph_store=graph_store, base_retriever=retriever
                )
            elif cfg.retriever_config.strategy == "graph_augmented":
                logger.warning(
                    "graph_augmented_strategy_ignored",
                    detail="set ENABLE_KNOWLEDGE_GRAPH=true to build and use the graph",
                )
            if cfg.vision_config.page_images:
                # Fail at startup, not on the first upload, if the extra is missing.
                from filing_qa.components.vision.page_images import require_pypdfium2

                require_pypdfium2()
            pipeline = cls(
                parser=kwargs.get("parser"),
                vision_describer=kwargs.get("vision_describer")
                or (build_vision_describer() if cfg.vision_config.enabled else None),
                embedder=embedder,
                vector_store=vector_store,
                retriever=retriever,
                reranker=reranker,
                generator=kwargs.get("generator") or build_generator(cfg.llm_config.provider),
                graph_store=graph_store,
                entity_extractor=entity_extractor,
                # Populate whichever index the retriever actually searches.
                bm25_index=(
                    retriever.bm25_index
                    if getattr(retriever, "bm25_index", None) is not None
                    else bm25_index
                ),
                config=cfg,
            )
            if pipeline._parser is None:
                pipeline._parser_factory = build_parser
        except ImportError as exc:
            logger.warning(
                "component_import_failed", error=str(exc), detail="Using minimal pipeline"
            )
            pipeline = cls(config=cfg)

        if pipeline._vector_store:
            await pipeline._vector_store.initialize()
        return pipeline

    # ── INGEST ────────────────────────────────────────────────────────────────

    async def ingest(
        self,
        file_paths: List[str],
        tenant_id: Optional[str] = None,
        process_vision: bool = True,
        batch_size: Optional[int] = None,
        skip_unchanged: bool = True,
        vision_describer: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Ingest PDF documents with delta detection, versioning, and full observability.

        ``vision_describer`` replaces the pipeline's describer for this call only, e.g.
        one built with a visitor's own API key; it is used only when ``process_vision``.
        """
        tenant_id = tenant_id or self._config.multi_tenancy_config.default_tenant
        batch_size = batch_size or self._config.batch_size
        start = time.perf_counter()

        async with async_trace_span(
            "ingest_pipeline", {"tenant_id": tenant_id, "num_files": len(file_paths)}
        ):
            # Document IDs come from each file's full contents. A file already indexed
            # for this tenant is skipped (same bytes, wherever it was uploaded from).
            document_ids: Dict[str, str] = {}  # file name -> document ID
            to_process, skipped = [], []
            for fp in file_paths:
                name, document_id = Path(fp).name, file_document_id(fp)
                if document_ids.get(name, document_id) != document_id:
                    raise IngestionError(
                        f"Two different files named {name!r} in one ingest call; "
                        "ingest them separately.",
                        document=name,
                    )
                document_ids[name] = document_id
                if skip_unchanged and self._version_manager.is_indexed(document_id, tenant_id):
                    skipped.append(fp)
                    logger.info(
                        "ingest_skipped_unchanged",
                        file=name,
                        document_id=document_id,
                        tenant_id=tenant_id,
                    )
                    continue
                to_process.append(fp)

            if not to_process:
                return {
                    "status": "success",
                    "tenant_id": tenant_id,
                    "num_files": 0,
                    "num_chunks": 0,
                    "skipped": len(skipped),
                    "documents": _document_entries(file_paths, document_ids, skipped),
                    "latency_s": round(time.perf_counter() - start, 2),
                }

            all_elements: List[Any] = []
            # Parser that actually produced each document's elements (fallbacks included).
            parsers_used: Dict[str, str] = {}

            # Parse
            if self._parser is None and self._parser_factory is not None:
                self._parser = self._parser_factory()
            if self._parser:
                elements = await self._parser.parse_batch(to_process, tenant_id=tenant_id)
                all_elements.extend(elements)
                default_parser = getattr(self._parser, "name", "unknown")
                for e in elements:
                    parsers_used.setdefault(
                        e.source_document, (e.metadata or {}).get("parser", default_parser)
                    )
                logger.info("parsing_complete", num_elements=len(elements), parsers=parsers_used)

            # PII redaction
            if self._redact_documents:
                all_elements = await self._redact_elements(all_elements)

            # Vision processing
            vision = vision_describer or self._vision
            num_images = num_image_descriptions = 0
            if process_vision and vision:
                with tempfile.TemporaryDirectory(prefix="filing-qa-pages-") as page_dir:
                    jobs = await self._collect_images(to_process)
                    if self._config.vision_config.page_images:
                        jobs += await asyncio.to_thread(
                            self._render_drawing_pages, to_process, page_dir
                        )
                    if jobs:
                        vision_elements = await self._process_vision_batched(
                            jobs, batch_size, tenant_id, vision
                        )
                        all_elements.extend(vision_elements)
                        num_images, num_image_descriptions = len(jobs), len(vision_elements)
                        logger.info(
                            "vision_complete",
                            images=len(jobs),
                            num_graph_elements=len(vision_elements),
                        )

            # Every chunk carries its document's ID, which is what deletes go by.
            all_elements = [_with_document_id(e, document_ids) for e in all_elements]

            # Embed + store
            if self._embedder and self._vector_store and all_elements:
                texts = [e.text for e in all_elements]
                embeddings = await self._embedder.embed(texts)
                await self._vector_store.upsert(all_elements, embeddings, tenant_id=tenant_id)

            # Keyword index (tenant-partitioned, in-memory — see BM25Index docstring)
            if self._bm25_index is not None and all_elements:
                bm25_chunks = [_element_to_chunk(e, tenant_id) for e in all_elements]
                await asyncio.to_thread(self._bm25_index.add, bm25_chunks, tenant_id=tenant_id)
                logger.info("bm25_index_updated", tenant_id=tenant_id, num_chunks=len(bm25_chunks))

            # Knowledge graph extraction (one LLM call per element)
            graph_stats = None
            if self._config.enable_knowledge_graph and self._graph_store and all_elements:
                graph_stats = await self._index_graph(all_elements, tenant_id)

            # Version registration + audit
            for fp in to_process:
                name = Path(fp).name
                self._version_manager.register(
                    document_ids[name],
                    name,
                    tenant_id,
                    page_count=len(
                        {e.page_number for e in all_elements if e.source_document == name}
                    ),
                )
                self._audit.log_ingest(
                    tenant_id=tenant_id,
                    source_doc=Path(fp).name,
                    num_chunks=len(all_elements),
                    doc_hash=_sha256(fp),
                    parser=getattr(self._parser, "name", "unknown"),
                )

            latency_s = time.perf_counter() - start
            record_ingest(
                tenant_id=tenant_id,
                parser=getattr(self._parser, "name", "unknown"),
                status="success",
                num_docs=len(to_process),
                num_chunks=len(all_elements),
                latency_s=latency_s,
            )
            return {
                "status": "success",
                "tenant_id": tenant_id,
                "num_files": len(to_process),
                "num_chunks": len(all_elements),
                # Images sent to the vision model, and descriptions it returned.
                "num_images": num_images,
                "num_image_descriptions": num_image_descriptions,
                "skipped": len(skipped),
                "documents": _document_entries(file_paths, document_ids, skipped),
                "latency_s": round(latency_s, 2),
                "parsers": parsers_used,
                **({"knowledge_graph": graph_stats} if graph_stats else {}),
            }

    async def _index_graph(self, elements: List[Any], tenant_id: str) -> Dict[str, int]:
        """Extract entities/relations from each element and add them to the graph."""
        from filing_qa.components.base import RetrievedChunk
        from filing_qa.components.knowledge_graph import EntityExtractor

        extractor = self._entity_extractor or EntityExtractor()
        semaphore = asyncio.Semaphore(self._config.num_workers)

        async def index_one(element: Any) -> None:
            async with semaphore:
                entities, relations = await extractor.extract(
                    element.text, element.source_document, tenant_id=tenant_id
                )
            chunk = RetrievedChunk(
                text=element.text,
                score=0.0,
                source_document=element.source_document,
                page_number=element.page_number,
                chunk_id=element.content_hash or _sha256(element.text)[:16],
                metadata={"type": element.type, "document_id": element.metadata["document_id"]},
            )
            self._graph_store.add_chunk_extraction(chunk, entities, relations, tenant_id)

        await asyncio.gather(*(index_one(e) for e in elements))
        stats = self._graph_store.stats(tenant_id)
        logger.info("knowledge_graph_indexed", tenant_id=tenant_id, **stats)
        return stats

    async def _redact_elements(self, elements: List[Any]) -> List[Any]:
        texts = [e.text for e in elements]
        redacted_pairs = self._pii_redactor.redact_batch(texts)
        result = []
        for elem, (redacted_text, found) in zip(elements, redacted_pairs, strict=True):
            d = elem.model_dump()
            d["text"] = redacted_text
            d["metadata"] = {**d.get("metadata", {}), "pii_redacted": found}
            result.append(elem.__class__(**d))
        return result

    async def _collect_images(self, pdf_paths: List[str]) -> List[Tuple[str, Optional[int], str]]:
        """Images the parser extracted from these PDFs (see parser.pdf_image_dir).

        Returns (document name, page number or None, image path) per image.
        """
        from filing_qa.components.parser import pdf_image_dir

        jobs: List[Tuple[str, Optional[int], str]] = []
        for pdf_path in pdf_paths:
            img_dir = pdf_image_dir(pdf_path)
            if img_dir.exists():
                jobs.extend(
                    (Path(pdf_path).name, None, str(p))
                    for p in sorted(img_dir.iterdir())
                    if p.suffix.lower() in (".png", ".jpg", ".jpeg")
                )
        return jobs

    def _render_drawing_pages(
        self, pdf_paths: List[str], out_dir: str
    ) -> List[Tuple[str, Optional[int], str]]:
        """Pages with many vector drawings (charts, tables), rendered for the vision model."""
        from filing_qa.components.vision.page_images import pages_with_drawings, render_pages

        cfg = self._config.vision_config
        budget = cfg.max_pages
        jobs: List[Tuple[str, Optional[int], str]] = []
        for pdf_path in pdf_paths:
            if budget <= 0:
                break
            pages = pages_with_drawings(pdf_path, cfg.page_min_drawings, budget)
            budget -= len(pages)
            name = Path(pdf_path).name
            jobs.extend((name, page, path) for page, path in render_pages(pdf_path, pages, out_dir))
        logger.info("drawing_pages_rendered", pages=len(jobs))
        return jobs

    async def _process_vision_batched(
        self,
        jobs: List[Tuple[str, Optional[int], str]],
        batch_size: int,
        tenant_id: str,
        vision: Any,
    ) -> List[Any]:
        """Describe each image; each description keeps its document name and page."""
        results: List[Any] = []
        for i in range(0, len(jobs), batch_size):
            batch = jobs[i : i + batch_size]
            elements = await asyncio.gather(
                *[vision.describe(path, document, tenant_id) for document, _, path in batch]
            )
            for (_, page, _), element in zip(batch, elements, strict=True):
                if element is None:
                    continue
                if page is not None:
                    element = element.model_copy(update={"page_number": page})
                results.append(element)
            if i + batch_size < len(jobs):
                await asyncio.sleep(0.5)
        return results

    # ── QUERY ─────────────────────────────────────────────────────────────────

    async def _run_program_of_thought(
        self, query: str, chunks: List[Any], tenant_id: str, generator: Any
    ) -> Optional[Any]:
        """Ask the LLM for a calculation program over the context, then sandbox it.

        Retrieved chunk text is untrusted: it is only ever shown to the LLM as
        data, never extracted or executed. The only code executed is what the
        LLM writes in response to the codegen prompt, and that still has to
        pass the PoT AST allowlist (see ADR 004).
        """
        from filing_qa.components.pot_executor import (
            POT_CODEGEN_SYSTEM_PROMPT,
            POT_NO_CALCULATION,
            PoTExecutor,
        )

        try:
            codegen = await generator.generate(
                query=query,
                context=chunks,
                tenant_id=tenant_id,
                system_prompt=POT_CODEGEN_SYSTEM_PROMPT,
            )
            program = (codegen.answer or "").strip()
            if not program or program == POT_NO_CALCULATION:
                logger.info("pot_skipped", reason="llm_declined_calculation")
                return None
            pot_result = await PoTExecutor().execute_from_llm_response(program)
            if not pot_result.success:
                logger.info("pot_failed", error=pot_result.error)
            return pot_result
        except Exception as exc:
            logger.warning("pot_execution_error", error=str(exc))
            return None

    @staticmethod
    def _with_pot_note(system_prompt: Optional[str], pot_result: Any) -> str:
        """Append the PoT result to the caller's prompt, or to the default one.

        Generators fall back to FINANCIAL_RAG_SYSTEM_PROMPT only when given no
        prompt, so the note must be appended to that default explicitly;
        otherwise the grounding/citation rules would be silently dropped.
        """
        from filing_qa.components.generator import FINANCIAL_RAG_SYSTEM_PROMPT

        pot_note = (
            f"\n\nCalculated value (exact): {pot_result.formatted(2)}\n"
            "This value was computed by executing the program below over figures "
            "from the source passages. Use it as the result of the calculation and "
            "cite the sources of its input figures.\n"
            f"```python\n{pot_result.code}\n```"
        )
        return (system_prompt or FINANCIAL_RAG_SYSTEM_PROMPT) + pot_note

    async def query(
        self,
        query_text: str,
        tenant_id: Optional[str] = None,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        system_prompt: Optional[str] = None,
        generator: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Execute a full RAG query with QueryAnalyzer routing, guardrails, and audit.

        ``generator`` replaces the pipeline's own generator for this query only (answer and
        Program-of-Thought), e.g. one built with the caller's own API key.
        """
        early, state = await self._begin_query(
            query_text, tenant_id, top_k, filters, system_prompt, generator
        )
        if early is not None:
            return early

        async with async_trace_span("query_pipeline", state.trace_attributes()):
            await self._retrieve_and_compute(state)

            t1 = time.perf_counter()
            answer = None
            if state.generator and state.chunks:
                answer = await state.generator.generate(
                    query=state.effective_query,
                    context=state.chunks,
                    tenant_id=state.tenant_id,
                    system_prompt=self._generation_prompt(state),
                )
            return await self._finish_query(state, answer, time.perf_counter() - t1)

    async def retrieve(
        self,
        query_text: str,
        tenant_id: Optional[str] = None,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Retrieval only: ranked chunks with citations, no LLM call.

        Uses the same query analysis (injection check, metadata filters, rewrite)
        and retriever as :meth:`query`, but skips the semantic cache, quota,
        Program-of-Thought and generation.
        """
        tenant_id = tenant_id or self._config.multi_tenancy_config.default_tenant
        analysis = self._query_analyzer.analyze(query_text, tenant_id=tenant_id)
        if analysis.is_injection:
            return {
                "status": "error",
                "error": f"Query blocked: {analysis.injection_reason}",
                "tenant_id": tenant_id,
            }
        t0 = time.perf_counter()
        chunks: List[Any] = []
        if self._retriever:
            chunks = await self._retriever.retrieve(
                query=analysis.rewritten_query,
                top_k=top_k,
                filters={**(filters or {}), **analysis.metadata_filters},
                tenant_id=tenant_id,
            )
        return {
            "status": "success",
            "query": query_text,
            "tenant_id": tenant_id,
            "chunks": [
                {
                    "text": c.text,
                    "document": c.source_document,
                    "page": c.page_number,
                    "chunk_id": c.chunk_id,
                    "score": c.score,
                    # "text", "table", or "graph" for an image or chart description.
                    "kind": (c.metadata or {}).get("chunk_type", "text"),
                }
                for c in chunks
            ],
            "metrics": {"retrieval_latency_s": round(time.perf_counter() - t0, 4)},
        }

    async def query_stream(
        self,
        query_text: str,
        tenant_id: Optional[str] = None,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        system_prompt: Optional[str] = None,
        generator: Optional[Any] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        """Same pipeline as :meth:`query`, but yields the answer as it is generated.

        Events, in order:

        * ``{"event": "sources", "sources": [...], "analysis": {...}}`` once
          retrieval (and Program-of-Thought, if used) has finished;
        * ``{"event": "token", "text": "..."}`` for each piece of the answer;
        * ``{"event": "done", "result": {...}}`` with the same payload
          :meth:`query` returns (guardrails, metrics, sources, ...).

        Guardrails need the complete answer, so they run after the last token:
        streamed text is unvalidated until the ``done`` event reports
        ``result["guardrails"]``. Early exits (quota, blocked query) and
        semantic-cache hits produce a single ``done`` event. ``generator`` is as in :meth:`query`.
        """
        early, state = await self._begin_query(
            query_text, tenant_id, top_k, filters, system_prompt, generator
        )
        if early is not None:
            yield {"event": "done", "result": _public_payload(early)}
            return

        async with async_trace_span("query_pipeline", state.trace_attributes()):
            await self._retrieve_and_compute(state)
            yield {
                "event": "sources",
                "sources": _source_entries(state.chunks),
                "analysis": state.analysis_summary(),
            }

            t1 = time.perf_counter()
            answer = None
            if state.generator and state.chunks:
                async for item in state.generator.generate_stream(
                    query=state.effective_query,
                    context=state.chunks,
                    tenant_id=state.tenant_id,
                    system_prompt=self._generation_prompt(state),
                ):
                    if isinstance(item, GeneratedAnswer):
                        answer = item
                    elif item:
                        yield {"event": "token", "text": item}
            payload = await self._finish_query(state, answer, time.perf_counter() - t1)
            yield {"event": "done", "result": _public_payload(payload)}

    # ── Query stages shared by query() and query_stream() ────────────────────

    async def _begin_query(
        self,
        query_text: str,
        tenant_id: Optional[str],
        top_k: int,
        filters: Optional[Dict[str, Any]],
        system_prompt: Optional[str],
        generator: Optional[Any] = None,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[_QueryState]]:
        """Quota, analysis and semantic cache. Returns (early payload, None) or (None, state)."""
        tenant_id = tenant_id or self._config.multi_tenancy_config.default_tenant
        start = time.perf_counter()

        # Quota check
        if not self._cost_tracker.check_quota(
            tenant_id, self._config.multi_tenancy_config.default_tokens_per_month
        ):
            return {
                "status": "error",
                "error": "Monthly token quota exceeded",
                "tenant_id": tenant_id,
            }, None

        # Query analysis — intent, filters, injection, rewrite
        analysis = self._query_analyzer.analyze(query_text, tenant_id=tenant_id)
        if analysis.is_injection:
            return {
                "status": "error",
                "error": f"Query blocked: {analysis.injection_reason}",
                "tenant_id": tenant_id,
            }, None

        state = _QueryState(
            query_text=query_text,
            tenant_id=tenant_id,
            start=start,
            analysis=analysis,
            # Merge analysis-derived filters with caller-supplied filters
            effective_filters={**(filters or {}), **analysis.metadata_filters},
            effective_top_k=max(top_k, analysis.suggested_top_k),
            effective_query=analysis.rewritten_query,
            system_prompt=system_prompt,
            generator=generator or self._generator,
        )

        # Semantic cache check — skip retrieval + generation entirely on a hit.
        # Only attempted for simple/non-PoT queries: numeric/agentic queries
        # have answers that depend on the exact retrieved figures, which is
        # already guaranteed fresh by retrieval, so we don't risk serving a
        # stale calculated value from a semantically-similar but distinct query.
        if self._semantic_cache and self._embedder and not analysis.use_pot:
            try:
                state.query_embedding = await self._embedder.embed_query(state.effective_query)
                cache_result = await self._semantic_cache.get(
                    state.query_embedding, tenant_id=tenant_id
                )
                if cache_result.hit and cache_result.answer_payload:
                    record_cache_hit("semantic", tenant_id=tenant_id)
                    logger.info(
                        "semantic_cache_served",
                        tenant_id=tenant_id,
                        similarity=round(cache_result.similarity, 4),
                    )
                    payload = dict(cache_result.answer_payload)
                    payload["query"] = query_text
                    payload["cache"] = {
                        "hit": True,
                        "matched_query": cache_result.matched_query,
                        "similarity": round(cache_result.similarity, 4),
                    }
                    return payload, None
            except Exception as exc:
                logger.warning("semantic_cache_check_failed", error=str(exc))
                state.query_embedding = None

        return None, state

    async def _retrieve_and_compute(self, state: _QueryState) -> None:
        """Retrieval, then Program-of-Thought for numeric queries."""
        t0 = time.perf_counter()
        if self._retriever:
            state.chunks = await self._retriever.retrieve(
                query=state.effective_query,
                top_k=state.effective_top_k,
                filters=state.effective_filters,
                tenant_id=state.tenant_id,
            )
        state.retrieval_latency_s = time.perf_counter() - t0

        if state.analysis.use_pot and state.chunks and state.generator:
            state.pot_result = await self._run_program_of_thought(
                state.effective_query, state.chunks, state.tenant_id, state.generator
            )

    def _generation_prompt(self, state: _QueryState) -> Optional[str]:
        """System prompt for the answer: the caller's, plus the PoT result if any."""
        if state.pot_result and state.pot_result.success:
            return self._with_pot_note(state.system_prompt, state.pot_result)
        return state.system_prompt

    async def _finish_query(
        self, state: _QueryState, answer: Optional[GeneratedAnswer], generation_latency_s: float
    ) -> Dict[str, Any]:
        """Guardrails, audit, metrics, response payload and semantic-cache write."""
        tenant_id, chunks, pot_result = state.tenant_id, state.chunks, state.pot_result
        retrieval_latency_s = state.retrieval_latency_s
        total_latency_s = time.perf_counter() - state.start

        # Guardrails
        guardrail_results: Dict[str, Any] = {}
        if answer and self._config.security_config.enable_guardrails:
            guardrail_results = self._guardrails.run_all_checks(
                query=state.query_text,
                answer=answer.answer,
                context_chunks=[c.text for c in chunks],
            )

        # Audit
        if answer:
            self._audit.log_query(
                tenant_id=tenant_id,
                query_hash=_sha256(state.query_text),
                answer_hash=_sha256(answer.answer),
                sources_cited=[c.source_document for c in answer.citations],
                model=answer.model_used,
                latency_ms=total_latency_s * 1000,
                cost_usd=answer.estimated_cost_usd,
                guardrail_passed=guardrail_results.get("overall_passed", True),
            )

        record_query(
            tenant_id=tenant_id,
            query_mode=self._config.query_mode,
            status="success",
            total_latency_s=total_latency_s,
            retrieval_latency_s=retrieval_latency_s,
            generation_latency_s=generation_latency_s,
            cost_usd=answer.estimated_cost_usd if answer else 0.0,
            model=answer.model_used if answer else "none",
            prompt_tokens=answer.prompt_tokens if answer else 0,
            completion_tokens=answer.completion_tokens if answer else 0,
            num_chunks=len(chunks),
        )

        response_payload = {
            "status": "success",
            "tenant_id": tenant_id,
            "query": state.query_text,
            "analysis": state.analysis_summary(),
            "answer": answer.answer if answer else None,
            "answer_obj": answer,
            "pot_result": (
                {"result": pot_result.result, "code": pot_result.code}
                if pot_result and pot_result.success
                else None
            ),
            "sources": _source_entries(chunks),
            "guardrails": guardrail_results,
            "metrics": {
                "total_latency_ms": round(total_latency_s * 1000, 1),
                "retrieval_latency_ms": round(retrieval_latency_s * 1000, 1),
                "generation_latency_ms": round(generation_latency_s * 1000, 1),
                "cost_usd": answer.estimated_cost_usd if answer else 0.0,
                "num_chunks": len(chunks),
            },
        }

        # Populate semantic cache for future similar queries. Only cache
        # clean successful answers that passed guardrails — never cache
        # a guardrail-flagged or empty answer, since a future "similar"
        # query would then silently inherit the same problem.
        if (
            self._semantic_cache
            and state.query_embedding
            and answer
            and guardrail_results.get("overall_passed", True)
        ):
            try:
                await self._semantic_cache.set(
                    query_text=state.effective_query,
                    query_embedding=state.query_embedding,
                    answer_payload=_public_payload(response_payload),
                    tenant_id=tenant_id,
                )
            except Exception as exc:
                logger.warning("semantic_cache_store_failed", error=str(exc))

        return response_payload

    # ── DOCUMENT MANAGEMENT ───────────────────────────────────────────────────

    async def list_documents(self, tenant_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Every document registered for a tenant, with its ID and status."""
        tenant_id = tenant_id or self._config.multi_tenancy_config.default_tenant
        return [
            {
                "document_id": d.document_id,
                "filename": d.filename,
                "status": d.status,
                "ingest_timestamp": d.ingest_timestamp,
                "page_count": d.page_count,
            }
            for d in self._version_manager.get_all_docs(tenant_id)
        ]

    async def delete_document(
        self, document_id: str, tenant_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Hard-delete one document of a tenant from every store that holds it.

        Steps: vector store, keyword index, knowledge graph, the tenant's cached
        answers (they may quote the document), cached embeddings of its chunks.
        Status goes ``deleting`` -> ``deleted``, or ``deletion_incomplete`` with the
        failed steps if any step raised; a retry runs every step again (each is a
        no-op once done). The registry record and the audit log entry remain; they
        hold the document ID and file name, no document text.
        """
        tenant_id = tenant_id or self._config.multi_tenancy_config.default_tenant
        registry = self._version_manager
        record = registry.get(document_id, tenant_id)
        if record is None:
            # Unregistered (e.g. a lost registry): still remove whatever matches.
            registry.register(document_id, "", tenant_id)
            record = registry.get(document_id, tenant_id)
            unregistered = True
        else:
            unregistered = False
        pending = set(record.pending_text_hashes)
        registry.set_status(document_id, tenant_id, "deleting")

        failed: List[str] = []
        removed_anything = False

        async def step(name: str, action) -> Any:
            nonlocal removed_anything
            try:
                result = await action()
            except Exception as exc:
                failed.append(name)
                logger.error(
                    "document_delete_step_failed",
                    step=name,
                    document_id=document_id,
                    tenant_id=tenant_id,
                    error_type=type(exc).__name__,
                )
                return None
            if result:
                removed_anything = True
            return result

        if self._vector_store is not None:
            texts = await step(
                "vector_store",
                lambda: self._vector_store.delete_document(document_id, tenant_id=tenant_id),
            )
            if texts:
                pending |= {hashlib.sha256(t.encode()).hexdigest() for t in texts}
                # Saved before the cache step, so a retry can still find the vectors.
                registry.set_status(
                    document_id, tenant_id, "deleting", pending_text_hashes=sorted(pending)
                )
        if self._bm25_index is not None:
            await step(
                "keyword_index",
                lambda: asyncio.to_thread(self._bm25_index.remove_document, document_id, tenant_id),
            )
        if self._graph_store is not None:
            await step(
                "knowledge_graph",
                lambda: asyncio.to_thread(
                    self._graph_store.remove_document, document_id, tenant_id
                ),
            )
        if self._semantic_cache:
            await step("answer_cache", lambda: self._semantic_cache.purge_tenant(tenant_id))
        if self._embedder is not None and pending:
            done = await step("embedding_cache", lambda: _forget(self._embedder, pending))
            if done:
                pending = set()

        if unregistered and not removed_anything and not failed:
            registry.forget(document_id, tenant_id)
            return {"status": "not_found", "document_id": document_id}
        if failed:
            registry.set_status(
                document_id,
                tenant_id,
                "deletion_incomplete",
                failed_steps=failed,
                pending_text_hashes=sorted(pending),
            )
            return {
                "status": "deletion_incomplete",
                "document_id": document_id,
                "failed_steps": failed,
            }
        registry.set_status(document_id, tenant_id, "deleted", pending_text_hashes=[])
        self._audit.log_deletion(tenant_id, document_id, reason="user_request")
        return {"status": "deleted", "document_id": document_id}

    # ── HEALTH ────────────────────────────────────────────────────────────────

    async def health_check(self) -> Dict[str, Any]:
        """Return component health for K8s liveness/readiness probes."""
        checks: Dict[str, str] = {}
        for name, component in [
            ("parser", self._parser),
            ("vision", self._vision),
            ("vector_store", self._vector_store),
            ("retriever", self._retriever),
            ("generator", self._generator),
        ]:
            if component is None:
                checks[name] = "not_configured"
            elif hasattr(component, "health_check"):
                try:
                    await component.health_check()
                    checks[name] = "ok"
                except Exception as exc:
                    checks[name] = f"error: {str(exc)[:80]}"
            else:
                checks[name] = "ok"
        all_ok = all(v in ("ok", "not_configured") for v in checks.values())
        return {"status": "healthy" if all_ok else "degraded", "components": checks}


async def create_pipeline(**kwargs) -> RAGPipeline:
    return await RAGPipeline.create(**kwargs)
