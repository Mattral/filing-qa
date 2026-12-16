"""Space logic on top of the filing_qa package (no Gradio imports, so it is testable).

- Each browser session gets its own tenant, derived on the server from Gradio's session
  hash, so visitors never see each other's documents or cached answers.
- Embeddings run in the Space (BAAI/bge-small-en-v1.5), so search works without signing in.
- Answers and chart descriptions run on Hugging Face Inference Providers with the signed-in
  visitor's own token (HF_TOKEN_SOURCE=request). The Space has no token of its own to fall
  back to.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

# Settings for the package; a Space variable with the same name overrides each one.
_SPACE_DEFAULTS = {
    "FILING_QA_PROFILE": "hf",
    "HF_TOKEN_SOURCE": "request",
    "VECTOR_STORE_CONFIG__PROVIDER": "memory",
    "VECTOR_STORE_CONFIG__EMBEDDING_PROVIDER": "local",
    "VISION_CONFIG__ENABLED": "true",  # built once; used only when a visitor asks for it
    "CACHE_CONFIG__BACKEND": "memory",
    "DOC_REGISTRY_PATH": "/tmp/filing-qa/registry.json",
    "SECURITY_CONFIG__AUDIT_LOG_PATH": "/tmp/filing-qa/audit",
    "LOGGING_CONFIG__LEVEL": "WARNING",
}
for _key, _value in _SPACE_DEFAULTS.items():
    os.environ.setdefault(_key, _value)

MAX_FILE_MB = 25
MAX_PAGES = 80
TOP_K = 5


class VisitorError(Exception):
    """A problem to show the visitor as is (no internal details)."""


@dataclass
class Source:
    document: str
    page: Optional[int]
    score: float
    text: str


@dataclass
class IngestOutcome:
    filename: str
    pages: int
    chunks: int
    charts_described: bool
    already_indexed: bool = False


@dataclass
class Answer:
    question: str
    answer: Optional[str]  # None when the visitor is not signed in
    sources: List[Source] = field(default_factory=list)
    model: str = ""
    latency_ms: float = 0.0
    grounded: Optional[bool] = None
    ungrounded_numbers: List[str] = field(default_factory=list)


def tenant_for_session(session_hash: str) -> str:
    """A tenant id the visitor cannot choose: derived from the server-side session hash."""
    if not session_hash:
        raise VisitorError("Your session could not be identified. Reload the page.")
    return "space-" + hashlib.sha256(session_hash.encode()).hexdigest()[:20]


_pipeline = None
_pipeline_lock = asyncio.Lock()


async def get_pipeline():
    """One pipeline per Space process, built on first use."""
    global _pipeline
    async with _pipeline_lock:
        if _pipeline is None:
            from filing_qa.pipeline import RAGPipeline

            _pipeline = await RAGPipeline.create()
    return _pipeline


def check_pdf(path: str) -> int:
    """Size and page limits before any work is done; returns the page count."""
    from pypdf import PdfReader

    file = Path(path)
    if file.suffix.lower() != ".pdf":
        raise VisitorError("Please upload a PDF file.")
    size_mb = file.stat().st_size / 1_000_000
    if size_mb > MAX_FILE_MB:
        raise VisitorError(f"The file is {size_mb:.0f} MB; the limit here is {MAX_FILE_MB} MB.")
    try:
        pages = len(PdfReader(str(file)).pages)
    except Exception as exc:
        raise VisitorError("This PDF could not be read.") from exc
    if pages > MAX_PAGES:
        raise VisitorError(
            f"The PDF has {pages} pages; the limit here is {MAX_PAGES}. "
            "Run filing-qa on your own machine for longer filings."
        )
    return pages


async def ingest(
    path: str, session_hash: str, token: Optional[str], describe_charts: bool
) -> IngestOutcome:
    """Index a PDF for this session. Chart descriptions need the visitor's token."""
    from filing_qa.utils.credentials import use_hf_token

    tenant = tenant_for_session(session_hash)
    pages = check_pdf(path)
    if describe_charts and not token:
        raise VisitorError("Sign in with Hugging Face to describe charts, or untick that option.")
    pipeline = await get_pipeline()

    async def run() -> Dict[str, Any]:
        return await pipeline.ingest([path], tenant_id=tenant, process_vision=describe_charts)

    if describe_charts:
        with use_hf_token(token):
            result = await run()
    else:
        result = await run()
    if result.get("status") not in (None, "success"):
        raise VisitorError("The document could not be indexed.")
    return IngestOutcome(
        filename=Path(path).name,
        pages=pages,
        chunks=int(result.get("num_chunks") or 0),
        charts_described=describe_charts,
        already_indexed=bool(result.get("skipped")) and not result.get("num_files"),
    )


def _sources_from_chunks(chunks: List[Dict[str, Any]]) -> List[Source]:
    return [
        Source(
            document=c.get("document", ""),
            page=c.get("page"),
            score=float(c.get("score") or 0.0),
            text=c.get("text") or c.get("text_preview") or "",
        )
        for c in chunks
    ]


async def ask(question: str, session_hash: str, token: Optional[str]) -> Answer:
    """Signed in: a cited answer. Not signed in: the passages search found."""
    from filing_qa.utils.credentials import use_hf_token

    question = (question or "").strip()
    if not question:
        raise VisitorError("Type a question first.")
    tenant = tenant_for_session(session_hash)
    pipeline = await get_pipeline()

    if not token:
        found = await pipeline.retrieve(question, tenant_id=tenant, top_k=TOP_K)
        if found.get("status") != "success":
            raise VisitorError(found.get("error") or "The search failed.")
        return Answer(question=question, answer=None, sources=_sources_from_chunks(found["chunks"]))

    with use_hf_token(token):
        result = await pipeline.query(question, tenant_id=tenant, top_k=TOP_K)
    if result.get("status") != "success":
        raise VisitorError(result.get("error") or "The question could not be answered.")
    answer_obj = result.get("answer_obj")
    chunks = (
        [
            {"document": c.source_document, "page": c.page_number, "score": c.score, "text": c.text}
            for c in answer_obj.citations
        ]
        if answer_obj is not None and answer_obj.citations
        else result.get("sources", [])
    )
    guard = result.get("guardrails") or {}
    return Answer(
        question=question,
        answer=result.get("answer") or "No answer was generated: nothing relevant was found.",
        sources=_sources_from_chunks(chunks),
        model=getattr(answer_obj, "model_used", "") or "",
        latency_ms=float((result.get("metrics") or {}).get("total_latency_ms") or 0.0),
        grounded=guard.get("numeric_grounding_passed"),
        ungrounded_numbers=[str(n) for n in guard.get("ungrounded_numbers") or []],
    )


def friendly_error(exc: Exception) -> str:
    """What to tell the visitor; never internal exception text."""
    from filing_qa.utils.exceptions import RAGError

    if isinstance(exc, VisitorError):
        return str(exc)
    if isinstance(exc, RAGError) and exc.code in (
        "QUOTA_EXCEEDED",
        "AUTHENTICATION_ERROR",
        "AUTHORIZATION_ERROR",
    ):
        return exc.message  # written for users: credits, token, permission
    return "Something went wrong on our side. Please try again."
