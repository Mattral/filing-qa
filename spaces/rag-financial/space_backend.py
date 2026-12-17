"""Space logic on top of the filing_qa package (no Gradio imports, so it is testable).

- Each browser session gets its own tenant, derived on the server from Gradio's session
  hash, so visitors never see each other's documents or cached answers.
- Embeddings run in the Space (BAAI/bge-small-en-v1.5), so search works without signing in.
- Written answers use the visitor's own account, never the Space's: either their own OpenAI
  or Gemini API key (used for that question only, never stored), or Hugging Face Inference
  Providers with their sign-in token (HF_TOKEN_SOURCE=request). Chart descriptions need the
  sign-in. The Space has no key or token of its own to fall back to.
- No visitor leaves with only an error: without a written answer (no key, no sign-in, or the
  model call failed) they get the passages search found and the sentences from them that best
  match the question, quoted as they are.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Settings for the package; a Space variable with the same name overrides each one.
_SPACE_DEFAULTS = {
    "FILING_QA_PROFILE": "hf",
    "HF_TOKEN_SOURCE": "request",
    "VECTOR_STORE_CONFIG__PROVIDER": "memory",
    "VECTOR_STORE_CONFIG__EMBEDDING_PROVIDER": "local",
    # No describer of the Space's own; charts are read only with a visitor's key.
    "VISION_CONFIG__ENABLED": "false",
    "VISION_CONFIG__PAGE_IMAGES": "true",
    "VISION_CONFIG__MAX_PAGES": "20",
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
# Visitor-key providers and their default models. A Space variable (SPACE_OPENAI_MODEL,
# SPACE_GEMINI_MODEL) overrides a default, and the visitor can name another model. OpenAI
# uses the package's config default. Gemini uses Google's alias for its current Flash model:
# fixed Gemini model ids are retired within months (gemini-2.5-flash already returns 404).
KEY_PROVIDERS = {"openai": "OpenAI", "gemini": "Gemini"}
KEY_MODEL_DEFAULTS = {"openai": None, "gemini": "gemini-flash-latest"}
MAX_KEY_CHARS = 300
_MODEL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,99}$")

logger = logging.getLogger(__name__)


# Sessions with at least one indexed filing (in memory, like the index itself).
_INDEXED_TENANTS: set = set()


class VisitorError(Exception):
    """A problem to show the visitor as is (no internal details)."""


@dataclass
class Source:
    document: str
    page: Optional[int]
    score: float
    text: str
    kind: str = "text"  # "graph" for a chart or image description


@dataclass
class IngestOutcome:
    filename: str
    pages: int
    chunks: int
    already_indexed: bool = False
    # Set when charts were requested: pages sent to the vision model, and described.
    chart_pages: Optional[int] = None
    charts_described: int = 0


@dataclass
class Quote:
    """A sentence copied from a passage, as is."""

    text: str
    document: str
    page: Optional[int]


@dataclass
class Trace:
    """How one answer was made, from the pipeline's own result (nothing made up here)."""

    intent: str = ""
    complexity: str = ""
    search_query: str = ""  # the question as searched, if the pipeline rewrote it
    filters: Dict[str, Any] = field(default_factory=dict)
    passages: int = 0
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    calculation: Optional[str] = None  # exact result of the Program-of-Thought step
    program: Optional[str] = None  # the model-written program it ran (shown, never run here)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached: bool = False
    # Set when no model wrote the answer: why, in the visitor's words.
    no_model_reason: Optional[str] = None


@dataclass
class Answer:
    question: str
    answer: Optional[str]  # None: no written answer (see notice)
    sources: List[Source] = field(default_factory=list)
    model: str = ""
    latency_ms: float = 0.0
    grounded: Optional[bool] = None
    ungrounded_numbers: List[str] = field(default_factory=list)
    # Without a written answer: the best-matching sentences, and why there is no answer
    # (None: the visitor has not signed in or added a key).
    quotes: List[Quote] = field(default_factory=list)
    notice: Optional[str] = None
    billed_to: str = ""  # whose account paid for the answer, for the visitor's information
    trace: Optional[Trace] = None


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


def max_chart_pages() -> int:
    """Most pages sent to the vision model per upload (VISION_CONFIG__MAX_PAGES)."""
    from filing_qa.config import get_config

    return get_config().vision_config.max_pages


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
    path: str,
    session_hash: str,
    provider: str = "",
    api_key: str = "",
    model: str = "",
    read_charts: bool = False,
) -> IngestOutcome:
    """Index a PDF for this session. Only reading charts calls a model, on the visitor's key."""
    tenant = tenant_for_session(session_hash)
    pages = check_pdf(path)
    describer = None
    if read_charts:
        if not (api_key or "").strip():
            raise VisitorError(
                "To read charts and tables, add your own OpenAI or Gemini key above, "
                "or untick that option."
            )
        describer = key_vision(provider, api_key, model)
    pipeline = await get_pipeline()
    result = await pipeline.ingest(
        [path],
        tenant_id=tenant,
        process_vision=read_charts,
        vision_describer=describer,
        # Reading charts adds to a filing indexed earlier without them.
        skip_unchanged=not read_charts,
    )
    if read_charts:
        logger.warning(
            "charts: %s %s/%s",
            KEY_PROVIDERS.get(provider, "?"),
            result.get("num_image_descriptions"),
            result.get("num_images"),
        )
    if result.get("status") not in (None, "success"):
        raise VisitorError("The document could not be indexed.")
    _INDEXED_TENANTS.add(tenant)
    return IngestOutcome(
        filename=Path(path).name,
        pages=pages,
        chunks=int(result.get("num_chunks") or 0),
        already_indexed=bool(result.get("skipped")) and not result.get("num_files"),
        chart_pages=int(result.get("num_images") or 0) if read_charts else None,
        charts_described=int(result.get("num_image_descriptions") or 0),
    )


def _sources_from_chunks(chunks: List[Dict[str, Any]]) -> List[Source]:
    return [
        Source(
            document=c.get("document", ""),
            page=c.get("page"),
            score=float(c.get("score") or 0.0),
            text=c.get("text") or c.get("text_preview") or "",
            kind=c.get("kind") or "text",
        )
        for c in chunks
    ]


_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "did",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "per",
        "that",
        "the",
        "their",
        "there",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "which",
        "who",
        "why",
        "with",
        "during",
        "over",
        "compared",
        "versus",
        "vs",
        "total",
    }
)


def _terms(text: str) -> set:
    return {
        word.rstrip("s")
        for word in re.findall(r"[a-z0-9]+", text.lower())
        if len(word) > 2 and word not in _STOPWORDS
    }


def best_quotes(question: str, sources: List[Source], limit: int = 2) -> List[Quote]:
    """Sentences from the top passages that share the most words with the question.

    No model: the sentences are copied as they are, so they cannot invent anything. Sentences
    with figures rank a little higher, since most questions here ask for a number. A further
    sentence is shown only if it matches nearly as well as the best one.
    """
    wanted = _terms(question)
    if not wanted:
        return []
    scored = []
    for rank, source in enumerate(sources[:3]):
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", source.text):
            sentence = sentence.strip()
            if not 20 <= len(sentence) <= 400:
                continue
            overlap = len(wanted & _terms(sentence))
            if overlap:
                bonus = 0.5 if re.search(r"\d", sentence) else 0.0
                scored.append((overlap + bonus - 0.1 * rank, sentence, source))
    scored.sort(key=lambda item: -item[0])
    quotes: List[Quote] = []
    for score, sentence, source in scored:
        if score < 0.6 * scored[0][0]:
            break
        if all(sentence != q.text for q in quotes):
            quotes.append(Quote(text=sentence, document=source.document, page=source.page))
        if len(quotes) == limit:
            break
    return quotes


def grounded_if_figures(answer: str, grounded: Optional[bool]) -> Optional[bool]:
    """The number check's result, or None when the answer states no figures to check."""
    return grounded if re.search(r"\d", answer) else None


def key_model(provider: str, requested: str = "") -> Optional[str]:
    """The model for a visitor key: theirs if given, else the Space's default for provider."""
    requested = (requested or "").strip()
    if requested:
        if not _MODEL_NAME.match(requested):
            raise VisitorError("That model name does not look right, e.g. gemini-flash-latest.")
        return requested
    return os.environ.get(f"SPACE_{provider.upper()}_MODEL") or KEY_MODEL_DEFAULTS.get(provider)


def _visitor_key(provider: str, api_key: str) -> Tuple[str, str]:
    """The visitor's provider and key, checked; raises VisitorError."""
    key = (api_key or "").strip()
    if len(key) > MAX_KEY_CHARS or any(ch.isspace() for ch in key):
        raise VisitorError("That API key does not look right. Paste the key on its own.")
    provider = (provider or "").strip().lower()
    if provider not in KEY_PROVIDERS:
        raise VisitorError("Choose OpenAI or Gemini for your API key.")
    return provider, key


def key_vision(provider: str, api_key: str, model: str = ""):
    """A vision describer that bills this visitor's own key, for one upload."""
    from filing_qa.components.vision import OpenAIVisionDescriber
    from filing_qa.components.vision.gemini_adapter import GeminiVisionDescriber
    from filing_qa.config import LLMConfig, VisionConfig

    provider, key = _visitor_key(provider, api_key)
    model = key_model(provider, model)
    if provider == "gemini":
        return GeminiVisionDescriber(model=model, api_key=key)
    # OpenAI's own endpoint (not the Space's), one model, no fallback model.
    cfg = VisionConfig(model=model or LLMConfig().model, base_url=None, fallback_model=None)
    return OpenAIVisionDescriber(vision_config=cfg, api_key=key)


def key_generator(provider: str, api_key: str, model: str = ""):
    """A generator that bills this visitor's own key, for one question."""
    from filing_qa.components.generator import GeminiGenerator, OpenAIGenerator
    from filing_qa.config import LLMConfig

    provider, key = _visitor_key(provider, api_key)
    model = key_model(provider, model)
    # Fresh settings, not the Space's own: the default endpoint of each provider, one model,
    # no fallback model (each retry would be billed to the visitor).
    cfg = LLMConfig(
        provider=provider,
        fallback_model=None,
        enable_model_routing=False,
        **({"model": model} if model else {}),
    )
    if provider == "openai":
        return OpenAIGenerator(llm_config=cfg, api_key=key)
    return GeminiGenerator(llm_config=cfg, api_key=key)


async def _without_answer(
    pipeline, question: str, tenant: str, notice: Optional[str] = None
) -> Answer:
    """Search results, the best-matching sentences and a trace; no model call."""
    found = await pipeline.retrieve(question, tenant_id=tenant, top_k=TOP_K)
    if found.get("status") != "success":
        raise VisitorError(found.get("error") or "The search failed.")
    sources = _sources_from_chunks(found["chunks"])
    metrics = found.get("metrics") or {}
    return Answer(
        question=question,
        answer=None,
        sources=sources,
        quotes=best_quotes(question, sources),
        notice=notice,
        trace=Trace(
            passages=len(sources),
            retrieval_ms=float(metrics.get("retrieval_latency_s") or 0.0) * 1000,
            no_model_reason=notice or "You have not signed in or added an API key.",
        ),
    )


async def ask(
    question: str,
    session_hash: str,
    token: Optional[str],
    provider: str = "",
    api_key: str = "",
    model: str = "",
) -> Answer:
    """A cited answer billed to the visitor's key or sign-in; otherwise what search found.

    A visitor's own API key takes precedence over their sign-in. If the model call fails
    (no credits, bad key, provider down), the visitor still gets the search results and the
    best-matching sentences, with a note saying why there is no written answer.
    """
    from filing_qa.utils.credentials import use_hf_token

    question = (question or "").strip()
    if not question:
        raise VisitorError("Type a question first.")
    tenant = tenant_for_session(session_hash)
    pipeline = await get_pipeline()

    generator = key_generator(provider, api_key, model) if (api_key or "").strip() else None
    label = KEY_PROVIDERS.get((provider or "").strip().lower(), "") if generator else "Hugging Face"
    if tenant not in _INDEXED_TENANTS:
        # Nothing to search: say so, and call no model.
        raise VisitorError(
            "Add a filing first: index a PDF in step 1, or use the sample report. "
            "If you just pressed Index filing, wait for the line under the buttons."
        )
    if generator is None and not token:
        return await _without_answer(pipeline, question, tenant)

    try:
        if generator is not None:
            result = await pipeline.query(
                question, tenant_id=tenant, top_k=TOP_K, generator=generator
            )
            billed_to = f"your {label} key"
        else:
            with use_hf_token(token):
                result = await pipeline.query(question, tenant_id=tenant, top_k=TOP_K)
            billed_to = "your Hugging Face account"
    except VisitorError:
        raise
    except Exception as exc:
        # Only the type and status are logged: some HTTP error messages carry request details.
        status = getattr(getattr(exc, "response", None), "status_code", None)
        logger.warning("answer_failed: %s %s %s", label, type(exc).__name__, status or "")
        used_model = getattr(generator, "name", "").split("/", 1)[-1] if generator else ""
        notice = model_failure(exc, label, used_model)
        return await _without_answer(pipeline, question, tenant, notice=notice)

    if result.get("status") != "success":
        raise VisitorError(result.get("error") or "The question could not be answered.")
    answer_obj = result.get("answer_obj")
    chunks = (
        [
            {
                "document": c.source_document,
                "page": c.page_number,
                "score": c.score,
                "text": c.text,
                "kind": (c.metadata or {}).get("chunk_type", "text"),
            }
            for c in answer_obj.citations
        ]
        if answer_obj is not None and answer_obj.citations
        else result.get("sources", [])
    )
    guard = result.get("guardrails") or {}
    if not result.get("answer"):
        billed_to = ""  # no passages matched, so no model was called
    return Answer(
        trace=_trace(result, question),
        question=question,
        answer=result.get("answer") or "No answer was generated: nothing relevant was found.",
        sources=_sources_from_chunks(chunks),
        model=getattr(answer_obj, "model_used", "") or "",
        latency_ms=float((result.get("metrics") or {}).get("total_latency_ms") or 0.0),
        grounded=grounded_if_figures(
            result.get("answer") or "", guard.get("numeric_grounding_passed")
        ),
        ungrounded_numbers=[str(n) for n in guard.get("ungrounded_numbers") or []],
        billed_to=billed_to,
    )


def _format_result(value: Any) -> Optional[str]:
    """12345.678 -> "12,345.678"; up to 4 decimals, no trailing zeros."""
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        text = f"{value:,.4f}".rstrip("0").rstrip(".")
        return text or "0"
    return str(value)


def _trace(result: Dict[str, Any], question: str) -> Trace:
    analysis = result.get("analysis") or {}
    metrics = result.get("metrics") or {}
    pot = result.get("pot_result") or {}
    answer_obj = result.get("answer_obj")
    rewritten = str(analysis.get("rewritten_query") or "")
    calculation = pot.get("result")
    return Trace(
        intent=str(analysis.get("intent") or "").replace("_", " "),
        complexity=str(analysis.get("complexity") or "").replace("_", " "),
        search_query=rewritten if rewritten and rewritten.strip() != question.strip() else "",
        filters=dict(analysis.get("filters_applied") or {}),
        passages=int(metrics.get("num_chunks") or len(result.get("sources") or [])),
        retrieval_ms=float(metrics.get("retrieval_latency_ms") or 0.0),
        generation_ms=float(metrics.get("generation_latency_ms") or 0.0),
        calculation=_format_result(calculation),
        program=pot.get("code") or None,
        prompt_tokens=int(getattr(answer_obj, "prompt_tokens", 0) or 0),
        completion_tokens=int(getattr(answer_obj, "completion_tokens", 0) or 0),
        cached=bool((result.get("cache") or {}).get("hit")),
    )


def _provider_status(response: Any) -> str:
    """Google's or OpenAI's short error status (e.g. INVALID_ARGUMENT), if well-formed."""
    try:
        error = response.json().get("error") or {}
    except Exception:
        return ""
    status = str(error.get("status") or error.get("code") or "")
    return status if re.fullmatch(r"[A-Za-z_]{1,40}", status) else ""


def model_failure(exc: Exception, provider: str = "", model: str = "") -> str:
    """Why there is no written answer, for the visitor; never internal exception text."""
    import httpx

    from filing_qa.utils.exceptions import RAGError

    if isinstance(exc, RAGError) and exc.code in (
        "QUOTA_EXCEEDED",
        "AUTHENTICATION_ERROR",
        "AUTHORIZATION_ERROR",
    ):
        return exc.message  # written for users: credits, key, permission
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        who = provider or "The model service"
        if code == 404 and model:
            return (
                f"{who} has no model named {model} for this key (HTTP 404). Enter a current "
                "model name under the API key."
            )
        status = _provider_status(exc.response)
        return f"{who} returned an error (HTTP {code}{', ' + status if status else ''})."
    if isinstance(exc, httpx.TransportError):
        return f"{provider or 'The model service'} could not be reached. Try again in a minute."
    return "The model service did not respond as expected, so there is no written answer."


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
