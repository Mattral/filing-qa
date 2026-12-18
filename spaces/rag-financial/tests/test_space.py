"""Tests for the Space: session isolation, escaping, limits and token handling.

The real filing_qa pipeline runs here with an in-memory store, a bag-of-words embedder and a
fake generator, so nothing is downloaded and no model is called.
"""

from __future__ import annotations

import hashlib
import math
import re
import sys
from pathlib import Path

import pytest

SPACE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(SPACE_DIR))

import space_backend as backend  # noqa: E402  (sets the package defaults first)
import space_render as render  # noqa: E402
from filing_qa.components.base import BaseEmbedder, BaseGenerator, GeneratedAnswer  # noqa: E402
from filing_qa.config import reset_config  # noqa: E402
from filing_qa.utils.credentials import request_hf_token  # noqa: E402

SAMPLE = str(SPACE_DIR / "examples" / "example_corp_quarterly_report.pdf")
VISITOR_TOKEN = "hf_visitor_token_for_tests"


class BagOfWordsEmbedder(BaseEmbedder):
    dim = 384

    @property
    def name(self) -> str:
        return "test/bag-of-words"

    @property
    def dimension(self) -> int:
        return self.dim

    async def embed(self, texts):
        return [self._vec(t) for t in texts]

    async def embed_query(self, query):
        return self._vec(query)

    def _vec(self, text):
        vec = [0.0] * self.dim
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            vec[int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


class RecordingGenerator(BaseGenerator):
    """Answers from the first chunk and records the token visible during the call."""

    def __init__(self):
        self.tokens_seen = []
        self.fail_with = None  # an exception to raise instead of answering

    @property
    def name(self) -> str:
        return "test/generator"

    async def generate(self, query, context, tenant_id=None, system_prompt=None):
        self.tokens_seen.append(request_hf_token())
        if self.fail_with is not None:
            raise self.fail_with
        return GeneratedAnswer(
            answer=f"Based on {context[0].source_document}.",
            citations=context,
            model_used="test-model",
        )

    async def generate_stream(self, *args, **kwargs):  # pragma: no cover - not used
        raise NotImplementedError


@pytest.fixture
async def pipeline(tmp_path, monkeypatch):
    from filing_qa.components.vector_store import InMemoryVectorStore
    from filing_qa.pipeline import RAGPipeline

    monkeypatch.setenv("DOC_REGISTRY_PATH", str(tmp_path / "registry.json"))
    monkeypatch.setenv("SECURITY_CONFIG__AUDIT_LOG_PATH", str(tmp_path / "audit"))
    monkeypatch.setenv("RERANKER_CONFIG__PROVIDER", "none")
    monkeypatch.setenv("VISION_CONFIG__ENABLED", "false")
    reset_config()
    generator = RecordingGenerator()
    built = await RAGPipeline.create(
        embedder=BagOfWordsEmbedder(), vector_store=InMemoryVectorStore(), generator=generator
    )
    monkeypatch.setattr(backend, "_pipeline", built)
    monkeypatch.setattr(backend, "_INDEXED_TENANTS", set())
    yield generator
    reset_config()


def _pdf(tmp_path, name, lines, pages=1):
    from pypdf import PdfWriter
    from pypdf.generic import ContentStream, DecodedStreamObject, NameObject

    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=612, height=792)
    page = writer.pages[0]
    font = {"/Type": "/Font", "/Subtype": "/Type1", "/BaseFont": "/Helvetica"}
    from pypdf.generic import DictionaryObject

    page[NameObject("/Resources")] = DictionaryObject(
        {
            NameObject("/Font"): DictionaryObject(
                {
                    NameObject("/F1"): DictionaryObject(
                        {NameObject(k): NameObject(v) for k, v in font.items()}
                    )
                }
            )
        }
    )
    ops = "BT /F1 12 Tf 72 720 Td " + " ".join(f"({line}) Tj 0 -16 Td" for line in lines) + " ET"
    stream = DecodedStreamObject()
    stream.set_data(ops.encode())
    page[NameObject("/Contents")] = writer._add_object(ContentStream(stream, writer))
    path = tmp_path / name
    with open(path, "wb") as f:
        writer.write(f)
    return str(path)


# ── Sessions are isolated ────────────────────────────────────────────────────


def test_tenant_is_derived_from_the_session_and_not_reversible():
    a, b = backend.tenant_for_session("session-a"), backend.tenant_for_session("session-b")
    assert a != b and a == backend.tenant_for_session("session-a")
    assert "session-a" not in a


def test_missing_session_is_refused():
    with pytest.raises(backend.VisitorError):
        backend.tenant_for_session("")


@pytest.mark.asyncio
async def test_one_visitors_document_is_invisible_to_another(pipeline, tmp_path):
    alice_pdf = _pdf(
        tmp_path, "alice_secret.pdf", ["Alice merger codename Bluebird closes in May."]
    )
    await backend.ingest(alice_pdf, "session-alice")
    await backend.ingest(SAMPLE, "session-bob")

    bob = await backend.ask("Bluebird merger codename", "session-bob", None)
    assert all(s.document != "alice_secret.pdf" for s in bob.sources)
    assert all("Bluebird" not in s.text for s in bob.sources)

    alice = await backend.ask("Bluebird merger codename", "session-alice", None)
    assert any("Bluebird" in s.text for s in alice.sources)


# ── Tokens ───────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_signed_out_gets_passages_and_no_model_call(pipeline):
    await backend.ingest(SAMPLE, "s1")
    result = await backend.ask("operating cash flow", "s1", None)
    assert result.answer is None
    assert result.sources and result.sources[0].page == 2
    assert pipeline.tokens_seen == []


@pytest.mark.asyncio
async def test_signed_in_answer_runs_with_the_visitors_token_only(pipeline):
    await backend.ingest(SAMPLE, "s1")
    result = await backend.ask("operating cash flow", "s1", VISITOR_TOKEN)
    assert result.answer == "Based on example_corp_quarterly_report.pdf."
    assert pipeline.tokens_seen == [VISITOR_TOKEN]
    assert request_hf_token() is None  # cleared after the request


# ── Visitor API keys ─────────────────────────────────────────────────────────

VISITOR_KEY = "sk-visitor-key-for-tests"
OPENAI_OK = {
    "choices": [{"message": {"content": "Operating cash flow was $3,308 million [1]."}}],
    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
}


@pytest.fixture
def provider_http(monkeypatch):
    """Mock the OpenAI and Gemini APIs; record each request. Nothing leaves the machine."""
    import httpx

    sent = []
    replies = []
    real_client = httpx.AsyncClient

    async def handler(request):
        sent.append(request)
        return replies.pop(0)

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *a, **k: real_client(*a, **k, transport=httpx.MockTransport(handler)),
    )
    return sent, replies


@pytest.mark.asyncio
async def test_visitor_key_answers_with_that_key_only(pipeline, provider_http):
    import httpx

    sent, replies = provider_http
    replies.append(httpx.Response(200, json=OPENAI_OK))
    await backend.ingest(SAMPLE, "s1")

    result = await backend.ask("operating cash flow", "s1", VISITOR_TOKEN, "openai", VISITOR_KEY)

    assert result.answer.startswith("Operating cash flow was $3,308 million")
    assert result.billed_to == "your OpenAI key"
    (request,) = sent
    assert request.url.host == "api.openai.com"
    assert request.headers["Authorization"] == f"Bearer {VISITOR_KEY}"
    assert VISITOR_TOKEN not in str(request.headers)
    assert pipeline.tokens_seen == []  # the key wins over the sign-in
    # Nothing kept: the next visitor without a key gets the Space's normal path.
    assert backend._pipeline._generator is pipeline


@pytest.mark.asyncio
async def test_gemini_key_goes_to_google_in_a_header(pipeline, provider_http):
    import httpx

    sent, replies = provider_http
    replies.append(
        httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "It was $3,308 million."}]}}]},
        )
    )
    await backend.ingest(SAMPLE, "s1")

    result = await backend.ask("operating cash flow", "s1", None, "gemini", "AIza-visitor")

    assert result.billed_to == "your Gemini key"
    (request,) = sent
    assert request.url.host == "generativelanguage.googleapis.com"
    assert request.headers["x-goog-api-key"] == "AIza-visitor"
    assert "AIza-visitor" not in str(request.url)


@pytest.mark.parametrize(
    ("provider", "key", "match"),
    [
        ("openai", "sk-a b", "does not look right"),
        ("openai", "x" * (backend.MAX_KEY_CHARS + 1), "does not look right"),
        ("other", "sk-ok", "OpenAI or Gemini"),
    ],
)
@pytest.mark.asyncio
async def test_malformed_keys_are_refused(pipeline, provider, key, match):
    with pytest.raises(backend.VisitorError, match=match):
        await backend.ask("operating cash flow", "s1", None, provider, key)


# ── Never only an error ──────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_signed_out_gets_the_best_matching_sentence(pipeline):
    await backend.ingest(SAMPLE, "s1")
    result = await backend.ask("What was operating cash flow in the third quarter?", "s1", None)
    assert result.answer is None and result.notice is None
    assert result.quotes, "expected a quoted sentence"
    top = result.quotes[0]
    assert "3,308" in top.text and top.page == 2
    # Quoted as is: the sentence appears verbatim in a passage.
    assert any(top.text in s.text for s in result.sources)


@pytest.mark.asyncio
async def test_no_credits_falls_back_to_search_with_a_reason(pipeline):
    from filing_qa.utils.exceptions import QuotaExceededError

    pipeline.fail_with = QuotaExceededError("Your credits are used up (HTTP 402).")
    await backend.ingest(SAMPLE, "s1")

    result = await backend.ask("operating cash flow", "s1", VISITOR_TOKEN)

    assert result.answer is None
    assert "credits are used up" in result.notice
    assert result.sources and result.quotes
    assert request_hf_token() is None


@pytest.mark.asyncio
async def test_rejected_key_falls_back_without_echoing_the_key(pipeline, provider_http):
    import httpx

    _, replies = provider_http
    replies.append(httpx.Response(401, json={"error": {"code": "invalid_api_key"}}))
    await backend.ingest(SAMPLE, "s1")

    result = await backend.ask("operating cash flow", "s1", None, "openai", VISITOR_KEY)

    assert result.answer is None and result.sources
    assert "rejected the API key" in result.notice
    assert VISITOR_KEY not in result.notice


@pytest.mark.asyncio
async def test_unexpected_model_failure_falls_back_without_internals(pipeline):
    pipeline.fail_with = RuntimeError("/srv/app/secret/path exploded")
    await backend.ingest(SAMPLE, "s1")

    result = await backend.ask("operating cash flow", "s1", VISITOR_TOKEN)

    assert result.answer is None and result.sources
    assert "secret" not in result.notice


def test_a_weak_second_match_is_not_quoted():
    question = "What was operating cash flow in the third quarter?"
    sources = [
        backend.Source(
            "f.pdf",
            2,
            1.0,
            "Operating cash flow was 3,308 million dollars for the third quarter of 2023.",
        ),
        backend.Source(
            "f.pdf",
            1,
            0.5,
            "Total revenues were 23,350 million dollars for the third quarter of 2023.",
        ),
    ]
    quotes = backend.best_quotes(question, sources)
    assert [q.page for q in quotes] == [2]


def test_quotes_need_shared_words():
    source = backend.Source("f.pdf", 1, 1.0, "Revenue grew strongly this year in all regions.")
    assert backend.best_quotes("operating cash flow", [source]) == []


# ── Limits ───────────────────────────────────────────────────────────────────


def test_too_many_pages_is_refused(tmp_path):
    path = _pdf(tmp_path, "long.pdf", ["x"], pages=backend.MAX_PAGES + 1)
    with pytest.raises(backend.VisitorError, match="limit"):
        backend.check_pdf(path)


def test_non_pdf_is_refused(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("hello")
    with pytest.raises(backend.VisitorError, match="PDF"):
        backend.check_pdf(str(path))


def test_unreadable_pdf_is_refused(tmp_path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"not a pdf")
    with pytest.raises(backend.VisitorError, match="could not be read"):
        backend.check_pdf(str(path))


# ── Rendering escapes untrusted text ─────────────────────────────────────────

PROBE = '<img src=x onerror="alert(1)"><script>alert(2)</script>'


def test_answer_and_passages_are_escaped():
    html = render.answer(
        backend.Answer(
            question=PROBE,
            answer=PROBE,
            sources=[backend.Source(document=PROBE, page=1, score=1.0, text=PROBE)],
            model=PROBE,
            grounded=False,
            ungrounded_numbers=[PROBE],
            billed_to=PROBE,
        )
    )
    assert "<script>" not in html and "<img" not in html
    assert "&lt;script&gt;" in html


def test_quotes_and_notices_are_escaped():
    html = render.answer(
        backend.Answer(
            question="q",
            answer=None,
            sources=[backend.Source(document=PROBE, page=1, score=1.0, text=PROBE)],
            quotes=[backend.Quote(text=PROBE, document=PROBE, page=1)],
            notice=PROBE,
        )
    )
    assert "<script>" not in html and "<img" not in html
    assert "no AI model was used" in html


def test_status_and_errors_are_escaped():
    outcome = backend.IngestOutcome(PROBE, 1, 1, False)
    assert "<script>" not in render.status(outcome)
    assert "<script>" not in render.error(PROBE)
    assert "<script>" not in render.signin_banner(PROBE)


# ── Errors shown to visitors ─────────────────────────────────────────────────


def test_internal_errors_are_not_shown():
    message = backend.friendly_error(RuntimeError("/srv/app/secret/path failed"))
    assert "secret" not in message


def test_credit_errors_are_explained():
    from filing_qa.utils.exceptions import QuotaExceededError

    message = backend.friendly_error(QuotaExceededError("credits are used up (HTTP 402)"))
    assert "credits" in message


@pytest.fixture
def app_module(monkeypatch):
    """The Space app, built without a Hugging Face login.

    Outside a Space, Gradio mocks sign-in with the machine's own HF login (whoami()).
    Tests have no login and must not call the Hub, so give it a fixed local profile.
    """
    pytest.importorskip("gradio")
    import gradio.oauth

    monkeypatch.setattr(
        gradio.oauth,
        "_get_mocked_oauth_info",
        lambda: {
            "access_token": "mock",
            "token_type": "bearer",
            "expires_in": 3600,
            "scope": "openid profile",
            "expires_at": 4102444800,
            "userinfo": {"name": "Test", "preferred_username": "test", "picture": ""},
        },
    )
    import app

    return app


def test_app_builds(app_module):
    import gradio

    assert isinstance(app_module.demo, gradio.Blocks)


def test_readme_metadata_fits_hub_limits():
    """The Hub rejects an upload whose short_description is over 60 characters."""
    import yaml

    text = (SPACE_DIR / "README.md").read_text()
    meta = yaml.safe_load(text.split("---")[1])
    assert len(meta["short_description"]) <= 60
    assert meta["hf_oauth"] is True and "inference-api" in meta["hf_oauth_scopes"]


def test_package_is_installed_from_a_pinned_archive():
    """git+https fails on the Space builder (Git LFS); a commit archive does not."""
    lines = (SPACE_DIR / "requirements.txt").read_text().splitlines()
    (req,) = [line for line in lines if line.startswith("filing-qa")]
    assert "git+" not in req
    assert re.search(r"/archive/[0-9a-f]{40}\.tar\.gz$", req), req


def test_css_uses_only_its_own_color_variables(app_module):
    """Gradio theme variables are not all defined under SSR on Spaces; an undefined one
    silently drops the border or color that uses it."""
    used = set(re.findall(r"var\((--[\w-]+)", app_module.CSS))
    assert used and all(name.startswith("--fq-") for name in used), used


# ── How this answer was made ─────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_answer_carries_a_trace_from_the_pipeline_result(pipeline):
    await backend.ingest(SAMPLE, "s1")
    result = await backend.ask("operating cash flow", "s1", VISITOR_TOKEN)
    t = result.trace
    assert t is not None and t.passages == len(result.sources) > 0
    assert t.intent and t.retrieval_ms >= 0
    assert "How this answer was made" in render.answer(result)


def test_trace_shows_the_calculation_and_program():
    result = {
        "analysis": {
            "intent": "numerical_calculation",
            "complexity": "moderate",
            "rewritten_query": "growth of revenue",
            "filters_applied": {"year": 2023},
        },
        "metrics": {"num_chunks": 3, "retrieval_latency_ms": 42.0, "generation_latency_ms": 1500.0},
        "pot_result": {"result": 9.0012, "code": "result = (23350 - 21454) / 21454 * 100"},
    }
    t = backend._trace(result, "How much did revenue grow?")
    assert t.calculation == "9.0012" and t.search_query == "growth of revenue"
    html = render.trace(t)
    assert "9.0012" in html and "21454" in html and "42 ms" in html and "1.5 s" in html
    assert "year = 2023" in html


@pytest.mark.parametrize(("value", "text"), [(12345.678, "12,345.678"), (10.0, "10"), (0, "0")])
def test_calculation_results_are_formatted(value, text):
    assert backend._format_result(value) == text


def test_trace_is_escaped():
    t = backend.Trace(
        intent=PROBE,
        complexity=PROBE,
        search_query=PROBE,
        filters={PROBE: PROBE},
        calculation=PROBE,
        program=PROBE,
    )
    html = render.trace(t)
    assert "<script>" not in html and "<img" not in html


def test_diagram_is_self_contained():
    html = render.how_it_works()
    assert "<svg" in html and "<script" not in html and "http" not in html.split("<svg")[1]


@pytest.mark.asyncio
async def test_no_credits_still_shows_an_answer_and_how_it_was_made(pipeline):
    from filing_qa.utils.exceptions import QuotaExceededError

    pipeline.fail_with = QuotaExceededError("Your credits are used up (HTTP 402).")
    await backend.ingest(SAMPLE, "s1")

    result = await backend.ask(
        "What was operating cash flow in the third quarter?", "s1", VISITOR_TOKEN
    )
    html = render.answer(result)

    assert result.trace is not None and "credits are used up" in result.trace.no_model_reason
    assert result.trace.passages == len(result.sources)
    assert 'class="fq-answer fq-answer-quoted"' in html
    assert "3,308 million dollars" in html.split("fq-answer-quoted")[1].split("</div>")[0]
    assert "How this answer was made" in html and "No model was called" in html
    assert "Every number in the answer is looked up" not in html  # no model answer to check


@pytest.mark.asyncio
async def test_signed_out_also_gets_the_quoted_answer_and_trace(pipeline):
    await backend.ingest(SAMPLE, "s1")
    result = await backend.ask("What was operating cash flow in the third quarter?", "s1", None)
    html = render.answer(result)
    assert "fq-answer-quoted" in html and "How this answer was made" in html
    assert "not signed in" in result.trace.no_model_reason


# ── Models for visitor keys ──────────────────────────────────────────────────

GEMINI_OK = {"candidates": [{"content": {"parts": [{"text": "It was $3,308 million."}]}}]}


@pytest.mark.parametrize(
    ("env", "requested", "expected"),
    [
        (None, "", "gemini-flash-latest"),  # Google's alias for the current Flash model
        ("gemini-3.8-flash", "", "gemini-3.8-flash"),  # Space variable
        ("gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.6-flash"),  # the visitor's choice
    ],
)
@pytest.mark.asyncio
async def test_gemini_model_choice(pipeline, provider_http, monkeypatch, env, requested, expected):
    import httpx

    if env:
        monkeypatch.setenv("SPACE_GEMINI_MODEL", env)
    else:
        monkeypatch.delenv("SPACE_GEMINI_MODEL", raising=False)
    sent, replies = provider_http
    replies.append(httpx.Response(200, json=GEMINI_OK))
    await backend.ingest(SAMPLE, "s1")

    await backend.ask("operating cash flow", "s1", None, "gemini", "AIza-visitor", requested)

    assert sent[0].url.path.endswith(f"/models/{expected}:generateContent")


@pytest.mark.parametrize("bad", ["gpt 4", "../../etc", "x" * 101, "-flag"])
@pytest.mark.asyncio
async def test_malformed_model_names_are_refused(pipeline, bad):
    with pytest.raises(backend.VisitorError, match="model name"):
        await backend.ask("operating cash flow", "s1", None, "openai", "sk-ok", bad)


@pytest.mark.asyncio
async def test_retired_model_is_explained(pipeline, provider_http):
    import httpx

    _, replies = provider_http
    replies.append(httpx.Response(404, json={"error": {"code": 404, "status": "NOT_FOUND"}}))
    await backend.ingest(SAMPLE, "s1")

    result = await backend.ask(
        "operating cash flow", "s1", None, "gemini", "AIza-visitor", "gemini-2.5-flash"
    )

    assert result.answer is None and result.quotes
    assert "Gemini has no model named gemini-2.5-flash" in result.notice
    assert "AIza-visitor" not in result.notice


@pytest.mark.asyncio
async def test_other_provider_errors_name_the_status_not_the_body(pipeline, provider_http):
    import httpx

    _, replies = provider_http
    replies.append(
        httpx.Response(
            400,
            json={"error": {"status": "INVALID_ARGUMENT", "message": "secret detail AIza-visitor"}},
        )
    )
    await backend.ingest(SAMPLE, "s1")

    result = await backend.ask("operating cash flow", "s1", None, "gemini", "AIza-visitor")

    assert result.notice == "Gemini returned an error (HTTP 400, INVALID_ARGUMENT)."


def test_ungrounded_warning_names_the_figures():
    html = render.answer(
        backend.Answer(
            question="q",
            answer="Revenue was $23,999M.",
            sources=[],
            grounded=False,
            ungrounded_numbers=["$23,999M"],
        )
    )
    assert "Not found in the passages below: <b>$23,999M</b>" in html


@pytest.mark.asyncio
async def test_indexing_makes_no_model_calls_and_claims_no_charts(pipeline):
    # The Space reads only the text layer; it must not say charts were described.
    outcome = await backend.ingest(SAMPLE, "s1")
    html = render.status(outcome)
    assert "chart" not in html.lower()
    assert backend.os.environ["VISION_CONFIG__ENABLED"] == "false"


@pytest.mark.asyncio
async def test_the_buttons_handlers_run(app_module, pipeline):
    # Call the functions the buttons are wired to, as Gradio does.
    request = type("Request", (), {"session_hash": "s-buttons"})()
    sample = await app_module.use_sample(request, None)
    assert "example_corp_quarterly_report.pdf" in sample and "fq-status-ok" in sample
    uploaded = await app_module.add_filing(str(SAMPLE), False, "openai", "", "", request, None)
    assert "fq-status-ok" in uploaded
    assert "Choose a PDF" in await app_module.add_filing(
        None, False, "openai", "", "", request, None
    )


# ── Charts and tables, read with the visitor's own key ──────────────────────


def _drawn_pdf(path: Path) -> Path:
    """A one-page PDF of 40 filled rectangles: a page the Space treats as a chart."""
    bars = b"\n".join(b"%d 100 12 %d re f" % (60 + 16 * i, 20 + 9 * i) for i in range(40))
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 792 612] /Contents 4 0 R >>",
        b"<< /Length %d >>\nstream\n" % len(bars) + bars + b"\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 5\n0000000000 65535 f \n" + b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % xref
    path.write_bytes(bytes(out))
    return path


class FakeVision:
    name = "fake/vision"

    def __init__(self, error=None, describe=True):
        self.calls = []
        self.error = error
        self.describe_ok = describe

    async def describe(self, image_path, source_document, tenant_id=None):
        from filing_qa.components.base import DocumentElement

        self.calls.append(source_document)
        if self.error:
            raise self.error
        if not self.describe_ok:
            return None
        return DocumentElement(
            type="graph",
            text="Bar chart of quarterly deliveries rising to 384,122.",
            source_document=source_document,
            content_hash="chart-" + source_document,
        )


@pytest.mark.asyncio
async def test_reading_charts_needs_the_visitors_key(pipeline, tmp_path):
    with pytest.raises(backend.VisitorError, match="add your own OpenAI or Gemini key"):
        await backend.ingest(str(_drawn_pdf(tmp_path / "deck.pdf")), "s1", read_charts=True)


@pytest.mark.asyncio
async def test_chart_pages_are_described_with_the_visitors_key_and_found(
    pipeline, tmp_path, monkeypatch
):
    vision = FakeVision()
    used = {}

    def fake_key_vision(provider, api_key, model=""):
        used.update(provider=provider, api_key=api_key)
        return vision

    monkeypatch.setattr(backend, "key_vision", fake_key_vision)
    deck = _drawn_pdf(tmp_path / "deck.pdf")
    outcome = await backend.ingest(str(deck), "s1", "gemini", "AIza-visitor", "", True)

    assert used == {"provider": "gemini", "api_key": "AIza-visitor"}
    assert vision.calls == ["deck.pdf"]
    assert (outcome.chart_pages, outcome.charts_described) == (1, 1)
    assert "charts and tables: 1 of 1 pages described" in render.status(outcome)
    result = await backend.ask("How many deliveries?", "s1", None)
    assert any(s.document == "deck.pdf" and s.page == 1 for s in result.sources)


@pytest.mark.asyncio
async def test_failed_chart_pages_are_reported_not_hidden(pipeline, tmp_path, monkeypatch):
    monkeypatch.setattr(backend, "key_vision", lambda *a: FakeVision(describe=False))
    deck = _drawn_pdf(tmp_path / "deck.pdf")
    outcome = await backend.ingest(str(deck), "s1", "gemini", "AIza-visitor", "", True)
    html = render.status(outcome)
    assert "0 of 1 pages described" in html and "check the model name" in html


@pytest.mark.asyncio
async def test_a_filing_without_drawn_pages_says_so(pipeline, monkeypatch):
    vision = FakeVision()
    monkeypatch.setattr(backend, "key_vision", lambda *a: vision)
    outcome = await backend.ingest(SAMPLE, "s1", "openai", "sk-visitor", "", True)
    assert vision.calls == []
    assert "no pages with charts or tables found" in render.status(outcome)


@pytest.mark.asyncio
async def test_a_rejected_key_while_reading_charts_is_explained(
    app_module, pipeline, tmp_path, monkeypatch
):
    from filing_qa.utils.exceptions import AuthenticationError

    error = AuthenticationError("The Gemini API key was rejected. Check the key and try again.")
    monkeypatch.setattr(backend, "key_vision", lambda *a: FakeVision(error=error))
    request = type("Request", (), {"session_hash": "s-key"})()
    deck = str(_drawn_pdf(tmp_path / "deck.pdf"))
    html = await app_module.add_filing(deck, True, "gemini", "AIza-bad", "", request, None)
    assert "Gemini API key was rejected" in html and "AIza-bad" not in html


def test_visitor_vision_goes_to_the_keys_own_provider(monkeypatch):
    from filing_qa.components.vision import OpenAIVisionDescriber
    from filing_qa.components.vision.gemini_adapter import GeminiVisionDescriber

    # Even if the Space's own vision setting points at the Hugging Face router.
    monkeypatch.setenv("VISION_CONFIG__BASE_URL", "https://router.huggingface.co/v1")
    reset_config()
    try:
        gemini = backend.key_vision("gemini", "AIza-visitor")
        assert isinstance(gemini, GeminiVisionDescriber)
        assert gemini.name == "gemini/gemini-flash-latest"
        openai = backend.key_vision("openai", "sk-visitor", "gpt-4o-mini")
        assert isinstance(openai, OpenAIVisionDescriber)
        assert openai._chat_url == "https://api.openai.com/v1/chat/completions"
        with pytest.raises(backend.VisitorError):
            backend.key_vision("anthropic", "sk-visitor")
    finally:
        reset_config()


@pytest.mark.asyncio
async def test_asking_before_any_filing_says_so_and_calls_no_model(pipeline, monkeypatch):
    called = []

    async def query(*args, **kwargs):
        called.append(args)

    monkeypatch.setattr(backend._pipeline, "query", query)
    with pytest.raises(backend.VisitorError, match="Add a filing first"):
        await backend.ask("How many vehicles were delivered?", "s-empty", None, "gemini", "AIza-k")
    assert called == []


def test_no_number_check_line_for_an_answer_without_figures():
    html = render.answer(
        backend.Answer(
            question="q",
            answer="This information is not available in the provided documents.",
            sources=[],
            grounded=backend.grounded_if_figures(
                "This information is not available in the provided documents.", True
            ),
        )
    )
    assert "Every number" not in html


@pytest.mark.asyncio
async def test_no_billing_line_when_no_model_was_called(pipeline, monkeypatch):
    await backend.ingest(SAMPLE, "s1")

    async def no_passages(*args, **kwargs):
        return {"status": "success", "answer": None, "sources": [], "metrics": {}}

    monkeypatch.setattr(backend._pipeline, "query", no_passages)
    result = await backend.ask("Unrelated question?", "s1", None, "gemini", "AIza-k")
    assert result.billed_to == ""
    assert "billed to" not in render.answer(result)


def test_chart_descriptions_are_labelled_in_the_passages():
    sources = backend._sources_from_chunks(
        [
            {"document": "deck.pdf", "page": 23, "score": 1.0, "text": "Bars", "kind": "graph"},
            {"document": "deck.pdf", "page": 5, "score": 0.5, "text": "Table"},
        ]
    )
    html = render.answer(backend.Answer(question="q", answer=None, sources=sources))
    assert "chart description · p. 23" in html and ">p. 5<" in html


def _chart_answer(program):
    return backend.Answer(
        question="How many vehicles did Tesla deliver in Q4 2024?",
        answer="About 0.50 million [Source: deck.pdf, Page 23].",
        sources=[
            backend.Source("deck.pdf", 23, 1.0, "Vehicle Deliveries, 4Q-2024: ~0.50", "graph"),
            backend.Source("deck.pdf", 5, 0.5, "Total deliveries 384,122"),
        ],
        trace=backend.Trace(calculation="500,000", program=program),
    )


def test_an_answer_citing_a_chart_description_says_its_figures_are_approximate():
    html = render.answer(_chart_answer('x = 0.50  # "4Q-2024: ~0.50"\nresult = x * 1_000_000'))
    assert "Cites a chart description (p. 23)" in html
    assert "approximate: it uses figures read off a chart" in html
    assert "Exact result" not in html


def test_no_chart_note_when_the_answer_cites_only_text_pages():
    result = _chart_answer("result = 384122")
    result.answer = "Total deliveries were 384,122 [Source: deck.pdf, Page 5]."
    html = render.answer(result)
    assert "Cites a chart description" not in html and "approximate" not in html
