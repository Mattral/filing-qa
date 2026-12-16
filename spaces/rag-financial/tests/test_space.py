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

    @property
    def name(self) -> str:
        return "test/generator"

    async def generate(self, query, context, tenant_id=None, system_prompt=None):
        self.tokens_seen.append(request_hf_token())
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
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): DictionaryObject(
            {NameObject(k): NameObject(v) for k, v in font.items()}
        )})}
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
    alice_pdf = _pdf(tmp_path, "alice_secret.pdf", ["Alice merger codename Bluebird closes in May."])
    await backend.ingest(alice_pdf, "session-alice", None, describe_charts=False)
    await backend.ingest(SAMPLE, "session-bob", None, describe_charts=False)

    bob = await backend.ask("Bluebird merger codename", "session-bob", None)
    assert all(s.document != "alice_secret.pdf" for s in bob.sources)
    assert all("Bluebird" not in s.text for s in bob.sources)

    alice = await backend.ask("Bluebird merger codename", "session-alice", None)
    assert any("Bluebird" in s.text for s in alice.sources)


# ── Tokens ───────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_signed_out_gets_passages_and_no_model_call(pipeline):
    await backend.ingest(SAMPLE, "s1", None, describe_charts=False)
    result = await backend.ask("operating cash flow", "s1", None)
    assert result.answer is None
    assert result.sources and result.sources[0].page == 2
    assert pipeline.tokens_seen == []


@pytest.mark.asyncio
async def test_signed_in_answer_runs_with_the_visitors_token_only(pipeline):
    await backend.ingest(SAMPLE, "s1", None, describe_charts=False)
    result = await backend.ask("operating cash flow", "s1", VISITOR_TOKEN)
    assert result.answer == "Based on example_corp_quarterly_report.pdf."
    assert pipeline.tokens_seen == [VISITOR_TOKEN]
    assert request_hf_token() is None  # cleared after the request


@pytest.mark.asyncio
async def test_chart_descriptions_need_sign_in(pipeline):
    with pytest.raises(backend.VisitorError, match="Sign in"):
        await backend.ingest(SAMPLE, "s1", None, describe_charts=True)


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
        )
    )
    assert "<script>" not in html and "<img" not in html
    assert "&lt;script&gt;" in html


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
