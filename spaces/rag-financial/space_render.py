"""HTML for the Space's result panels.

Everything shown here that came from a model or a document is untrusted, so it is always
passed through html.escape(); no Markdown or HTML from those sources is rendered.
"""

from __future__ import annotations

from html import escape
from typing import List, Optional

from space_backend import Answer, IngestOutcome, Quote, Source

GITHUB_URL = "https://github.com/Mattral/filing-qa"


def _page(source: Source) -> str:
    return f"p. {source.page}" if source.page else "page unknown"


def signin_banner(username: Optional[str]) -> str:
    if username:
        return (
            '<div class="fq-banner fq-banner-ok">'
            f"Signed in as <b>{escape(username)}</b>. Answers and chart descriptions use your "
            "Hugging Face Inference Providers credits, unless you add your own API key.</div>"
        )
    return (
        '<div class="fq-banner">'
        "<b>Search works without an account.</b> For written answers, sign in with Hugging "
        "Face or add your own OpenAI or Gemini key: the model calls are billed to your own "
        "account, never to this Space.</div>"
    )


def empty_answer() -> str:
    return (
        '<div class="fq-empty">'
        '<div class="fq-empty-title">Answers appear here</div>'
        "<p>Add a filing on the left, or try the sample report, then ask a question. Each "
        "answer lists the passages and pages it was based on.</p></div>"
    )


def status(outcome: IngestOutcome) -> str:
    if outcome.already_indexed:
        detail = "already indexed in this session"
    else:
        charts = " · charts described" if outcome.charts_described else ""
        detail = f"{outcome.pages} pages · {outcome.chunks} passages{charts}"
    return (
        '<div class="fq-status fq-status-ok">'
        f'<span class="fq-dot"></span><b>{escape(outcome.filename)}</b>'
        f'<span class="fq-muted"> · {escape(detail)}</span></div>'
    )


def status_message(text: str) -> str:
    return f'<div class="fq-status">{escape(text)}</div>'


def error(text: str) -> str:
    return f'<div class="fq-error">{escape(text)}</div>'


def _sources(sources: List[Source]) -> str:
    if not sources:
        return '<p class="fq-muted">No passages matched. Try other words.</p>'
    cards = []
    for i, s in enumerate(sources, 1):
        text = s.text if len(s.text) <= 600 else s.text[:600].rstrip() + " …"
        cards.append(
            '<div class="fq-source">'
            f'<div class="fq-source-head"><span class="fq-num">{i}</span>'
            f"<b>{escape(s.document)}</b>"
            f'<span class="fq-chip">{escape(_page(s))}</span></div>'
            f'<div class="fq-source-text">{escape(text)}</div></div>'
        )
    return "".join(cards)


def _quotes(quotes: List[Quote]) -> str:
    items = "".join(
        f'<blockquote class="fq-quote">{escape(q.text)}'
        f'<span class="fq-chip">{escape(_page(q))}</span></blockquote>'
        for q in quotes
    )
    return (
        '<div class="fq-section">Best-matching sentences</div>'
        f"{items}"
        '<div class="fq-meta">Copied from the filing as they are; no AI model was used.</div>'
    )


def answer(result: Answer) -> str:
    parts = [f'<div class="fq-question">{escape(result.question)}</div>']
    if result.answer is None:
        if result.notice:
            parts.append(
                '<div class="fq-notice"><b>No written answer this time.</b> '
                f"{escape(result.notice)} Below is what search found.</div>"
            )
        else:
            parts.append(
                '<div class="fq-notice">For a written answer, sign in with Hugging Face (top '
                "right) or add your own API key under the question. Below is what search "
                "found.</div>"
            )
        if result.quotes:
            parts.append(_quotes(result.quotes))
    else:
        parts.append(f'<div class="fq-answer">{escape(result.answer)}</div>')
        if result.grounded is False and result.ungrounded_numbers:
            numbers = ", ".join(escape(n) for n in result.ungrounded_numbers[:8])
            parts.append(
                '<div class="fq-check fq-check-warn">Check these numbers: they do not appear '
                f"in the passages below ({numbers}). Derived figures are flagged too.</div>"
            )
        elif result.grounded:
            parts.append(
                '<div class="fq-check">Every number in the answer appears in the passages '
                "below. This does not prove each number is used correctly.</div>"
            )
        meta = []
        if result.billed_to:
            meta.append(f"billed to {escape(result.billed_to)}")
        if result.model:
            meta.append(escape(result.model))
        if result.latency_ms:
            meta.append(f"{result.latency_ms / 1000:.1f} s")
        if meta:
            parts.append(f'<div class="fq-meta">{" · ".join(meta)}</div>')
    parts.append(f'<div class="fq-section">Passages ({len(result.sources)})</div>')
    parts.append(_sources(result.sources))
    return "".join(parts)
