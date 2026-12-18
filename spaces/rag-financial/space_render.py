"""HTML for the Space's result panels.

Everything shown here that came from a model or a document is untrusted, so it is always
passed through html.escape(); no Markdown or HTML from those sources is rendered.
"""

from __future__ import annotations

import re
from html import escape
from typing import List, Optional, Union

from space_backend import Answer, IngestOutcome, Quote, Source, Trace

GITHUB_URL = "https://github.com/Mattral/filing-qa"


def _page(source: Union[Source, Quote]) -> str:
    page = f"p. {source.page}" if source.page else "page unknown"
    return f"chart description · {page}" if getattr(source, "kind", "") == "graph" else page


def signin_banner(username: Optional[str]) -> str:
    if username:
        return (
            '<div class="fq-banner fq-banner-ok">'
            f"Signed in as <b>{escape(username)}</b>. Answers use your "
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
        detail = f"{outcome.pages} pages · {outcome.chunks} passages"
        if outcome.chart_pages == 0:
            detail += " · no pages with charts or tables found"
        elif outcome.chart_pages:
            detail += (
                f" · charts and tables: {outcome.charts_described} of "
                f"{outcome.chart_pages} pages described"
            )
            if outcome.charts_described < outcome.chart_pages:
                detail += " (the rest failed; check the model name under your key)"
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


def _quoted_answer(quotes: List[Quote]) -> str:
    """The best-matching sentence in the answer box, labelled as a quote; others below it."""
    best, more = quotes[0], quotes[1:]
    also = "".join(
        f'<blockquote class="fq-quote">{escape(q.text)}'
        f'<span class="fq-chip">{escape(_page(q))}</span></blockquote>'
        for q in more
    )
    return (
        f'<div class="fq-answer fq-answer-quoted">{escape(best.text)}</div>'
        f'<div class="fq-meta">Quoted from {escape(best.document)}, {escape(_page(best))}; '
        "copied as it is, no AI model was used.</div>"
        + (f'<div class="fq-section">Also relevant</div>{also}' if also else "")
    )


def _ms(value: float) -> str:
    return f"{value:.0f} ms" if value < 1000 else f"{value / 1000:.1f} s"


def trace(t: Trace) -> str:
    """'How this answer was made': each step from the pipeline's own result."""
    steps = []
    read = []
    if t.intent:
        read.append(f"as a <b>{escape(t.intent)}</b> question")
    if t.complexity:
        read.append(f"({escape(t.complexity)})")
    detail = " ".join(read) or "for search"
    if t.search_query:
        detail += f"; searched for <q>{escape(t.search_query)}</q>"
    if t.filters:
        pairs = ", ".join(f"{escape(str(k))} = {escape(str(v))}" for k, v in t.filters.items())
        detail += f"; filters: {pairs}"
    if read or t.search_query or t.filters:
        steps.append(("Question", f"Read {detail}."))
    if t.cached:
        steps.append(
            (
                "Cache",
                "A very similar question was answered earlier in this session; "
                "that answer was reused.",
            )
        )
    else:
        steps.append(
            (
                "Search",
                f"{t.passages} passage{'s' if t.passages != 1 else ''} in {_ms(t.retrieval_ms)}: "
                "meaning-based and keyword search, merged by rank.",
            )
        )
    if t.calculation is not None:
        program = f'<pre class="fq-code">{escape(t.program)}</pre>' if t.program else ""
        # The arithmetic is exact; its inputs are not when they were read off a chart ("~").
        approx = (
            " (approximate: it uses figures read off a chart)" if "~" in (t.program or "") else ""
        )
        steps.append(
            (
                "Calculation",
                f"Result <b>{escape(t.calculation)}</b>{approx}, computed by running a short program "
                "the model wrote over figures from the passages, in a checked calculator that "
                f"allows only arithmetic and a few functions such as round and sum.{program}",
            )
        )
    if t.no_model_reason is not None:
        steps.append(("Answer", f"No model was called: {escape(t.no_model_reason)}"))
        steps.append(
            (
                "Quote",
                "The sentence above was picked from the top passages because it shares the most "
                "words with your question; figures rank a little higher. It is copied as it is.",
            )
        )
    elif not t.cached:
        tokens = ""
        if t.prompt_tokens or t.completion_tokens:
            tokens = f", {t.prompt_tokens:,} tokens in, {t.completion_tokens:,} out"
        steps.append(("Answer", f"Written in {_ms(t.generation_ms)}{tokens}, citing the passages."))
    if t.no_model_reason is None:
        steps.append(
            ("Check", "Every number in the answer is looked up in the passages (result above).")
        )
    items = "".join(
        f'<li><span class="fq-step-name">{name}</span><span>{body}</span></li>'
        for name, body in steps
    )
    return (
        '<details class="fq-trace"><summary>How this answer was made</summary>'
        f'<ol class="fq-steps">{items}</ol></details>'
    )


_BOX = (
    '<g><rect x="{x}" y="{y}" width="{w}" height="46" rx="10" class="fq-d-box{cls}"/>'
    '<text x="{cx}" y="{ty}" class="fq-d-title">{title}</text>'
    '<text x="{cx}" y="{sy}" class="fq-d-sub">{sub}</text></g>'
)


def _row(y: int, boxes) -> str:
    """Boxes left to right with arrows between them; boxes are (title, sub, width, accent)."""
    parts, x = [], 0
    for i, (title, sub, w, accent) in enumerate(boxes):
        if i:
            parts.append(
                f'<path d="M{x - 26} {y + 23} h18" class="fq-d-line" marker-end="url(#fq-arrow)"/>'
            )
        parts.append(
            _BOX.format(
                x=x,
                y=y,
                w=w,
                cx=x + w / 2,
                ty=y + 20,
                sy=y + 36,
                title=title,
                sub=sub,
                cls=" fq-d-accent" if accent else "",
            )
        )
        x += w + 30
    return "".join(parts)


def how_it_works() -> str:
    """The pipeline as a small diagram; colors come from the page theme."""
    ingest = _row(
        28,
        [
            ("PDF", "up to 80 pages", 110, False),
            ("Pages", "text per page", 120, False),
            ("Passages", "searchable pieces", 140, False),
            ("Index", "vectors + keywords", 150, True),
        ],
    )
    ask = _row(
        120,
        [
            ("Question", "injection check", 120, False),
            ("Search", "meaning + keywords", 150, True),
            ("Calculate", "for numeric questions", 160, False),
            ("Answer", "your model, cited", 140, True),
            ("Check", "numbers vs passages", 150, False),
        ],
    )
    svg = (
        '<svg class="fq-diagram" viewBox="-4 0 880 176" role="img" '
        'aria-label="Indexing: PDF to pages to passages to index. Asking: question, search, '
        'calculate, answer, check.">'
        '<defs><marker id="fq-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
        'markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" class="fq-d-head"/></marker>'
        "</defs>"
        '<text x="0" y="16" class="fq-d-label">When you add a filing</text>'
        f"{ingest}"
        '<text x="0" y="108" class="fq-d-label">When you ask</text>'
        f"{ask}</svg>"
    )
    return (
        f'<div class="fq-how">{svg}<p class="fq-muted">Search runs inside this Space, so it '
        "works without an account. Only answers and reading charts call a model, "
        "billed to your own account. The calculator runs only checked arithmetic; "
        "text from documents is never run as code.</p></div>"
    )


def _cited_chart_pages(result: Answer) -> List[int]:
    """Pages the answer cites that have a chart description among its passages."""
    cited = {int(n) for n in re.findall(r"\bPage\s+(\d+)", result.answer or "")}
    charts = {s.page for s in result.sources if s.kind == "graph" and s.page}
    return sorted(cited & charts)


def answer(result: Answer) -> str:
    parts = [f'<div class="fq-question">{escape(result.question)}</div>']
    if result.answer is None:
        if result.notice:
            parts.append(
                '<div class="fq-notice"><b>No AI-written answer this time.</b> '
                f"{escape(result.notice)} Below is the closest sentence from the filing and "
                "what search found.</div>"
            )
        else:
            parts.append(
                '<div class="fq-notice">For an AI-written answer, sign in with Hugging Face (top '
                "right) or add your own API key under the question. Below is the closest "
                "sentence from the filing and what search found.</div>"
            )
        if result.quotes:
            parts.append(_quoted_answer(result.quotes))
        if result.trace is not None:
            parts.append(trace(result.trace))
    else:
        parts.append(f'<div class="fq-answer">{escape(result.answer)}</div>')
        if result.grounded is False and result.ungrounded_numbers:
            numbers = ", ".join(escape(n) for n in result.ungrounded_numbers[:8])
            parts.append(
                '<div class="fq-check fq-check-warn">Not found in the passages below: '
                f"<b>{numbers}</b>. Check these figures; correctly calculated ones are listed "
                "too.</div>"
            )
        elif result.grounded:
            parts.append(
                '<div class="fq-check">Every number in the answer appears in the passages '
                "below. This does not prove each number is used correctly.</div>"
            )
        chart_pages = _cited_chart_pages(result)
        if chart_pages:
            pages = ", ".join(f"p. {n}" for n in chart_pages)
            parts.append(
                f'<div class="fq-meta">Cites a chart description ({pages}): figures read '
                "from a chart's bars or lines are approximate.</div>"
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
        if result.trace is not None:
            parts.append(trace(result.trace))
    parts.append(f'<div class="fq-section">Passages ({len(result.sources)})</div>')
    parts.append(_sources(result.sources))
    return "".join(parts)
