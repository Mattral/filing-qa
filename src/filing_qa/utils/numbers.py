"""Reading figures out of financial text.

Shared by the evaluator (expected-value recall) and the guardrails (numeric
grounding), so both read "$23,350M", "23,350 million dollars" and "$23.35 billion"
as the same value.
"""

from __future__ import annotations

import re
from typing import List, Tuple

NUMBER_RE = re.compile(
    r"(?<![\w.])[-$]*(\d[\d,]*(?:\.\d+)?)(?!\d|\.\d|-[A-Za-z])\s*"
    r"(%|percent\b|trillion\b|billion\b|million\b|thousand\b|[TBMK]\b)?",
    re.IGNORECASE,
)
SCALE = {
    "trillion": 1e12,
    "t": 1e12,
    "billion": 1e9,
    "b": 1e9,
    "million": 1e6,
    "m": 1e6,
    "thousand": 1e3,
    "k": 1e3,
}
# Citations such as "[Source: report.pdf, Page 1]" name pages, not figures.
CITATION_RE = re.compile(r"\[[^\]]*Source[^\]]*\]", re.IGNORECASE)


def parse_number_spans(text: str) -> List[Tuple[float, str, str]]:
    """Return ``(value, kind, matched_text)`` for each figure in ``text``.

    ``kind`` is "pct", "scaled" (had a unit word or suffix) or "plain".
    """
    found = []
    for match in NUMBER_RE.finditer(text):
        value = float(match.group(1).replace(",", ""))
        unit = (match.group(2) or "").lower()
        if unit in ("%", "percent"):
            kind = "pct"
        elif unit:
            kind, value = "scaled", value * SCALE[unit]
        else:
            kind = "plain"
        found.append((value, kind, match.group(0).strip()))
    return found


def parse_numbers(text: str) -> List[Tuple[float, str]]:
    """Return ``(value, kind)`` for each figure in ``text``; see :func:`parse_number_spans`."""
    return [(value, kind) for value, kind, _ in parse_number_spans(text)]


_SCALES = (1e-12, 1e-9, 1e-6, 1e-3, 1.0, 1e3, 1e6, 1e9, 1e12)


def _is_date_or_small(value: float, kind: str) -> bool:
    """Years and small integers (dates, ranks, counts) are not checked."""
    return kind != "pct" and float(value).is_integer() and (value <= 31 or 1990 <= value <= 2035)


def ungrounded_figures(answer: str, context_texts: List[str], rel_tol: float = 0.01) -> List[str]:
    """Figures stated in ``answer`` whose value appears nowhere in ``context_texts``.

    Citations are removed first, and years and integers up to 31 are skipped.
    Values are compared within ``rel_tol`` and across thousand/million/billion
    scaling, so "$23,350M" is grounded by "23,350 million dollars" or by a table
    cell "23,350"; percentages are compared only with figures at the same scale.
    Correct derived figures (growth rates, sums) are flagged too, so a hit is a
    figure to check, not proof that it is wrong. Returns the figures as written.
    """
    available = [(v, k) for text in context_texts for v, k in parse_numbers(text)]
    flagged: List[str] = []
    for value, kind, written in parse_number_spans(CITATION_RE.sub(" ", answer)):
        if _is_date_or_small(value, kind):
            continue
        scales = (1.0,) if kind == "pct" else _SCALES
        if not any(
            abs(have - value * s) <= rel_tol * max(abs(value * s), 1e-9)
            for have, _ in available
            for s in scales
        ):
            flagged.append(written)
    return flagged
