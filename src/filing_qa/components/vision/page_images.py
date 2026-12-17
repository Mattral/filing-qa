"""Render PDF pages that contain drawings as images, for a vision model to describe.

Charts in investor decks and filings are often drawn as vector paths rather than
embedded as pictures, so extracting a PDF's images misses them (and finds photos
instead). Pages with many drawing paths (charts, diagrams, ruled tables) are rendered
whole. Needs pypdfium2: ``pip install 'filing-qa[charts]'``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Tuple

from filing_qa.utils.exceptions import ConfigurationError

# Long side of a rendered page, in pixels: enough for chart labels, small enough to
# keep each vision call's image cost low.
MAX_SIDE_PX = 1600


def require_pypdfium2() -> Any:
    """Import pypdfium2 or raise a ConfigurationError saying how to install it."""
    try:
        import pypdfium2
    except ImportError as exc:
        raise ConfigurationError(
            "VISION_CONFIG__PAGE_IMAGES is on but pypdfium2 is not installed. "
            "Install it with: pip install 'filing-qa[charts]', or turn page images off.",
            config_key="VISION_CONFIG__PAGE_IMAGES",
        ) from exc
    return pypdfium2


def drawing_counts(pdf_path: str) -> List[int]:
    """Number of vector path objects on each page (including inside form objects)."""
    pdfium = require_pypdfium2()
    import pypdfium2.raw as raw

    pdf = pdfium.PdfDocument(pdf_path)
    try:
        counts = []
        for page in pdf:
            counts.append(
                sum(1 for obj in page.get_objects(max_depth=4) if obj.type == raw.FPDF_PAGEOBJ_PATH)
            )
            page.close()
        return counts
    finally:
        pdf.close()


def pages_with_drawings(pdf_path: str, min_drawings: int, max_pages: int) -> List[int]:
    """1-based page numbers with at least ``min_drawings`` paths, in page order.

    When more pages qualify than ``max_pages``, the ones with the most paths are kept.
    """
    counts = drawing_counts(pdf_path)
    candidates = [(n, page) for page, n in enumerate(counts, start=1) if n >= min_drawings]
    kept = sorted(candidates, key=lambda c: (-c[0], c[1]))[: max(max_pages, 0)]
    return sorted(page for _, page in kept)


def render_pages(pdf_path: str, pages: List[int], out_dir: str) -> List[Tuple[int, str]]:
    """Render ``pages`` (1-based) to PNG files in ``out_dir``; returns (page, path) pairs."""
    pdfium = require_pypdfium2()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pdf = pdfium.PdfDocument(pdf_path)
    rendered: List[Tuple[int, str]] = []
    try:
        for number in pages:
            page = pdf[number - 1]
            width, height = page.get_size()
            scale = min(2.0, MAX_SIDE_PX / max(width, height, 1.0))
            path = out / f"{Path(pdf_path).stem}_page{number:04d}.png"
            page.render(scale=scale).to_pil().convert("RGB").save(path)
            page.close()
            rendered.append((number, str(path)))
        return rendered
    finally:
        pdf.close()
