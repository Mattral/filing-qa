"""Pages with drawn charts or tables are rendered and described, with their page number.

Charts in decks are often vector drawings, not embedded images, so image extraction
misses them. The PDF here is built in the test: page 1 is a "bar chart" of 40 filled
rectangles, page 2 is text only. Vision calls are made by a fake describer.
"""

from __future__ import annotations

import struct
import sys
import zlib
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from filing_qa.components.base import DocumentElement
from filing_qa.components.version_manager import DocumentVersionManager
from filing_qa.components.vision.page_images import (
    MAX_SIDE_PX,
    pages_with_drawings,
    render_pages,
    require_pypdfium2,
)
from filing_qa.config import reset_config
from filing_qa.pipeline import RAGPipeline
from filing_qa.utils.exceptions import AuthenticationError, ConfigurationError


def _pdf(pages: list[bytes]) -> bytes:
    """A minimal valid PDF with one content stream per page (792x612 points)."""
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>"]
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(len(pages)))
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())
    font = 3 + 2 * len(pages)
    for i, content in enumerate(pages):
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 792 612] /Contents {4 + 2 * i} 0 R "
            f"/Resources << /Font << /F1 {font} 0 R >> >> >>".encode()
        )
        objects.append(b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return bytes(out)


BARS = b"\n".join(b"%d 100 12 %d re f" % (60 + 16 * i, 20 + 9 * i) for i in range(40))
TEXT = b"BT /F1 12 Tf 72 500 Td (Revenue grew 9 percent in the quarter.) Tj ET"


@pytest.fixture
def deck(tmp_path) -> Path:
    path = tmp_path / "deck.pdf"
    path.write_bytes(_pdf([BARS, TEXT]))
    return path


def test_only_pages_with_enough_drawings_are_chosen(deck):
    assert pages_with_drawings(str(deck), min_drawings=30, max_pages=20) == [1]
    assert pages_with_drawings(str(deck), min_drawings=41, max_pages=20) == []
    assert pages_with_drawings(str(deck), min_drawings=30, max_pages=0) == []


def test_the_most_drawn_pages_are_kept_within_the_limit(tmp_path):
    few = b"\n".join(b"%d 100 12 50 re f" % (60 + 16 * i) for i in range(31))
    path = tmp_path / "three.pdf"
    path.write_bytes(_pdf([few, BARS, few]))
    assert pages_with_drawings(str(path), min_drawings=30, max_pages=1) == [2]
    assert pages_with_drawings(str(path), min_drawings=30, max_pages=2) == [1, 2]


def test_pages_render_as_png_no_larger_than_the_limit(deck, tmp_path):
    rendered = render_pages(str(deck), [1], str(tmp_path / "out"))
    assert [page for page, _ in rendered] == [1]
    data = Path(rendered[0][1]).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", data[16:24])
    # 792x612 points at the 2x cap; never more than MAX_SIDE_PX on the long side.
    assert (width, height) == (1584, 1224) and max(width, height) <= MAX_SIDE_PX
    # The bars are drawn in black on a white page: both colours are present.
    pixels = zlib.decompressobj().decompress(data[data.index(b"IDAT") + 4 :])
    assert b"\x00\x00\x00" in pixels and b"\xff\xff\xff" in pixels


def test_missing_pypdfium2_is_a_clear_configuration_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "pypdfium2", None)
    with pytest.raises(ConfigurationError, match=r"filing-qa\[charts\]"):
        require_pypdfium2()


# ── Through the pipeline ─────────────────────────────────────────────────────


@pytest.fixture
def page_images_on(monkeypatch):
    monkeypatch.setenv("VISION_CONFIG__PAGE_IMAGES", "true")
    reset_config()
    yield
    reset_config()


def _pipeline(tmp_path, deck: Path, own_vision=None) -> RAGPipeline:
    parser = MagicMock()
    parser.name = "fake_parser"
    parser.parse_batch = AsyncMock(
        return_value=[
            DocumentElement(
                type="text",
                text="Revenue grew 9 percent in the quarter.",
                source_document=deck.name,
                page_number=2,
                content_hash="text-p2",
            )
        ]
    )
    embedder = MagicMock()
    embedder.embed = AsyncMock(side_effect=lambda texts: [[1.0, 0.0] for _ in texts])
    store = MagicMock()
    store.upsert = AsyncMock()
    return RAGPipeline(
        parser=parser,
        vision_describer=own_vision,
        embedder=embedder,
        vector_store=store,
        audit_logger=MagicMock(),
        version_manager=DocumentVersionManager(registry_path=str(tmp_path / "versions.json")),
        semantic_cache=False,
    )


class FakeDescriber:
    name = "fake/vision"

    def __init__(self, error: Exception | None = None):
        self.calls: list[tuple[str, str]] = []
        self.error = error

    async def describe(self, image_path, source_document, tenant_id=None):
        self.calls.append((image_path, source_document))
        assert Path(image_path).is_file()
        if self.error:
            raise self.error
        return DocumentElement(
            type="graph",
            text="Bar chart: revenue rising across 40 periods.",
            source_document=source_document,
            content_hash="chart-1",
        )


async def test_drawn_chart_pages_are_described_with_document_and_page(
    page_images_on, tmp_path, deck
):
    describer = FakeDescriber()
    pipeline = _pipeline(tmp_path, deck)

    result = await pipeline.ingest([str(deck)], tenant_id="t", vision_describer=describer)

    assert (result["num_images"], result["num_image_descriptions"]) == (1, 1)
    # Only the drawn page is sent, under the real file name; the rendered file is removed.
    assert [doc for _, doc in describer.calls] == [deck.name]
    assert not Path(describer.calls[0][0]).exists()
    stored = pipeline._vector_store.upsert.call_args.args[0]
    chart = [e for e in stored if e.type == "graph"]
    assert [(c.source_document, c.page_number) for c in chart] == [(deck.name, 1)]


async def test_the_call_describer_replaces_the_pipelines_own(page_images_on, tmp_path, deck):
    own = FakeDescriber()
    visitor = FakeDescriber()
    pipeline = _pipeline(tmp_path, deck, own_vision=own)

    await pipeline.ingest([str(deck)], tenant_id="t", vision_describer=visitor)

    assert own.calls == [] and len(visitor.calls) == 1


async def test_no_pages_are_rendered_when_vision_is_not_requested(page_images_on, tmp_path, deck):
    describer = FakeDescriber()
    pipeline = _pipeline(tmp_path, deck)

    await pipeline.ingest(
        [str(deck)], tenant_id="t", process_vision=False, vision_describer=describer
    )

    assert describer.calls == []


async def test_page_images_are_off_by_default(tmp_path, deck):
    reset_config()
    describer = FakeDescriber()
    await _pipeline(tmp_path, deck).ingest([str(deck)], tenant_id="t", vision_describer=describer)
    assert describer.calls == []


async def test_a_bad_key_stops_the_ingest_with_a_clear_error(page_images_on, tmp_path, deck):
    describer = FakeDescriber(error=AuthenticationError("The Gemini API key was rejected."))
    with pytest.raises(AuthenticationError):
        await _pipeline(tmp_path, deck).ingest(
            [str(deck)], tenant_id="t", vision_describer=describer
        )


async def test_search_results_say_which_passages_are_chart_descriptions(
    page_images_on, tmp_path, deck
):
    from filing_qa.components.retriever import BM25Index, HybridRetriever

    pipeline = _pipeline(tmp_path, deck)
    pipeline._vector_store.search = AsyncMock(return_value=[])
    pipeline._embedder.embed_query = AsyncMock(return_value=[1.0, 0.0])
    bm25 = BM25Index()
    pipeline._bm25_index = bm25
    pipeline._retriever = HybridRetriever(
        vector_store=pipeline._vector_store, embedder=pipeline._embedder, bm25_index=bm25
    )
    await pipeline.ingest([str(deck)], tenant_id="t", vision_describer=FakeDescriber())

    found = await pipeline.retrieve("bar chart revenue periods", tenant_id="t", top_k=5)

    kinds = {(c["kind"], c["page"]) for c in found["chunks"]}
    assert ("graph", 1) in kinds and ("text", 2) in kinds


def test_chart_prompt_asks_for_what_the_image_shows_only():
    from filing_qa.components.generator import FINANCIAL_RAG_SYSTEM_PROMPT
    from filing_qa.components.vision import FINANCIAL_CHART_PROMPT

    # A bar with no data label must not come back as a reported figure the model
    # remembers (e.g. 0.496M Tesla deliveries read off a bar reaching 0.5).
    assert "Never add figures from your own knowledge" in FINANCIAL_CHART_PROMPT
    assert "start it with '~'" in FINANCIAL_CHART_PROMPT
    assert "exact numbers" not in FINANCIAL_CHART_PROMPT
    assert 'written with "~" was read from a chart' in FINANCIAL_RAG_SYSTEM_PROMPT
