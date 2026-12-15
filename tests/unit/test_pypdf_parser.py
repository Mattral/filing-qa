"""pypdf as a first-class parser: text layer only, no extra dependencies."""

from __future__ import annotations

from pathlib import Path

import pytest

from filing_qa.components.parser import PyPDFParser, _split_page, build_parser
from filing_qa.utils.exceptions import PDFParsingError

FIXTURE = str(Path(__file__).parents[1] / "fixtures" / "smoke_filing.pdf")


@pytest.mark.asyncio
async def test_parses_the_fixture_with_correct_pages_and_label():
    elements = await PyPDFParser().parse(FIXTURE, tenant_id="t")
    assert [e.page_number for e in elements] == [1, 2]
    assert {e.metadata["parser"] for e in elements} == {"pypdf"}
    assert all("parser_fallback_from" not in e.metadata for e in elements)
    assert {e.source_document for e in elements} == {"smoke_filing.pdf"}
    assert "Operating cash flow was 3,308 million dollars" in elements[1].text
    assert all(e.tenant_id == "t" for e in elements)


def test_factory_builds_pypdf():
    assert isinstance(build_parser("pypdf"), PyPDFParser)


def test_long_page_is_split_at_line_breaks_within_the_limit():
    text = "\n".join(f"line {i} " + "x" * 30 for i in range(100))
    pieces = _split_page(text, 400)
    assert len(pieces) > 1
    assert all(len(p) <= 400 for p in pieces)
    assert "".join(p.replace("\n", "") for p in pieces) == text.replace("\n", "")


def test_overlong_single_line_is_cut():
    assert [len(p) for p in _split_page("y" * 1000, 400)] == [400, 400, 200]


def test_short_and_empty_pages():
    assert _split_page("short page", 400) == ["short page"]
    assert _split_page("", 400) == []
    assert _split_page("  \n ", 400) == []


@pytest.mark.asyncio
async def test_unreadable_file_raises(tmp_path):
    bad = tmp_path / "broken.pdf"
    bad.write_bytes(b"not a pdf")
    with pytest.raises(PDFParsingError, match="pypdf failed on broken.pdf"):
        await PyPDFParser().parse(str(bad))


@pytest.mark.asyncio
async def test_batch_raises_instead_of_dropping_a_failed_file(tmp_path):
    bad = tmp_path / "broken.pdf"
    bad.write_bytes(b"not a pdf")
    with pytest.raises(PDFParsingError, match="Could not parse: broken.pdf"):
        await PyPDFParser().parse_batch([FIXTURE, str(bad)])
