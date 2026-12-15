"""PDF Parser implementations: Unstructured (default), Docling, Marker.

All implement BaseParser. Switch provider via config without code changes.
"""

from __future__ import annotations

import asyncio
import hashlib
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, List, Optional

import structlog

from filing_qa.components.base import BaseParser, DocumentElement
from filing_qa.config import get_config
from filing_qa.utils.deps import require_package
from filing_qa.utils.exceptions import ConfigurationError, PDFParsingError
from filing_qa.utils.telemetry import async_trace_span, record_document_parsed

logger = structlog.get_logger(__name__)


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def pdf_image_dir(pdf_path: str) -> Path:
    """Where images extracted from a PDF are written: next to it, in "<stem>_images/"."""
    path = Path(pdf_path)
    return path.parent / f"{path.stem}_images"


def _group_by_page(elements: List[Any]) -> List[List[Any]]:
    """Consecutive runs of partition elements on the same page; page breaks dropped."""
    groups: List[List[Any]] = []
    current_page: Any = object()
    for element in elements:
        if type(element).__name__ == "PageBreak":
            continue
        page = getattr(getattr(element, "metadata", None), "page_number", None)
        if not groups or page != current_page:
            groups.append([])
            current_page = page
        groups[-1].append(element)
    return groups


_PARSER_KEY = "PDF_PARSING_CONFIG__PRIMARY_PARSER"


def _split_page(text: str, max_chars: int) -> List[str]:
    """Split one page's text into pieces of at most max_chars, at line breaks."""
    if not text.strip():
        return []  # blank page: no element
    if len(text) <= max_chars:
        return [text]
    pieces: List[str] = []
    current = ""
    for line in text.splitlines(keepends=True):
        while len(line) > max_chars:  # a single overlong line: cut at whitespace if possible
            if current:
                pieces.append(current)
                current = ""
            cut = line.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            pieces.append(line[:cut])
            line = line[cut:].lstrip(" ")
        if len(current) + len(line) > max_chars and current:
            pieces.append(current)
            current = ""
        current += line
    if current:
        pieces.append(current)
    return [piece.strip() for piece in pieces if piece.strip()]


def _parse_with_pypdf(
    file_path: str, tenant_id: Optional[str], max_chars: int, metadata: dict
) -> List[DocumentElement]:
    """The PDF's text layer via pypdf: chunks never span pages (no tables, no OCR)."""
    import pypdf

    source = Path(file_path).name
    now = datetime.now(UTC).isoformat()
    elements: List[DocumentElement] = []
    with open(file_path, "rb") as f:
        reader = pypdf.PdfReader(f)
        for page_num, page in enumerate(reader.pages, 1):
            for piece in _split_page((page.extract_text() or "").strip(), max_chars):
                elements.append(
                    DocumentElement(
                        type="text",
                        text=piece,
                        source_document=source,
                        page_number=page_num,
                        ingest_timestamp=now,
                        content_hash=_content_hash(piece),
                        tenant_id=tenant_id,
                        metadata=dict(metadata),
                    )
                )
    return elements


async def _parse_batch_strict(parser: BaseParser, file_paths: List[str], tenant_id) -> list:
    """Parse files concurrently; a failed file raises instead of being dropped."""
    results = await asyncio.gather(
        *(parser.parse(fp, tenant_id=tenant_id) for fp in file_paths), return_exceptions=True
    )
    elements: List[DocumentElement] = []
    failed = []
    for fp, result in zip(file_paths, results, strict=True):
        if isinstance(result, BaseException):
            logger.error("batch_parse_file_failed", file=fp, error=str(result))
            failed.append(Path(fp).name)
        else:
            elements.extend(result)
    if failed:
        raise PDFParsingError(f"Could not parse: {', '.join(failed)}")
    return elements


class PyPDFParser(BaseParser):
    """Text-layer parser with no extra dependencies (pypdf is a core dependency).

    Page-accurate and fast, but it reads no tables as tables, runs no OCR and
    sees no images. Use the unstructured hi_res parser for those.
    """

    def __init__(self) -> None:
        self._cfg = get_config().pdf_parsing_config

    @property
    def name(self) -> str:
        return "pypdf"

    async def parse(self, file_path: str, tenant_id: Optional[str] = None) -> List[DocumentElement]:
        try:
            elements = await asyncio.to_thread(
                _parse_with_pypdf,
                file_path,
                tenant_id,
                self._cfg.max_characters,
                {"parser": "pypdf"},
            )
        except Exception as exc:
            raise PDFParsingError(
                f"pypdf failed on {Path(file_path).name}: {type(exc).__name__}",
                file_path=file_path,
            ) from exc
        record_document_parsed("pypdf")
        logger.info("pypdf_parse_complete", file=Path(file_path).name, num_chunks=len(elements))
        return elements

    async def parse_batch(
        self, file_paths: List[str], tenant_id: Optional[str] = None
    ) -> List[DocumentElement]:
        return await _parse_batch_strict(self, file_paths, tenant_id)


class UnstructuredParser(BaseParser):
    """Parser backed by unstructured.io — good general-purpose baseline."""

    def __init__(self) -> None:
        self._cfg = get_config().pdf_parsing_config
        # Checked here so a missing piece stops startup instead of degrading every parse.
        require_package(
            "unstructured.partition.pdf",
            "PDF parser 'unstructured'",
            "pip install 'filing-qa[parsing]'",
            _PARSER_KEY,
        )
        if self._cfg.unstructured_strategy == "hi_res":
            require_package(
                "unstructured_inference",
                "PDF_PARSING_CONFIG__UNSTRUCTURED_STRATEGY=hi_res",
                "pip install 'filing-qa[parsing]'",
                "PDF_PARSING_CONFIG__UNSTRUCTURED_STRATEGY",
            )
            if shutil.which("tesseract") is None:
                raise ConfigurationError(
                    "PDF_PARSING_CONFIG__UNSTRUCTURED_STRATEGY=hi_res needs the tesseract "
                    "OCR binary on PATH (apt-get install tesseract-ocr), or set the strategy "
                    "to 'fast'",
                    config_key="PDF_PARSING_CONFIG__UNSTRUCTURED_STRATEGY",
                )

    @property
    def name(self) -> str:
        return "unstructured"

    @property
    def variant(self) -> str:
        """Parser and strategy as recorded per document, e.g. "unstructured/hi_res"."""
        return f"unstructured/{self._cfg.unstructured_strategy}"

    async def parse(self, file_path: str, tenant_id: Optional[str] = None) -> List[DocumentElement]:
        async with async_trace_span(
            "parse_document", {"parser": self.name, "file": Path(file_path).name}
        ):
            return await asyncio.to_thread(self._parse_sync, file_path, tenant_id)

    def _parse_sync(self, file_path: str, tenant_id: Optional[str]) -> List[DocumentElement]:
        try:
            from unstructured.chunking.title import chunk_by_title
            from unstructured.partition.pdf import partition_pdf
        except ImportError as exc:
            return self._fallback(file_path, tenant_id, exc)

        try:
            raw = partition_pdf(
                filename=file_path,
                strategy=self._cfg.unstructured_strategy,
                infer_table_structure=self._cfg.infer_table_structure,
                extract_images_in_pdf=self._cfg.extract_images,
                # Without this, unstructured writes figures to ./figures in the working
                # directory (not writable in the image), and the vision step never finds them.
                extract_image_block_output_dir=str(pdf_image_dir(file_path)),
                include_page_breaks=True,
            )
            # A chunk carries one page number, so chunks must not span pages, or text
            # after a page break is cited to the chunk's first page. chunk_by_title's
            # small-section combining merges across pages even with
            # multipage_sections=False, so each page is chunked on its own.
            chunks = []
            for page_elements in _group_by_page(raw):
                chunks.extend(
                    chunk_by_title(
                        page_elements,
                        multipage_sections=False,
                        max_characters=self._cfg.max_characters,
                        new_after_n_chars=self._cfg.new_after_n_chars,
                        combine_text_under_n_chars=self._cfg.combine_text_under_n_chars,
                    )
                )
            now = datetime.now(UTC).isoformat()
            source = Path(file_path).name
            elements = []
            for chunk in chunks:
                text = str(chunk).strip()
                if not text:
                    continue
                page = getattr(chunk.metadata, "page_number", None)
                element_type = type(chunk).__name__.lower()
                if "table" in element_type:
                    etype = "table"
                elif "image" in element_type or "figure" in element_type:
                    etype = "image"
                else:
                    etype = "text"
                elements.append(
                    DocumentElement(
                        type=etype,
                        text=text,
                        source_document=source,
                        page_number=page,
                        ingest_timestamp=now,
                        content_hash=_content_hash(text),
                        tenant_id=tenant_id,
                        metadata={"parser": self.variant, "raw_type": element_type},
                    )
                )
            logger.info(
                "unstructured_parse_complete",
                file=source,
                parser=self.variant,
                num_chunks=len(elements),
            )
            record_document_parsed(self.variant)
            return elements
        except Exception as exc:
            return self._fallback(file_path, tenant_id, exc)

    def _fallback(
        self, file_path: str, tenant_id: Optional[str], exc: BaseException
    ) -> List[DocumentElement]:
        """Use the configured fallback parser, or fail the document if none is configured."""
        fallback = self._cfg.fallback_parser
        if fallback == "none":
            raise PDFParsingError(
                f"{self.variant} failed on {Path(file_path).name}: {type(exc).__name__}",
                file_path=file_path,
            ) from exc
        logger.warning(
            "pdf_parser_fallback",
            file=Path(file_path).name,
            primary=self.variant,
            fallback=fallback,
            error_type=type(exc).__name__,
            error=str(exc)[:300],
        )
        elements = self._fallback_parse(file_path, tenant_id)
        record_document_parsed(fallback, fallback_from=self.variant)
        return elements

    def _fallback_parse(self, file_path: str, tenant_id: Optional[str]) -> List[DocumentElement]:
        """Fallback: the PDF's text layer via pypdf (no tables/OCR); chunks never span pages."""
        try:
            return _parse_with_pypdf(
                file_path,
                tenant_id,
                self._cfg.max_characters,
                {"parser": "pypdf", "parser_fallback_from": self.variant},
            )
        except Exception as exc:
            logger.error("fallback_parse_failed", file=file_path, error=str(exc))
            raise PDFParsingError(
                f"pypdf fallback failed on {Path(file_path).name}: {type(exc).__name__}",
                file_path=file_path,
            ) from exc

    async def parse_batch(
        self, file_paths: List[str], tenant_id: Optional[str] = None
    ) -> List[DocumentElement]:
        tasks = [self.parse(fp, tenant_id=tenant_id) for fp in file_paths]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        elements: List[DocumentElement] = []
        failed = []
        for fp, result in zip(file_paths, results, strict=True):
            if isinstance(result, BaseException):
                logger.error("batch_parse_file_failed", file=fp, error=str(result))
                failed.append(Path(fp).name)
            else:
                elements.extend(result)
        if failed:
            # Dropping a document here would report a successful ingest with missing data.
            raise PDFParsingError(f"Could not parse: {', '.join(failed)}")
        return elements


class DoclingParser(BaseParser):
    """IBM Docling parser — superior table/layout extraction."""

    def __init__(self) -> None:
        require_package(
            "docling.document_converter",
            "PDF parser 'docling'",
            "pip install 'filing-qa[docling]'",
            _PARSER_KEY,
        )

    @property
    def name(self) -> str:
        return "docling"

    async def parse(self, file_path: str, tenant_id: Optional[str] = None) -> List[DocumentElement]:
        return await asyncio.to_thread(self._parse_sync, file_path, tenant_id)

    def _parse_sync(self, file_path: str, tenant_id: Optional[str]) -> List[DocumentElement]:
        from docling.document_converter import DocumentConverter

        converter = DocumentConverter()
        result = converter.convert(file_path)
        now = datetime.now(UTC).isoformat()
        source = Path(file_path).name
        elements = []
        for page in result.pages:
            for element in page.elements:
                text = getattr(element, "text", "").strip()
                if not text:
                    continue
                etype = "table" if "table" in type(element).__name__.lower() else "text"
                elements.append(
                    DocumentElement(
                        type=etype,
                        text=text,
                        source_document=source,
                        page_number=getattr(page, "page_no", None),
                        ingest_timestamp=now,
                        content_hash=_content_hash(text),
                        tenant_id=tenant_id,
                        metadata={"parser": self.name},
                    )
                )
        logger.info("docling_parse_complete", file=source, num_elements=len(elements))
        return elements

    async def parse_batch(
        self, file_paths: List[str], tenant_id: Optional[str] = None
    ) -> List[DocumentElement]:
        tasks = [self.parse(fp, tenant_id=tenant_id) for fp in file_paths]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        elements: List[DocumentElement] = []
        failed = []
        for fp, result in zip(file_paths, results, strict=True):
            if isinstance(result, BaseException):
                logger.error("docling_batch_file_failed", file=fp, error=str(result))
                failed.append(Path(fp).name)
            else:
                elements.extend(result)
        if failed:
            raise PDFParsingError(f"Could not parse: {', '.join(failed)}")
        return elements


def build_parser(provider: Optional[str] = None) -> BaseParser:
    """Factory: the parser named in config or by argument. Unknown names raise."""
    name = provider or get_config().pdf_parsing_config.primary_parser
    if name == "pypdf":
        return PyPDFParser()
    if name == "unstructured":
        return UnstructuredParser()
    if name == "docling":
        return DoclingParser()
    if name == "marker":
        from filing_qa.components.parser.marker_adapter import MarkerParser

        return MarkerParser()
    raise ConfigurationError(
        f"Unknown PDF parser {name!r}; expected unstructured, pypdf, docling or marker",
        config_key=_PARSER_KEY,
    )
