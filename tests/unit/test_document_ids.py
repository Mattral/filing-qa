"""Every indexed chunk carries the ID of the file it came from (what deletes go by)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from filing_qa.components.base import DocumentElement, RetrievedChunk
from filing_qa.components.retriever import BM25Index
from filing_qa.components.vector_store import InMemoryVectorStore
from filing_qa.components.vector_store.qdrant_adapter import _point_id
from filing_qa.components.version_manager import DocumentVersionManager, file_document_id
from filing_qa.pipeline import RAGPipeline
from filing_qa.utils.exceptions import IngestionError

BOILERPLATE = "Forward-looking statements involve risks and uncertainties."


def _elem(text: str, source: str, page: int = 1) -> DocumentElement:
    return DocumentElement(
        type="text", text=text, source_document=source, page_number=page, content_hash=text[:8]
    )


def _parser_for(elements_by_name):
    """A parser returning the given elements for each file name it is asked about."""

    async def parse_batch(paths, tenant_id=None):
        from pathlib import Path

        return [e for p in paths for e in elements_by_name[Path(p).name]]

    parser = MagicMock()
    parser.name = "fake"
    parser.parse_batch = AsyncMock(side_effect=parse_batch)
    return parser


@pytest.fixture
def pipeline_factory(tmp_path):
    def build(elements_by_name):
        embedder = MagicMock()
        embedder.embed = AsyncMock(side_effect=lambda texts: [[1.0, 0.0] for _ in texts])
        store = InMemoryVectorStore()
        bm25 = BM25Index()
        pipeline = RAGPipeline(
            parser=_parser_for(elements_by_name),
            embedder=embedder,
            vector_store=store,
            audit_logger=MagicMock(),
            version_manager=DocumentVersionManager(str(tmp_path / "documents.json")),
            semantic_cache=False,
        )
        pipeline._bm25_index = bm25
        return pipeline, store, bm25

    return build


def _write(tmp_path, folder: str, name: str, content: bytes) -> str:
    path = tmp_path / folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return str(path)


async def test_every_chunk_in_every_store_carries_its_document_id(tmp_path, pipeline_factory):
    pdf = _write(tmp_path, "up", "acme.pdf", b"%PDF acme")
    pipeline, store, bm25 = pipeline_factory(
        {"acme.pdf": [_elem("Revenue was 42.3M", "acme.pdf"), _elem(BOILERPLATE, "acme.pdf", 9)]}
    )

    result = await pipeline.ingest([pdf], tenant_id="acme", process_vision=False)

    document_id = file_document_id(pdf)
    assert result["documents"] == [
        {"filename": "acme.pdf", "document_id": document_id, "status": "indexed"}
    ]
    stored = [item["element"] for item in store._data["acme"]]
    assert {e.metadata["document_id"] for e in stored} == {document_id}
    indexed = bm25.search("revenue forward looking", tenant_id="acme")
    assert indexed and {c.metadata["document_id"] for c in indexed} == {document_id}
    assert [d["document_id"] for d in await pipeline.list_documents("acme")] == [document_id]


async def test_the_same_bytes_from_another_upload_folder_are_unchanged(tmp_path, pipeline_factory):
    # API uploads land in a new temp folder each time; the ID must not depend on it.
    first = _write(tmp_path, "upload-1", "acme.pdf", b"%PDF acme")
    second = _write(tmp_path, "upload-2", "acme.pdf", b"%PDF acme")
    pipeline, _, _ = pipeline_factory({"acme.pdf": [_elem("Revenue was 42.3M", "acme.pdf")]})

    await pipeline.ingest([first], tenant_id="acme", process_vision=False)
    again = await pipeline.ingest([second], tenant_id="acme", process_vision=False)

    assert again["num_files"] == 0
    assert again["documents"][0]["status"] == "unchanged"
    assert pipeline._parser.parse_batch.await_count == 1


async def test_a_changed_file_with_the_same_name_is_a_second_document(tmp_path, pipeline_factory):
    v1 = _write(tmp_path, "a", "acme.pdf", b"%PDF version 1")
    v2 = _write(tmp_path, "b", "acme.pdf", b"%PDF version 2")
    pipeline, _, bm25 = pipeline_factory({"acme.pdf": [_elem(BOILERPLATE, "acme.pdf")]})

    await pipeline.ingest([v1], tenant_id="acme", process_vision=False)
    await pipeline.ingest([v2], tenant_id="acme", process_vision=False)

    ids = [d["document_id"] for d in await pipeline.list_documents("acme")]
    assert ids == [file_document_id(v1), file_document_id(v2)]
    # Same text, page and file name in both: still one BM25 entry per document.
    assert bm25.count("acme") == 2


async def test_two_different_files_with_one_name_in_a_call_are_refused(tmp_path, pipeline_factory):
    a = _write(tmp_path, "a", "acme.pdf", b"%PDF one")
    b = _write(tmp_path, "b", "acme.pdf", b"%PDF two")
    pipeline, _, _ = pipeline_factory({"acme.pdf": []})

    with pytest.raises(IngestionError, match="Two different files named 'acme.pdf'"):
        await pipeline.ingest([a, b], tenant_id="acme", process_vision=False)


async def test_a_chunk_naming_an_unknown_file_is_not_indexed(tmp_path, pipeline_factory):
    pdf = _write(tmp_path, "up", "acme.pdf", b"%PDF acme")
    pipeline, store, _ = pipeline_factory({"acme.pdf": [_elem("Revenue", "elsewhere.pdf")]})

    with pytest.raises(IngestionError, match="elsewhere.pdf"):
        await pipeline.ingest([pdf], tenant_id="acme", process_vision=False)
    assert store._data.get("acme", []) == []


def test_bm25_keeps_identical_text_from_two_documents_apart():
    index = BM25Index()
    chunks = [
        RetrievedChunk(
            text=BOILERPLATE,
            score=0,
            source_document="acme.pdf",
            chunk_id="same",
            metadata={"document_id": doc},
        )
        for doc in ("doc-1", "doc-2", "doc-1")
    ]
    index.add(chunks, tenant_id="acme")
    assert index.count("acme") == 2


def test_qdrant_point_ids_differ_between_documents_with_the_same_file_name():
    def element(document_id):
        return DocumentElement(
            type="text",
            text=BOILERPLATE,
            source_document="acme.pdf",
            page_number=1,
            content_hash="same",
            metadata={"document_id": document_id},
        )

    assert _point_id(element("doc-1"), 0) != _point_id(element("doc-2"), 0)
    assert _point_id(element("doc-1"), 0) == _point_id(element("doc-1"), 5)
