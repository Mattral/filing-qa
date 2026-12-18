"""Deleting a document removes it from every store, through the real pipeline."""

from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from filing_qa.components.base import DocumentElement
from filing_qa.components.retriever import BM25Index, HybridRetriever
from filing_qa.components.vector_store import InMemoryVectorStore
from filing_qa.components.version_manager import DocumentVersionManager, file_document_id
from filing_qa.pipeline import RAGPipeline
from filing_qa.utils.semantic_cache import SemanticQueryCache

SECRET = "Acme plans a confidential merger with Initech in Q1."
KEEP = "Acme revenue was 42.3M in the third quarter."


class FakeEmbedder:
    """Same vector for every text, so search returns every chunk of the tenant."""

    name = "fake"
    dimension = 2

    def __init__(self):
        self.forgotten: list[str] = []

    async def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]

    async def embed_query(self, query):
        return [1.0, 0.0]

    async def forget(self, text_hashes):
        self.forgotten.extend(text_hashes)


def _parser(texts_by_name):
    async def parse_batch(paths, tenant_id=None):
        return [
            DocumentElement(
                type="text",
                text=text,
                source_document=Path(p).name,
                page_number=i + 1,
                content_hash=hashlib.sha256(text.encode()).hexdigest()[:12],
            )
            for p in paths
            for i, text in enumerate(texts_by_name[Path(p).name])
        ]

    parser = MagicMock()
    parser.name = "fake"
    parser.parse_batch = AsyncMock(side_effect=parse_batch)
    return parser


@pytest.fixture
def setup(tmp_path):
    store, bm25, embedder = InMemoryVectorStore(), BM25Index(), FakeEmbedder()
    cache = SemanticQueryCache(redis_url=None)
    audit = MagicMock()
    pipeline = RAGPipeline(
        parser=_parser({"merger.pdf": [SECRET], "results.pdf": [KEEP]}),
        embedder=embedder,
        vector_store=store,
        retriever=HybridRetriever(vector_store=store, embedder=embedder, bm25_index=bm25),
        audit_logger=audit,
        version_manager=DocumentVersionManager(str(tmp_path / "documents.json")),
        semantic_cache=cache,
    )
    pipeline._bm25_index = bm25

    def pdf(folder: str, name: str, content: bytes) -> str:
        path = tmp_path / folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return str(path)

    return pipeline, store, bm25, embedder, cache, audit, pdf


async def _texts(pipeline, tenant):
    found = await pipeline.retrieve("confidential merger Initech revenue", tenant_id=tenant)
    return {c["text"] for c in found["chunks"]}


async def test_delete_removes_the_document_everywhere_and_only_there(setup):
    pipeline, store, bm25, embedder, cache, audit, pdf = setup
    merger = pdf("a", "merger.pdf", b"%PDF acme merger")
    await pipeline.ingest([merger, pdf("a", "results.pdf", b"%PDF results")], tenant_id="acme")
    # Another tenant uploads a different file with the same name.
    await pipeline.ingest([pdf("b", "merger.pdf", b"%PDF globex merger")], tenant_id="globex")
    await cache.set("Is there a merger?", [1.0, 0.0], {"answer": SECRET}, tenant_id="acme")
    assert SECRET in await _texts(pipeline, "acme")

    document_id = file_document_id(merger)
    result = await pipeline.delete_document(document_id, tenant_id="acme")

    assert result == {"status": "deleted", "document_id": document_id}
    assert await _texts(pipeline, "acme") == {KEEP}
    assert bm25.search("confidential merger Initech", tenant_id="acme") == []
    assert not (await cache.get([1.0, 0.0], tenant_id="acme")).hit
    assert embedder.forgotten == [hashlib.sha256(SECRET.encode()).hexdigest()]
    assert SECRET in await _texts(pipeline, "globex")
    statuses = {d["filename"]: d["status"] for d in await pipeline.list_documents("acme")}
    assert statuses == {"merger.pdf": "deleted", "results.pdf": "indexed"}
    audit.log_deletion.assert_called_once_with("acme", document_id, reason="user_request")

    # Deleting again succeeds: every step is a no-op now.
    again = await pipeline.delete_document(document_id, tenant_id="acme")
    assert again["status"] == "deleted"


async def test_a_failed_step_reports_incomplete_and_a_retry_finishes_the_job(setup):
    pipeline, store, bm25, embedder, cache, audit, pdf = setup
    merger = pdf("a", "merger.pdf", b"%PDF acme merger")
    await pipeline.ingest([merger], tenant_id="acme")
    document_id = file_document_id(merger)

    # The vector store delete works, but the embedding cache is unreachable.
    embedder.forget = AsyncMock(side_effect=ConnectionError("redis down"))
    result = await pipeline.delete_document(document_id, tenant_id="acme")

    assert result == {
        "status": "deletion_incomplete",
        "document_id": document_id,
        "failed_steps": ["embedding_cache"],
    }
    record = pipeline._version_manager.get(document_id, "acme")
    assert record.status == "deletion_incomplete"
    secret_hash = hashlib.sha256(SECRET.encode()).hexdigest()
    assert record.pending_text_hashes == [secret_hash]  # hashes only, never text
    audit.log_deletion.assert_not_called()

    # The chunks are already gone from the store; the retry still removes the vectors.
    embedder.forget = AsyncMock()
    retry = await pipeline.delete_document(document_id, tenant_id="acme")
    assert retry["status"] == "deleted"
    embedder.forget.assert_awaited_once_with([secret_hash])
    assert pipeline._version_manager.get(document_id, "acme").pending_text_hashes == []


async def test_a_failing_vector_store_is_never_reported_as_deleted(setup):
    pipeline, store, bm25, embedder, cache, audit, pdf = setup
    merger = pdf("a", "merger.pdf", b"%PDF acme merger")
    await pipeline.ingest([merger], tenant_id="acme")
    store.delete_document = AsyncMock(side_effect=ConnectionError("store down"))

    result = await pipeline.delete_document(file_document_id(merger), tenant_id="acme")

    assert result["status"] == "deletion_incomplete"
    assert result["failed_steps"] == ["vector_store"]
    assert SECRET in {item["element"].text for item in store._data["acme"]}


async def test_an_unknown_document_is_not_found_and_leaves_no_record(setup):
    pipeline, *_ = setup
    assert (await pipeline.delete_document("0" * 32, tenant_id="acme"))["status"] == "not_found"
    assert await pipeline.list_documents("acme") == []


async def test_a_document_can_be_ingested_again_after_delete(setup):
    pipeline, store, bm25, embedder, cache, audit, pdf = setup
    merger = pdf("a", "merger.pdf", b"%PDF acme merger")
    await pipeline.ingest([merger], tenant_id="acme")
    await pipeline.delete_document(file_document_id(merger), tenant_id="acme")

    result = await pipeline.ingest([merger], tenant_id="acme")

    assert result["documents"][0]["status"] == "indexed"
    assert SECRET in await _texts(pipeline, "acme")
