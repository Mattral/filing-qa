"""Each store can drop one document's data, and fails loudly when it cannot."""

from __future__ import annotations

import hashlib
from unittest.mock import AsyncMock, MagicMock

import pytest

from filing_qa.components.base import RetrievedChunk
from filing_qa.components.embedder import RedisEmbeddingCache
from filing_qa.components.knowledge_graph import Entity, InMemoryGraphStore, Relation
from filing_qa.components.retriever import BM25Index
from filing_qa.utils.exceptions import CacheError
from filing_qa.utils.semantic_cache import SemanticQueryCache


def _chunk(text: str, document_id: str, chunk_id: str) -> RetrievedChunk:
    return RetrievedChunk(
        text=text,
        score=0.0,
        source_document="acme.pdf",
        chunk_id=chunk_id,
        metadata={"document_id": document_id},
    )


# ── BM25 ──────────────────────────────────────────────────────────────────


def test_bm25_remove_document_drops_its_chunks_and_their_term_statistics():
    index = BM25Index()
    index.add(
        [
            _chunk("Confidential merger with Initech", "doc-old", "c1"),
            _chunk("Revenue was 42.3M", "doc-new", "c2"),
        ],
        tenant_id="acme",
    )
    index.add([_chunk("Confidential merger with Initech", "doc-old", "c1")], tenant_id="globex")

    assert index.remove_document("doc-old", tenant_id="acme") == 1

    assert index.search("merger Initech", tenant_id="acme") == []
    assert [c.chunk_id for c in index.search("revenue", tenant_id="acme")] == ["c2"]
    assert index.count("globex") == 1  # another tenant's copy is untouched
    assert index.remove_document("doc-old", tenant_id="acme") == 0  # repeat: nothing left


# ── Knowledge graph ───────────────────────────────────────────────────────


def _entity(name: str, document: str) -> Entity:
    return Entity(
        id=f"acme/{name}", type="COMPANY", name=name, source_document=document, tenant_id="acme"
    )


def test_graph_remove_document_drops_its_chunks_relations_and_orphan_entities():
    graph = InMemoryGraphStore()
    tesla, initech, globex = (_entity(n, "acme.pdf") for n in ("tesla", "initech", "globex"))
    old = _chunk("Tesla to acquire Initech", "doc-old", "c1")
    new = _chunk("Tesla competes with Globex", "doc-new", "c2")
    graph.add_chunk_extraction(
        old, [tesla, initech], [Relation(tesla.id, "ACQUIRES", initech.id, "acme.pdf")], "acme"
    )
    graph.add_chunk_extraction(
        new, [tesla, globex], [Relation(tesla.id, "COMPETES_WITH", globex.id, "acme.pdf")], "acme"
    )

    assert graph.remove_document("doc-old", tenant_id="acme") == 1

    assert graph.stats("acme") == {"entities": 2, "relations": 1, "chunks": 1}
    assert initech.id not in graph._entities  # only the deleted document mentioned it
    assert [c.text for _, c in graph.chunks_for_entity(tesla.id)] == [new.text]
    assert all(pred != "ACQUIRES" for pred, _, _ in graph._edges[tesla.id])
    assert graph.remove_document("doc-old", tenant_id="acme") == 0


def test_graph_delete_leaves_entities_of_other_documents_alone():
    graph = InMemoryGraphStore()
    globex = _entity("globex", "other.pdf")
    graph.add_entity(globex)  # known to the graph, but not from the deleted document
    tesla = _entity("tesla", "acme.pdf")
    graph.add_chunk_extraction(_chunk("Tesla", "doc-old", "c1"), [tesla], [], "acme")

    graph.remove_document("doc-old", tenant_id="acme")

    assert globex.id in graph._entities and tesla.id not in graph._entities


def test_graph_keeps_identical_text_from_two_documents_apart():
    graph = InMemoryGraphStore()
    tesla = _entity("tesla", "acme.pdf")
    for document_id in ("doc-old", "doc-new"):
        graph.add_chunk_extraction(_chunk("Tesla", document_id, "same"), [tesla], [], "acme")

    graph.remove_document("doc-old", tenant_id="acme")

    assert graph.stats("acme")["chunks"] == 1 and tesla.id in graph._entities


# ── Semantic cache ────────────────────────────────────────────────────────


async def test_semantic_cache_purge_removes_the_tenants_answers_only():
    cache = SemanticQueryCache(redis_url=None)
    for tenant in ("acme", "globex"):
        await cache.set("What was revenue?", [1.0, 0.0], {"answer": "42.3M"}, tenant_id=tenant)

    await cache.purge_tenant("acme")

    assert not (await cache.get([1.0, 0.0], tenant_id="acme")).hit
    assert (await cache.get([1.0, 0.0], tenant_id="globex")).hit


async def test_semantic_cache_purge_raises_when_redis_fails():
    cache = SemanticQueryCache(redis_url="redis://cache:6379/0")
    client = MagicMock()
    client.delete = AsyncMock(side_effect=ConnectionError("redis down"))
    cache._client = client

    with pytest.raises(ConnectionError):
        await cache.purge_tenant("acme")


async def test_semantic_cache_purge_raises_when_redis_is_unavailable(monkeypatch):
    cache = SemanticQueryCache(redis_url="redis://cache:6379/0")
    monkeypatch.setattr(cache, "_get_client", lambda: None)

    with pytest.raises(CacheError, match="not cleared"):
        await cache.purge_tenant("acme")


# ── Embedding cache ───────────────────────────────────────────────────────


async def test_embedding_cache_removes_the_vectors_of_the_given_text_hashes():
    cache = RedisEmbeddingCache("redis://cache:6379/0")
    client = MagicMock()
    client.delete = AsyncMock()
    cache._client = client

    digest = hashlib.sha256(b"Revenue was 42.3M").hexdigest()
    await cache.delete_hashes([digest, digest], "text-embedding-3-small")

    client.delete.assert_awaited_once_with(f"embed:text-embedding-3-small:{digest}")


async def test_embedding_cache_delete_raises_when_redis_is_unavailable(monkeypatch):
    cache = RedisEmbeddingCache("redis://cache:6379/0")
    monkeypatch.setattr(cache, "_get_client", lambda: None)

    with pytest.raises(CacheError, match="not removed"):
        await cache.delete_hashes(["abc"], "model")
