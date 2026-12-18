"""Vector store adapters against the real backends (no mocks).

Each adapter upserts chunks, is queried, then a fresh adapter instance (as a
restarted process would create) queries the same store again. Results must carry
the exact text, source, chunk id and page number that were written.

- deeplake runs when the package is installed (local dataset in a temp dir).
- qdrant runs when TEST_QDRANT_URL points at a Qdrant server.
- qdrant-local runs when qdrant-client is installed (Qdrant local mode, a folder, no server).
- pgvector runs when TEST_PGVECTOR_DSN points at Postgres with the vector extension.

CI provides the servers as service containers; locally these cases are skipped
with the reason shown.
"""

from __future__ import annotations

import importlib.util
import os
import uuid

import pytest

from filing_qa.components.base import DocumentElement, RetrievedChunk
from filing_qa.components.vector_store import build_vector_store
from filing_qa.config import reset_config

DIM = 8
SOURCE = "tesla_10q_q3_2023.pdf"
CHUNKS = [
    ("Total revenues were $23,350 million for the quarter.", 4),
    ("Operating cash flow was $3,308 million.", 7),
    ("Gross margin decreased to 17.9%.", 5),
]


def _vec(i: int) -> list[float]:
    """One-hot vectors, so each query has exactly one best match."""
    v = [0.0] * DIM
    v[i] = 1.0
    return v


def _elements(tenant: str) -> list[DocumentElement]:
    return [
        DocumentElement(
            type="text",
            text=text,
            source_document=SOURCE,
            page_number=page,
            content_hash=f"hash-{i}",
            tenant_id=tenant,
        )
        for i, (text, page) in enumerate(CHUNKS)
    ]


def _assert_chunk(chunk: RetrievedChunk, index: int) -> None:
    text, page = CHUNKS[index]
    assert type(chunk.text) is str and chunk.text == text
    assert type(chunk.source_document) is str and chunk.source_document == SOURCE
    assert type(chunk.page_number) is int and chunk.page_number == page
    assert type(chunk.chunk_id) is str and chunk.chunk_id == f"hash-{index}"
    assert type(chunk.score) is float


def _skip_unless(condition: bool, reason: str):
    return pytest.mark.skipif(not condition, reason=reason)


BACKENDS = [
    pytest.param(
        "deeplake",
        marks=_skip_unless(
            importlib.util.find_spec("deeplake") is not None, "deeplake not installed"
        ),
    ),
    pytest.param(
        "qdrant",
        marks=_skip_unless(bool(os.environ.get("TEST_QDRANT_URL")), "TEST_QDRANT_URL not set"),
    ),
    pytest.param(
        "qdrant-local",
        marks=_skip_unless(
            importlib.util.find_spec("qdrant_client") is not None, "qdrant-client not installed"
        ),
    ),
    pytest.param(
        "pgvector",
        marks=_skip_unless(bool(os.environ.get("TEST_PGVECTOR_DSN")), "TEST_PGVECTOR_DSN not set"),
    ),
]


@pytest.fixture
def backend_env(request, tmp_path, monkeypatch):
    provider = request.param
    name = f"roundtrip_{uuid.uuid4().hex[:10]}"
    monkeypatch.setenv("VECTOR_STORE_CONFIG__PROVIDER", provider)
    monkeypatch.setenv("VECTOR_STORE_CONFIG__EMBEDDING_DIM", str(DIM))
    monkeypatch.setenv("VECTOR_STORE_CONFIG__COLLECTION_NAME", name)
    if provider == "deeplake":
        monkeypatch.setenv("VECTOR_STORE_CONFIG__DATASET_PATH", str(tmp_path / name))
    elif provider == "qdrant":
        monkeypatch.setenv("VECTOR_STORE_CONFIG__QDRANT_URL", os.environ["TEST_QDRANT_URL"])
    elif provider == "qdrant-local":
        # Local mode: a folder on disk, no server.
        monkeypatch.setenv("VECTOR_STORE_CONFIG__PROVIDER", "qdrant")
        monkeypatch.setenv("VECTOR_STORE_CONFIG__QDRANT_PATH", str(tmp_path / name))
    elif provider == "pgvector":
        monkeypatch.setenv(
            "VECTOR_STORE_CONFIG__CONNECTION_STRING", os.environ["TEST_PGVECTOR_DSN"]
        )
    reset_config()
    yield provider
    reset_config()


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_env", BACKENDS, indirect=True)
async def test_upsert_query_reopen_query(backend_env):
    provider = "qdrant" if backend_env == "qdrant-local" else backend_env
    tenant = "acme"

    store = build_vector_store(provider)
    await store.initialize(tenant_id=tenant)
    await store.upsert(_elements(tenant), [_vec(i) for i in range(len(CHUNKS))], tenant_id=tenant)

    first = await store.search(_vec(1), top_k=2, tenant_id=tenant)
    assert len(first) == 2
    _assert_chunk(first[0], 1)
    assert first[0].score == pytest.approx(1.0, abs=1e-4)

    # A new instance holds no in-process state: everything must come from the store.
    reopened = build_vector_store(provider)
    await reopened.initialize(tenant_id=tenant)
    second = await reopened.search(_vec(2), top_k=3, tenant_id=tenant)
    assert len(second) == 3
    _assert_chunk(second[0], 2)
    assert sorted(c.chunk_id for c in second) == ["hash-0", "hash-1", "hash-2"]
    for chunk in second:
        _assert_chunk(chunk, int(chunk.chunk_id.split("-")[1]))


@pytest.mark.asyncio
@pytest.mark.skipif(
    importlib.util.find_spec("qdrant_client") is None, reason="qdrant-client not installed"
)
async def test_qdrant_local_mode_persists_to_disk(tmp_path, monkeypatch):
    """Data written in local mode is read back by a new client after the first one closes."""
    from filing_qa.components.vector_store import qdrant_adapter

    monkeypatch.setenv("VECTOR_STORE_CONFIG__PROVIDER", "qdrant")
    monkeypatch.setenv("VECTOR_STORE_CONFIG__EMBEDDING_DIM", str(DIM))
    monkeypatch.setenv("VECTOR_STORE_CONFIG__QDRANT_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setattr(qdrant_adapter, "_LOCAL_CLIENTS", {})
    reset_config()

    store = build_vector_store("qdrant")
    await store.initialize(tenant_id="acme")
    await store.upsert(_elements("acme"), [_vec(i) for i in range(len(CHUNKS))], tenant_id="acme")
    await store._get_async_client().close()
    qdrant_adapter._LOCAL_CLIENTS.clear()  # as if the process restarted

    reopened = build_vector_store("qdrant")
    hits = await reopened.search(_vec(1), top_k=1, tenant_id="acme")
    _assert_chunk(hits[0], 1)
    await reopened._get_async_client().close()
    reset_config()


@pytest.mark.asyncio
@pytest.mark.skipif(
    importlib.util.find_spec("qdrant_client") is None, reason="qdrant-client not installed"
)
async def test_identical_text_in_two_documents_keeps_both_chunks(tmp_path, monkeypatch):
    """Point IDs used to come from the text hash alone, so the second chunk replaced the first."""
    from filing_qa.components.vector_store import qdrant_adapter

    monkeypatch.setenv("VECTOR_STORE_CONFIG__PROVIDER", "qdrant")
    monkeypatch.setenv("VECTOR_STORE_CONFIG__EMBEDDING_DIM", str(DIM))
    monkeypatch.setenv("VECTOR_STORE_CONFIG__QDRANT_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setattr(qdrant_adapter, "_LOCAL_CLIENTS", {})
    reset_config()
    text = "Forward-looking statements involve risks and uncertainties."
    elements = [
        DocumentElement(
            type="text", text=text, source_document=doc, page_number=2, content_hash="same"
        )
        for doc in ("10k_2023.pdf", "10k_2024.pdf")
    ]
    store = build_vector_store("qdrant")
    await store.initialize(tenant_id="acme")
    await store.upsert(elements, [_vec(0), _vec(0)], tenant_id="acme")
    hits = await store.search(_vec(0), top_k=5, tenant_id="acme")
    assert sorted(h.source_document for h in hits) == ["10k_2023.pdf", "10k_2024.pdf"]
    await store._get_async_client().close()
    reset_config()


def _document(tenant: str, document_id: str, indices: list[int]) -> list[DocumentElement]:
    return [
        DocumentElement(
            type="text",
            text=CHUNKS[i][0],
            source_document=SOURCE,
            page_number=CHUNKS[i][1],
            content_hash=f"hash-{i}",
            tenant_id=tenant,
            metadata={"document_id": document_id},
        )
        for i in indices
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_env", [pytest.param("memory"), *BACKENDS], indirect=True)
async def test_delete_document_removes_only_its_chunks_and_survives_reopen(backend_env):
    provider = "qdrant" if backend_env == "qdrant-local" else backend_env
    store = build_vector_store(provider)
    for tenant in ("acme", "globex"):
        await store.initialize(tenant_id=tenant)
        # Two documents with the same file name; doc-old holds chunks 0 and 1.
        await store.upsert(
            _document(tenant, "doc-old", [0, 1]) + _document(tenant, "doc-new", [2]),
            [_vec(0), _vec(1), _vec(2)],
            tenant_id=tenant,
        )

    removed = await store.delete_document("doc-old", tenant_id="acme")

    assert sorted(removed) == sorted([CHUNKS[0][0], CHUNKS[1][0]])
    if provider != "memory":  # a new instance must see the delete too
        store = build_vector_store(provider)
        await store.initialize(tenant_id="acme")
    left = await store.search(_vec(0), top_k=10, tenant_id="acme")
    assert [c.chunk_id for c in left] == ["hash-2"]
    other = await store.search(_vec(0), top_k=10, tenant_id="globex")
    assert sorted(c.chunk_id for c in other) == ["hash-0", "hash-1", "hash-2"]
    # Deleting again is not an error: there is nothing left to remove.
    assert await store.delete_document("doc-old", tenant_id="acme") == []


@pytest.mark.asyncio
@pytest.mark.skipif(importlib.util.find_spec("deeplake") is None, reason="deeplake not installed")
async def test_deeplake_dataset_from_before_document_ids_gains_the_column(tmp_path, monkeypatch):
    import deeplake
    import numpy as np

    path = tmp_path / "legacy"
    legacy = deeplake.empty(str(path))
    with legacy:
        legacy.create_tensor("embedding", htype="embedding", dtype="float32")
        for name in (
            "text",
            "source_document",
            "page_number",
            "element_type",
            "content_hash",
            "tenant_id",
        ):
            legacy.create_tensor(name, htype="text")
        legacy.embedding.extend(np.array([_vec(0)], dtype="float32"))
        for name, value in (
            ("text", CHUNKS[0][0]),
            ("source_document", SOURCE),
            ("page_number", "4"),
            ("element_type", "text"),
            ("content_hash", "hash-0"),
            ("tenant_id", ""),
        ):
            legacy[name].extend([value])
    monkeypatch.setenv("VECTOR_STORE_CONFIG__PROVIDER", "deeplake")
    monkeypatch.setenv("VECTOR_STORE_CONFIG__DATASET_PATH", str(path))
    reset_config()

    store = build_vector_store("deeplake")
    await store.upsert(_document("default", "doc-new", [1]), [_vec(1)], tenant_id="default")
    assert await store.delete_document("doc-new") == [CHUNKS[1][0]]

    left = await store.search(_vec(0), top_k=5)
    assert [c.chunk_id for c in left] == ["hash-0"]  # the old row is kept, with an empty ID
    reset_config()
