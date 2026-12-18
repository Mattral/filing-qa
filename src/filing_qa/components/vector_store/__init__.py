"""Vector store implementations: Qdrant (default), pgvector, DeepLake, in-memory.

All implement BaseVectorStore with multi-tenant namespace isolation.
"""

from __future__ import annotations

import asyncio
import os
import shutil
from typing import Any, Dict, List, Optional

import structlog

from filing_qa.components.base import BaseVectorStore, DocumentElement, RetrievedChunk
from filing_qa.components.vector_store._deps import require_package
from filing_qa.config import get_config
from filing_qa.utils.exceptions import ConfigurationError, VectorStorageError

logger = structlog.get_logger(__name__)


def _text_cell(sample: Any) -> str:
    """One value of a DeepLake text tensor as a plain string.

    ``ds.text[i].numpy()`` is a one-element array; ``str(...tolist())`` of it gives
    "['...']" rather than the stored text.
    """
    value = sample.numpy()
    if hasattr(value, "tolist"):
        value = value.tolist()
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return "" if value is None else str(value)


# Text tensors of a DeepLake dataset, besides the "embedding" tensor.
_TEXT_TENSORS = (
    "text",
    "source_document",
    "page_number",
    "element_type",
    "content_hash",
    "tenant_id",
    "document_id",
)


def _create_tensors(ds: Any) -> None:
    ds.create_tensor("embedding", htype="embedding", dtype="float32")
    for name in _TEXT_TENSORS:
        ds.create_tensor(name, htype="text")


class DeepLakeVectorStoreAdapter(BaseVectorStore):
    """DeepLake vector store with tenant-namespaced datasets."""

    def __init__(self) -> None:
        require_package("deeplake", "deeplake", "pip install 'deeplake>=3.9,<4'")
        self._cfg = get_config().vector_store_config
        self._stores: Dict[str, Any] = {}

    @property
    def name(self) -> str:
        return "deeplake"

    def _dataset_path(self, tenant_id: Optional[str]) -> str:
        base = self._cfg.dataset_path or f"./data/vectorstore/{self._cfg.collection_name}"
        if tenant_id and tenant_id != "default":
            return f"{base}_{tenant_id}"
        return base

    async def initialize(self, tenant_id: Optional[str] = None) -> None:
        logger.info("deeplake_vector_store_ready", path=self._dataset_path(tenant_id))

    async def upsert(
        self,
        elements: List[DocumentElement],
        embeddings: List[List[float]],
        tenant_id: Optional[str] = None,
    ) -> None:
        path = self._dataset_path(tenant_id)
        await asyncio.to_thread(self._upsert_sync, elements, embeddings, path)

    def _upsert_sync(
        self, elements: List[DocumentElement], embeddings: List[List[float]], path: str
    ) -> None:
        try:
            import deeplake
            import numpy as np

            ds = (
                deeplake.load(path)
                if deeplake.exists(path)
                else deeplake.empty(path, overwrite=False)
            )
            with ds:
                if "embedding" not in ds.tensors:
                    _create_tensors(ds)
                if "document_id" not in ds.tensors:
                    # Datasets from before document IDs: existing rows get an empty ID.
                    ds.create_tensor("document_id", htype="text")
                    ds.document_id.extend([""] * len(ds.text))

                ds.embedding.extend(np.array(embeddings, dtype="float32"))
                ds.text.extend([e.text for e in elements])
                ds.source_document.extend([e.source_document for e in elements])
                ds.page_number.extend([str(e.page_number or "") for e in elements])
                ds.element_type.extend([e.type for e in elements])
                ds.content_hash.extend([e.content_hash or "" for e in elements])
                ds.tenant_id.extend([e.tenant_id or "" for e in elements])
                ds.document_id.extend([(e.metadata or {}).get("document_id", "") for e in elements])
            logger.info("deeplake_upsert_complete", path=path, num_elements=len(elements))
        except Exception as exc:
            logger.error("deeplake_upsert_failed", error=str(exc))
            raise

    async def search(
        self,
        query_vector: List[float],
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
        tenant_id: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        path = self._dataset_path(tenant_id)
        return await asyncio.to_thread(self._search_sync, query_vector, top_k, path)

    def _search_sync(
        self, query_vector: List[float], top_k: int, path: str
    ) -> List[RetrievedChunk]:
        try:
            import deeplake
            import numpy as np

            if not deeplake.exists(path):
                return []
            ds = deeplake.load(path, read_only=True)
            embeddings = ds.embedding.numpy()
            query = np.array(query_vector, dtype="float32")
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            q_norm = np.linalg.norm(query)
            if norms.any() and q_norm:
                similarities = (embeddings @ query) / (norms.flatten() * q_norm + 1e-9)
            else:
                similarities = np.zeros(len(embeddings))
            top_indices = np.argsort(similarities)[::-1][:top_k]
            results = []
            for idx in top_indices:
                i = int(idx)
                page = _text_cell(ds.page_number[i])
                results.append(
                    RetrievedChunk(
                        text=_text_cell(ds.text[i]),
                        score=float(similarities[idx]),
                        source_document=_text_cell(ds.source_document[i]),
                        page_number=int(page) if page.isdigit() else None,
                        chunk_id=_text_cell(ds.content_hash[i]) or None,
                    )
                )
            return results
        except Exception as exc:
            # Failing loudly: an empty result here would look like "no relevant documents".
            logger.error("deeplake_search_failed", error=str(exc))
            raise

    async def delete_document(self, document_id: str, tenant_id: Optional[str] = None) -> List[str]:
        path = self._dataset_path(tenant_id)
        return await asyncio.to_thread(self._delete_sync, document_id, path)

    def _delete_sync(self, document_id: str, path: str) -> List[str]:
        import deeplake
        import numpy as np

        if not deeplake.exists(path):
            return []
        ds = deeplake.load(path, read_only=True)
        if "document_id" not in ds.tensors:
            return []  # written before document IDs: nothing can match
        ids = [_text_cell(ds.document_id[i]) for i in range(len(ds))]
        removed_rows = {i for i, d in enumerate(ids) if d == document_id}
        if not removed_rows:
            return []
        if "://" in path:
            raise VectorStorageError(
                "Deleting from a remote DeepLake dataset is not supported; use a local "
                "dataset path, or Qdrant or pgvector.",
            )
        removed = [_text_cell(ds.text[i]) for i in sorted(removed_rows)]
        kept = [i for i in range(len(ds)) if i not in removed_rows]
        embeddings = ds.embedding.numpy()[kept] if kept else np.zeros((0, 0), "float32")
        columns = {t: [_text_cell(ds[t][i]) for i in kept] for t in _TEXT_TENSORS}

        # Write the remaining rows to a new dataset, then swap it in. Dataset.pop()
        # fails in deeplake 3.9 on the embedding tensor's links, and a rewrite also
        # leaves no copy of the removed rows in version history.
        rewrite = f"{path}.rewrite"
        shutil.rmtree(rewrite, ignore_errors=True)
        new = deeplake.empty(rewrite, overwrite=True)
        with new:
            _create_tensors(new)
            if kept:
                new.embedding.extend(embeddings.astype("float32"))
                for tensor, values in columns.items():
                    new[tensor].extend(values)
        shutil.rmtree(path)
        os.replace(rewrite, path)
        logger.info("deeplake_delete_complete", path=path, num_chunks=len(removed))
        return removed


class InMemoryVectorStore(BaseVectorStore):
    """In-memory vector store for testing and development."""

    def __init__(self) -> None:
        self._data: Dict[str, List[Any]] = {}

    @property
    def name(self) -> str:
        return "in_memory"

    async def initialize(self, tenant_id: Optional[str] = None) -> None:
        self._data.setdefault(tenant_id or "default", [])

    async def upsert(
        self,
        elements: List[DocumentElement],
        embeddings: List[List[float]],
        tenant_id: Optional[str] = None,
    ) -> None:
        key = tenant_id or "default"
        self._data.setdefault(key, [])
        for elem, vec in zip(elements, embeddings, strict=True):
            self._data[key].append({"element": elem, "vector": vec})

    async def search(
        self,
        query_vector: List[float],
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
        tenant_id: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        import math

        key = tenant_id or "default"
        data = self._data.get(key, [])
        scored = []
        for item in data:
            v = item["vector"]
            dot = sum(a * b for a, b in zip(query_vector, v, strict=True))
            norm_q = math.sqrt(sum(x**2 for x in query_vector))
            norm_v = math.sqrt(sum(x**2 for x in v))
            score = dot / (norm_q * norm_v + 1e-9)
            scored.append((score, item["element"]))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            RetrievedChunk(
                text=e.text,
                score=s,
                source_document=e.source_document,
                page_number=e.page_number,
                chunk_id=e.content_hash,
            )
            for s, e in scored[:top_k]
        ]

    async def delete_document(self, document_id: str, tenant_id: Optional[str] = None) -> List[str]:
        key = tenant_id or "default"
        kept, removed = [], []
        for item in self._data.get(key, []):
            element = item["element"]
            if (element.metadata or {}).get("document_id") == document_id:
                removed.append(element.text)
            else:
                kept.append(item)
        self._data[key] = kept
        return removed


def build_vector_store(provider: Optional[str] = None) -> BaseVectorStore:
    cfg = get_config().vector_store_config
    name = provider or cfg.provider
    if name == "memory":
        return InMemoryVectorStore()
    if name == "pgvector":
        from filing_qa.components.vector_store.pgvector_adapter import PGVectorAdapter

        return PGVectorAdapter()
    if name == "qdrant":
        from filing_qa.components.vector_store.qdrant_adapter import QdrantAdapter

        return QdrantAdapter()
    if name == "deeplake":
        return DeepLakeVectorStoreAdapter()
    raise ConfigurationError(
        f"Unknown vector store provider {name!r}; expected qdrant, pgvector, deeplake or memory",
        config_key="VECTOR_STORE_CONFIG__PROVIDER",
    )
