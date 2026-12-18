"""Document registry: one record per (tenant, document ID).

A document's ID is derived from the file's full contents (``file_document_id``), so the
same file uploaded twice is the same document, wherever it was uploaded from, and a
changed file is a new document. The file name is kept for display only.

Each record has a status:

- ``indexed``: the document's chunks are in the stores.
- ``deleting``: a delete is in progress.
- ``deleted``: every store confirmed the delete.
- ``deletion_incomplete``: a delete started but at least one store failed; retry it.

Registries written before document IDs existed (lists of versions keyed by a hash of
the file path) are kept in the file untouched but ignored here; their chunks carry no
document ID and cannot be deleted by ID. Re-ingest those documents.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import structlog

logger = structlog.get_logger(__name__)

DocumentStatus = Literal["indexed", "deleting", "deleted", "deletion_incomplete"]

# Hex characters of the SHA-256 kept in a document ID (128 bits).
_ID_LENGTH = 32


def file_document_id(path: str | Path) -> str:
    """The document ID of a file: a SHA-256 of its full contents."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()[:_ID_LENGTH]


class DocumentRecord:
    """Registry record for one document of one tenant."""

    def __init__(
        self,
        document_id: str,
        tenant_id: str,
        filename: str,
        ingest_timestamp: str,
        page_count: int = 0,
        status: DocumentStatus = "indexed",
        failed_steps: Optional[List[str]] = None,
        updated_at: Optional[str] = None,
        pending_text_hashes: Optional[List[str]] = None,
    ) -> None:
        self.document_id = document_id
        self.tenant_id = tenant_id
        self.filename = filename
        self.ingest_timestamp = ingest_timestamp
        self.page_count = page_count
        self.status: DocumentStatus = status
        self.failed_steps = list(failed_steps or [])
        self.updated_at = updated_at or ingest_timestamp
        # SHA-256 of chunk texts already removed from the vector store whose cached
        # embeddings are not yet removed (kept only while a delete is unfinished).
        self.pending_text_hashes = list(pending_text_hashes or [])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "document_id": self.document_id,
            "tenant_id": self.tenant_id,
            "filename": self.filename,
            "ingest_timestamp": self.ingest_timestamp,
            "page_count": self.page_count,
            "status": self.status,
            "failed_steps": self.failed_steps,
            "updated_at": self.updated_at,
            "pending_text_hashes": self.pending_text_hashes,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> DocumentRecord:
        return cls(
            document_id=d["document_id"],
            tenant_id=d["tenant_id"],
            filename=d.get("filename", ""),
            ingest_timestamp=d.get("ingest_timestamp", ""),
            page_count=d.get("page_count", 0),
            status=d.get("status", "indexed"),
            failed_steps=d.get("failed_steps"),
            updated_at=d.get("updated_at"),
            pending_text_hashes=d.get("pending_text_hashes"),
        )


class DocumentVersionManager:
    """File-backed document registry, keyed by (tenant, document ID).

    The JSON file is rewritten on every change. For several replicas, replace
    ``_load``/``_save`` with a shared store; the interface stays the same.
    """

    def __init__(self, registry_path: Optional[str] = None) -> None:
        if registry_path is None:
            from filing_qa.config import get_config

            registry_path = get_config().doc_registry_path
        self._path = Path(registry_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._registry: Dict[str, Any] = self._load()

    def _load(self) -> Dict[str, Any]:
        if not self._path.exists():
            return {}
        data = json.loads(self._path.read_text())
        legacy = sum(1 for v in data.values() if not isinstance(v, dict))
        if legacy:
            logger.warning(
                "document_registry_legacy_entries",
                count=legacy,
                note="written before document IDs; ignored. Re-ingest those documents.",
            )
        return data

    def _save(self) -> None:
        self._path.write_text(json.dumps(self._registry, indent=2))

    @staticmethod
    def _key(tenant_id: str, document_id: str) -> str:
        return f"{tenant_id}:{document_id}"

    def get(self, document_id: str, tenant_id: str) -> Optional[DocumentRecord]:
        entry = self._registry.get(self._key(tenant_id, document_id))
        return DocumentRecord.from_dict(entry) if isinstance(entry, dict) else None

    def is_indexed(self, document_id: str, tenant_id: str) -> bool:
        """True if this exact file is already indexed for the tenant (skip re-ingest)."""
        record = self.get(document_id, tenant_id)
        return record is not None and record.status == "indexed"

    def register(
        self, document_id: str, filename: str, tenant_id: str, page_count: int = 0
    ) -> DocumentRecord:
        """Record an ingested document as indexed (also after an earlier delete)."""
        record = DocumentRecord(
            document_id=document_id,
            tenant_id=tenant_id,
            filename=filename,
            ingest_timestamp=datetime.now(UTC).isoformat(),
            page_count=page_count,
        )
        self._registry[self._key(tenant_id, document_id)] = record.to_dict()
        self._save()
        logger.info("document_registered", document_id=document_id, tenant_id=tenant_id)
        return record

    def set_status(
        self,
        document_id: str,
        tenant_id: str,
        status: DocumentStatus,
        failed_steps: Optional[List[str]] = None,
        pending_text_hashes: Optional[List[str]] = None,
    ) -> DocumentRecord:
        """Change a document's status; raises KeyError if it is not registered.

        ``pending_text_hashes`` replaces the stored list when given.
        """
        record = self.get(document_id, tenant_id)
        if record is None:
            raise KeyError(document_id)
        record.status = status
        record.failed_steps = list(failed_steps or [])
        if pending_text_hashes is not None:
            record.pending_text_hashes = list(pending_text_hashes)
        record.updated_at = datetime.now(UTC).isoformat()
        self._registry[self._key(tenant_id, document_id)] = record.to_dict()
        self._save()
        return record

    def forget(self, document_id: str, tenant_id: str) -> None:
        """Drop a record entirely (only for one created by mistake)."""
        if self._registry.pop(self._key(tenant_id, document_id), None) is not None:
            self._save()

    def get_all_docs(self, tenant_id: str) -> List[DocumentRecord]:
        """Every document record of one tenant, oldest first."""
        prefix = f"{tenant_id}:"
        records = [
            DocumentRecord.from_dict(v)
            for k, v in self._registry.items()
            if k.startswith(prefix) and isinstance(v, dict)
        ]
        return sorted(records, key=lambda r: r.ingest_timestamp)
