"""Document management endpoints: list a tenant's documents, delete one by its ID."""

from __future__ import annotations

from typing import Optional

import structlog
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from filing_qa.api.errors import error_response
from filing_qa.api.middleware.auth import resolve_tenant

router = APIRouter()
logger = structlog.get_logger(__name__)


@router.get("/documents", summary="List all ingested documents for a tenant")
async def list_documents(request: Request, tenant_id: Optional[str] = None):
    """Return all documents and their current version info for a tenant."""
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        return JSONResponse(status_code=503, content={"error": "Pipeline not ready"})
    effective_tenant = resolve_tenant(request, tenant_id)
    try:
        docs = await pipeline.list_documents(tenant_id=effective_tenant)
        return {"tenant_id": effective_tenant, "total": len(docs), "documents": docs}
    except Exception as exc:
        return error_response(request, "document_list_failed", "list_documents_failed", exc)


# HTTP status per delete outcome. An incomplete delete is a server-side failure:
# the caller should retry, and must not treat the document as gone.
_DELETE_STATUS = {"deleted": 200, "not_found": 404, "deletion_incomplete": 500}


@router.delete("/documents/{document_id}", summary="Delete a document and all its chunks")
async def delete_document(request: Request, document_id: str, tenant_id: Optional[str] = None):
    """Remove a document (by the ``document_id`` ingest returned) from every store.

    200 ``deleted``: every store confirmed. 404 ``not_found``. 500 ``deletion_incomplete``
    with ``failed_steps``: some store failed; retry the same request.
    """
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        return JSONResponse(status_code=503, content={"error": "Pipeline not ready"})
    effective_tenant = resolve_tenant(request, tenant_id)
    try:
        result = await pipeline.delete_document(document_id, tenant_id=effective_tenant)
    except Exception as exc:
        return error_response(request, "document_delete_failed", "delete_document_failed", exc)
    return JSONResponse(status_code=_DELETE_STATUS.get(result.get("status"), 500), content=result)
