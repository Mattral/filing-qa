"""Tenant management endpoints (RBAC stub)."""

from typing import Optional

import structlog
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from filing_qa.api.middleware.auth import TENANT_MISMATCH_BODY, resolve_tenant

router = APIRouter()
logger = structlog.get_logger(__name__)


class TenantCreate(BaseModel):
    tenant_id: str
    display_name: Optional[str] = None
    queries_per_day: int = 1000
    tokens_per_month: int = 10_000_000


@router.post("/tenants", summary="Register a new tenant")
async def create_tenant(request: Request, body: TenantCreate):
    if getattr(request.state, "tenant_bound", False):
        # Only the operator key may register tenants.
        return JSONResponse(status_code=403, content=TENANT_MISMATCH_BODY)
    logger.info("tenant_created", tenant_id=body.tenant_id)
    return {"status": "created", "tenant_id": body.tenant_id, "config": body.model_dump()}


@router.get("/tenants/{tenant_id}/usage", summary="Get tenant usage summary")
async def get_usage(request: Request, tenant_id: str):
    tenant_id = resolve_tenant(request, tenant_id)
    from filing_qa.utils.cost_tracker import get_cost_tracker

    tracker = get_cost_tracker()
    summary = tracker.get_tenant_summary(tenant_id)
    if not summary:
        return {"tenant_id": tenant_id, "total_cost_usd": 0.0, "total_tokens": 0, "query_count": 0}
    return {
        "tenant_id": tenant_id,
        "total_cost_usd": summary.total_cost_usd,
        "total_tokens": summary.total_tokens,
        "query_count": summary.query_count,
    }
