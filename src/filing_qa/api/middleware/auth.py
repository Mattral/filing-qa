"""API key authentication, with each tenant key bound to one tenant.

Two kinds of key:

* ``RAG_API_KEYS``: a JSON object mapping the SHA-256 hex digest of a key to the tenant it
  belongs to, e.g. ``{"9f86d0...": "acme"}``. Only hashes are configured. A request with such a
  key always acts as that tenant; naming another tenant (``X-Tenant-ID`` header, or a
  ``tenant_id`` in the body, query or form) is refused with 403 ``tenant_mismatch``.
* ``RAG_API_MASTER_KEY``: the operator's key. It may act as any tenant, chosen with
  ``X-Tenant-ID`` (default ``default``).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from typing import Dict

import structlog
from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from filing_qa.config import get_config

logger = structlog.get_logger(__name__)

_EXEMPT_PATHS = {"/health", "/healthz", "/readyz", "/metrics", "/docs", "/redoc", "/openapi.json"}
_HEX_SHA256 = frozenset("0123456789abcdef")


def hash_api_key(api_key: str) -> str:
    """The SHA-256 hex digest to put in RAG_API_KEYS for this key."""
    return hashlib.sha256(api_key.encode()).hexdigest()


def tenant_keys() -> Dict[str, str]:
    """RAG_API_KEYS as {sha256 hex: tenant}; raises ConfigurationError if malformed."""
    from filing_qa.utils.exceptions import ConfigurationError

    raw = os.environ.get("RAG_API_KEYS", "").strip()
    if not raw:
        return {}
    try:
        table = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ConfigurationError(
            'RAG_API_KEYS is not valid JSON; expected {"<sha256 hex of key>": "<tenant>"}',
            config_key="RAG_API_KEYS",
        ) from exc
    if not isinstance(table, dict):
        raise ConfigurationError(
            "RAG_API_KEYS must be a JSON object of key hashes to tenants",
            config_key="RAG_API_KEYS",
        )
    keys: Dict[str, str] = {}
    for digest, tenant in table.items():
        digest = str(digest).strip().lower()
        if len(digest) != 64 or not set(digest) <= _HEX_SHA256:
            raise ConfigurationError(
                "RAG_API_KEYS keys must be SHA-256 hex digests of the API keys, not the keys "
                "themselves",
                config_key="RAG_API_KEYS",
            )
        if not isinstance(tenant, str) or not tenant.strip():
            raise ConfigurationError(
                "RAG_API_KEYS values must be non-empty tenant ids", config_key="RAG_API_KEYS"
            )
        keys[digest] = tenant.strip()
    return keys


def unauthenticated_access_reason() -> str | None:
    """Why requests may pass without a key, or None when a key is required.

    With ``RAG_API_MASTER_KEY`` or ``RAG_API_KEYS`` set, a key is always required. Without
    them, requests are rejected unless ``ENVIRONMENT=development`` is set explicitly
    (process env or .env; the config default does not count) or ``AUTH_DISABLED=true``.
    """
    if os.environ.get("RAG_API_MASTER_KEY", "") or os.environ.get("RAG_API_KEYS", "").strip():
        return None
    if os.environ.get("AUTH_DISABLED", "").strip().lower() in ("1", "true", "yes"):
        return "AUTH_DISABLED=true"
    cfg = get_config()
    if cfg.environment == "development" and "environment" in cfg.model_fields_set:
        return "ENVIRONMENT=development"
    return None


def log_auth_startup_status() -> None:
    """Check the key configuration and log once at startup how requests are authenticated.

    Raises ConfigurationError if RAG_API_KEYS is malformed, so the API does not start.
    """
    tenant_keys()
    reason = unauthenticated_access_reason()
    if reason:
        logger.warning(
            "api_auth_disabled",
            reason=reason,
            detail="RAG_API_MASTER_KEY is not set; requests are accepted without a key",
        )
    elif reason is None and not (
        os.environ.get("RAG_API_MASTER_KEY", "") or os.environ.get("RAG_API_KEYS", "").strip()
    ):
        logger.error(
            "api_auth_unconfigured",
            detail="Neither RAG_API_MASTER_KEY nor RAG_API_KEYS is set; all API requests will "
            "be rejected (401)",
        )


class APIKeyMiddleware(BaseHTTPMiddleware):
    """Validates X-API-Key header against hashed keys in environment."""

    async def dispatch(self, request: Request, call_next) -> Response:
        path = request.url.path
        if path in _EXEMPT_PATHS or path.startswith("/docs") or path.startswith("/redoc"):
            return await call_next(request)

        master_key = os.environ.get("RAG_API_MASTER_KEY", "")
        try:
            keys = tenant_keys()
        except Exception:
            # Checked at startup; if it changed since, fail closed.
            return JSONResponse(
                status_code=401, content={"error": "API authentication is misconfigured"}
            )
        if not master_key and not keys:
            # Fail closed: without a configured key, only an explicit development or
            # AUTH_DISABLED setting lets requests through.
            if unauthenticated_access_reason():
                return await call_next(request)
            return JSONResponse(
                status_code=401, content={"error": "API authentication is not configured"}
            )

        api_key = request.headers.get("X-API-Key", "")
        if not api_key:
            return JSONResponse(status_code=401, content={"error": "Missing X-API-Key header"})

        # Hash both (equal-length inputs), then compare in constant time.
        provided_hash = hashlib.sha256(api_key.encode()).digest()
        header_tenant = request.headers.get("X-Tenant-ID")
        if master_key and hmac.compare_digest(
            provided_hash, hashlib.sha256(master_key.encode()).digest()
        ):
            # Operator key: may act as any tenant.
            request.state.tenant_id = header_tenant or "default"
            request.state.tenant_bound = False
            return await call_next(request)

        bound_tenant = keys.get(provided_hash.hex())
        if bound_tenant is None:
            logger.warning(
                "invalid_api_key",
                path=path,
                ip=request.client.host if request.client else "unknown",
            )
            return JSONResponse(status_code=403, content={"error": "Invalid API key"})
        if header_tenant and header_tenant != bound_tenant:
            logger.warning("tenant_mismatch", path=path, source="header")
            return JSONResponse(status_code=403, content=TENANT_MISMATCH_BODY)
        request.state.tenant_id = bound_tenant
        request.state.tenant_bound = True
        return await call_next(request)


TENANT_MISMATCH_BODY = {
    "code": "tenant_mismatch",
    "message": "This API key belongs to another tenant.",
}


class TenantMismatchError(Exception):
    """A request with a tenant-bound key named a different tenant."""


def resolve_tenant(request: Request, requested: str | None = None) -> str:
    """The tenant a request acts as.

    A tenant-bound key always acts as its own tenant; naming another one raises
    TenantMismatchError (answered with 403 ``tenant_mismatch``). The operator key, and
    unauthenticated development mode, use ``requested`` if given.
    """
    current = getattr(request.state, "tenant_id", None) or "default"
    if requested and requested != current:
        if getattr(request.state, "tenant_bound", False):
            logger.warning("tenant_mismatch", path=request.url.path, source="request")
            raise TenantMismatchError()
        return requested
    return current
