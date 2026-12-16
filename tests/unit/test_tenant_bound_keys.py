"""API keys are bound to tenants: a key for tenant A can never act as tenant B.

Before the fix, the only key was the shared RAG_API_MASTER_KEY, and any caller could pick a
tenant with the X-Tenant-ID header or a ``tenant_id`` in the body, query or form, so one
tenant's key could read, ingest into and delete another tenant's documents.
"""

from __future__ import annotations

import hashlib
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from filing_qa.utils.exceptions import ConfigurationError

KEY_A = "key-for-tenant-acme"
KEY_B = "key-for-tenant-globex"
MASTER = "operator-master-key"
A, B = "acme", "globex"


def hash_api_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def _pipeline():
    pipeline = MagicMock()
    pipeline.query = AsyncMock(
        side_effect=lambda **kw: {
            "status": "success",
            "query": kw["query_text"],
            "answer": "ok",
            "sources": [],
            "guardrails": {},
            "metrics": {},
            "tenant_id": kw["tenant_id"],
        }
    )
    pipeline.retrieve = AsyncMock(
        side_effect=lambda **kw: {"status": "success", "chunks": [], "tenant_id": kw["tenant_id"]}
    )
    pipeline.ingest = AsyncMock(return_value={"status": "success"})
    pipeline.list_documents = AsyncMock(return_value=[])
    pipeline.delete_document = AsyncMock(return_value={"status": "deleted"})
    return pipeline


@pytest.fixture
def api(monkeypatch):
    import json

    monkeypatch.setenv("RAG_API_MASTER_KEY", MASTER)
    monkeypatch.setenv("RAG_API_KEYS", json.dumps({hash_api_key(KEY_A): A, hash_api_key(KEY_B): B}))
    from filing_qa.api.app import create_app

    app = create_app()
    pipeline = _pipeline()
    app.state.pipeline = pipeline
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, pipeline


def _tenants_used(pipeline) -> set:
    used = set()
    for mock in (
        pipeline.query,
        pipeline.retrieve,
        pipeline.ingest,
        pipeline.list_documents,
        pipeline.delete_document,
    ):
        for call in mock.await_args_list:
            used.add(call.kwargs.get("tenant_id"))
    return used


# Every way a request can name a tenant, each naming tenant B.
CROSS_TENANT_PROBES = [
    ("post", "/api/v1/query", {"json": {"query": "revenue?", "tenant_id": B}}),
    ("post", "/api/v1/retrieve", {"json": {"query": "revenue?", "tenant_id": B}}),
    ("post", "/api/v1/query", {"json": {"query": "revenue?"}, "headers": {"X-Tenant-ID": B}}),
    ("get", f"/api/v1/documents?tenant_id={B}", {}),
    ("delete", f"/api/v1/documents/q3.pdf?tenant_id={B}", {}),
    (
        "post",
        "/api/v1/ingest",
        {"files": {"file": ("q3.pdf", b"%PDF-1.4", "application/pdf")}, "data": {"tenant_id": B}},
    ),
    (
        "post",
        "/api/v1/feedback",
        {
            "json": {
                "query_id": "q1",
                "query_text": "q",
                "answer_text": "a",
                "rating": "thumbs_up",
                "tenant_id": B,
            }
        },
    ),
    ("get", f"/api/v1/tenants/{B}/usage", {}),
]


@pytest.mark.parametrize(("method", "path", "kwargs"), CROSS_TENANT_PROBES)
def test_key_for_tenant_a_requesting_tenant_b_gets_403(api, method, path, kwargs):
    client, pipeline = api
    headers = {"X-API-Key": KEY_A, **kwargs.pop("headers", {})}
    response = getattr(client, method)(path, headers=headers, **kwargs)
    assert response.status_code == 403, response.text
    assert response.json()["code"] == "tenant_mismatch"
    assert B not in _tenants_used(pipeline)


def test_tenant_key_acts_as_its_own_tenant(api):
    client, pipeline = api
    response = client.post("/api/v1/query", headers={"X-API-Key": KEY_A}, json={"query": "q"})
    assert response.status_code == 200
    assert response.json()["tenant_id"] == A
    # Naming its own tenant explicitly is fine.
    response = client.post(
        "/api/v1/query", headers={"X-API-Key": KEY_A}, json={"query": "q", "tenant_id": A}
    )
    assert response.status_code == 200
    assert _tenants_used(pipeline) == {A}


def test_each_key_gets_its_own_tenant(api):
    client, pipeline = api
    client.get("/api/v1/documents", headers={"X-API-Key": KEY_A})
    client.get("/api/v1/documents", headers={"X-API-Key": KEY_B})
    tenants = [c.kwargs["tenant_id"] for c in pipeline.list_documents.await_args_list]
    assert tenants == [A, B]


def test_operator_key_may_choose_any_tenant(api):
    client, pipeline = api
    response = client.get("/api/v1/documents", headers={"X-API-Key": MASTER, "X-Tenant-ID": B})
    assert response.status_code == 200
    assert pipeline.list_documents.await_args.kwargs["tenant_id"] == B


def test_only_the_operator_key_registers_tenants(api):
    client, _ = api
    body = {"tenant_id": "initech"}
    assert (
        client.post("/api/v1/tenants", headers={"X-API-Key": KEY_A}, json=body).status_code == 403
    )
    assert (
        client.post("/api/v1/tenants", headers={"X-API-Key": MASTER}, json=body).status_code == 200
    )


def test_unknown_key_is_rejected(api):
    client, _ = api
    response = client.get("/api/v1/documents", headers={"X-API-Key": "not-a-key"})
    assert response.status_code == 403


def test_documented_hash_matches_the_helper():
    from filing_qa.api.middleware.auth import hash_api_key as helper

    assert helper(KEY_A) == hash_api_key(KEY_A)


def test_tenant_keys_alone_require_a_key(monkeypatch):
    """RAG_API_KEYS without a master key still means every request needs a key."""
    import json

    monkeypatch.delenv("RAG_API_MASTER_KEY", raising=False)
    monkeypatch.setenv("RAG_API_KEYS", json.dumps({hash_api_key(KEY_A): A}))
    from filing_qa.api.app import create_app

    app = create_app()
    app.state.pipeline = _pipeline()
    with TestClient(app, raise_server_exceptions=False) as client:
        assert client.get("/api/v1/documents").status_code == 401
        assert client.get("/api/v1/documents", headers={"X-API-Key": KEY_A}).status_code == 200


@pytest.mark.parametrize(
    "value",
    [
        "not json",
        '["a list"]',
        '{"key-for-tenant-acme": "acme"}',  # a plain key instead of its hash
        f'{{"{hash_api_key(KEY_A)}": ""}}',
    ],
)
def test_malformed_key_table_stops_startup(monkeypatch, value):
    monkeypatch.setenv("RAG_API_KEYS", value)
    from filing_qa.api.app import create_app

    with pytest.raises(ConfigurationError, match="RAG_API_KEYS"):
        create_app()
