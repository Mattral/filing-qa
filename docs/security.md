# Security & Compliance

- **API Auth**: X-API-Key header, constant-time SHA-256 comparison
- **Tenant isolation**: each key in `RAG_API_KEYS` (stored as a SHA-256 hash) belongs to one tenant; a request with it that names another tenant gets `403 tenant_mismatch`. `RAG_API_MASTER_KEY` is the operator's key and may act as any tenant
- **PII Redaction** (opt-in, off by default): Presidio entities plus labelled account/routing numbers and check-digit-validated CUSIP/ISIN, applied before embedding. Public filings name executives and list figures that are the answer, so redaction is for private documents
- **Guardrails**: Numeric grounding + prompt injection detection on every query
- **Audit Trail**: Append-only JSONL with a SHA-256 hash per event, not chained
- **Container**: Non-root user UID 1001, minimal runtime image
- **Document delete**: `DELETE /api/v1/documents/{document_id}` removes a document from the vector store, keyword index, knowledge graph and caches; it reports `deleted` only when every step succeeded (details in SECURITY.md)

See [SECURITY.md](../SECURITY.md) for the full policy.
