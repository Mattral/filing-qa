# Security & Compliance

- **API Auth**: X-API-Key header, constant-time SHA-256 comparison
- **PII Redaction** (opt-in, off by default): Presidio entities plus labelled account/routing numbers and check-digit-validated CUSIP/ISIN, applied before embedding. Public filings name executives and list figures that are the answer, so redaction is for private documents
- **Guardrails**: Numeric grounding + prompt injection detection on every query
- **Audit Trail**: Append-only JSONL with a SHA-256 hash per event, not chained
- **Container**: Non-root user UID 1001, minimal runtime image
- **GDPR/CCPA**: Soft-delete endpoint + deletion audit events

See [SECURITY.md](../SECURITY.md) for the full policy.
