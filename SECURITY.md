# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 2.x     | ✅ Active support  |
| 1.x     | ❌ End of life     |

## Reporting a Vulnerability

**Please do not open a public GitHub issue for security vulnerabilities.**

Report security issues privately through GitHub:
**[Report a vulnerability](https://github.com/Mattral/filing-qa/security/advisories/new)**
(Security tab → Report a vulnerability).

Include:
- Description of the vulnerability
- Steps to reproduce
- Potential impact assessment
- Suggested fix (if known)

We will acknowledge receipt within **48 hours** and provide a resolution timeline within **7 days**.

## Security Model

### API Authentication
- All API endpoints (except `/health`, `/healthz`, `/readyz`) require `X-API-Key` header.
- Keys are compared via constant-time SHA-256 hash comparison to prevent timing attacks.
- Set `RAG_API_MASTER_KEY` in environment — never hardcode in source.

### PII Handling
- All ingested text is passed through Presidio PII detection before embedding.
- PII entities (SSN, IBAN, account numbers, CUSIP, ISIN) are replaced with typed tokens.
- Raw PII never reaches the vector store.

### Secrets Management
- All API keys are loaded from environment variables via `pydantic-settings`.
- Keys are stored as `SecretStr` — never logged or serialized in plaintext.
- The `.env` file is in `.gitignore` — never commit it.

### Audit Trail
- Every ingest and query event is written to an append-only JSONL file.
- Each audit record includes a SHA-256 content hash for tamper detection.
- Queries are logged with hashed query text (not raw) for privacy.

### Sandboxed Code Execution
- Program-of-Thought code is AST-validated against an allowlist before execution.
- Blocked: `import`, `exec`, `eval`, `open`, `__builtins__`, `os`, `sys`, network calls.
- Hard 5-second execution timeout prevents denial-of-service via infinite loops.

### Prompt Injection
- Query-time prompt injection detection blocks known attack patterns.
- Detected injections are logged and return a 400 error — the pipeline is not executed.

### Container Security
- Docker image runs as non-root user (UID 1001).
- Multi-stage build minimizes attack surface (no build tools in runtime image).
- Trivy vulnerability scanning runs on every CI build.

### Deleting a document
- Ingest returns a `document_id` for each file: a SHA-256 of the file's contents. Every chunk
  stored for the file carries it. `GET /api/v1/documents` lists a tenant's documents with
  their IDs and status.
- `DELETE /api/v1/documents/{document_id}` removes the document for the caller's tenant (the
  tenant comes from the API key) from: the vector store (Qdrant, pgvector, a local DeepLake
  dataset, or the in-memory store), the keyword (BM25) index, the knowledge graph (its
  chunks, the relations taken from them, and entities no other chunk mentions), all cached
  answers of that tenant (they may quote the document and do not record their sources), and
  the cached embeddings of its chunks.
- The response is `deleted` (200) only when every one of those steps succeeded. If any step
  fails, the response is `deletion_incomplete` (500) with the failed steps, and the same
  request can be retried; steps already done are no-ops. An unknown ID gives `not_found`
  (404). Remote (`hub://`) DeepLake datasets cannot be deleted from and report incomplete.
- What remains: the registry record (document ID, file name, timestamps, status) and an
  audit log entry with the tenant ID, document ID and reason. Neither holds document text.
  While a delete is incomplete, the record also holds SHA-256 hashes of the removed chunk
  texts, to finish clearing cached embeddings on retry.
- Uploaded files are not kept: the API writes each upload to a temporary folder that is
  removed when ingest ends.
- Not covered: copies outside this service (backups or snapshots of the vector database,
  Redis persistence files, logs or traces sent to an observability backend). Data ingested before document IDs existed has no
  ID and cannot be deleted by ID; re-ingest it into a new collection.
