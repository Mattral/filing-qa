"""Minimal OpenAI-compatible server for the smoke tests (stdlib only).

- POST /v1/chat/completions: the same fixed completion every time.
- POST /v1/embeddings: deterministic bag-of-words vectors (token hashing, L2-normalized),
  so texts that share words are similar and retrieval stays meaningful without a model.
- GET anything: 200, enough for health and `filing-qa doctor` probes.

This exercises the real OpenAI client paths without a key or a model.

Usage: python tests/smoke/stub_openai.py [PORT] [EMBEDDING_DIM]   (defaults 9000, 768)
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ANSWER = (
    "Operating cash flow was 3,308 million dollars in the third quarter of 2023 "
    "[Source: smoke_filing.pdf, Page 2]."
)


EMBEDDING_DIM = 768


def embed(text: str) -> list:
    vec = [0.0] * EMBEDDING_DIM
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        bucket = int(hashlib.md5(token.encode()).hexdigest(), 16) % EMBEDDING_DIM
        vec[bucket] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # health probe for the workflow
        self._send(200, {"status": "ok"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        if self.path.endswith("/embeddings"):
            texts = body.get("input", [])
            texts = [texts] if isinstance(texts, str) else texts
            self._send(
                200,
                {
                    "object": "list",
                    "model": body.get("model", "stub"),
                    "data": [
                        {"object": "embedding", "index": i, "embedding": embed(t)}
                        for i, t in enumerate(texts)
                    ],
                },
            )
            return
        if not self.path.endswith("/chat/completions"):
            self._send(404, {"error": f"unexpected path {self.path}"})
            return
        self._send(
            200,
            {
                "id": "stub-1",
                "object": "chat.completion",
                "model": body.get("model", "stub"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": ANSWER},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            },
        )

    def _send(self, status: int, payload: dict) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write("stub_openai: " + fmt % args + "\n")


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 9000
    if len(sys.argv) > 2:
        EMBEDDING_DIM = int(sys.argv[2])
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
