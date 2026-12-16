"""Request-scoped credentials.

A multi-user front end (for example a Hugging Face Space where each visitor signs in) runs
pipeline calls with the visitor's own Hugging Face token, so usage is billed to the visitor:

    with use_hf_token(visitor_token):
        answer = await pipeline.query(question)

The token lives in a ContextVar: it is visible only to the code running in this context
(asyncio tasks and asyncio.to_thread calls started inside it inherit it) and is reset when
the block exits. It is never logged or stored. With HF_TOKEN_SOURCE=request, the configured
HF_TOKEN is never used, so a call without a request token fails instead of falling back to
the deployment's own account.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, Optional

_request_hf_token: ContextVar[Optional[str]] = ContextVar("request_hf_token", default=None)


@contextmanager
def use_hf_token(token: str) -> Iterator[None]:
    """Run the block with this Hugging Face token for every HF call it makes."""
    token = (token or "").strip()
    if not token:
        raise ValueError("use_hf_token() needs a non-empty token")
    reset = _request_hf_token.set(token)
    try:
        yield
    finally:
        _request_hf_token.reset(reset)


def request_hf_token() -> Optional[str]:
    """The token set by use_hf_token() for the current context, if any."""
    return _request_hf_token.get()
