"""Clear errors for OpenAI and Gemini API key, permission and quota problems.

A rejected key or an exhausted quota is about the key's account, not about the request; say so
instead of surfacing a raw HTTP error. Messages never contain the key.

A plain OpenAI 429 (rate limit) is left as an HTTP error, so the generator can still retry on
its fallback model; only 429 ``insufficient_quota`` (no credit left) becomes a quota error.
"""

from __future__ import annotations

import httpx

from filing_qa.utils.exceptions import AuthenticationError, AuthorizationError, QuotaExceededError


def _body(response: httpx.Response) -> str:
    """The response body, or "" for an unread stream."""
    try:
        return response.text
    except httpx.ResponseNotRead:
        return ""


async def aread_error_body(response: httpx.Response) -> None:
    """Read a streamed error response so its body can be inspected."""
    if response.status_code >= 400:
        await response.aread()


def raise_for_openai_status(response: httpx.Response) -> None:
    """Like response.raise_for_status(), with clear errors for key and billing problems."""
    status = response.status_code
    if status == 401:
        raise AuthenticationError(
            "OpenAI rejected the API key (HTTP 401). Check that the key is valid."
        )
    if status == 403:
        raise AuthorizationError(
            "OpenAI refused the request (HTTP 403). The key's project may not have access "
            "to this model."
        )
    if status == 429 and "insufficient_quota" in _body(response):
        raise QuotaExceededError(
            "The OpenAI account of this API key has no credit left (HTTP 429, "
            "insufficient_quota). Check its billing settings.",
            quota_type="openai_credits",
        )
    response.raise_for_status()


def raise_for_gemini_status(response: httpx.Response) -> None:
    """Like response.raise_for_status(), with clear errors for key and quota problems."""
    status = response.status_code
    body = _body(response)
    if status == 401 or (status == 400 and "API_KEY_INVALID" in body):
        raise AuthenticationError(
            "Google rejected the Gemini API key. Check that the key is valid."
        )
    if status == 403:
        raise AuthorizationError(
            "Google refused the request (HTTP 403). The key may not have the Gemini API "
            "enabled, or the model is not available to it."
        )
    if status == 429:
        raise QuotaExceededError(
            "The Gemini API key hit its rate limit or quota (HTTP 429). Wait a minute, or "
            "check the key's quota in Google AI Studio.",
            quota_type="gemini_quota",
        )
    response.raise_for_status()
