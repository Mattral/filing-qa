"""Clear errors for Hugging Face Inference Providers responses.

401/402/403 from the HF router are about the token's account (bad token, no credits, missing
permission), not about the request; say so instead of surfacing a raw HTTP error.
"""

from __future__ import annotations

import httpx

from filing_qa.utils.exceptions import AuthenticationError, AuthorizationError, QuotaExceededError


def raise_for_hf_status(response: httpx.Response) -> None:
    """Like response.raise_for_status(), with clear errors for token and billing problems."""
    status = response.status_code
    if status == 401:
        raise AuthenticationError(
            "Hugging Face rejected HF_TOKEN (HTTP 401). Check that the token is valid."
        )
    if status == 402:
        raise QuotaExceededError(
            "The Hugging Face Inference Providers credits of this token's account are used up "
            "(HTTP 402). Add credits in the Hugging Face billing settings or wait for the "
            "monthly reset.",
            quota_type="hf_inference_credits",
        )
    if status == 403:
        raise AuthorizationError(
            "Hugging Face refused the request (HTTP 403). The token needs the 'Make calls to "
            "Inference Providers' permission, and gated models need their license accepted."
        )
    response.raise_for_status()
