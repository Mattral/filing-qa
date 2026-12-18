"""Google Gemini vision adapter for chart and image descriptions.

Usage: set VISION_CONFIG__PROVIDER=gemini and GOOGLE_API_KEY in .env. The model is
VISION_CONFIG__MODEL when it names a Gemini model, else VISION_CONFIG__GEMINI_MODEL.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import List, Optional

import httpx
import structlog

from filing_qa.components.base import BaseVisionDescriber, DocumentElement
from filing_qa.components.vision import FINANCIAL_CHART_PROMPT
from filing_qa.config import get_config
from filing_qa.utils.cost_tracker import get_cost_tracker
from filing_qa.utils.exceptions import (
    AuthenticationError,
    AuthorizationError,
    QuotaExceededError,
)
from filing_qa.utils.provider_errors import raise_for_gemini_status

logger = structlog.get_logger(__name__)

# Calls per image when Gemini replies with no text (one retry).
_ATTEMPTS = 2
# Google's temporary errors (e.g. 503 "model overloaded"): wait, then try again.
_TEMPORARY_STATUSES = frozenset({500, 502, 503, 504})
_SERVER_ERROR_WAITS_S = (2.0, 5.0)
# Finish reasons where Google withholds the text on purpose (e.g. RECITATION: output too
# close to text it has seen). Not retried.
_REFUSALS = frozenset({"RECITATION", "SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII"})

# Estimated USD per 1M tokens, for cost tracking only; unlisted models use a default.
_GEMINI_PRICING = {
    "gemini-2.5-flash": {"prompt": 0.15, "completion": 0.60},
    "gemini-2.5-pro": {"prompt": 1.25, "completion": 5.00},
    "gemini-3.5-flash": {"prompt": 0.15, "completion": 0.60},
    "gemini-3.1-flash-lite": {"prompt": 0.05, "completion": 0.20},
}


class GeminiVisionDescriber(BaseVisionDescriber):
    """Google Gemini vision adapter for financial chart extraction (Google AI Studio API).

    ``model`` and ``api_key`` override the configured model and GOOGLE_API_KEY for
    this instance, e.g. a visitor's own key. Key, permission and quota errors are
    raised; other failures skip the image (logged).
    """

    def __init__(
        self,
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        timeout: int = 120,
        api_key: Optional[str] = None,
    ) -> None:
        if api_key is not None and not api_key.strip():
            raise ValueError("api_key is empty; pass None to use GOOGLE_API_KEY.")
        cfg = get_config().vision_config
        self._model = model or (cfg.model if "gemini" in cfg.model else cfg.gemini_model)
        self._max_tokens = max_tokens or cfg.max_tokens
        self._headroom = cfg.thinking_headroom_tokens
        self._temperature = temperature
        self._timeout = timeout
        self._api_key = api_key.strip() if api_key else None
        self._cost_tracker = get_cost_tracker()

    @property
    def name(self) -> str:
        return f"gemini/{self._model}"

    def _generation_config(self) -> dict:
        # On thinking models maxOutputTokens covers hidden reasoning and the description,
        # so leave room for both. Temperature and thinking settings keep the model's
        # defaults unless set: Google advises against lowering Gemini 3's temperature
        # (it can loop), and thinkingBudget is the older setting.
        config: dict = {"maxOutputTokens": self._max_tokens + self._headroom}
        if self._temperature is not None:
            config["temperature"] = self._temperature
        return config

    def _get_api_key(self) -> str:
        # The caller's key if given, else GOOGLE_API_KEY from .env or the environment.
        return self._api_key or get_config().get_google_key()

    def _encode_image(self, image_path: str) -> str:
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    async def describe(
        self, image_path: str, source_document: str, tenant_id: Optional[str] = None
    ) -> Optional[DocumentElement]:
        try:
            api_key = self._get_api_key()
            image_b64 = await asyncio.to_thread(self._encode_image, image_path)

            # Key goes in a header, not the query string, so it never lands in URL logs.
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{self._model}:generateContent"
            )
            payload = {
                "contents": [
                    {
                        "parts": [
                            {"text": FINANCIAL_CHART_PROMPT},
                            {"inline_data": {"mime_type": "image/png", "data": image_b64}},
                        ]
                    }
                ],
                "generationConfig": self._generation_config(),
            }

            # An empty reply (no text, finished normally) happens now and then on
            # thinking models; ask once more before giving up on the image.
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                for attempt in range(1, _ATTEMPTS + 1):
                    resp = await self._post(client, url, payload, api_key, image_path)
                    raise_for_gemini_status(resp)
                    data = resp.json()
                    candidate = (data.get("candidates") or [{}])[0]
                    # Thinking models may return several parts; skip any marked as thoughts.
                    parts = (candidate.get("content") or {}).get("parts") or []
                    description = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                    if description.strip():
                        break
                    usage = data.get("usageMetadata", {})
                    logger.warning(
                        "gemini_vision_empty",
                        model=self._model,
                        image=Path(image_path).name,
                        attempt=attempt,
                        finish_reason=candidate.get("finishReason"),
                        block_reason=(data.get("promptFeedback") or {}).get("blockReason"),
                        thoughts_tokens=usage.get("thoughtsTokenCount", 0),
                        output_tokens=usage.get("candidatesTokenCount", 0),
                    )
                    if candidate.get("finishReason") in _REFUSALS:
                        return None  # asking again gets the same refusal, and is billed
                else:
                    return None

            truncated = candidate.get("finishReason") == "MAX_TOKENS"
            if truncated:
                usage = data.get("usageMetadata", {})
                logger.warning(
                    "gemini_vision_truncated",
                    model=self._model,
                    image=Path(image_path).name,
                    thoughts_tokens=usage.get("thoughtsTokenCount", 0),
                    output_tokens=usage.get("candidatesTokenCount", 0),
                )

            # Approximate cost tracking (Gemini doesn't always return usage)
            usage = data.get("usageMetadata", {})
            prompt_tokens = usage.get("promptTokenCount", 500)
            completion_tokens = usage.get("candidatesTokenCount", 200)
            pricing = _GEMINI_PRICING.get(self._model, {"prompt": 0.10, "completion": 0.40})
            cost_usd = (
                prompt_tokens * pricing["prompt"] + completion_tokens * pricing["completion"]
            ) / 1_000_000

            self._cost_tracker.record(
                tenant_id=tenant_id or "default",
                model=self._model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )

            logger.info(
                "gemini_vision_complete",
                model=self._model,
                image=Path(image_path).name,
                cost_usd=round(cost_usd, 6),
            )

            return DocumentElement(
                type="graph",
                text=description,
                source_document=source_document,
                ingest_timestamp=datetime.now(UTC).isoformat(),
                content_hash=hashlib.sha256(description.encode()).hexdigest()[:12],
                tenant_id=tenant_id,
                metadata={
                    "vision_model": self._model,
                    "image_path": image_path,
                    "cost_usd": cost_usd,
                    "truncated": truncated,
                },
            )

        except (AuthenticationError, AuthorizationError, QuotaExceededError):
            # Every other image would fail the same way: tell the caller.
            raise
        except Exception as exc:
            status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
            logger.error(
                "gemini_vision_failed",
                image=Path(image_path).name,
                error_type=type(exc).__name__,
                status=status,
            )
            return None

    async def _post(
        self, client: httpx.AsyncClient, url: str, payload: dict, api_key: str, image_path: str
    ) -> httpx.Response:
        """POST, waiting and trying again while Google reports a temporary server error."""
        for attempt, wait in enumerate((*_SERVER_ERROR_WAITS_S, None), start=1):
            resp = await client.post(url, json=payload, headers={"x-goog-api-key": api_key})
            if resp.status_code not in _TEMPORARY_STATUSES or wait is None:
                return resp
            logger.warning(
                "gemini_vision_retry",
                image=Path(image_path).name,
                status=resp.status_code,
                attempt=attempt,
                wait_s=wait,
            )
            await asyncio.sleep(wait)
        return resp

    async def describe_batch(
        self, image_paths: List[str], source_document: str, tenant_id: Optional[str] = None
    ) -> List[DocumentElement]:
        sem = asyncio.Semaphore(4)  # Gemini allows higher concurrency

        async def _describe(path: str) -> Optional[DocumentElement]:
            async with sem:
                return await self.describe(path, source_document, tenant_id)

        results = await asyncio.gather(*[_describe(p) for p in image_paths])
        return [r for r in results if r is not None]
