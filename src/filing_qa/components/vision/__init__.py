"""Vision/multimodal describer implementations.

Providers:
  openai      → OpenAIVisionDescriber    (GPT-4o, highest accuracy)
  gemini      → GeminiVisionDescriber    (Gemini Flash by default)
  qwen2-vl    → Qwen2VLDescriber         (open-source, via Together.ai)
  local_vllm  → LocalVLLMDescriber       (any HF model via vLLM, fully private)

Fallback chain:
  FallbackVisionDescriber wraps multiple providers in priority order.

All implement BaseVisionDescriber — switch via config with zero code changes:
    VISION_CONFIG__PROVIDER=gemini
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
from datetime import UTC, datetime
from typing import List, Optional

import httpx
import structlog

from filing_qa.components.base import BaseVisionDescriber, DocumentElement
from filing_qa.config import VisionConfig, get_config, is_hf_router
from filing_qa.utils.cost_tracker import get_cost_tracker
from filing_qa.utils.exceptions import (
    AuthenticationError,
    AuthorizationError,
    QuotaExceededError,
)
from filing_qa.utils.provider_errors import raise_for_openai_status
from filing_qa.utils.telemetry import async_trace_span

logger = structlog.get_logger(__name__)

FINANCIAL_CHART_PROMPT = (
    "You are describing an image from a financial report (a chart, table or figure). "
    "Describe only what the image itself shows. Never add figures from your own knowledge "
    "of the company or period, even if you know them.\n"
    "Give:\n"
    "1. Type (bar chart, line chart, table, ...), title and subtitle\n"
    "2. Axis labels, units and legend entries\n"
    "3. Values, one per line as 'series, period: value':\n"
    "   - A value printed in the image (data label, table cell): copy it exactly.\n"
    "   - A value with no label, read from a bar's or line's position against the axis: "
    "start it with '~' and give it only to the precision the gridlines allow "
    "(e.g. '~0.5' for a bar reaching the 0.5 gridline, not '0.496').\n"
    "4. Main trends, highs and lows\n"
    "5. Footnotes and sources\n"
    "If several charts share the image, cover each one. Be complete but brief."
)


def _encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


class OpenAIVisionDescriber(BaseVisionDescriber):
    """Vision through an OpenAI-compatible chat API (OpenAI, or the Hugging Face router).

    ``vision_config`` and ``api_key`` override the configured ones for this instance,
    e.g. a visitor's own OpenAI key. The key is sent as a Bearer token to
    ``vision_config.base_url``: pass a config whose base_url belongs to the key's
    provider. Key, permission and quota errors are raised; other failures skip the
    image (logged).
    """

    def __init__(
        self, vision_config: Optional[VisionConfig] = None, api_key: Optional[str] = None
    ) -> None:
        if api_key is not None and not api_key.strip():
            raise ValueError("api_key is empty; pass None to use the configured key.")
        self._api_key = api_key.strip() if api_key else None
        self._cfg = vision_config or get_config().vision_config
        self._cost_tracker = get_cost_tracker()
        base = (self._cfg.base_url or "https://api.openai.com/v1").rstrip("/")
        self._chat_url = f"{base}/chat/completions"
        if self._api_key is None and is_hf_router(self._cfg.base_url):
            # describe() logs and skips failed images, so check the token up front.
            get_config().check_hf_token()

    @property
    def name(self) -> str:
        return f"openai/{self._cfg.model}"

    async def describe(
        self,
        image_path: str,
        source_document: str,
        tenant_id: Optional[str] = None,
    ) -> Optional[DocumentElement]:
        async with async_trace_span("vision_describe", {"model": self._cfg.model}):
            try:
                headers = (
                    {"Authorization": f"Bearer {self._api_key}"}
                    if self._api_key
                    else get_config().openai_auth_headers(self._cfg.base_url)
                )
                image_b64 = await asyncio.to_thread(_encode_image, image_path)
                payload = {
                    "model": self._cfg.model,
                    "max_tokens": self._cfg.max_tokens,
                    "temperature": self._cfg.temperature,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": FINANCIAL_CHART_PROMPT},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/png;base64,{image_b64}",
                                        "detail": self._cfg.detail_level,
                                    },
                                },
                            ],
                        }
                    ],
                }
                for attempt in range(self._cfg.retry_max_attempts):
                    try:
                        async with httpx.AsyncClient(timeout=self._cfg.timeout_seconds) as client:
                            resp = await client.post(self._chat_url, headers=headers, json=payload)
                            raise_for_openai_status(resp)
                            data = resp.json()
                        break
                    except httpx.HTTPStatusError as exc:
                        if (
                            exc.response.status_code == 429
                            and attempt < self._cfg.retry_max_attempts - 1
                        ):
                            await asyncio.sleep(self._cfg.retry_backoff_factor**attempt)
                        else:
                            raise

                description = data["choices"][0]["message"]["content"]
                usage = data.get("usage", {})
                self._cost_tracker.record(
                    tenant_id=tenant_id or "default",
                    model=self._cfg.model,
                    prompt_tokens=usage.get("prompt_tokens", 0),
                    completion_tokens=usage.get("completion_tokens", 0),
                )
                return DocumentElement(
                    type="graph",
                    text=description,
                    source_document=source_document,
                    ingest_timestamp=datetime.now(UTC).isoformat(),
                    content_hash=hashlib.sha256(description.encode()).hexdigest()[:12],
                    tenant_id=tenant_id,
                    metadata={"vision_model": self._cfg.model, "image_path": image_path},
                )
            except (AuthenticationError, AuthorizationError, QuotaExceededError):
                # Every other image would fail the same way: tell the caller.
                raise
            except Exception as exc:
                logger.error(
                    "vision_describe_failed", image=image_path, error_type=type(exc).__name__
                )
                return None

    async def describe_batch(
        self,
        image_paths: List[str],
        source_document: str,
        tenant_id: Optional[str] = None,
    ) -> List[DocumentElement]:
        sem = asyncio.Semaphore(4)

        async def _describe_with_sem(path: str) -> Optional[DocumentElement]:
            async with sem:
                return await self.describe(path, source_document, tenant_id)

        results = await asyncio.gather(*[_describe_with_sem(p) for p in image_paths])
        return [r for r in results if r is not None]


class Qwen2VLDescriber(BaseVisionDescriber):
    """Qwen2-VL via Together.ai — open-source, 5–20× cheaper, private inference."""

    def __init__(
        self,
        base_url: str = "https://api.together.xyz/v1",
        model: str = "Qwen/Qwen2-VL-72B-Instruct",
    ) -> None:
        self._base_url = base_url
        self._model = model

    @property
    def name(self) -> str:
        return f"qwen2vl/{self._model}"

    async def describe(
        self,
        image_path: str,
        source_document: str,
        tenant_id: Optional[str] = None,
    ) -> Optional[DocumentElement]:
        import os

        api_key = os.environ.get("TOGETHER_API_KEY", "")
        if not api_key:
            logger.warning("TOGETHER_API_KEY not set — skipping Qwen2-VL")
            return None
        try:
            image_b64 = await asyncio.to_thread(_encode_image, image_path)
            payload = {
                "model": self._model,
                "max_tokens": 1500,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": FINANCIAL_CHART_PROMPT},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                            },
                        ],
                    }
                ],
            }
            async with httpx.AsyncClient(timeout=120) as client:
                resp = await client.post(
                    f"{self._base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json=payload,
                )
                resp.raise_for_status()
                description = resp.json()["choices"][0]["message"]["content"]
            return DocumentElement(
                type="graph",
                text=description,
                source_document=source_document,
                ingest_timestamp=datetime.now(UTC).isoformat(),
                content_hash=hashlib.sha256(description.encode()).hexdigest()[:12],
                tenant_id=tenant_id,
                metadata={"vision_model": self._model, "image_path": image_path},
            )
        except Exception as exc:
            logger.error("qwen2vl_describe_failed", image=image_path, error=str(exc))
            return None

    async def describe_batch(
        self,
        image_paths: List[str],
        source_document: str,
        tenant_id: Optional[str] = None,
    ) -> List[DocumentElement]:
        results = await asyncio.gather(
            *[self.describe(p, source_document, tenant_id) for p in image_paths]
        )
        return [r for r in results if r is not None]


def build_vision_describer(
    provider: Optional[str] = None,
    use_fallback_chain: bool = True,
) -> BaseVisionDescriber:
    """Factory: build vision describer by provider name.

    With use_fallback_chain=True (default), wraps in FallbackVisionDescriber
    so failures automatically try the next provider.
    """
    from filing_qa.components.vision.fallback_chain import FallbackVisionDescriber
    from filing_qa.components.vision.gemini_adapter import GeminiVisionDescriber
    from filing_qa.components.vision.local_vllm_adapter import LocalVLLMDescriber

    cfg = get_config().vision_config
    name = provider or cfg.provider

    providers = {
        "openai": OpenAIVisionDescriber,
        "gemini": GeminiVisionDescriber,
        "qwen2-vl": Qwen2VLDescriber,
        "qwen2vl": Qwen2VLDescriber,
        "local_vllm": LocalVLLMDescriber,
    }

    primary_cls = providers.get(name, OpenAIVisionDescriber)
    primary = primary_cls()

    if use_fallback_chain and cfg.fallback_model:
        # Build a simple 2-provider chain: primary → openai fallback
        fallback = OpenAIVisionDescriber()
        if name != "openai" and fallback.name != primary.name:
            return FallbackVisionDescriber([primary, fallback])

    return primary
