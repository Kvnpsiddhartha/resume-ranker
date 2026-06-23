"""
core/providers/openrouter_provider.py
======================================
OpenRouter provider — OpenAI-compatible API.

Sends requests through https://openrouter.ai/api/v1 using the
``openai`` Python client pointed at the OpenRouter base URL.

Features
--------
- ``complete()`` with tenacity retry on rate-limit / connection errors
- ``complete_batch()`` with ``asyncio.Semaphore(20)`` concurrency control
- Graceful handling of ``None`` content responses (some proxy models)
"""

from __future__ import annotations

if __name__ == "__main__":
    import sys
    from pathlib import Path
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

import asyncio
import time
from typing import Literal

import openai
from loguru import logger
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from core.providers.base import BaseProvider, BatchRequest, BatchResult

# ---------------------------------------------------------------------------
# Retry-eligible exception types for OpenAI-compat clients
# ---------------------------------------------------------------------------
_RETRY_EXCEPTIONS = (
    openai.RateLimitError,
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.InternalServerError,
)

_DEFAULT_CONCURRENCY = 20


def _build_retry(attempts: int = 3, backoff: float = 2.0):
    return retry(
        retry=retry_if_exception_type(_RETRY_EXCEPTIONS),
        stop=stop_after_attempt(attempts),
        wait=wait_exponential(multiplier=backoff, min=backoff, max=60),
        reraise=True,
    )


class OpenRouterProvider(BaseProvider):
    """
    LLM provider backed by OpenRouter's OpenAI-compatible API.

    Parameters
    ----------
    api_key:
        OpenRouter API key (``sk-or-…``).
    base_url:
        OpenRouter API base URL.
    model:
        Model string (e.g. ``'anthropic/claude-sonnet-4-6'``).
    retry_attempts:
        Number of retry attempts on transient errors.
    retry_backoff_seconds:
        Base backoff (seconds) for exponential retry.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://openrouter.ai/api/v1",
        model: str = "anthropic/claude-sonnet-4-6",
        retry_attempts: int = 3,
        retry_backoff_seconds: float = 2.0,
    ) -> None:
        if not api_key:
            raise ValueError(
                "API key not configured for provider 'openrouter'. "
                "Set OPENROUTER_API_KEY in your .env file."
            )
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._retry_attempts = retry_attempts
        self._retry_backoff = retry_backoff_seconds

        # Lazy client — avoids event-loop issues at import time
        self._client: openai.AsyncOpenAI | None = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_client(self) -> openai.AsyncOpenAI:
        if self._client is None:
            self._client = openai.AsyncOpenAI(
                api_key=self._api_key,
                base_url=self._base_url,
            )
        return self._client

    # ------------------------------------------------------------------
    # BaseProvider interface
    # ------------------------------------------------------------------

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def provider_name(self) -> str:
        return "openrouter"

    async def complete(
        self,
        prompt: str,
        system: str = "",
        max_tokens: int = 1000,
        temperature: float = 0.0,
        response_format: Literal["text", "json"] = "text",
    ) -> str:
        """
        Single completion via OpenRouter with retry.

        ``response_format="json"`` enables ``response_format={"type": "json_object"}``
        where supported; falls back gracefully if the upstream model ignores it.
        """
        client = self._get_client()

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        extra_kwargs: dict = {}
        if response_format == "json":
            extra_kwargs["response_format"] = {"type": "json_object"}

        @_build_retry(self._retry_attempts, self._retry_backoff)
        async def _call() -> str:
            t0 = time.monotonic()
            resp = await client.chat.completions.create(
                model=self._model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                **extra_kwargs,
            )
            elapsed_ms = (time.monotonic() - t0) * 1_000

            choice = resp.choices[0] if resp.choices else None
            content = choice.message.content if choice else None

            if content is None:
                logger.warning(
                    "OpenRouter returned None content",
                    model=self._model,
                    finish_reason=choice.finish_reason if choice else "no_choice",
                )
                return ""

            logger.debug(
                "OpenRouter complete",
                model=self._model,
                elapsed_ms=round(elapsed_ms, 1),
                finish_reason=choice.finish_reason if choice else None,
            )
            return content

        return await _call()

    async def complete_batch(
        self,
        requests: list[BatchRequest],
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> list[BatchResult]:
        """
        Batch completion via concurrent sequential calls (Semaphore=20).

        OpenRouter has no native batch endpoint, so we fan out with a
        concurrency cap to avoid rate-limiting.
        """
        if not requests:
            return []

        sem = asyncio.Semaphore(_DEFAULT_CONCURRENCY)

        async def _one(req: BatchRequest) -> BatchResult:
            t0 = time.monotonic()
            async with sem:
                try:
                    response = await self.complete(
                        prompt=req.prompt,
                        system=req.system,
                        max_tokens=max_tokens,
                        temperature=temperature,
                    )
                    return BatchResult(
                        id=req.id,
                        response=response,
                        latency_ms=(time.monotonic() - t0) * 1_000,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "OpenRouter batch item failed",
                        req_id=req.id,
                        error=str(exc),
                    )
                    return BatchResult(
                        id=req.id,
                        response="",
                        error=str(exc),
                        latency_ms=(time.monotonic() - t0) * 1_000,
                    )

        results = await asyncio.gather(*[_one(r) for r in requests])
        errors = sum(1 for r in results if not r.ok)
        logger.info(
            "OpenRouter batch complete",
            total=len(results),
            errors=errors,
        )
        return list(results)


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

def _smoke_test() -> None:
    import os
    import sys
    import asyncio as _asyncio
    from pathlib import Path as _Path

    _repo_root = str(_Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

    api_key = os.getenv("OPENROUTER_API_KEY", "")
    if not api_key:
        print("OPENROUTER_API_KEY not set — skipping live smoke test")
        return

    base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    model = os.getenv("OPENROUTER_MODEL", "anthropic/claude-sonnet-4-6")

    provider = OpenRouterProvider(api_key=api_key, base_url=base_url, model=model)
    print(f"provider_name = {provider.provider_name!r}")
    print(f"model_name    = {provider.model_name!r}")

    async def _run():
        result = await provider.complete("Reply with the single word: HELLO")
        print(f"complete() → {result!r}")

    _asyncio.run(_run())
    print("✓ OpenRouterProvider smoke test passed")


if __name__ == "__main__":
    _smoke_test()
