"""
core/providers/anthropic_provider.py
=====================================
Anthropic provider implementation with native Message Batches API support.

Features
--------
- Single completion via ``anthropic.AsyncAnthropic``
- Batch completion via Anthropic Batches API (async, polled)
- Sequential fallback when ``use_batch_api=False``
- Tenacity retry on rate-limit and transient API errors
- Graceful per-item error handling (never raises from ``complete_batch``)
- Separate ``submit_batch`` / ``poll_batch`` for step3b_retrieve_batch.py
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Direct-run path bootstrap (python core/providers/anthropic_provider.py)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    from pathlib import Path
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

import asyncio
import time
from typing import Literal

import anthropic
from loguru import logger
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from core.providers.base import BaseProvider, BatchRequest, BatchResult

# ---------------------------------------------------------------------------
# Retry decorator — applied to single-completion calls
# ---------------------------------------------------------------------------
_RETRY_EXCEPTIONS = (
    anthropic.RateLimitError,
    anthropic.APIStatusError,
    anthropic.APIConnectionError,
    anthropic.APITimeoutError,
)

_POLL_INTERVAL_SECONDS = 5    # initial poll interval
_POLL_MAX_INTERVAL = 60       # cap back-off at 60 s
_POLL_MAX_WAIT_SECONDS = 3600 # give up after 1 hour


def _build_retry(attempts: int = 3, backoff: float = 2.0):
    """Return a tenacity ``retry`` decorator for LLM calls."""
    return retry(
        retry=retry_if_exception_type(_RETRY_EXCEPTIONS),
        stop=stop_after_attempt(attempts),
        wait=wait_exponential(multiplier=backoff, min=backoff, max=60),
        reraise=True,
    )


class AnthropicProvider(BaseProvider):
    """
    LLM provider backed by the Anthropic Messages API.

    Parameters
    ----------
    api_key:
        Anthropic API key (``sk-ant-…``).
    model:
        Model identifier (e.g. ``'claude-sonnet-4-6'``).
    use_batch_api:
        When ``True``, ``complete_batch()`` uses the Anthropic Message
        Batches API (async, ~50 % cheaper).  When ``False``, falls back
        to concurrent sequential calls.
    max_tokens:
        Default max tokens for single completions.
    retry_attempts:
        Number of retry attempts on transient errors.
    retry_backoff_seconds:
        Base backoff (seconds) for exponential retry.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "claude-sonnet-4-6",
        use_batch_api: bool = True,
        max_tokens: int = 1000,
        retry_attempts: int = 3,
        retry_backoff_seconds: float = 2.0,
    ) -> None:
        if not api_key:
            raise ValueError(
                "API key not configured for provider 'anthropic'. "
                "Set ANTHROPIC_API_KEY in your .env file."
            )
        self._api_key = api_key
        self._model = model
        self._use_batch_api = use_batch_api
        self._default_max_tokens = max_tokens
        self._retry_attempts = retry_attempts
        self._retry_backoff = retry_backoff_seconds

        # Lazy client — instantiated on first use (avoids event-loop issues)
        self._client: anthropic.AsyncAnthropic | None = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_client(self) -> anthropic.AsyncAnthropic:
        if self._client is None:
            self._client = anthropic.AsyncAnthropic(api_key=self._api_key)
        return self._client

    # ------------------------------------------------------------------
    # BaseProvider interface
    # ------------------------------------------------------------------

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def provider_name(self) -> str:
        return "anthropic"

    async def complete(
        self,
        prompt: str,
        system: str = "",
        max_tokens: int | None = None,
        temperature: float = 0.0,
        response_format: Literal["text", "json"] = "text",
    ) -> str:
        """
        Single completion with built-in retry on rate-limit / transient errors.

        The ``response_format`` parameter is a hint only; Anthropic does not
        yet have a native JSON mode — the caller should instruct the model
        via the system prompt.
        """
        effective_max_tokens = max_tokens or self._default_max_tokens
        client = self._get_client()

        @_build_retry(self._retry_attempts, self._retry_backoff)
        async def _call() -> str:
            t0 = time.monotonic()
            kwargs: dict = dict(
                model=self._model,
                max_tokens=effective_max_tokens,
                temperature=temperature,
                messages=[{"role": "user", "content": prompt}],
            )
            if system:
                kwargs["system"] = system

            msg = await client.messages.create(**kwargs)
            elapsed_ms = (time.monotonic() - t0) * 1_000

            text = msg.content[0].text if msg.content else ""
            logger.debug(
                "Anthropic complete",
                model=self._model,
                input_tokens=msg.usage.input_tokens,
                output_tokens=msg.usage.output_tokens,
                elapsed_ms=round(elapsed_ms, 1),
            )
            return text

        return await _call()

    async def complete_batch(
        self,
        requests: list[BatchRequest],
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> list[BatchResult]:
        """
        Batch completion.

        When ``use_batch_api=True``:
            Submits via Anthropic Batches API, polls until done, returns results.
            Large request lists are chunked into ≤100-item sub-batches.

        When ``use_batch_api=False``:
            Falls back to concurrent sequential calls (concurrency=10).
        """
        if not requests:
            return []

        if not self._use_batch_api:
            logger.info(
                "Batch API disabled — falling back to sequential",
                n_requests=len(requests),
            )
            return await self._sequential_batch(
                requests, max_tokens, temperature, concurrency=10
            )

        # Split into ≤100-item chunks (Anthropic hard limit)
        chunk_size = 100
        chunks = [requests[i : i + chunk_size] for i in range(0, len(requests), chunk_size)]
        all_results: list[BatchResult] = []

        for chunk_idx, chunk in enumerate(chunks):
            logger.info(
                "Submitting Anthropic batch chunk",
                chunk=chunk_idx + 1,
                total_chunks=len(chunks),
                n_requests=len(chunk),
            )
            try:
                batch_id = await self.submit_batch(chunk, max_tokens, temperature)
                results = await self.poll_batch(batch_id)
                all_results.extend(results)
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "Batch chunk failed — falling back to sequential for this chunk",
                    chunk=chunk_idx + 1,
                    error=str(exc),
                )
                fallback = await self._sequential_batch(
                    chunk, max_tokens, temperature, concurrency=10
                )
                all_results.extend(fallback)

        return all_results

    # ------------------------------------------------------------------
    # Batch API primitives (used externally by step3b_retrieve_batch.py)
    # ------------------------------------------------------------------

    async def submit_batch(
        self,
        requests: list[BatchRequest],
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> str:
        """
        Submit a batch of requests to the Anthropic Message Batches API.

        Parameters
        ----------
        requests:
            List of ``BatchRequest`` items (≤100 per Anthropic limit).
        max_tokens:
            Max tokens per response.
        temperature:
            Sampling temperature.

        Returns
        -------
        str
            The Anthropic batch ID (use with ``poll_batch``).
        """
        if len(requests) > 100:
            raise ValueError(
                f"Anthropic Batches API supports ≤100 requests per call; "
                f"got {len(requests)}.  Chunk the list before calling submit_batch()."
            )

        client = self._get_client()

        batch_requests = []
        for req in requests:
            msg_params: dict = dict(
                model=self._model,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=[{"role": "user", "content": req.prompt}],
            )
            if req.system:
                msg_params["system"] = req.system

            batch_requests.append(
                {
                    "custom_id": req.id,
                    "params": msg_params,
                }
            )

        batch = await client.messages.batches.create(requests=batch_requests)
        logger.info(
            "Batch submitted",
            batch_id=batch.id,
            n_requests=len(requests),
        )
        return batch.id

    async def poll_batch(self, batch_id: str) -> list[BatchResult]:
        """
        Poll the Anthropic Batches API until *batch_id* is complete.

        Parameters
        ----------
        batch_id:
            Batch ID returned by ``submit_batch()``.

        Returns
        -------
        list[BatchResult]
            One ``BatchResult`` per request in the batch.
        """
        client = self._get_client()
        interval = _POLL_INTERVAL_SECONDS
        deadline = time.monotonic() + _POLL_MAX_WAIT_SECONDS

        while True:
            batch = await client.messages.batches.retrieve(batch_id)
            status = batch.processing_status

            logger.debug(
                "Batch poll",
                batch_id=batch_id,
                status=status,
                request_counts=str(batch.request_counts),
            )

            if status == "ended":
                break

            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"Batch {batch_id!r} did not complete within "
                    f"{_POLL_MAX_WAIT_SECONDS}s."
                )

            await asyncio.sleep(interval)
            interval = min(interval * 1.5, _POLL_MAX_INTERVAL)

        # Collect results from the streaming results iterator
        results: list[BatchResult] = []
        async for item in await client.messages.batches.results(batch_id):
            req_id: str = item.custom_id
            result_type: str = item.result.type

            if result_type == "succeeded":
                msg = item.result.message
                text = msg.content[0].text if msg.content else ""
                tokens = msg.usage.input_tokens + msg.usage.output_tokens
                results.append(
                    BatchResult(
                        id=req_id,
                        response=text,
                        tokens_used=tokens,
                    )
                )
            elif result_type == "errored":
                err = item.result.error
                error_msg = f"{err.type}: {getattr(err, 'message', str(err))}"
                logger.warning(
                    "Batch item errored",
                    req_id=req_id,
                    error=error_msg,
                )
                results.append(
                    BatchResult(
                        id=req_id,
                        response="",
                        error=error_msg,
                    )
                )
            elif result_type == "canceled":
                results.append(
                    BatchResult(
                        id=req_id,
                        response="",
                        error="Request was canceled by Anthropic.",
                    )
                )
            else:
                results.append(
                    BatchResult(
                        id=req_id,
                        response="",
                        error=f"Unknown result type: {result_type!r}",
                    )
                )

        logger.info(
            "Batch complete",
            batch_id=batch_id,
            total=len(results),
            errors=sum(1 for r in results if not r.ok),
        )
        return results


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

def _smoke_test() -> None:
    import os
    import sys
    import asyncio as _asyncio
    from pathlib import Path as _Path

    # Ensure repo root is on sys.path when running this file directly
    _repo_root = str(_Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

    api_key = os.getenv("ANTHROPIC_API_KEY", "")
    if not api_key:
        print("ANTHROPIC_API_KEY not set — skipping live smoke test")
        return

    provider = AnthropicProvider(api_key=api_key, use_batch_api=False)
    print(f"provider_name = {provider.provider_name!r}")
    print(f"model_name    = {provider.model_name!r}")

    async def _run():
        result = await provider.complete("Reply with the single word: HELLO")
        print(f"complete() → {result!r}")

    _asyncio.run(_run())
    print("✓ AnthropicProvider smoke test passed")


if __name__ == "__main__":
    _smoke_test()
