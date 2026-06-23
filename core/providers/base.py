"""
core/providers/base.py
======================
Abstract base class for all LLM provider implementations.

All concrete providers (Anthropic, OpenRouter, AIML) must implement this
interface so that the rest of the codebase remains provider-agnostic.

Protocol
--------
- ``complete()``        — single completion (async)
- ``complete_batch()``  — batch completion (async); falls back to sequential
- ``complete_with_retry()`` — wraps ``complete()`` with exponential backoff
- ``model_name``        — property returning model identifier string
- ``provider_name``     — property returning provider identifier string
"""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Literal, Optional

from loguru import logger
from tenacity import (
    AsyncRetrying,
    RetryError,
    stop_after_attempt,
    wait_exponential,
)


# ---------------------------------------------------------------------------
# Data transfer objects
# ---------------------------------------------------------------------------

@dataclass
class BatchRequest:
    """
    A single item in a batch LLM call.

    Attributes
    ----------
    id:
        Caller-assigned identifier; echoed back in ``BatchResult.id``.
    prompt:
        The user-turn content.
    system:
        Optional system prompt; defaults to empty string.
    metadata:
        Arbitrary key-value data carried through the batch pipeline for
        caller convenience (not sent to the LLM).
    """

    id: str
    prompt: str
    system: str = ""
    metadata: dict = field(default_factory=dict)


@dataclass
class BatchResult:
    """
    The result of a single batch LLM call.

    Attributes
    ----------
    id:
        Echoes ``BatchRequest.id``.
    response:
        The LLM text response.  Empty string on error.
    error:
        Error description if the call failed; ``None`` on success.
    latency_ms:
        Wall-clock latency in milliseconds.
    tokens_used:
        Total tokens consumed (prompt + completion); 0 if unknown.
    """

    id: str
    response: str
    error: Optional[str] = None
    latency_ms: float = 0.0
    tokens_used: int = 0

    @property
    def ok(self) -> bool:
        """True when the call succeeded (no error)."""
        return self.error is None


# ---------------------------------------------------------------------------
# Abstract base class
# ---------------------------------------------------------------------------

class BaseProvider(ABC):
    """
    Abstract LLM provider interface.

    All concrete providers implement this class so the pipeline can swap
    between Anthropic, OpenRouter, and AIML without changing call sites.

    Subclasses must implement:
    - ``complete()``
    - ``complete_batch()``
    - ``model_name`` (property)
    - ``provider_name`` (property)
    """

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    async def complete(
        self,
        prompt: str,
        system: str = "",
        max_tokens: int = 1000,
        temperature: float = 0.0,
        response_format: Literal["text", "json"] = "text",
    ) -> str:
        """
        Single LLM completion.

        Parameters
        ----------
        prompt:
            The user-turn message.
        system:
            Optional system prompt.
        max_tokens:
            Maximum tokens in the response.
        temperature:
            Sampling temperature; 0.0 for deterministic output.
        response_format:
            ``"json"`` instructs the model to emit valid JSON only
            (provider-specific; not all providers honour this).

        Returns
        -------
        str
            The model response text.
        """
        ...

    @abstractmethod
    async def complete_batch(
        self,
        requests: list[BatchRequest],
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> list[BatchResult]:
        """
        Batch LLM completion.

        The order of results is **not** guaranteed to match the order of
        *requests*.  Callers should key results by ``BatchResult.id``.

        Parameters
        ----------
        requests:
            List of ``BatchRequest`` items.
        max_tokens:
            Maximum tokens per response.
        temperature:
            Sampling temperature.

        Returns
        -------
        list[BatchResult]
            One ``BatchResult`` per input request (may be in any order).
        """
        ...

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Fully-qualified model identifier (e.g. ``'claude-sonnet-4-6'``)."""
        ...

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Short provider identifier (e.g. ``'anthropic'``, ``'openrouter'``)."""
        ...

    # ------------------------------------------------------------------
    # Concrete helpers
    # ------------------------------------------------------------------

    async def complete_with_retry(
        self,
        prompt: str,
        system: str = "",
        max_tokens: int = 1000,
        temperature: float = 0.0,
        response_format: Literal["text", "json"] = "text",
        attempts: int = 3,
        backoff_base: float = 2.0,
    ) -> str:
        """
        Call ``complete()`` with exponential back-off retry.

        Retry is triggered on any ``Exception`` raised by ``complete()``;
        concrete subclasses narrow the exception types in their own
        ``@retry`` decorators.

        Parameters
        ----------
        attempts:
            Total number of attempts (including the first).
        backoff_base:
            Base of the exponential back-off in seconds.
        """
        t0 = time.monotonic()
        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(attempts),
                wait=wait_exponential(multiplier=backoff_base, min=backoff_base, max=60),
                reraise=True,
            ):
                with attempt:
                    result = await self.complete(
                        prompt=prompt,
                        system=system,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        response_format=response_format,
                    )
            elapsed_ms = (time.monotonic() - t0) * 1_000
            logger.debug(
                "complete_with_retry succeeded",
                provider=self.provider_name,
                model=self.model_name,
                elapsed_ms=round(elapsed_ms, 1),
            )
            return result
        except RetryError as exc:
            logger.error(
                "complete_with_retry exhausted all attempts",
                provider=self.provider_name,
                attempts=attempts,
                error=str(exc),
            )
            raise

    async def _sequential_batch(
        self,
        requests: list[BatchRequest],
        max_tokens: int,
        temperature: float,
        concurrency: int = 10,
    ) -> list[BatchResult]:
        """
        Fallback: run requests sequentially (or with limited concurrency)
        using ``asyncio.Semaphore``.

        Parameters
        ----------
        concurrency:
            Maximum simultaneous in-flight requests.
        """
        if not requests:
            return []

        sem = asyncio.Semaphore(concurrency)
        results: list[BatchResult] = []

        async def _call(req: BatchRequest) -> BatchResult:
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
                        "Sequential batch item failed",
                        req_id=req.id,
                        error=str(exc),
                    )
                    return BatchResult(
                        id=req.id,
                        response="",
                        error=str(exc),
                        latency_ms=(time.monotonic() - t0) * 1_000,
                    )

        results = await asyncio.gather(*[_call(r) for r in requests])
        return list(results)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(provider={self.provider_name!r}, model={self.model_name!r})"
