"""Featherless provider backed by its OpenAI-compatible chat API."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Literal

import openai
from loguru import logger
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from core.providers.base import BaseProvider, BatchRequest, BatchResult


_RETRY_EXCEPTIONS = (
    openai.RateLimitError,
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.InternalServerError,
)
# gpt-oss-120b consumes two Featherless concurrency units per request. A
# Feather Pro Plus account with four units can therefore safely run two calls.
_MAX_CONCURRENCY = 2


def _build_retry(attempts: int, backoff: float):
    return retry(
        retry=retry_if_exception_type(_RETRY_EXCEPTIONS),
        stop=stop_after_attempt(attempts),
        wait=wait_exponential(multiplier=backoff, min=backoff, max=60),
        reraise=True,
    )


class FeatherlessProvider(BaseProvider):
    """Immediate Featherless completions with a safe 120B-model concurrency cap."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.featherless.ai/v1",
        model: str = "openai/gpt-oss-120b",
        retry_attempts: int = 3,
        retry_backoff_seconds: float = 2.0,
        max_concurrency: int = _MAX_CONCURRENCY,
        cache_dir: str | Path | None = "./artifacts/llm_cache",
        cache_enabled: bool = True,
    ) -> None:
        if not api_key:
            raise ValueError(
                "API key not configured for provider 'featherless'. "
                "Set FEATHERLESS_API_KEY in your .env file."
            )
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._retry_attempts = retry_attempts
        self._retry_backoff = retry_backoff_seconds
        self._max_concurrency = max(1, min(int(max_concurrency), _MAX_CONCURRENCY))
        self._cache_dir = Path(cache_dir) if cache_dir else None
        self._cache_enabled = cache_enabled and self._cache_dir is not None
        self._client: openai.AsyncOpenAI | None = None

    def _get_client(self) -> openai.AsyncOpenAI:
        if self._client is None:
            self._client = openai.AsyncOpenAI(api_key=self._api_key, base_url=self._base_url)
        return self._client

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def provider_name(self) -> str:
        return "featherless"

    def _cache_path(
        self,
        prompt: str,
        system: str,
        max_tokens: int,
        temperature: float,
        response_format: Literal["text", "json"],
    ) -> Path | None:
        if not self._cache_enabled or self._cache_dir is None:
            return None
        payload = json.dumps(
            {
                "provider": self.provider_name,
                "model": self.model_name,
                "prompt": prompt,
                "system": system,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "response_format": response_format,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return self._cache_dir / f"{hashlib.sha256(payload).hexdigest()}.json"

    @staticmethod
    def _read_cached_response(path: Path | None) -> str | None:
        if path is None:
            return None
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            response = value.get("response") if isinstance(value, dict) else None
            return response if isinstance(response, str) else None
        except (OSError, json.JSONDecodeError):
            return None

    def _write_cached_response(self, path: Path | None, response: str) -> None:
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=path.parent, delete=False
            ) as temporary:
                json.dump({"response": response}, temporary, ensure_ascii=False)
                temporary.write("\n")
                temporary_name = temporary.name
            os.replace(temporary_name, path)
        except OSError as exc:
            logger.warning("Unable to persist Featherless response cache", path=str(path), error=str(exc))

    async def complete(
        self,
        prompt: str,
        system: str = "",
        max_tokens: int = 1000,
        temperature: float = 0.0,
        response_format: Literal["text", "json"] = "text",
    ) -> str:
        cache_path = self._cache_path(prompt, system, max_tokens, temperature, response_format)
        cached_response = self._read_cached_response(cache_path)
        if cached_response is not None:
            logger.debug("Featherless cache hit", model=self._model, cache_path=str(cache_path))
            return cached_response

        client = self._get_client()
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        async def request(include_json_mode: bool):
            kwargs: dict = {}
            if include_json_mode:
                kwargs["response_format"] = {"type": "json_object"}

            @_build_retry(self._retry_attempts, self._retry_backoff)
            async def call():
                return await client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    **kwargs,
                )

            return await call()

        started = time.monotonic()
        try:
            response = await request(response_format == "json")
        except openai.BadRequestError:
            if response_format != "json":
                raise
            logger.warning(
                "Featherless rejected JSON response mode; retrying with prompt-only JSON enforcement",
                model=self._model,
            )
            response = await request(False)

        choice = response.choices[0] if response.choices else None
        content = choice.message.content if choice else None
        if content is None:
            logger.warning("Featherless returned None content", model=self._model)
            return ""
        logger.debug(
            "Featherless complete",
            model=self._model,
            elapsed_ms=round((time.monotonic() - started) * 1_000, 1),
            finish_reason=choice.finish_reason if choice else None,
        )
        self._write_cached_response(cache_path, content)
        return content

    async def complete_batch(
        self,
        requests: list[BatchRequest],
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> list[BatchResult]:
        if not requests:
            return []
        semaphore = asyncio.Semaphore(self._max_concurrency)

        async def one(request: BatchRequest) -> BatchResult:
            started = time.monotonic()
            async with semaphore:
                try:
                    response = await self.complete(
                        prompt=request.prompt,
                        system=request.system,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        response_format="json",
                    )
                    return BatchResult(
                        id=request.id,
                        response=response,
                        latency_ms=(time.monotonic() - started) * 1_000,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Featherless batch item failed", req_id=request.id, error=str(exc))
                    return BatchResult(
                        id=request.id,
                        response="",
                        error=str(exc),
                        latency_ms=(time.monotonic() - started) * 1_000,
                    )

        results = await asyncio.gather(*(one(request) for request in requests))
        logger.info(
            "Featherless batch complete",
            total=len(results),
            errors=sum(not result.ok for result in results),
            concurrency=self._max_concurrency,
        )
        return list(results)
