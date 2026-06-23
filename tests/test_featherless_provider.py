"""Unit tests for the Featherless OpenAI-compatible provider."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import httpx
import openai
from pydantic import ValidationError

from config.settings import Settings
from core.providers.factory import get_provider
from core.providers.featherless_provider import FeatherlessProvider


def _response(content: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")]
    )


class _Completions:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[dict] = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class FeatherlessProviderTests(unittest.IsolatedAsyncioTestCase):
    def _provider(self, responses, concurrency: int = 99):
        provider = FeatherlessProvider(
            api_key="test-key", max_concurrency=concurrency, cache_enabled=False
        )
        completions = _Completions(responses)
        provider._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        return provider, completions

    async def test_json_mode_forwards_system_prompt_and_model(self):
        provider, completions = self._provider([_response('{"ok":true}')])

        result = await provider.complete("candidate", system="system", response_format="json")

        self.assertEqual(result, '{"ok":true}')
        self.assertEqual(completions.calls[0]["model"], "openai/gpt-oss-120b")
        self.assertEqual(completions.calls[0]["messages"][0], {"role": "system", "content": "system"})
        self.assertEqual(completions.calls[0]["response_format"], {"type": "json_object"})

    async def test_complete_reuses_disk_cache_for_an_identical_request(self):
        with TemporaryDirectory() as cache_dir:
            provider, completions = self._provider([_response("cached response")])
            provider._cache_dir = Path(cache_dir)
            provider._cache_enabled = True

            first = await provider.complete("candidate", system="system")
            second = await provider.complete("candidate", system="system")

            self.assertEqual((first, second), ("cached response", "cached response"))
            self.assertEqual(len(completions.calls), 1)

    async def test_json_mode_falls_back_when_endpoint_rejects_response_format(self):
        request = httpx.Request("POST", "https://api.featherless.ai/v1/chat/completions")
        rejected = openai.BadRequestError("unsupported response_format", response=httpx.Response(400, request=request), body=None)
        provider, completions = self._provider([rejected, _response('{"ok":true}')])

        result = await provider.complete("candidate", response_format="json")

        self.assertEqual(result, '{"ok":true}')
        self.assertIn("response_format", completions.calls[0])
        self.assertNotIn("response_format", completions.calls[1])

    async def test_batch_returns_item_errors_and_caps_concurrency(self):
        provider, _ = self._provider([])
        self.assertEqual(provider._max_concurrency, 4)

        async def fake_complete(*, prompt, **_kwargs):
            if prompt == "bad":
                raise RuntimeError("provider failure")
            return "{}"

        provider.complete = fake_complete  # type: ignore[method-assign]
        results = await provider.complete_batch([
            SimpleNamespace(id="good", prompt="good", system=""),
            SimpleNamespace(id="bad", prompt="bad", system=""),
        ])
        self.assertTrue(results[0].ok)
        self.assertFalse(results[1].ok)
        self.assertIn("provider failure", results[1].error or "")


class FeatherlessFactoryTests(unittest.TestCase):
    def test_factory_selects_featherless_and_stage_model_override(self):
        settings = Settings(provider="featherless", featherless_api_key="test-key")
        provider = get_provider(
            settings=settings,
            cfg={"retry_attempts": 1, "retry_backoff_seconds": 0, "max_concurrency": 4},
            model="openai/gpt-oss-120b",
        )
        self.assertIsInstance(provider, FeatherlessProvider)
        self.assertEqual(provider.model_name, "openai/gpt-oss-120b")
        self.assertEqual(provider._base_url, "https://api.featherless.ai/v1")
        self.assertEqual(provider._api_key, "test-key")

    def test_factory_rejects_missing_featherless_key(self):
        settings = Settings(provider="featherless", featherless_api_key="")
        with self.assertRaisesRegex(ValueError, "FEATHERLESS_API_KEY"):
            get_provider(settings=settings, cfg={})

    def test_settings_reject_unknown_provider(self):
        with self.assertRaises(ValidationError):
            Settings(provider="unknown-provider")


if __name__ == "__main__":
    unittest.main()
