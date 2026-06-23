"""
core/providers/factory.py
==========================
Provider factory — returns a configured ``BaseProvider`` instance based on
the active ``settings.provider`` value.

Usage
-----
    from core.providers.factory import get_provider

    provider = get_provider()           # reads settings + pipeline_cfg singletons
    result = await provider.complete("Hello")

    # Override for testing:
    provider = get_provider(settings=my_settings, cfg=my_cfg)

API key validation happens here (at factory time), not at call time, so
misconfiguration is surfaced immediately rather than on the first LLM call.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from loguru import logger

from core.providers.base import BaseProvider

if TYPE_CHECKING:
    from config.settings import Settings


def get_provider(
    settings: "Settings | None" = None,
    cfg: "dict[str, Any] | None" = None,
    model: str | None = None,
) -> BaseProvider:
    """
    Instantiate and return the configured LLM provider.

    Parameters
    ----------
    settings:
        A ``Settings`` instance.  Defaults to the module-level singleton
        imported from ``config.settings``.
    cfg:
        The ``pipeline_cfg["pipeline"]["llm_scoring"]`` sub-dict.
        Defaults to the module-level ``pipeline_cfg`` singleton.
    model:
        Optional model override for a specific pipeline stage.

    Returns
    -------
    BaseProvider
        A fully initialised provider ready for async calls.

    Raises
    ------
    ValueError
        If the provider name is not recognised, or if the required API key
        is empty.
    """
    # Lazy-import singletons to avoid circular imports at module load
    if settings is None:
        from config.settings import settings as _settings
        settings = _settings

    if cfg is None:
        from config.settings import pipeline_cfg as _pipeline_cfg
        cfg = _pipeline_cfg["pipeline"]["llm_scoring"]

    provider_name: str = settings.provider.lower()

    retry_attempts: int = int(cfg.get("retry_attempts", 3))
    retry_backoff: float = float(cfg.get("retry_backoff_seconds", 2.0))

    logger.debug(
        "Creating provider",
        provider=provider_name,
        model=model or cfg.get("model"),
        use_batch_api=cfg.get("use_batch_api"),
    )

    if provider_name == "anthropic":
        from core.providers.anthropic_provider import AnthropicProvider

        return AnthropicProvider(
            api_key=settings.anthropic_api_key,
            model=model or cfg.get("model", "claude-sonnet-4-6"),
            use_batch_api=bool(cfg.get("use_batch_api", True)),
            max_tokens=int(cfg.get("max_tokens", 1000)),
            retry_attempts=retry_attempts,
            retry_backoff_seconds=retry_backoff,
        )

    if provider_name == "openrouter":
        from core.providers.openrouter_provider import OpenRouterProvider

        return OpenRouterProvider(
            api_key=settings.openrouter_api_key,
            base_url=settings.openrouter_base_url,
            model=model or settings.openrouter_model or cfg.get("model", "anthropic/claude-sonnet-4-6"),
            retry_attempts=retry_attempts,
            retry_backoff_seconds=retry_backoff,
        )

    if provider_name == "aiml":
        from core.providers.aiml_provider import AIMLProvider

        return AIMLProvider(
            api_key=settings.aiml_api_key,
            base_url=settings.aiml_base_url,
            model=model or settings.aiml_model or cfg.get("model", "claude-sonnet-4-6"),
            retry_attempts=retry_attempts,
            retry_backoff_seconds=retry_backoff,
        )

    if provider_name == "featherless":
        from core.providers.featherless_provider import FeatherlessProvider

        return FeatherlessProvider(
            api_key=settings.featherless_api_key,
            base_url=settings.featherless_base_url,
            model=model or settings.featherless_model or cfg.get("model", "openai/gpt-oss-120b"),
            retry_attempts=retry_attempts,
            retry_backoff_seconds=retry_backoff,
            max_concurrency=int(cfg.get("max_concurrency", 4)),
            cache_dir=cfg.get("response_cache_dir", "./artifacts/llm_cache"),
            cache_enabled=bool(cfg.get("response_cache_enabled", True)),
        )

    raise ValueError(
        f"Unknown provider: {provider_name!r}. "
        f"Must be one of: 'featherless', 'anthropic', 'openrouter', 'aiml'. "
        f"Check the PROVIDER variable in your .env file."
    )


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

def _smoke_test() -> None:
    from config.settings import settings

    print(f"Active provider from settings: {settings.provider!r}")
    try:
        provider = get_provider()
        print(f"Provider created: {provider!r}")
        print("✓ factory smoke test passed")
    except ValueError as exc:
        print(f"ValueError (expected if key not set): {exc}")


if __name__ == "__main__":
    _smoke_test()
