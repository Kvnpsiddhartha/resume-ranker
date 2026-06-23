"""
config/settings.py
==================
Centralised configuration for redrob-ranker.

Loads secrets from .env (or environment variables) via Pydantic-Settings,
and non-secret pipeline parameters from config/pipeline_config.yaml.

Usage
-----
    from config.settings import settings, pipeline_cfg, configure_logging

    configure_logging()
    print(settings.provider)
    batch_size = pipeline_cfg["pipeline"]["llm_scoring"]["batch_size"]

Notes
-----
- `.env` file is optional — all fields can be set via environment variables.
- `pipeline_config.yaml` is mandatory; a `FileNotFoundError` is raised if absent.
- Never put API keys in `pipeline_config.yaml`.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import yaml
from loguru import logger
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# ---------------------------------------------------------------------------
# Resolve config directory regardless of working directory
# ---------------------------------------------------------------------------
_CONFIG_DIR = Path(__file__).parent
_PIPELINE_YAML = _CONFIG_DIR / "pipeline_config.yaml"


# ---------------------------------------------------------------------------
# Settings — loaded from .env / environment
# ---------------------------------------------------------------------------

class Settings(BaseSettings):
    """
    Pydantic-Settings model for all runtime secrets and log preferences.

    All fields can be overridden by environment variables (uppercase).
    If a `.env` file is present it is loaded automatically; its absence is
    not an error — the application falls back to environment variables.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",            # ignore unknown env vars silently
        case_sensitive=False,      # PROVIDER and provider both work
    )

    # ------------------------------------------------------------------
    # Provider selection
    # ------------------------------------------------------------------
    provider: str = "featherless"  # featherless | anthropic | openrouter | aiml

    # ------------------------------------------------------------------
    # Anthropic
    # ------------------------------------------------------------------
    anthropic_api_key: str = ""

    # ------------------------------------------------------------------
    # OpenRouter  (OpenAI-compatible)
    # ------------------------------------------------------------------
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "anthropic/claude-sonnet-4-6"

    # ------------------------------------------------------------------
    # AI/ML API  (OpenAI-compatible)
    # ------------------------------------------------------------------
    aiml_api_key: str = ""
    aiml_base_url: str = "https://api.aimlapi.com/v1"
    aiml_model: str = "claude-sonnet-4-6"

    # Featherless (OpenAI-compatible open-weight inference)
    featherless_api_key: str = ""
    featherless_base_url: str = "https://api.featherless.ai/v1"
    featherless_model: str = "openai/gpt-oss-120b"

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------
    log_level: str = "INFO"
    log_format: str = "json"      # json | text

    # ------------------------------------------------------------------
    # Validators
    # ------------------------------------------------------------------
    @field_validator("provider")
    @classmethod
    def _validate_provider(cls, v: str) -> str:
        allowed = {"anthropic", "openrouter", "aiml", "featherless"}
        if v.lower() not in allowed:
            raise ValueError(
                f"Invalid PROVIDER='{v}'. Must be one of: {sorted(allowed)}"
            )
        return v.lower()

    @field_validator("log_format")
    @classmethod
    def _validate_log_format(cls, v: str) -> str:
        allowed = {"json", "text"}
        if v.lower() not in allowed:
            raise ValueError(
                f"Invalid LOG_FORMAT='{v}'. Must be one of: {sorted(allowed)}"
            )
        return v.lower()

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, v: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if v.upper() not in allowed:
            raise ValueError(
                f"Invalid LOG_LEVEL='{v}'. Must be one of: {sorted(allowed)}"
            )
        return v.upper()


# ---------------------------------------------------------------------------
# Pipeline YAML loader
# ---------------------------------------------------------------------------

def load_pipeline_cfg(path: Path = _PIPELINE_YAML) -> dict[str, Any]:
    """
    Load and return the pipeline configuration from a YAML file.

    Parameters
    ----------
    path:
        Path to ``pipeline_config.yaml``.  Defaults to the file co-located
        with this module.

    Returns
    -------
    dict
        Parsed YAML content as a plain Python dict.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    yaml.YAMLError
        If the file cannot be parsed.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Pipeline config not found at '{path.resolve()}'. "
            "Ensure 'config/pipeline_config.yaml' exists in the repository root."
        )
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(
            f"Pipeline config at '{path}' must be a YAML mapping; got {type(cfg).__name__}."
        )
    return cfg


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def configure_logging(
    level: str | None = None,
    fmt: str | None = None,
) -> None:
    """
    Configure loguru for the entire application.

    Should be called once at application startup (e.g. at the top of
    ``rank.py`` or any precompute script).

    Parameters
    ----------
    level:
        Override log level (defaults to ``settings.log_level``).
    fmt:
        Override format — ``"json"`` or ``"text"``
        (defaults to ``settings.log_format``).
    """
    effective_level = (level or settings.log_level).upper()
    effective_fmt = (fmt or settings.log_format).lower()

    logger.remove()  # remove default handler

    if effective_fmt == "json":
        logger.add(
            sys.stderr,
            level=effective_level,
            serialize=True,           # loguru built-in JSON serialisation
            enqueue=True,             # thread-safe
            backtrace=True,
            diagnose=False,           # set True only in dev; leaks locals in prod
        )
    else:
        _text_fmt = (
            "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> — "
            "<level>{message}</level>"
        )
        logger.add(
            sys.stderr,
            level=effective_level,
            format=_text_fmt,
            colorize=True,
            enqueue=True,
            backtrace=True,
            diagnose=False,
        )

    logger.debug(
        "Logging configured",
        level=effective_level,
        format=effective_fmt,
    )


# ---------------------------------------------------------------------------
# Module-level singletons
# ---------------------------------------------------------------------------

#: Singleton settings instance — import and use directly.
settings: Settings = Settings()

#: Singleton pipeline config dict — import and use directly.
pipeline_cfg: dict[str, Any] = load_pipeline_cfg()


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

def _smoke_test() -> None:
    configure_logging(fmt="text")
    logger.info("Settings loaded", provider=settings.provider)
    logger.info(
        "Pipeline config loaded",
        embedding_model=pipeline_cfg["pipeline"]["embedding_model"],
    )
    print(f"provider        = {settings.provider!r}")
    print(f"log_level       = {settings.log_level!r}")
    print(f"embedding_model = {pipeline_cfg['pipeline']['embedding_model']!r}")
    print("✓ config/settings.py smoke test passed")


if __name__ == "__main__":
    _smoke_test()
