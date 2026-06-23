#!/usr/bin/env python3
"""Step 3b: retrieve submitted Anthropic oracle-score batches into JSONL."""

from __future__ import annotations

if __name__ == "__main__":
    import sys
    from pathlib import Path as _BootPath
    _repo_root = str(_BootPath(__file__).resolve().parents[1])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

import argparse
import asyncio
import json
from pathlib import Path

from loguru import logger

from config.settings import configure_logging, pipeline_cfg
from core.providers.anthropic_provider import AnthropicProvider
from core.providers.factory import get_provider
from precompute.step3_llm_score import _save_results


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    artifacts_dir = Path(pipeline_cfg["paths"]["artifacts_dir"])
    parser = argparse.ArgumentParser(description="Retrieve Anthropic LLM-oracle score batches (Step 3b).")
    parser.add_argument("--batch-id", action="append", default=[], help="Batch ID; repeat for multiple batches.")
    parser.add_argument("--out-dir", type=Path, default=artifacts_dir)
    return parser.parse_args(argv)


def _load_batch_ids(explicit_ids: list[str], out_dir: Path) -> list[str]:
    if explicit_ids:
        return list(dict.fromkeys(batch_id.strip() for batch_id in explicit_ids if batch_id.strip()))
    manifest = out_dir / "batch_ids.json"
    if manifest.is_file():
        try:
            ids = json.loads(manifest.read_text(encoding="utf-8")).get("batch_ids", [])
            if isinstance(ids, list):
                return list(dict.fromkeys(str(batch_id).strip() for batch_id in ids if str(batch_id).strip()))
        except (OSError, json.JSONDecodeError, AttributeError) as exc:
            raise ValueError(f"Unable to read {manifest}: {exc}") from exc
    legacy = out_dir / "batch_id.txt"
    if legacy.is_file():
        return list(dict.fromkeys(line.strip() for line in legacy.read_text(encoding="utf-8").splitlines() if line.strip()))
    raise FileNotFoundError("No batch IDs supplied and neither batch_ids.json nor batch_id.txt exists")


async def async_main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        batch_ids = _load_batch_ids(args.batch_id, args.out_dir)
    except (OSError, ValueError) as exc:
        logger.error("Cannot determine submitted batch IDs", error=str(exc))
        return 1
    provider = get_provider()
    if not isinstance(provider, AnthropicProvider):
        logger.error("Batch retrieval requires PROVIDER=anthropic", active_provider=provider.provider_name)
        return 1
    saved = 0
    failed = 0
    for batch_id in batch_ids:
        try:
            results = await provider.poll_batch(batch_id)
        except Exception as exc:  # safe to rerun later; no output was written for this batch
            failed += 1
            logger.error("Batch retrieval failed", batch_id=batch_id, error=str(exc), error_type=type(exc).__name__)
            continue
        saved += _save_results(results, args.out_dir / "llm_scores.jsonl")
        errors = sum(not result.ok for result in results)
        logger.info("Batch retrieved", batch_id=batch_id, total=len(results), provider_errors=errors)
    if failed:
        logger.error("One or more batches were not retrieved", failed=failed, succeeded=len(batch_ids) - failed)
        return 1
    logger.success("LLM batch results saved", batches=len(batch_ids), saved=saved, path=str(args.out_dir / "llm_scores.jsonl"))
    return 0


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    try:
        return asyncio.run(async_main(argv))
    except (OSError, ValueError) as exc:
        logger.error("Batch retrieval failed", error=str(exc), error_type=type(exc).__name__)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
