#!/usr/bin/env python3
"""
precompute/step5_extract_features.py
======================================
Step 5: Extract the 50 structured (non-semantic, non-LLM) features for all
candidates in the pool.

Run
---
    python precompute/step5_extract_features.py
    python precompute/step5_extract_features.py \\
        --candidates data/candidates.jsonl \\
        --jd-structure artifacts/jd_structure.json \\
        --out-dir artifacts

Input
-----
- ``candidates.jsonl`` (or ``.jsonl.gz``): one JSON object per line, each
  matching ``candidate_schema.json``.
- ``artifacts/jd_structure.json``: structured JD produced by
  ``precompute/step1_parse_jd.py``.

Output
------
- ``artifacts/all_features.pkl``: ``list[{"id": str, "features": dict[str, float]}]``
- ``artifacts/honeypot_ids.txt``: one ``CAND_XXXXXXX`` per line.

Runtime target: ~25 seconds for 100K candidates on a single CPU core.
"""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Iterator

from loguru import logger
from tqdm import tqdm

# Ensure the repo root is importable when this script is run directly
# (e.g. ``python precompute/step5_extract_features.py`` from the repo root,
# or via an absolute path from any working directory).
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config.settings import configure_logging, pipeline_cfg  # noqa: E402
from core.features.extractor import extract_features  # noqa: E402

#: Expected candidate_id pattern, used only for the post-run sanity check
#: logged at the end of the run (not for filtering/validation of input).
_CANDIDATE_ID_RE = r"^CAND_[0-9]{7}$"


# ---------------------------------------------------------------------------
# Streaming candidate loader
# ---------------------------------------------------------------------------


def load_candidates_streaming(path: Path) -> Iterator[dict]:
    """Yield candidate dicts one at a time from a ``.jsonl`` or ``.jsonl.gz`` file.

    Streaming (rather than loading the whole file into memory) keeps peak
    memory low even for a 100K-record / ~465MB-uncompressed pool, and lets
    the caller drive a ``tqdm`` progress bar without first counting lines.

    Parameters
    ----------
    path:
        Path to ``candidates.jsonl`` or ``candidates.jsonl.gz``.

    Yields
    ------
    dict
        One parsed JSON record per non-blank line. Lines that fail to
        parse are logged and skipped rather than aborting the whole run.
    """
    opener = gzip.open if path.suffix == ".gz" else open
    mode = "rt"
    with opener(path, mode, encoding="utf-8") as fh:
        for line_num, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                logger.warning(
                    "Skipping unparsable JSONL line",
                    file=str(path),
                    line_num=line_num,
                    error=str(exc),
                )
                continue


def _resolve_candidates_path(configured_path: Path) -> Path:
    """Resolve the candidates file, preferring an existing plain ``.jsonl``
    but falling back to a sibling ``.jsonl.gz`` if that's what's on disk.
    """
    if configured_path.exists():
        return configured_path
    gz_path = configured_path.with_suffix(configured_path.suffix + ".gz")
    if gz_path.exists():
        logger.info("Plain candidates file not found; using gzipped sibling", path=str(gz_path))
        return gz_path
    raise FileNotFoundError(
        f"Candidates file not found at '{configured_path}' or '{gz_path}'. "
        "Pass --candidates explicitly, or unpack candidates.jsonl.gz first."
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    paths_cfg = pipeline_cfg.get("paths", {})
    default_candidates = paths_cfg.get("candidates_file", "./data/candidates.jsonl")
    default_artifacts_dir = paths_cfg.get("artifacts_dir", "./artifacts")

    parser = argparse.ArgumentParser(
        description="Extract structured features for all candidates and write artifacts/all_features.pkl",
    )
    parser.add_argument(
        "--candidates",
        type=Path,
        default=Path(default_candidates),
        help=f"Path to candidates.jsonl or .jsonl.gz (default: {default_candidates})",
    )
    parser.add_argument(
        "--jd-structure",
        type=Path,
        default=Path(default_artifacts_dir) / "jd_structure.json",
        help="Path to artifacts/jd_structure.json (default: <artifacts_dir>/jd_structure.json)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(default_artifacts_dir),
        help=f"Output directory for artifacts (default: {default_artifacts_dir})",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    configure_logging()
    args = _parse_args()

    candidates_path = _resolve_candidates_path(args.candidates)
    jd_structure_path = args.jd_structure
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if not jd_structure_path.exists():
        logger.error(
            "jd_structure.json not found; run precompute/step1_parse_jd.py first",
            path=str(jd_structure_path),
        )
        sys.exit(1)

    logger.info("Loading JD structure", path=str(jd_structure_path))
    jd_structure: dict = json.loads(jd_structure_path.read_text(encoding="utf-8"))

    logger.info("Starting feature extraction", candidates_path=str(candidates_path))
    t0 = time.monotonic()

    all_features: list[dict] = []
    honeypot_ids: set[str] = set()
    parse_errors = 0

    # total=None would still render a bar with tqdm, but we know the
    # expected pool size from the brief (100K); tqdm handles overshoot
    # gracefully if the actual count differs.
    for candidate in tqdm(
        load_candidates_streaming(candidates_path),
        desc="Extracting features",
        unit="candidate",
        total=100_000,
    ):
        candidate_id = candidate.get("candidate_id")
        if not candidate_id:
            parse_errors += 1
            logger.warning("Candidate record missing candidate_id; skipping")
            continue

        try:
            feats = extract_features(candidate, jd_structure)
        except Exception:  # noqa: BLE001 — never let one bad record kill a 100K-record batch
            parse_errors += 1
            logger.exception(
                "extract_features failed for candidate; skipping",
                candidate_id=candidate_id,
            )
            continue

        all_features.append({"id": candidate_id, "features": feats})
        if feats.get("is_honeypot", 0.0) >= 1.0:
            honeypot_ids.add(candidate_id)

    elapsed = time.monotonic() - t0

    # ------------------------------------------------------------------
    # Persist artifacts
    # ------------------------------------------------------------------
    features_path = out_dir / "all_features.pkl"
    honeypot_path = out_dir / "honeypot_ids.txt"

    with features_path.open("wb") as fh:
        pickle.dump(all_features, fh)

    honeypot_path.write_text(
        "\n".join(sorted(honeypot_ids)) + ("\n" if honeypot_ids else ""),
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------
    n = len(all_features)
    ghost_count = sum(1 for f in all_features if f["features"].get("is_ghost", 0.0) >= 1.0)
    consulting_only = sum(1 for f in all_features if f["features"].get("is_consulting_only", 0.0) >= 1.0)

    logger.info(
        "Feature extraction complete",
        candidates_processed=n,
        parse_errors=parse_errors,
        elapsed_seconds=round(elapsed, 2),
    )
    logger.info(f"Honeypots detected: {len(honeypot_ids)}")
    logger.info(f"Ghost candidates: {ghost_count}")
    logger.info(f"Consulting-only: {consulting_only}")
    logger.info("Artifacts written", all_features=str(features_path), honeypot_ids=str(honeypot_path))

    if elapsed > 30 and n >= 90_000:
        logger.warning(
            "Extraction took longer than the ~25s/100K target",
            elapsed_seconds=round(elapsed, 2),
        )


if __name__ == "__main__":
    main()
