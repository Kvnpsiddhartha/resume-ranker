#!/usr/bin/env python3
"""
precompute/step2_stratified_sample.py
======================================
Step 2: Stratified sampling for LLM oracle scoring.

Reads the full 100K `candidates.jsonl` (or `.jsonl.gz`) and produces a
stratified sample of candidate IDs for Step 3 (LLM oracle scoring).

Why stratified, not random
---------------------------
A random 2,000-sample from a 100K pool yields only ~20 AI-titled candidates.
LightGBM cannot learn to discriminate between strong and weak ML engineers
from 20 examples. Stratified sampling guarantees full coverage of the
AI-titled tier (~994 candidates) plus a meaningful adjacent-title sample
(400) plus a "rest" sample for negative-class diversity — giving sufficient
signal in the competitive tier while staying within LLM-scoring budget.

Usage
-----
    python precompute/step2_stratified_sample.py
    python precompute/step2_stratified_sample.py --candidates data/candidates.jsonl.gz
    python precompute/step2_stratified_sample.py --stats-only
    python precompute/step2_stratified_sample.py --seed 99 --total 2500

Outputs
-------
    artifacts/scoring_sample_ids.json   list[str], ~2000 candidate IDs
    artifacts/sample_stats.json         stratification stats (for verification)
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Iterator

from loguru import logger

# ---------------------------------------------------------------------------
# Make the repo root importable when this script is run directly
# (e.g. `python precompute/step2_stratified_sample.py` from repo root).
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config.settings import configure_logging, pipeline_cfg, settings  # noqa: E402
from core.features.constants import AI_TITLES, ADJACENT_TITLES  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CAND_PATTERN = re.compile(r"^CAND_[0-9]{7}$")
MIN_SAMPLE_SIZE = 1000


# ---------------------------------------------------------------------------
# Streaming I/O
# ---------------------------------------------------------------------------

def load_candidates_streaming(path: Path) -> Iterator[dict[str, Any]]:
    """
    Stream JSONL records one at a time without loading the full file into
    memory. Transparently handles gzip-compressed input based on suffix.

    Parameters
    ----------
    path:
        Path to a `.jsonl` or `.jsonl.gz` file.

    Yields
    ------
    dict
        One parsed candidate record per line.

    Raises
    ------
    ValueError
        If the file contains no non-blank lines.
    """
    opener = gzip.open if path.suffix == ".gz" else open
    n_yielded = 0
    with opener(path, "rt", encoding="utf-8") as fh:  # type: ignore[arg-type]
        for line_num, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
                n_yielded += 1
            except json.JSONDecodeError as exc:
                logger.warning(
                    "Skipping malformed JSON line",
                    line_number=line_num,
                    error=str(exc),
                )
    if n_yielded == 0:
        raise ValueError(f"Candidates file is empty or unparsable: {path}")


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def classify_candidate(
    candidate: dict[str, Any],
    ai_titles: frozenset[str],
    adjacent_titles: frozenset[str],
) -> str:
    """
    Classify a candidate into one of three strata based on current title.

    Parameters
    ----------
    candidate:
        Raw candidate dict (must contain ``profile.current_title``).
    ai_titles:
        Exact-match (lowercased) titles indicating an AI/ML background.
    adjacent_titles:
        Exact-match (lowercased) titles adjacent to AI/ML.

    Returns
    -------
    str
        One of ``"ai"``, ``"adjacent"``, or ``"rest"``. Candidates with a
        missing or ``None`` title are classified as ``"rest"``.
    """
    profile = candidate.get("profile") or {}
    title = profile.get("current_title")
    if not title:
        return "rest"
    title = title.lower().strip()
    if title in ai_titles:
        return "ai"
    if title in adjacent_titles:
        return "adjacent"
    return "rest"


# ---------------------------------------------------------------------------
# Core sampling logic
# ---------------------------------------------------------------------------

def stratified_sample(
    candidates_path: Path,
    total: int,
    adjacent_count: int,
    seed: int,
    ai_titles: frozenset[str] = AI_TITLES,
    adjacent_titles: frozenset[str] = ADJACENT_TITLES,
) -> tuple[list[str], dict[str, Any]]:
    """
    Produce a stratified sample of candidate IDs.

    Strategy
    --------
    1. Pass 1 (streaming): classify every candidate into ai | adjacent | rest,
       retaining only candidate IDs (never full records) in memory.
    2. Compose the sample:
         tier_ai       = ALL ai candidates (never sub-sampled — too valuable)
         tier_adjacent = random.sample(adjacent_ids, min(adjacent_count, n))
         tier_rest     = random.sample(rest_ids, max(0, total - len(ai) - len(adjacent)))
    3. Shuffle the combined list deterministically (seeded) for reproducibility.

    Parameters
    ----------
    candidates_path:
        Path to the candidates JSONL (or JSONL.gz) file.
    total:
        Target overall sample size. If the AI tier alone exceeds this, the
        AI tier still wins — LLM scoring cost is bounded by absolute count,
        not by ``total``.
    adjacent_count:
        Number of adjacent-title candidates to draw (capped to availability).
    seed:
        Random seed. Determines the "rest" and "adjacent" draws. The AI tier
        is always included in full and is therefore seed-independent.
    ai_titles, adjacent_titles:
        Title sets used for classification (injectable for testing).

    Returns
    -------
    (sample_ids, stats)
        ``sample_ids`` is a shuffled ``list[str]`` of candidate IDs.
        ``stats`` is a dict of stratification counts and fractions.

    Raises
    ------
    ValueError
        If the candidates file is empty.
    """
    rng = random.Random(seed)

    ai_ids: list[str] = []
    adjacent_ids: list[str] = []
    rest_ids: list[str] = []

    total_candidates = 0
    logger.info("Pass 1: classifying candidates by title tier...", source=str(candidates_path))

    for candidate in load_candidates_streaming(candidates_path):
        total_candidates += 1
        cid = candidate.get("candidate_id")
        if not cid:
            logger.warning("Candidate missing candidate_id; skipping", record_index=total_candidates)
            continue

        tier = classify_candidate(candidate, ai_titles, adjacent_titles)
        if tier == "ai":
            ai_ids.append(cid)
        elif tier == "adjacent":
            adjacent_ids.append(cid)
        else:
            rest_ids.append(cid)

    if total_candidates == 0:
        raise ValueError(f"candidates file is empty: {candidates_path}")

    ai_fraction = len(ai_ids) / total_candidates
    logger.info(
        "Classification complete",
        total_candidates=total_candidates,
        ai_found=len(ai_ids),
        ai_fraction=f"{ai_fraction:.1%}",
        adjacent_found=len(adjacent_ids),
        rest_found=len(rest_ids),
    )

    # Sanity-check against expectations (warn only — dataset composition
    # may legitimately differ across runs/datasets).
    if len(ai_ids) < 500:
        logger.warning(
            "AI-titled candidate count is lower than expected (~994); "
            "proceeding anyway",
            ai_found=len(ai_ids),
        )

    # --- Compose tiers -----------------------------------------------------
    tier_ai = sorted(ai_ids)  # ALL ai candidates — never sub-sampled

    n_adjacent = min(adjacent_count, len(adjacent_ids))
    tier_adjacent = rng.sample(adjacent_ids, n_adjacent) if n_adjacent > 0 else []

    remaining = max(0, total - len(tier_ai) - len(tier_adjacent))
    n_rest = min(remaining, len(rest_ids))
    tier_rest = rng.sample(rest_ids, n_rest) if n_rest > 0 else []

    if len(tier_ai) > total:
        logger.warning(
            "AI tier alone exceeds requested total sample size; "
            "including all AI candidates regardless (cost bounded by absolute count)",
            ai_tier_size=len(tier_ai),
            requested_total=total,
        )

    combined = tier_ai + tier_adjacent + tier_rest
    rng.shuffle(combined)

    stats = {
        "total_candidates": total_candidates,
        "total_sample": len(combined),
        "ai_candidates_in_pool": len(ai_ids),
        "ai_candidates_in_sample": len(tier_ai),
        "adjacent_candidates_in_pool": len(adjacent_ids),
        "adjacent_in_sample": len(tier_adjacent),
        "rest_candidates_in_pool": len(rest_ids),
        "rest_in_sample": len(tier_rest),
        "ai_sample_fraction": (len(tier_ai) / len(combined)) if combined else 0.0,
        "requested_total": total,
        "requested_adjacent_count": adjacent_count,
        "seed": seed,
    }

    logger.info(
        "Sample composition",
        ai=len(tier_ai),
        adjacent=len(tier_adjacent),
        rest=len(tier_rest),
        total_sample=len(combined),
    )

    return combined, stats


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_sample(sample_ids: list[str]) -> None:
    """
    Validate structural invariants of the produced sample.

    Raises
    ------
    AssertionError
        If any invariant is violated (ID format, duplicates, minimum size).
    """
    malformed = [cid for cid in sample_ids if not CAND_PATTERN.match(cid)]
    assert not malformed, (
        f"ID format violation: {len(malformed)} IDs do not match "
        f"CAND_[0-9]{{7}} (e.g. {malformed[:3]!r})"
    )

    assert len(set(sample_ids)) == len(sample_ids), (
        f"Duplicate IDs in sample: {len(sample_ids) - len(set(sample_ids))} duplicate(s) found"
    )

    assert len(sample_ids) >= MIN_SAMPLE_SIZE, (
        f"Sample too small: {len(sample_ids)} < {MIN_SAMPLE_SIZE}"
    )


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_outputs(sample_ids: list[str], stats: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """
    Write ``scoring_sample_ids.json`` and ``sample_stats.json`` to *out_dir*.

    Returns
    -------
    (sample_path, stats_path)
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    sample_path = out_dir / "scoring_sample_ids.json"
    stats_path = out_dir / "sample_stats.json"

    sample_path.write_text(json.dumps(sample_ids, indent=2), encoding="utf-8")
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    return sample_path, stats_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments, falling back to pipeline_cfg defaults."""
    strat_cfg = pipeline_cfg["pipeline"]["stratified_sample"]
    paths_cfg = pipeline_cfg["paths"]

    parser = argparse.ArgumentParser(
        description="Stratified candidate sampler for LLM oracle scoring (Step 2).",
    )
    parser.add_argument(
        "--candidates",
        type=Path,
        default=Path(paths_cfg["candidates_file"]),
        help="Path to candidates.jsonl or candidates.jsonl.gz "
        f"(default: {paths_cfg['candidates_file']})",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(paths_cfg["artifacts_dir"]),
        help=f"Output artifact directory (default: {paths_cfg['artifacts_dir']})",
    )
    parser.add_argument(
        "--total",
        type=int,
        default=int(strat_cfg["total"]),
        help=f"Target overall sample size (default: {strat_cfg['total']})",
    )
    parser.add_argument(
        "--adjacent-count",
        type=int,
        default=int(strat_cfg["adjacent_count"]),
        help=f"Number of adjacent-title candidates to sample (default: {strat_cfg['adjacent_count']})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=int(strat_cfg["seed"]),
        help=f"Random seed for adjacent/rest sampling (default: {strat_cfg['seed']})",
    )
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Compute and print stats without writing any files (dry run).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entry point. Returns process exit code."""
    configure_logging()
    args = parse_args(argv)

    if not args.candidates.exists():
        logger.error("Candidates file not found", path=str(args.candidates))
        return 1

    try:
        sample_ids, stats = stratified_sample(
            candidates_path=args.candidates,
            total=args.total,
            adjacent_count=args.adjacent_count,
            seed=args.seed,
        )
    except ValueError as exc:
        logger.error("Failed to build stratified sample", error=str(exc))
        return 1

    try:
        validate_sample(sample_ids)
    except AssertionError as exc:
        logger.error("Sample validation failed", error=str(exc))
        return 1

    logger.info(
        "Sample validated",
        total_sample=len(sample_ids),
        ai_fraction=f"{stats['ai_sample_fraction']:.1%}",
    )

    if args.stats_only:
        print(json.dumps(stats, indent=2))
        logger.info("Stats-only mode: no files written")
        return 0

    sample_path, stats_path = save_outputs(sample_ids, stats, args.out_dir)
    logger.success(
        "Sample saved",
        sample_path=str(sample_path),
        stats_path=str(stats_path),
        count=len(sample_ids),
    )
    return 0


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

def _smoke_test() -> None:
    """
    Lightweight in-memory smoke test using synthetic candidates — does not
    touch disk artifacts or require the real 100K dataset.
    """
    import tempfile

    configure_logging(fmt="text")

    synthetic: list[dict[str, Any]] = []
    # 5 AI-titled candidates
    for i in range(5):
        synthetic.append(
            {
                "candidate_id": f"CAND_{i:07d}",
                "profile": {"current_title": "ML Engineer"},
            }
        )
    # 5 adjacent-titled candidates
    for i in range(5, 10):
        synthetic.append(
            {
                "candidate_id": f"CAND_{i:07d}",
                "profile": {"current_title": "Software Engineer"},
            }
        )
    # 20 "rest" candidates, one with a missing title
    for i in range(10, 30):
        title = None if i == 29 else "Sales Manager"
        synthetic.append(
            {
                "candidate_id": f"CAND_{i:07d}",
                "profile": {"current_title": title},
            }
        )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        candidates_path = tmp_path / "candidates.jsonl"
        with candidates_path.open("w", encoding="utf-8") as fh:
            for c in synthetic:
                fh.write(json.dumps(c) + "\n")

        sample_ids, stats = stratified_sample(
            candidates_path=candidates_path,
            total=15,
            adjacent_count=3,
            seed=42,
        )

        assert stats["ai_candidates_in_sample"] == 5, "All 5 AI candidates must be included"
        assert stats["adjacent_in_sample"] == 3, "Adjacent count must respect cap"
        assert len(sample_ids) == len(set(sample_ids)), "No duplicates expected"
        assert all(CAND_PATTERN.match(cid) for cid in sample_ids), "All IDs must match pattern"

        padding_needed = MIN_SAMPLE_SIZE - len(sample_ids)
        padded = sample_ids + [f"CAND_{i:07d}" for i in range(30, 30 + padding_needed)]
        validate_sample(padded)  # exercises validate_sample() against MIN_SAMPLE_SIZE

        # Determinism: same seed → same result
        sample_ids_2, _ = stratified_sample(
            candidates_path=candidates_path, total=15, adjacent_count=3, seed=42,
        )
        assert sample_ids == sample_ids_2, "Same seed must produce identical sample"

        # Different seed → AI tier identical, composition may differ
        sample_ids_3, stats_3 = stratified_sample(
            candidates_path=candidates_path, total=15, adjacent_count=3, seed=99,
        )
        assert stats_3["ai_candidates_in_sample"] == 5
        assert set(sample_ids[:0]) == set()  # placeholder no-op for clarity

        # gzip path support
        gz_path = tmp_path / "candidates.jsonl.gz"
        with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
            for c in synthetic:
                fh.write(json.dumps(c) + "\n")
        sample_ids_gz, stats_gz = stratified_sample(
            candidates_path=gz_path, total=15, adjacent_count=3, seed=42,
        )
        assert stats_gz["ai_candidates_in_sample"] == 5, "gzip path must classify identically"

    print("✓ precompute/step2_stratified_sample.py smoke test passed")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--smoke-test":
        _smoke_test()
        sys.exit(0)
    sys.exit(main())
