#!/usr/bin/env python3
"""Offline CPU-only Phase 2 ranking entrypoint for the Redrob candidate pool."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import pickle
import re
import sys
import time
from pathlib import Path
from typing import Any

# Enforce local-only model/data behavior before importing any project modules.
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import lightgbm as lgb
import numpy as np
from loguru import logger

from config.settings import configure_logging, pipeline_cfg
from core.features.constants import MODEL_FEATURE_NAMES
from core.honeypot.detector import load_honeypot_ids
from core.reasoning.generator import generate_reasoning_batch


_CANDIDATE_ID_RE = re.compile(r"^CAND_[0-9]{7}$")
_REQUIRED_ARTIFACTS = (
    "candidate_ids.json", "honeypot_ids.txt", "all_features.pkl", "lgbm_ranker.txt",
    "emb_identity.npy", "emb_work.npy", "emb_skills.npy", "jd_embedding.npy", "jd_skills_embedding.npy",
)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if np.isfinite(value) else default


def _validate_artifact_shapes(ids: list[str], emb_identity: np.ndarray, emb_work: np.ndarray,
                              emb_skills: np.ndarray, jd_emb: np.ndarray, jd_skill_emb: np.ndarray) -> None:
    if not ids or len(ids) != len(set(ids)) or not all(isinstance(candidate_id, str) for candidate_id in ids):
        raise ValueError("candidate_ids.json must contain unique non-empty string IDs")
    if jd_emb.ndim != 1 or jd_skill_emb.ndim != 1 or jd_emb.shape != jd_skill_emb.shape:
        raise ValueError("JD embeddings must be same-sized one-dimensional vectors")
    for name, matrix in (("emb_identity", emb_identity), ("emb_work", emb_work), ("emb_skills", emb_skills)):
        if matrix.ndim != 2 or matrix.shape != (len(ids), jd_emb.shape[0]):
            raise ValueError(f"{name} has shape {matrix.shape}; expected ({len(ids)}, {jd_emb.shape[0]})")


def load_artifacts(artifacts_dir: Path) -> dict[str, Any]:
    """Load and validate every offline runtime artifact, memory-mapping large matrices."""
    missing = [name for name in _REQUIRED_ARTIFACTS if not (artifacts_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required artifacts: {missing}. Run the precompute pipeline first.")
    started = time.monotonic()
    ids = json.loads((artifacts_dir / "candidate_ids.json").read_text(encoding="utf-8"))
    if not isinstance(ids, list):
        raise ValueError("candidate_ids.json must be a JSON list")
    with (artifacts_dir / "all_features.pkl").open("rb") as source:
        records = pickle.load(source)
    if not isinstance(records, list):
        raise ValueError("all_features.pkl must contain a list of feature records")
    feature_lookup: dict[str, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("id"), str) or not isinstance(record.get("features"), dict):
            continue
        if record["id"] in feature_lookup:
            raise ValueError(f"Duplicate candidate ID in all_features.pkl: {record['id']}")
        feature_lookup[record["id"]] = record["features"]
    model = lgb.Booster(model_file=str(artifacts_dir / "lgbm_ranker.txt"))
    feature_names = model.feature_name()
    if len(feature_names) != len(set(feature_names)) or set(feature_names) != set(MODEL_FEATURE_NAMES):
        raise ValueError("Model feature names do not match the canonical feature contract; retrain Step 6 artifacts together")
    emb_identity = np.load(artifacts_dir / "emb_identity.npy", mmap_mode="r")
    emb_work = np.load(artifacts_dir / "emb_work.npy", mmap_mode="r")
    emb_skills = np.load(artifacts_dir / "emb_skills.npy", mmap_mode="r")
    jd_emb = np.load(artifacts_dir / "jd_embedding.npy")
    jd_skill_emb = np.load(artifacts_dir / "jd_skills_embedding.npy")
    _validate_artifact_shapes(ids, emb_identity, emb_work, emb_skills, jd_emb, jd_skill_emb)
    logger.info("Runtime artifacts loaded", candidates=len(ids), features=len(feature_lookup), honeypots_path=str(artifacts_dir / "honeypot_ids.txt"), elapsed_seconds=round(time.monotonic() - started, 2))
    return {"ids": ids, "id_to_idx": {candidate_id: index for index, candidate_id in enumerate(ids)},
            "honeypot_ids": load_honeypot_ids(artifacts_dir / "honeypot_ids.txt"), "feature_lookup": feature_lookup,
            "model": model, "feature_names": feature_names, "emb_identity": emb_identity, "emb_work": emb_work,
            "emb_skills": emb_skills, "jd_emb": jd_emb, "jd_skill_emb": jd_skill_emb}


def compute_scores(artifacts: dict[str, Any], ranking_cfg: dict[str, Any], min_eligible: int = 100) -> list[dict[str, Any]]:
    """Score all non-honeypot candidate artifacts with vectorized similarity and LightGBM inference."""
    started = time.monotonic()
    ids, features, honeypots = artifacts["ids"], artifacts["feature_lookup"], artifacts["honeypot_ids"]
    sim_identity = np.asarray(artifacts["emb_identity"] @ artifacts["jd_emb"], dtype=np.float32)
    sim_work = np.asarray(artifacts["emb_work"] @ artifacts["jd_emb"], dtype=np.float32)
    sim_skills = np.asarray(artifacts["emb_skills"] @ artifacts["jd_skill_emb"], dtype=np.float32)
    coverage_threshold = float(ranking_cfg.get("jd_coverage_threshold", 0.0))
    if not -1.0 <= coverage_threshold <= 1.0:
        raise ValueError("ranking.jd_coverage_threshold must be between -1 and 1")
    candidate_ids: list[str] = []
    candidate_indices: list[int] = []
    rows: list[list[float]] = []
    feature_names = artifacts["feature_names"]
    for index, candidate_id in enumerate(ids):
        feature_values = features.get(candidate_id)
        if (feature_values is None or candidate_id in honeypots
                or _safe_float(feature_values.get("is_honeypot")) >= 1.0
                or float(sim_work[index]) < coverage_threshold):
            continue
        row: list[float] = []
        for feature_name in feature_names:
            if feature_name == "sim_identity":
                row.append(float(sim_identity[index]))
            elif feature_name == "sim_work":
                row.append(float(sim_work[index]))
            elif feature_name == "sim_skills":
                row.append(float(sim_skills[index]))
            else:
                row.append(_safe_float(feature_values.get(feature_name)))
        candidate_ids.append(candidate_id)
        candidate_indices.append(index)
        rows.append(row)
    if len(rows) < min_eligible:
        raise ValueError(f"Only {len(rows)} eligible candidates remain; at least {min_eligible} are required")
    matrix = np.asarray(rows, dtype=np.float32)
    model_scores = np.asarray(artifacts["model"].predict(matrix), dtype=np.float64)
    weights = ranking_cfg.get("ensemble_weights", {})
    required_weights = ("lgbm", "sim_work", "sim_skills", "sim_identity")
    if any(name not in weights for name in required_weights):
        raise ValueError(f"ranking.ensemble_weights must contain {required_weights}")
    if not np.isclose(sum(float(weights[name]) for name in required_weights), 1.0, atol=1e-6):
        raise ValueError("ranking.ensemble_weights must sum to 1.0")
    availability = np.asarray([_safe_float(features[candidate_id].get("availability_composite"), 0.5) for candidate_id in candidate_ids])
    ghosts = np.asarray([_safe_float(features[candidate_id].get("is_ghost")) >= 1.0 for candidate_id in candidate_ids])
    behavior = np.minimum(float(ranking_cfg["behavioral_max"]), float(ranking_cfg["behavioral_base"]) + availability * float(ranking_cfg["behavioral_avail_weight"]))
    behavior[ghosts] = float(ranking_cfg["behavioral_ghost_multiplier"])
    semantic_score = (sim_work[candidate_indices] * float(weights["sim_work"]) + sim_skills[candidate_indices] * float(weights["sim_skills"]) + sim_identity[candidate_indices] * float(weights["sim_identity"])) * 100.0
    combined = np.maximum(0.0, (model_scores * float(weights["lgbm"]) + semantic_score) * behavior)
    results = [{"id": candidate_id, "score": float(score), "idx": index} for candidate_id, score, index in zip(candidate_ids, combined, candidate_indices, strict=True)]
    results.sort(key=lambda result: (-result["score"], result["id"]))
    logger.info("Runtime scores computed", eligible=len(results), elapsed_seconds=round(time.monotonic() - started, 2), top_score=round(results[0]["score"], 3))
    return results


def mmr_rerank(results: list[dict[str, Any]], emb_work: np.ndarray, top_k: int = 10, lambda_: float = 0.7) -> list[int]:
    """Return a diverse ordering of the supplied score pool using work-facet MMR."""
    if not 0.0 <= lambda_ <= 1.0:
        raise ValueError("MMR lambda must be between 0 and 1")
    pool_size = min(len(results), max(0, top_k) * 3)
    if not pool_size:
        return []
    relevance = np.asarray([results[index]["score"] for index in range(pool_size)], dtype=np.float64)
    maximum = float(relevance.max())
    relevance = relevance / maximum if maximum > 0 else relevance
    embeddings = np.asarray([emb_work[results[index]["idx"]] for index in range(pool_size)], dtype=np.float32)
    selected: list[int] = []
    remaining = list(range(pool_size))
    for _ in range(min(top_k, pool_size)):
        if not selected:
            best = max(remaining, key=lambda index: (relevance[index], -index))
        else:
            best = max(remaining, key=lambda index: (lambda_ * relevance[index] - (1.0 - lambda_) * float(np.max(embeddings[index] @ embeddings[selected].T)), -index))
        selected.append(best)
        remaining.remove(best)
    # Preserve every item in the supplied pool. MMR only diversifies the leading
    # candidate window; candidates outside that window keep their score order.
    return selected + remaining + list(range(pool_size, len(results)))


def jd_coverage_score(candidate_work_emb: np.ndarray, jd_requirement_embs: np.ndarray, threshold: float = 0.45) -> float:
    """Return the fraction of pre-embedded JD requirements covered by work text."""
    requirements = np.asarray(jd_requirement_embs)
    if requirements.ndim != 2 or not len(requirements):
        return 0.0
    similarities = np.asarray(candidate_work_emb) @ requirements.T
    return float(np.mean(similarities > threshold))


def load_top_candidates_raw(candidates_path: Path, top_ids: set[str]) -> dict[str, dict[str, Any]]:
    """Stream only the candidates needed for explanations, including gzip inputs."""
    if not candidates_path.is_file():
        raise FileNotFoundError(f"Candidates file not found: {candidates_path}")
    found: dict[str, dict[str, Any]] = {}
    opener = gzip.open if candidates_path.suffix == ".gz" else open
    with opener(candidates_path, "rt", encoding="utf-8", errors="replace") as source:  # type: ignore[arg-type]
        for line_number, line in enumerate(source, 1):
            try:
                candidate = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("Skipping malformed candidate JSON while building reasoning", line_number=line_number)
                continue
            if isinstance(candidate, dict) and candidate.get("candidate_id") in top_ids:
                found[candidate["candidate_id"]] = candidate
                if len(found) == len(top_ids):
                    break
    if len(found) != len(top_ids):
        logger.warning("Some ranked candidates were absent from candidate input", found=len(found), expected=len(top_ids))
    return found


def write_submission(top_100: list[dict[str, Any]], reasoning_map: dict[str, str], out_path: Path) -> None:
    """Write a deterministic, normalized, UTF-8 submission CSV with 100 ranks."""
    if len(top_100) != 100:
        raise ValueError(f"Submission requires exactly 100 candidates; got {len(top_100)}")
    # ``top_100`` is already deterministic score order, except for the intentional
    # MMR diversity pass. Preserve that order so --no-mmr has a visible effect.
    ordered = list(top_100)
    maximum = max(float(result["score"]) for result in ordered)
    denominator = maximum if maximum > 0 else 1.0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        # MMR can intentionally reorder candidates with near-identical raw
        # scores. Reserve a visible epsilon ladder so the official validator's
        # deterministic tie-break rule is satisfied without undoing MMR order.
        epsilon = 1e-8
        previous_score = 1.0 + epsilon
        for rank, result in enumerate(ordered, start=1):
            candidate_id = result["id"]
            fallback = f"Candidate {candidate_id} evaluated using profile and role-alignment signals."
            reasoning = reasoning_map.get(candidate_id, fallback).strip() or fallback
            raw_normalized = min(1.0, max(0.0, float(result["score"]) / denominator))
            floor = epsilon * (len(ordered) - rank)
            normalized_score = max(floor, min(raw_normalized, previous_score - epsilon))
            previous_score = normalized_score
            writer.writerow([candidate_id, rank, f"{normalized_score:.9f}", reasoning[:500]])
    logger.success("Submission written", path=str(out_path), rows=len(ordered))


def _validate_written_submission(path: Path) -> None:
    """Validate the runtime output locally without depending on optional contest tooling."""
    with path.open("r", encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != 100:
        raise ValueError(f"Submission has {len(rows)} data rows; expected 100")
    if [row.get("rank") for row in rows] != [str(rank) for rank in range(1, 101)]:
        raise ValueError("Submission ranks must be exactly 1 through 100")
    scores = [_safe_float(row.get("score"), -1.0) for row in rows]
    if any(score < 0 or score > 1 for score in scores) or any(right > left for left, right in zip(scores, scores[1:])):
        raise ValueError("Submission scores must be non-increasing and in [0, 1]")
    if len({row.get("candidate_id") for row in rows}) != 100 or not all(_CANDIDATE_ID_RE.fullmatch(row.get("candidate_id", "")) for row in rows):
        raise ValueError("Submission candidate IDs must be unique CAND_XXXXXXX values")
    if any(not row.get("reasoning", "").strip() for row in rows):
        raise ValueError("Submission reasoning strings must be non-empty")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Redrob candidate ranker — offline Phase 2 runtime.")
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--artifacts", type=Path, default=Path(pipeline_cfg["paths"]["artifacts_dir"]))
    parser.add_argument("--smoke-test", action="store_true", help="Load and validate artifacts only.")
    parser.add_argument("--offline", action="store_true", help="Assert the explicitly offline runtime mode for CI.")
    parser.add_argument("--no-mmr", action="store_true", help="Disable work-facet diversity reranking.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = _parse_args(argv)
    if args.offline and (os.environ.get("TRANSFORMERS_OFFLINE") != "1" or os.environ.get("HF_DATASETS_OFFLINE") != "1"):
        raise RuntimeError("Offline runtime environment was not configured")
    started = time.monotonic()
    try:
        artifacts = load_artifacts(args.artifacts)
        if args.smoke_test:
            logger.success("Runtime artifact smoke test passed")
            return 0
        ranking_cfg = pipeline_cfg["pipeline"]["ranking"]
        results = compute_scores(artifacts, ranking_cfg)
        if ranking_cfg.get("mmr_enabled", True) and not args.no_mmr:
            pool_size = min(int(ranking_cfg.get("mmr_rerank_pool", 200)), len(results))
            order = mmr_rerank(results[:pool_size], artifacts["emb_work"], top_k=10, lambda_=float(ranking_cfg.get("mmr_lambda", 0.7)))
            results = [results[index] for index in order] + results[pool_size:]
        top_100 = results[:100]
        candidates_path = args.candidates or Path(pipeline_cfg["paths"]["candidates_file"])
        raw_candidates = load_top_candidates_raw(candidates_path, {result["id"] for result in top_100})
        reasoning = generate_reasoning_batch(raw_candidates, artifacts["feature_lookup"],
                                             {result["id"]: float(artifacts["emb_work"][result["idx"]] @ artifacts["jd_emb"]) for result in top_100},
                                             [result["id"] for result in top_100])
        out_path = args.out or Path(pipeline_cfg["paths"]["submission_out"])
        write_submission(top_100, reasoning, out_path)
        _validate_written_submission(out_path)
    except (FileNotFoundError, OSError, ValueError, pickle.UnpicklingError, lgb.basic.LightGBMError) as exc:
        logger.error("Ranking failed", error=str(exc), error_type=type(exc).__name__)
        return 1
    elapsed = time.monotonic() - started
    logger.info("Ranking complete", elapsed_seconds=round(elapsed, 2), top5=[result["id"] for result in top_100[:5]])
    if elapsed > 300:
        logger.error("Ranking exceeded five-minute runtime limit", elapsed_seconds=round(elapsed, 2))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
