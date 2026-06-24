#!/usr/bin/env python3
"""Validate completeness and structural integrity of precompute artifacts."""

from __future__ import annotations

if __name__ == "__main__":
    import sys
    from pathlib import Path as _BootPath

    _repo_root = str(_BootPath(__file__).resolve().parents[1])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np


REQUIRED_ARTIFACTS: dict[str, str] = {
    "jd_structure.json": "structured JD intent",
    "jd_embedding.npy": "JD work/identity embedding",
    "jd_skills_embedding.npy": "JD skills embedding",
    "candidate_ids.json": "ordered candidate IDs",
    "emb_identity.npy": "identity embeddings",
    "emb_work.npy": "work embeddings",
    "emb_skills.npy": "skills embeddings",
    "all_features.pkl": "structured features",
    "lgbm_ranker.txt": "trained LightGBM model",
    "honeypot_ids.txt": "honeypot exclusions",
    "llm_scores.jsonl": "LLM oracle labels",
    "scoring_sample_ids.json": "stratified scoring sample",
}


def _load_json(path: Path, errors: list[str]) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"JSON ERROR: {path.name}: {exc}")
        return None


def _check_embedding(path: Path, n_candidates: int, errors: list[str]) -> None:
    try:
        matrix = np.load(path, mmap_mode="r")
    except (OSError, ValueError) as exc:
        errors.append(f"LOAD ERROR: {path.name}: {exc}")
        return
    expected = (n_candidates, 384)
    if matrix.shape != expected:
        errors.append(f"SHAPE ERROR: {path.name} is {matrix.shape}, expected {expected}")
    if matrix.dtype != np.float32:
        errors.append(f"DTYPE ERROR: {path.name} is {matrix.dtype}, expected float32")
    if matrix.ndim == 2 and matrix.shape[0]:
        # Zero vectors are deliberate for blank profile facets; all non-zero rows must be normalized.
        sample_indices = np.linspace(0, matrix.shape[0] - 1, num=min(100, matrix.shape[0]), dtype=int)
        norms = np.linalg.norm(np.asarray(matrix[sample_indices]), axis=1)
        if not np.isfinite(norms).all() or not np.all(np.isclose(norms, 0.0, atol=1e-5) | np.isclose(norms, 1.0, atol=1e-4)):
            errors.append(f"NORMALIZATION ERROR: {path.name} sampled rows are neither zero nor L2-normalized")


def check_artifacts(artifacts_dir: Path, expected_candidates: int | None = 100_000) -> list[str]:
    """Return all detectable artifact defects; an empty result means valid artifacts."""
    errors: list[str] = []
    for filename, description in REQUIRED_ARTIFACTS.items():
        path = artifacts_dir / filename
        if not path.is_file():
            errors.append(f"MISSING: {filename} ({description})")
        elif path.stat().st_size == 0:
            errors.append(f"EMPTY: {filename}")
    if errors:
        return errors

    ids = _load_json(artifacts_dir / "candidate_ids.json", errors)
    if not isinstance(ids, list) or not all(isinstance(candidate_id, str) and candidate_id for candidate_id in ids):
        errors.append("FORMAT ERROR: candidate_ids.json must be a list of non-empty strings")
        return errors
    if len(ids) != len(set(ids)):
        errors.append("DUPLICATE ERROR: candidate_ids.json contains duplicate IDs")
    if expected_candidates is not None and len(ids) != expected_candidates:
        errors.append(f"COUNT ERROR: candidate_ids.json has {len(ids)}, expected {expected_candidates}")

    for filename in ("emb_identity.npy", "emb_work.npy", "emb_skills.npy"):
        _check_embedding(artifacts_dir / filename, len(ids), errors)
    for filename in ("jd_embedding.npy", "jd_skills_embedding.npy"):
        try:
            vector = np.load(artifacts_dir / filename)
            if vector.shape != (384,) or vector.dtype != np.float32:
                errors.append(f"SHAPE/DTYPE ERROR: {filename} is {vector.shape} {vector.dtype}, expected (384,) float32")
            elif not np.isclose(np.linalg.norm(vector), 1.0, atol=1e-4):
                errors.append(f"NORMALIZATION ERROR: {filename} is not L2-normalized")
        except (OSError, ValueError) as exc:
            errors.append(f"LOAD ERROR: {filename}: {exc}")

    try:
        with (artifacts_dir / "all_features.pkl").open("rb") as source:
            features = pickle.load(source)
        feature_ids = [record.get("id") for record in features if isinstance(record, dict)] if isinstance(features, list) else []
        if not isinstance(features, list) or len(features) != len(ids):
            errors.append(f"COUNT ERROR: all_features.pkl has {len(features) if isinstance(features, list) else 'non-list'}, expected {len(ids)}")
        elif set(feature_ids) != set(ids):
            errors.append("ID ALIGNMENT ERROR: all_features.pkl IDs do not match candidate_ids.json")
    except (OSError, pickle.UnpicklingError, EOFError, AttributeError) as exc:
        errors.append(f"LOAD ERROR: all_features.pkl: {exc}")

    honeypots = [line.strip() for line in (artifacts_dir / "honeypot_ids.txt").read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
    if not 50 <= len(set(honeypots)) <= 150:
        errors.append(f"HONEYPOT COUNT ERROR: {len(set(honeypots))} detected, expected 50-150")
    scores = (artifacts_dir / "llm_scores.jsonl").read_text(encoding="utf-8", errors="replace").splitlines()
    malformed_scores = 0
    for line in scores:
        try:
            if not isinstance(json.loads(line).get("candidate_id"), str):
                malformed_scores += 1
        except (json.JSONDecodeError, AttributeError):
            malformed_scores += 1
    if malformed_scores:
        errors.append(f"FORMAT ERROR: llm_scores.jsonl has {malformed_scores} malformed record(s)")
    try:
        import lightgbm as lgb
        from core.features.constants import MODEL_FEATURE_NAMES
        model = lgb.Booster(model_file=str(artifacts_dir / "lgbm_ranker.txt"))
        if model.feature_name() != MODEL_FEATURE_NAMES:
            errors.append("MODEL FEATURE CONTRACT ERROR: feature names/order do not match the 53-feature runtime contract")
    except Exception as exc:  # model-library errors vary by supported LightGBM version
        errors.append(f"MODEL LOAD ERROR: {exc}")
    report_path = artifacts_dir / "training_report.json"
    if report_path.is_file():
        report = _load_json(report_path, errors)
        source = report.get("label_source") if isinstance(report, dict) else None
        if source not in {"live_oracle", "offline_fixture"}:
            errors.append("TRAINING REPORT ERROR: label_source must be live_oracle or offline_fixture")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate Redrob precompute artifacts.")
    parser.add_argument("--artifacts", type=Path, default=Path("./artifacts"))
    parser.add_argument("--expected-candidates", type=int, default=100_000, help="Use 0 to disable the exact-count check.")
    args = parser.parse_args(argv)
    errors = check_artifacts(args.artifacts, None if args.expected_candidates == 0 else args.expected_candidates)
    if errors:
        print(f"Artifact validation failed ({len(errors)} issue(s)):")
        for error in errors:
            print(f"  - {error}")
        return 1
    print(f"Artifact validation passed: {args.artifacts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
