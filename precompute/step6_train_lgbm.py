#!/usr/bin/env python3
"""Step 6: train the LightGBM oracle-score regressor from precomputed artifacts."""

from __future__ import annotations

if __name__ == "__main__":
    import sys
    from pathlib import Path as _BootPath
    _repo_root = str(_BootPath(__file__).resolve().parents[1])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

import argparse
import json
import os
import pickle
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from config.settings import configure_logging, pipeline_cfg
from core.features.constants import MODEL_FEATURE_NAMES


_MIN_TRAINING_SAMPLES = 500


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if np.isfinite(number) else default


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def load_llm_scores(path: Path) -> dict[str, dict[str, Any]]:
    """Load valid JSONL score records keyed by candidate ID; last record wins safely."""
    scores: dict[str, dict[str, Any]] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            candidate_id = record.get("candidate_id")
            if not isinstance(candidate_id, str) or not candidate_id:
                raise ValueError("missing candidate_id")
            if candidate_id in scores:
                logger.warning("Duplicate LLM score; replacing prior record", candidate_id=candidate_id, line_number=line_number)
            scores[candidate_id] = record
        except (json.JSONDecodeError, ValueError, AttributeError) as exc:
            logger.warning("Skipping malformed LLM score record", line_number=line_number, error=str(exc))
    return scores


def load_feature_lookup(path: Path) -> dict[str, dict[str, Any]]:
    """Load feature artifact with structural validation before model construction."""
    with path.open("rb") as source:
        records = pickle.load(source)
    if not isinstance(records, list):
        raise ValueError("all_features.pkl must contain a list of {id, features} records")
    lookup: dict[str, dict[str, Any]] = {}
    for index, record in enumerate(records):
        if not isinstance(record, dict) or not isinstance(record.get("id"), str) or not isinstance(record.get("features"), dict):
            logger.warning("Skipping malformed feature record", record_index=index)
            continue
        candidate_id = record["id"]
        if candidate_id in lookup:
            raise ValueError(f"Duplicate candidate ID in all_features.pkl: {candidate_id}")
        lookup[candidate_id] = record["features"]
    return lookup


def _validate_embeddings(ids: list[str], matrices: list[np.ndarray], jd_emb: np.ndarray, jd_skill_emb: np.ndarray) -> None:
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("candidate_ids.json is empty or contains duplicate IDs")
    if jd_emb.ndim != 1 or jd_skill_emb.ndim != 1 or jd_emb.shape != jd_skill_emb.shape:
        raise ValueError("JD embedding artifacts must be equally-sized one-dimensional vectors")
    for name, matrix in zip(("emb_identity", "emb_work", "emb_skills"), matrices, strict=True):
        if matrix.ndim != 2 or matrix.shape[0] != len(ids) or matrix.shape[1] != jd_emb.shape[0]:
            raise ValueError(f"{name}.npy shape {matrix.shape} does not align with candidate IDs / JD embedding")


def _llm_meta_features(result: dict[str, Any]) -> dict[str, float]:
    signals = result.get("production_signals_found")
    return {
        "llm_career_desc_quality": _as_float(result.get("career_description_quality"), 3.0),
        "llm_is_keyword_stuffer": float(_as_bool(result.get("is_keyword_stuffer"))),
        "llm_is_researcher": float(str(result.get("shipper_vs_researcher") or "").lower() == "researcher"),
        "llm_prod_signals_count": float(len(signals) if isinstance(signals, list) else 0),
        "llm_disqualifier_hit": float(_as_bool(result.get("disqualifier_triggered"))),
    }


def build_training_dataset(
    llm_scores: dict[str, dict], feat_lookup: dict[str, dict], id_to_idx: dict[str, int],
    emb_identity: np.ndarray, emb_work: np.ndarray, emb_skills: np.ndarray,
    jd_emb: np.ndarray, jd_skill_emb: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Join labels, structured features, and dot-product semantic similarities."""
    rows: list[list[float]] = []
    labels: list[float] = []
    cids_used: list[str] = []
    invalid_values = 0
    for candidate_id in sorted(llm_scores):
        oracle = llm_scores[candidate_id]
        features = feat_lookup.get(candidate_id)
        index = id_to_idx.get(candidate_id)
        if features is None:
            logger.warning("Missing structured features for LLM-scored candidate; skipping", candidate_id=candidate_id)
            continue
        if index is None:
            logger.warning("Missing embedding index for LLM-scored candidate; skipping", candidate_id=candidate_id)
            continue
        semantic = {
            "sim_identity": float(emb_identity[index] @ jd_emb),
            "sim_work": float(emb_work[index] @ jd_emb),
            "sim_skills": float(emb_skills[index] @ jd_skill_emb),
        }
        full_features = {**features, **semantic, **_llm_meta_features(oracle)}
        row: list[float] = []
        for feature_name in MODEL_FEATURE_NAMES:
            raw_value = full_features.get(feature_name, 0.0)
            value = _as_float(raw_value)
            if value == 0.0 and raw_value not in (0, 0.0, False, None, "0", "0.0"):
                invalid_values += 1
            row.append(value)
        score = max(0.0, min(100.0, _as_float(oracle.get("score"), 10.0)))
        if _as_float(features.get("is_honeypot")) >= 1.0 or _as_bool(oracle.get("disqualifier_triggered")):
            score = 0.0
        rows.append(row)
        labels.append(score)
        cids_used.append(candidate_id)
    if not rows:
        return np.empty((0, len(MODEL_FEATURE_NAMES)), dtype=np.float32), np.empty(0, dtype=np.float32), list(MODEL_FEATURE_NAMES), []
    X = np.asarray(rows, dtype=np.float32)
    y = np.asarray(labels, dtype=np.float32)
    if invalid_values:
        logger.warning("Replaced non-finite or non-numeric feature values with zero", count=invalid_values)
    logger.info("Training dataset built", samples=len(X), features=X.shape[1], min_score=float(y.min()), mean_score=round(float(y.mean()), 2), max_score=float(y.max()), zero_scored=int((y == 0).sum()))
    return X, y, list(MODEL_FEATURE_NAMES), cids_used


def train_lgbm(X: np.ndarray, y: np.ndarray, feature_names: list[str], lgbm_cfg: dict[str, Any], seed: int = 42) -> tuple[Any, dict[str, Any]]:
    """Train a seeded LightGBM regressor with holdout early stopping and metrics."""
    import lightgbm as lgb
    from sklearn.model_selection import train_test_split

    if len(X) < 2:
        raise ValueError("At least two training rows are required")
    if np.all(y == 0):
        raise ValueError("All training labels are zero")
    test_size = float(lgbm_cfg.get("val_split", 0.15))
    if not 0.0 < test_size < 1.0:
        raise ValueError("val_split must be strictly between 0 and 1")
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=test_size, random_state=seed)
    params = {
        "objective": "regression", "metric": ["rmse", "mae"], "learning_rate": float(lgbm_cfg["learning_rate"]),
        "num_leaves": int(lgbm_cfg["num_leaves"]), "max_depth": int(lgbm_cfg["max_depth"]),
        "min_data_in_leaf": int(lgbm_cfg["min_data_in_leaf"]), "feature_fraction": float(lgbm_cfg["feature_fraction"]),
        "bagging_fraction": float(lgbm_cfg["bagging_fraction"]), "bagging_freq": int(lgbm_cfg["bagging_freq"]),
        "lambda_l1": float(lgbm_cfg["lambda_l1"]), "lambda_l2": float(lgbm_cfg["lambda_l2"]),
        "seed": seed, "feature_fraction_seed": seed, "bagging_seed": seed, "data_random_seed": seed,
        "verbose": -1,
    }
    if int(lgbm_cfg.get("num_threads", 0) or 0) > 0:
        params["num_threads"] = int(lgbm_cfg["num_threads"])
    train_data = lgb.Dataset(X_train, label=y_train, feature_name=feature_names, free_raw_data=False)
    validation_data = lgb.Dataset(X_val, label=y_val, reference=train_data, free_raw_data=False)
    model = lgb.train(params, train_data, num_boost_round=int(lgbm_cfg["num_boost_round"]), valid_sets=[validation_data],
                      callbacks=[lgb.early_stopping(int(lgbm_cfg["early_stopping_rounds"]), verbose=False), lgb.log_evaluation(100)])
    predictions = model.predict(X_val, num_iteration=model.best_iteration)
    rmse = float(np.sqrt(np.mean((predictions - y_val) ** 2)))
    mae = float(np.mean(np.abs(predictions - y_val)))
    from scipy.stats import spearmanr

    pearson_correlation = float(np.corrcoef(predictions, y_val)[0, 1]) if np.std(predictions) and np.std(y_val) else 0.0
    spearman_correlation = float(spearmanr(predictions, y_val).statistic) if np.std(predictions) and np.std(y_val) else 0.0
    metrics = {"val_rmse": rmse, "val_mae": mae, "val_pearson_correlation": pearson_correlation,
               "val_spearman_rank_correlation": spearman_correlation,
               "best_iteration": int(model.best_iteration or model.current_iteration()), "n_train": len(X_train),
               "n_val": len(X_val), "n_features": len(feature_names)}
    logger.info("LightGBM validation complete", **{key: round(value, 4) if isinstance(value, float) else value for key, value in metrics.items()})
    if not 8 <= rmse <= 25:
        logger.warning("Validation RMSE outside expected range", rmse=round(rmse, 2), expected="8-25")
    if spearman_correlation <= 0.5:
        logger.warning("Validation Spearman rank correlation is below target", correlation=round(spearman_correlation, 3), target=">0.5")
    return model, metrics


def _atomic_json(path: Path, content: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as temporary:
        json.dump(content, temporary, indent=2, sort_keys=True)
        temporary.write("\n")
        temporary_name = temporary.name
    os.replace(temporary_name, path)


def log_and_save_feature_importance(model: Any, feature_names: list[str], artifacts_dir: Path, top_n: int = 20, plot: bool = False) -> dict[str, float]:
    """Persist gain importance and optionally make a nonessential local plot."""
    importance = {name: float(gain) for name, gain in zip(feature_names, model.feature_importance(importance_type="gain"), strict=True)}
    ordered = dict(sorted(importance.items(), key=lambda item: item[1], reverse=True))
    _atomic_json(artifacts_dir / "feature_importance.json", {"importances": ordered})
    logger.info("Top gain features", top=list(ordered.items())[:top_n])
    if "sim_work" not in list(ordered)[:5]:
        logger.warning("sim_work is not among the top five gain features", top5=list(ordered)[:5])
    if plot:
        try:
            import matplotlib.pyplot as plt
            top = list(ordered.items())[:top_n][::-1]
            figure, axis = plt.subplots(figsize=(10, max(4, len(top) * 0.35)))
            axis.barh([item[0] for item in top], [item[1] for item in top])
            axis.set_xlabel("Gain importance")
            figure.tight_layout()
            figure.savefig(artifacts_dir / "feature_importance.png", dpi=150)
            plt.close(figure)
        except ImportError:
            logger.warning("--plot requested but matplotlib is not installed; skipped plot")
    return ordered


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    cfg = pipeline_cfg["pipeline"]["lightgbm"]
    parser = argparse.ArgumentParser(description="Train LightGBM oracle-score regressor (Step 6).")
    parser.add_argument("--artifacts", type=Path, default=Path(pipeline_cfg["paths"]["artifacts_dir"]))
    parser.add_argument("--val-split", type=float, default=float(cfg["val_split"]))
    parser.add_argument("--seed", type=int, default=int(cfg["seed"]))
    parser.add_argument("--plot", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = _parse_args(argv)
    required = ("llm_scores.jsonl", "all_features.pkl", "candidate_ids.json", "emb_identity.npy", "emb_work.npy", "emb_skills.npy", "jd_embedding.npy", "jd_skills_embedding.npy")
    missing = [name for name in required if not (args.artifacts / name).is_file()]
    if missing:
        logger.error("Required training artifacts are missing", artifacts_dir=str(args.artifacts), missing=missing)
        return 1
    try:
        scores = load_llm_scores(args.artifacts / "llm_scores.jsonl")
        features = load_feature_lookup(args.artifacts / "all_features.pkl")
        ids = json.loads((args.artifacts / "candidate_ids.json").read_text(encoding="utf-8"))
        if not isinstance(ids, list) or not all(isinstance(candidate_id, str) for candidate_id in ids):
            raise ValueError("candidate_ids.json must be a list of strings")
        matrices = [np.load(args.artifacts / name, mmap_mode="r") for name in ("emb_identity.npy", "emb_work.npy", "emb_skills.npy")]
        jd_emb = np.load(args.artifacts / "jd_embedding.npy")
        jd_skill_emb = np.load(args.artifacts / "jd_skills_embedding.npy")
        _validate_embeddings(ids, matrices, jd_emb, jd_skill_emb)
        cfg = dict(pipeline_cfg["pipeline"]["lightgbm"])
        cfg["val_split"] = args.val_split
        X, y, feature_names, cids = build_training_dataset(scores, features, {candidate_id: index for index, candidate_id in enumerate(ids)}, *matrices, jd_emb, jd_skill_emb)
        if len(X) < _MIN_TRAINING_SAMPLES:
            raise RuntimeError(f"Training set too small ({len(X)} samples); need at least {_MIN_TRAINING_SAMPLES}. Check artifact alignment.")
        model, metrics = train_lgbm(X, y, feature_names, cfg, args.seed)
        with tempfile.NamedTemporaryFile(suffix=".txt", dir=args.artifacts, delete=False) as temporary:
            temporary_model = temporary.name
        try:
            model.save_model(temporary_model)
            os.replace(temporary_model, args.artifacts / "lgbm_ranker.txt")
        finally:
            if os.path.exists(temporary_model):
                os.unlink(temporary_model)
        importance = log_and_save_feature_importance(model, feature_names, args.artifacts, plot=args.plot)
        label_source = "offline_fixture" if scores and all(record.get("label_source") == "offline_fixture" for record in scores.values()) else "live_oracle"
        _atomic_json(args.artifacts / "training_report.json", {"metrics": metrics, "hyperparams": cfg, "feature_names": feature_names,
                                                                  "n_llm_scores": len(scores), "n_training_samples": len(X), "seed": args.seed,
                                                                  "label_source": label_source,
                                                                  "top_features": list(importance.items())[:20]})
        predictions = model.predict(X, num_iteration=model.best_iteration)
        logger.info("Top training predictions", top=[{"candidate_id": cids[int(index)], "prediction": round(float(predictions[int(index)]), 2), "label": float(y[int(index)])}
                                                        for index in np.argsort(predictions)[-10:][::-1]])
        logger.success("LightGBM artifacts saved", model=str(args.artifacts / "lgbm_ranker.txt"))
        return 0
    except (OSError, ValueError, RuntimeError, pickle.UnpicklingError) as exc:
        logger.error("LightGBM training failed", error=str(exc), error_type=type(exc).__name__)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
