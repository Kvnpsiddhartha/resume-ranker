#!/usr/bin/env python3
"""Comprehensive local submission validation with official-validator delegation."""

from __future__ import annotations

import argparse
import csv
import gzip
import importlib
import json
import re
import statistics
from pathlib import Path
from typing import Any

_TOOL_VOCAB = frozenset({"elasticsearch", "qdrant", "pinecone", "weaviate", "faiss", "pytorch", "tensorflow", "bert", "transformers"})
_NEGATIVE_TONE = frozenset({"concern", "inactive", "gap", "note:", "consulting", "outside", "uncertain"})
_AI_TITLE_MARKERS = ("ai", "ml", "machine learning", "nlp", "data scientist", "applied scientist")


def _colour(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m"


def load_submission(csv_path: str | Path) -> list[dict[str, str]]:
    with Path(csv_path).open("r", encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def check_format(csv_path: str | Path) -> tuple[list[str], list[str]]:
    try:
        validator = getattr(importlib.import_module("validate_submission"), "validate_submission")
        return list(validator(str(csv_path)) or []), []
    except ModuleNotFoundError:
        return ["Official validator validate_submission.py was not found; add the hackathon-provided file to the repository."], []
    except Exception as exc:
        return [f"Official validator failed: {type(exc).__name__}: {exc}"], []


def check_honeypots(rows: list[dict[str, str]], artifacts_dir: Path) -> tuple[list[str], list[str]]:
    artifact = artifacts_dir / "honeypot_ids.txt"
    if not artifact.is_file():
        return [], [f"honeypot_ids.txt not found at {artifact}; skipped honeypot check"]
    honeypots = {line.strip() for line in artifact.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()}
    matches = [row.get("candidate_id", "") for row in rows if row.get("candidate_id", "") in honeypots]
    if len(matches) > 10:
        return [f"DISQUALIFICATION RISK: {len(matches)} honeypots in top 100 ({len(matches)/max(1, len(rows)):.1%}): {matches[:10]}"], []
    return [], ([f"Honeypots present: {len(matches)} ({len(matches)/max(1, len(rows)):.1%}): {matches[:10]}"] if matches else [])


def check_reasoning_quality(rows: list[dict[str, str]]) -> tuple[list[str], list[str]]:
    reasons = [row.get("reasoning", "").strip() for row in rows]
    errors: list[str] = []
    warnings: list[str] = []
    empty = [index + 1 for index, reason in enumerate(reasons) if not reason]
    if empty:
        errors.append(f"EMPTY REASONINGS at ranks: {empty[:10]}")
    duplicate_count = len(reasons) - len(set(reasons))
    if duplicate_count > 5:
        errors.append(f"Too many duplicate reasonings: {duplicate_count}")
    elif duplicate_count:
        warnings.append(f"Duplicate reasonings: {duplicate_count}")
    too_long = [index + 1 for index, reason in enumerate(reasons) if len(reason) > 500]
    if too_long:
        errors.append(f"Reasoning exceeds 500 characters at ranks: {too_long[:10]}")
    short = [index + 1 for index, reason in enumerate(reasons) if reason and len(reason) < 20]
    if short:
        warnings.append(f"Very short reasoning at ranks: {short[:10]}")
    generic = [phrase for phrase in ("candidate evaluated at rank", "profile unavailable", "strong candidate", "highly recommended") if sum(phrase in reason.lower() for reason in reasons) > 20]
    if generic:
        warnings.append(f"Generic reasoning phrases are overused: {generic}")
    if sum(any(word in reason.lower() for word in _NEGATIVE_TONE) for reason in reasons[:5]) >= 3:
        warnings.append("Rank-tone mismatch: at least 3 top-five reasonings contain concern language")
    return errors, warnings


def check_score_distribution(rows: list[dict[str, str]]) -> tuple[list[str], list[str]]:
    try:
        scores = [float(row["score"]) for row in rows]
    except (KeyError, TypeError, ValueError) as exc:
        return [f"Non-numeric score: {exc}"], []
    if not scores:
        return ["Submission contains no scores"], []
    if len(set(scores)) == 1:
        return ["All scores are identical — ranking is not differentiating candidates"], []
    warnings = []
    if max(scores) - min(scores) < .05:
        warnings.append(f"Very narrow score range: {min(scores):.4f}–{max(scores):.4f}")
    if any(right > left for left, right in zip(scores, scores[1:])):
        return ["Scores are not non-increasing in submission order"], warnings
    if any(score < 0 or score > 1 for score in scores):
        return ["Scores are outside the required [0, 1] range"], warnings
    return [], warnings


def check_candidate_profiles(rows: list[dict[str, str]], candidates_path: Path, verbose: bool = False) -> tuple[list[str], list[str]]:
    if not candidates_path.is_file():
        return [], [f"Candidates file not found at {candidates_path}; skipped profile cross-check"]
    requested = {row.get("candidate_id", ""): row.get("reasoning", "").lower() for row in rows}
    found: set[str] = set()
    warnings: list[str] = []
    opener = gzip.open if candidates_path.suffix == ".gz" else open
    with opener(candidates_path, "rt", encoding="utf-8", errors="replace") as source:  # type: ignore[arg-type]
        for line in source:
            try:
                candidate = json.loads(line)
            except json.JSONDecodeError:
                continue
            candidate_id = candidate.get("candidate_id") if isinstance(candidate, dict) else None
            if candidate_id not in requested:
                continue
            found.add(candidate_id)
            profile = candidate.get("profile") if isinstance(candidate.get("profile"), dict) else {}
            skills = {str(skill.get("name", "")).lower() for skill in candidate.get("skills", []) if isinstance(skill, dict)}
            career = " ".join(str(job.get("description", "")) for job in candidate.get("career_history", []) if isinstance(job, dict)).lower()
            for tool in _TOOL_VOCAB:
                if tool in requested[candidate_id] and tool not in skills and tool not in career:
                    warnings.append(f"Possible tool hallucination: {tool!r} in reasoning for {candidate_id}")
            title = str(profile.get("current_title", "")).lower()
            if verbose and not any(marker in title for marker in _AI_TITLE_MARKERS):
                warnings.append(f"Top-submission candidate {candidate_id} has non-AI current title: {profile.get('current_title', '')!r}")
            if len(found) == len(requested):
                break
    missing = set(requested) - found
    return ([f"Candidate IDs not found in candidate pool: {sorted(missing)[:10]}"] if missing else []), warnings


def print_report(csv_path: Path, errors: list[str], warnings: list[str]) -> None:
    print("\n" + _colour("=" * 60, "1"))
    print(_colour("Submission Validation Report", "1"), csv_path)
    print(_colour("=" * 60, "1"))
    for error in errors:
        print(_colour("✗ " + error, "31"))
    for warning in warnings:
        print(_colour("! " + warning, "33"))
    if not errors:
        print(_colour("✓ Submission passes all blocking checks.", "32"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Comprehensive Redrob submission validator")
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--artifacts", type=Path, default=Path("./artifacts"))
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    errors, warnings = check_format(args.csv_path)
    try:
        rows = load_submission(args.csv_path)
    except (OSError, csv.Error) as exc:
        errors.append(f"Cannot read submission CSV: {exc}")
        print_report(args.csv_path, errors, warnings)
        return 1
    for check in (lambda: check_honeypots(rows, args.artifacts), lambda: check_reasoning_quality(rows), lambda: check_score_distribution(rows), lambda: check_candidate_profiles(rows, args.candidates or Path("./data/candidates.jsonl"), args.verbose)):
        check_errors, check_warnings = check()
        errors.extend(check_errors)
        warnings.extend(check_warnings)
    print_report(args.csv_path, errors, warnings)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
