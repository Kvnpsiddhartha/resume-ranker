#!/usr/bin/env python3
"""Run the official submission validator plus local honeypot/reasoning checks."""

from __future__ import annotations

import argparse
import csv
import importlib
from pathlib import Path


def _read_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def extra_checks(csv_path: str | Path, artifacts_dir: str | Path = "./artifacts") -> tuple[list[str], list[str]]:
    """Return (errors, warnings) for checks outside the official validator."""
    path = Path(csv_path)
    errors: list[str] = []
    warnings: list[str] = []
    try:
        rows = _read_rows(path)
    except (OSError, csv.Error) as exc:
        return [f"Could not read submission CSV: {exc}"], warnings
    reasonings = [row.get("reasoning", "") for row in rows]
    if any(not reasoning.strip() for reasoning in reasonings):
        errors.append(f"EMPTY REASONINGS: {sum(not reasoning.strip() for reasoning in reasonings)} row(s)")
    if reasonings and len(set(reasonings)) < len(reasonings) * 0.9:
        errors.append(f"LOW REASONING DIVERSITY: {len(set(reasonings))}/{len(reasonings)} unique strings")
    honeypot_path = Path(artifacts_dir) / "honeypot_ids.txt"
    if not honeypot_path.is_file():
        warnings.append(f"Honeypot artifact not found; skipped honeypot check: {honeypot_path}")
        return errors, warnings
    honeypots = {line.strip() for line in honeypot_path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()}
    matches = [row.get("candidate_id", "") for row in rows if row.get("candidate_id", "") in honeypots]
    if matches:
        message = f"HONEYPOT WARNING: {len(matches)} honeypot(s) in top 100: {matches[:5]}"
        if len(matches) > 10:
            errors.append("DISQUALIFICATION RISK: honeypot count exceeds 10. " + message)
        else:
            warnings.append(message)
    return errors, warnings


def _official_validate(csv_path: Path) -> list[str]:
    try:
        module = importlib.import_module("validate_submission")
    except ModuleNotFoundError:
        return ["Official validator module validate_submission.py was not found in the repository."]
    validator = getattr(module, "validate_submission", None)
    if not callable(validator):
        return ["validate_submission.py does not expose callable validate_submission(path)."]
    try:
        result = validator(str(csv_path))
        return list(result or [])
    except Exception as exc:  # official validator errors must be surfaced cleanly
        return [f"Official validator raised {type(exc).__name__}: {exc}"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a Redrob submission CSV.")
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--artifacts", type=Path, default=Path("./artifacts"))
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    official_errors = _official_validate(args.csv_path)
    extra_errors, warnings = extra_checks(args.csv_path, args.artifacts)
    for warning in warnings:
        print(f"WARNING: {warning}")
    errors = official_errors + extra_errors
    if errors:
        print(f"Validation failed ({len(errors)} issue(s)):")
        for error in errors:
            print(f"  - {error}")
        return 1
    print("Submission is valid and passes additional checks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
