"""Deterministic, explainable detection of synthetic candidate honeypots.

The checks in this module intentionally identify only logically implausible
records. They are not a proxy for candidate quality and must never be used as
soft ranking signals.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Optional

from loguru import logger


_DAYS_PER_MONTH = 30.44
_EXPECTED_MIN_HONEYPOTS = 80
_EXPECTED_MAX_HONEYPOTS = 104


@dataclass(frozen=True, slots=True)
class HoneypotResult:
    """Detection outcome and auditable evidence for one candidate."""

    candidate_id: str
    is_honeypot: bool
    reasons: list[str] = field(default_factory=list)
    expert_count: int = 0
    zero_duration_expert_count: int = 0
    impossible_tenure: bool = False


def _proficiency(skill: Any) -> str:
    return str(skill.get("proficiency") or "").strip().lower() if isinstance(skill, dict) else ""


def _duration_months(record: Any) -> float:
    """Coerce malformed durations to zero, the conservative dataset policy."""
    if not isinstance(record, dict):
        return 0.0
    try:
        return float(record.get("duration_months") or 0)
    except (TypeError, ValueError):
        return 0.0


def _parse_date(value: Any) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not value:
        return None
    try:
        return datetime.strptime(str(value).strip(), "%Y-%m-%d").date()
    except (TypeError, ValueError):
        return None


def _valid_threshold(value: Any, default: int) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return default


def check_expert_overload(skills: list[dict], threshold: int = 8) -> tuple[bool, int]:
    """Return whether the number of expert-level skills reaches *threshold*."""
    threshold = _valid_threshold(threshold, 8)
    expert_count = sum(1 for skill in (skills or []) if _proficiency(skill) == "expert")
    return expert_count >= threshold, expert_count


def check_zero_duration_expert(skills: list[dict], min_violations: int = 3) -> tuple[bool, int]:
    """Return whether advanced/expert zero-month claims reach *min_violations*."""
    min_violations = _valid_threshold(min_violations, 3)
    violations = sum(
        1
        for skill in (skills or [])
        if _proficiency(skill) in {"advanced", "expert"} and _duration_months(skill) == 0.0
    )
    return violations >= min_violations, violations


def check_impossible_tenure(
    career_history: list[dict], today: date, tolerance_months: int = 6,
) -> tuple[bool, list[str]]:
    """Identify current roles whose claimed tenure exceeds elapsed time plus grace."""
    tolerance_months = _valid_threshold(tolerance_months, 6)
    reasons: list[str] = []
    for entry in career_history or []:
        if not isinstance(entry, dict) or not entry.get("is_current"):
            continue
        start_date = _parse_date(entry.get("start_date"))
        if start_date is None:
            continue
        claimed_months = _duration_months(entry)
        elapsed_months = (today - start_date).days / _DAYS_PER_MONTH
        if claimed_months > elapsed_months + tolerance_months:
            title = str(entry.get("title") or "current role").strip()
            reasons.append(
                "impossible_tenure: "
                f"{title!r} started {start_date.isoformat()} claims {claimed_months:g} months "
                f"vs {max(0.0, elapsed_months):.1f} elapsed (tolerance={tolerance_months})"
            )
    return bool(reasons), reasons


def detect_honeypot(
    candidate: dict,
    today: Optional[date] = None,
    expert_threshold: int = 8,
    zero_duration_min: int = 3,
    tenure_tolerance: int = 6,
) -> HoneypotResult:
    """Run every hard-rule check for one raw candidate record."""
    if not isinstance(candidate, dict):
        raise TypeError("candidate must be a dictionary")
    today = today or date.today()
    skills = candidate.get("skills") if isinstance(candidate.get("skills"), list) else []
    career = candidate.get("career_history") if isinstance(candidate.get("career_history"), list) else []
    candidate_id = str(candidate.get("candidate_id") or "")

    overload, expert_count = check_expert_overload(skills, expert_threshold)
    zero_duration, zero_count = check_zero_duration_expert(skills, zero_duration_min)
    impossible_tenure, tenure_reasons = check_impossible_tenure(career, today, tenure_tolerance)

    reasons: list[str] = []
    if overload:
        reasons.append(f"expert_overload: {expert_count} expert skills (threshold={expert_threshold})")
    if zero_duration:
        reasons.append(
            "zero_duration_expert: "
            f"{zero_count} advanced/expert skills with 0 months usage (threshold={zero_duration_min})"
        )
    reasons.extend(tenure_reasons)
    return HoneypotResult(
        candidate_id=candidate_id,
        is_honeypot=bool(reasons),
        reasons=reasons,
        expert_count=expert_count,
        zero_duration_expert_count=zero_count,
        impossible_tenure=impossible_tenure,
    )


def detect_honeypots(
    candidates: list[dict], cfg: Optional[dict] = None, today: Optional[date] = None,
) -> tuple[set[str], list[HoneypotResult]]:
    """Run deterministic checks over a batch and return IDs plus every result."""
    cfg = cfg if isinstance(cfg, dict) else {}
    expert_threshold = _valid_threshold(cfg.get("expert_overload_threshold", 8), 8)
    zero_duration_min = _valid_threshold(cfg.get("zero_duration_expert_min", 3), 3)
    tenure_tolerance = _valid_threshold(cfg.get("impossible_tenure_tolerance_months", 6), 6)
    check_date = today or date.today()

    results = [
        detect_honeypot(
            candidate,
            today=check_date,
            expert_threshold=expert_threshold,
            zero_duration_min=zero_duration_min,
            tenure_tolerance=tenure_tolerance,
        )
        for candidate in candidates
    ]
    honeypots = [result for result in results if result.is_honeypot]
    honeypot_ids = {result.candidate_id for result in honeypots if result.candidate_id}
    expert_hits = sum(result.expert_count >= expert_threshold for result in honeypots)
    zero_duration_hits = sum(result.zero_duration_expert_count >= zero_duration_min for result in honeypots)
    tenure_hits = sum(result.impossible_tenure for result in honeypots)

    logger.info(
        "Honeypot detection complete",
        candidates=len(candidates),
        honeypots=len(honeypots),
        expert_overload=expert_hits,
        zero_duration_expert=zero_duration_hits,
        impossible_tenure=tenure_hits,
    )
    for result in honeypots[:5]:
        logger.info("Honeypot sample", candidate_id=result.candidate_id, reasons=result.reasons)
    if len(candidates) >= 1_000 and not (_EXPECTED_MIN_HONEYPOTS <= len(honeypots) <= _EXPECTED_MAX_HONEYPOTS):
        logger.warning(
            "Honeypot count outside expected dataset range",
            detected=len(honeypots),
            expected_range=f"{_EXPECTED_MIN_HONEYPOTS}-{_EXPECTED_MAX_HONEYPOTS}",
        )
    return honeypot_ids, results


def load_honeypot_ids(path: str | Path) -> set[str]:
    """Load non-empty IDs from an artifact file; a missing artifact is safe."""
    source = Path(path)
    if not source.is_file():
        logger.warning("Honeypot ID artifact not found; proceeding with no exclusions", path=str(source))
        return set()
    try:
        return {line.strip() for line in source.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()}
    except OSError as exc:
        logger.warning("Unable to read honeypot ID artifact; proceeding with no exclusions", path=str(source), error=str(exc))
        return set()


def save_honeypot_ids(honeypot_ids: set[str], path: str | Path) -> None:
    """Atomically persist sorted IDs, one per line, for Phase 2 exclusion."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    contents = "\n".join(sorted(str(candidate_id) for candidate_id in honeypot_ids if str(candidate_id)))
    if contents:
        contents += "\n"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=target.parent, delete=False) as temporary:
        temporary.write(contents)
        temporary_name = temporary.name
    try:
        os.replace(temporary_name, target)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
