"""
core/features/utils.py
=======================
Pure helper functions used by ``core/features/extractor.py``.

These are intentionally free of any I/O or side effects — every function
takes plain Python primitives in and returns plain Python primitives out,
which keeps them trivially unit-testable and safe to call 100K times in a
tight loop without surprises.

Public API
----------
    safe_parse_date(s) -> date | None
    yoe_distance(yoe, sweet_spot) -> float
    title_is_ai(title) -> bool
    company_is_consulting(company) -> bool
    career_trajectory(career_history, today) -> int
    tenure_stats(career_history) -> dict[str, float]
    proficiency_multiplier(proficiency) -> float
    normalize_skill_name(name) -> str
"""

from __future__ import annotations

if __name__ == "__main__":
    import sys
    from pathlib import Path as _BootPath
    _repo_root = str(_BootPath(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

import re
from datetime import date, datetime
from typing import Optional

from core.features.constants import AI_TITLES, CONSULTING_FIRMS

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

#: Seniority tokens used by career_trajectory() to detect upward movement.
#: Ordered low -> high; used only for membership checks, not as a strict
#: ladder, since real title strings mix conventions (e.g. "Staff" vs "Lead").
_SENIORITY_TOKENS: tuple[str, ...] = (
    "intern",
    "junior",
    "associate",
    "engineer",
    "senior",
    "lead",
    "staff",
    "principal",
    "director",
    "vp",
    "head",
)

#: Rank of each seniority token for ordinal comparison. Tokens not listed
#: (e.g. a bare "Engineer" with no qualifier) default to rank 2 via
#: ``_seniority_rank``'s fallback.
_SENIORITY_RANK: dict[str, int] = {
    "intern": 0,
    "junior": 1,
    "associate": 1,
    "engineer": 2,
    "senior": 3,
    "lead": 4,
    "staff": 4,
    "principal": 5,
    "director": 6,
    "vp": 7,
    "head": 6,
}

#: Common skill-name aliases normalized to a single canonical spelling so
#: that lookups against SKILL_LIFTS / cluster sets in constants.py are not
#: defeated by harmless spelling/punctuation variance in the raw data.
_SKILL_ALIASES: dict[str, str] = {
    "huggingface": "hugging face",
    "hugging-face": "hugging face",
    "sentence-transformers": "sentence transformers",
    "sentencetransformers": "sentence transformers",
    "fine tuning": "fine-tuning",
    "finetuning": "fine-tuning",
    "fine tuning llms": "fine-tuning",
    "fine-tuning llms": "fine-tuning",
    "vectordb": "vector search",
    "vector database": "vector search",
    "vector databases": "vector search",
    "a-b testing": "a/b testing",
    "ab testing": "a/b testing",
    "learning to rank (ltr)": "learning to rank",
    "ltr": "learning to rank",
    "k8s": "kubernetes",
    "tf": "tensorflow",
    "scikit learn": "scikit-learn",
    "sklearn": "scikit-learn",
    "elastic search": "elasticsearch",
    "amazon web services": "aws",
    "google cloud platform": "gcp",
    "google cloud": "gcp",
}

# ---------------------------------------------------------------------------
# Date handling
# ---------------------------------------------------------------------------


def safe_parse_date(s: Optional[str]) -> Optional[date]:
    """Parse a ``YYYY-MM-DD`` string into a ``date``, never raising.

    Parameters
    ----------
    s:
        Date string, possibly ``None`` or malformed.

    Returns
    -------
    date | None
        Parsed date, or ``None`` if ``s`` is ``None``, empty, or unparsable.
    """
    if not s:
        return None
    if isinstance(s, date):
        return s
    try:
        return datetime.strptime(str(s).strip(), "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None


# ---------------------------------------------------------------------------
# Experience
# ---------------------------------------------------------------------------


def yoe_distance(yoe: float, sweet_spot: tuple[float, float]) -> float:
    """Distance of ``yoe`` from the JD's ideal experience band.

    Zero inside the band; otherwise the (non-negative) gap to the nearer
    edge of the band.

    Parameters
    ----------
    yoe:
        Candidate's years of experience.
    sweet_spot:
        ``(low, high)`` ideal experience band from the JD structure.

    Returns
    -------
    float
        ``0.0`` if ``low <= yoe <= high``; otherwise the distance to the
        nearest edge.

    Examples
    --------
    >>> yoe_distance(7, (5, 9))
    0.0
    >>> yoe_distance(3, (5, 9))
    2.0
    >>> yoe_distance(12, (5, 9))
    3.0
    """
    low, high = sweet_spot
    if low > high:
        low, high = high, low
    if yoe < low:
        return float(low - yoe)
    if yoe > high:
        return float(yoe - high)
    return 0.0


# ---------------------------------------------------------------------------
# Title / company classification
# ---------------------------------------------------------------------------


def title_is_ai(title: str) -> bool:
    """Case-insensitive membership check against ``AI_TITLES``.

    Parameters
    ----------
    title:
        Job title string (any case).

    Returns
    -------
    bool
        ``True`` if the lowercased, stripped title exactly matches an
        entry in ``AI_TITLES``.
    """
    if not title:
        return False
    return title.strip().lower() in AI_TITLES


def company_is_consulting(company: str) -> bool:
    """Fuzzy check of ``company`` against ``CONSULTING_FIRMS``.

    Matching is a case-insensitive *substring* check in both directions:
    a candidate's employer string like "Tata Consultancy Services (TCS)"
    matches the constant "tata consultancy", and a short employer string
    like "TCS" matches if it equals or is contained in a known firm name.

    Parameters
    ----------
    company:
        Raw employer name string from career history.

    Returns
    -------
    bool
        ``True`` if ``company`` fuzzy-matches a known consulting firm.
    """
    if not company:
        return False
    company_lower = company.strip().lower()
    if not company_lower:
        return False
    for firm in CONSULTING_FIRMS:
        if firm in company_lower or company_lower in firm:
            return True
    return False


# ---------------------------------------------------------------------------
# Career trajectory
# ---------------------------------------------------------------------------


def _seniority_rank(title: str) -> int:
    """Best-effort ordinal seniority rank extracted from a title string.

    Scans the lowercased title for known seniority tokens and returns the
    highest rank found. Titles with no recognizable token default to rank
    2 (treated as a plain "engineer"-level role), which is a neutral
    middle value rather than penalizing unusual title wording.
    """
    title_lower = (title or "").lower()
    best = None
    for token in _SENIORITY_TOKENS:
        if re.search(rf"\b{re.escape(token)}\b", title_lower):
            rank = _SENIORITY_RANK.get(token, 2)
            if best is None or rank > best:
                best = rank
    return best if best is not None else 2


def career_trajectory(career_history: list[dict], today: date) -> int:
    """Classify the candidate's title-seniority trend over time.

    Sorts career entries chronologically by ``start_date`` (entries with
    unparsable dates are dropped from consideration) and compares the
    seniority rank of the two most recent roles.

    Parameters
    ----------
    career_history:
        List of raw career-entry dicts (each with at least ``title`` and
        ``start_date``).
    today:
        Injectable "current" date; unused directly but kept in the
        signature for interface stability and potential future
        recency-weighting.

    Returns
    -------
    int
        ``2`` ascending, ``1`` lateral, ``0`` mixed/unknown (including
        fewer than 2 usable entries), ``-1`` descending.
    """
    del today  # not currently needed for a 2-point trend; kept for API stability

    dated_entries: list[tuple[date, dict]] = []
    for entry in career_history or []:
        start = safe_parse_date(entry.get("start_date"))
        if start is not None:
            dated_entries.append((start, entry))

    if len(dated_entries) < 2:
        return 0

    dated_entries.sort(key=lambda pair: pair[0])
    prev_entry = dated_entries[-2][1]
    last_entry = dated_entries[-1][1]

    prev_rank = _seniority_rank(prev_entry.get("title", ""))
    last_rank = _seniority_rank(last_entry.get("title", ""))

    if last_rank > prev_rank:
        return 2
    if last_rank == prev_rank:
        return 1
    return -1


# ---------------------------------------------------------------------------
# Tenure statistics
# ---------------------------------------------------------------------------


def tenure_stats(career_history: list[dict]) -> dict[str, float]:
    """Compute tenure summary statistics over a candidate's career history.

    Entries missing both ``start_date`` and ``duration_months`` in a usable
    form are skipped entirely (per the edge-case rule: "career_history
    entries with missing start_date/end_date: skip those entries for
    tenure calc"). ``duration_months`` is read directly when present and
    non-negative; it is the authoritative source of tenure length (start/
    end dates are not re-derived from it).

    Parameters
    ----------
    career_history:
        List of raw career-entry dicts.

    Returns
    -------
    dict[str, float]
        Keys: ``max_tenure_months``, ``avg_tenure_months``, ``num_jobs``,
        ``total_career_months``. All zero if there are no usable entries.
    """
    durations: list[float] = []
    for entry in career_history or []:
        start = safe_parse_date(entry.get("start_date"))
        duration = entry.get("duration_months")
        if start is None or duration is None:
            continue
        try:
            duration_f = float(duration)
        except (TypeError, ValueError):
            continue
        if duration_f < 0:
            continue
        durations.append(duration_f)

    if not durations:
        return {
            "max_tenure_months": 0.0,
            "avg_tenure_months": 0.0,
            "num_jobs": 0.0,
            "total_career_months": 0.0,
        }

    return {
        "max_tenure_months": max(durations),
        "avg_tenure_months": sum(durations) / len(durations),
        "num_jobs": float(len(durations)),
        "total_career_months": sum(durations),
    }


# ---------------------------------------------------------------------------
# Skill helpers
# ---------------------------------------------------------------------------


def proficiency_multiplier(proficiency: str) -> float:
    """Map a proficiency level string to a numeric trust multiplier.

    Parameters
    ----------
    proficiency:
        One of ``"beginner"``, ``"intermediate"``, ``"advanced"``,
        ``"expert"`` (case-insensitive). Unrecognized values default to
        the most conservative multiplier (``0.3``).

    Returns
    -------
    float
        ``beginner`` -> 0.3, ``intermediate`` -> 0.6, ``advanced`` -> 0.9,
        ``expert`` -> 1.0.
    """
    mapping = {
        "beginner": 0.3,
        "intermediate": 0.6,
        "advanced": 0.9,
        "expert": 1.0,
    }
    return mapping.get((proficiency or "").strip().lower(), 0.3)


def normalize_skill_name(name: str) -> str:
    """Lowercase, strip, and normalize a skill name against known aliases.

    Parameters
    ----------
    name:
        Raw skill name as it appears on the candidate's profile.

    Returns
    -------
    str
        Canonicalized skill name suitable for lookups against
        ``SKILL_LIFTS`` / cluster sets in ``constants.py``. Falls back to
        the lowercased+stripped input if no alias applies.
    """
    cleaned = (name or "").strip().lower()
    return _SKILL_ALIASES.get(cleaned, cleaned)


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------


def _smoke_test() -> None:
    from datetime import date as _date

    assert safe_parse_date("2024-01-15") == _date(2024, 1, 15)
    assert safe_parse_date(None) is None
    assert safe_parse_date("not-a-date") is None
    assert safe_parse_date("") is None

    assert yoe_distance(7, (5, 9)) == 0.0
    assert yoe_distance(3, (5, 9)) == 2.0
    assert yoe_distance(12, (5, 9)) == 3.0
    assert yoe_distance(5, (5, 9)) == 0.0
    assert yoe_distance(9, (5, 9)) == 0.0

    assert title_is_ai("ML Engineer") is True
    assert title_is_ai("Senior AI Engineer") is True
    assert title_is_ai("Marketing Manager") is False
    assert title_is_ai("") is False

    assert company_is_consulting("Tata Consultancy Services (TCS)") is True
    assert company_is_consulting("Infosys Ltd") is True
    assert company_is_consulting("Acme Robotics Inc") is False
    assert company_is_consulting("") is False

    history_ascending = [
        {"title": "Software Engineer", "start_date": "2018-01-01"},
        {"title": "Senior Software Engineer", "start_date": "2021-01-01"},
        {"title": "Staff Engineer", "start_date": "2023-06-01"},
    ]
    assert career_trajectory(history_ascending, _date(2025, 1, 1)) == 2

    history_lateral = [
        {"title": "Senior Engineer", "start_date": "2018-01-01"},
        {"title": "Senior Software Engineer", "start_date": "2021-01-01"},
    ]
    assert career_trajectory(history_lateral, _date(2025, 1, 1)) == 1

    history_descending = [
        {"title": "Engineering Director", "start_date": "2018-01-01"},
        {"title": "Senior Engineer", "start_date": "2022-01-01"},
    ]
    assert career_trajectory(history_descending, _date(2025, 1, 1)) == -1

    assert career_trajectory([], _date(2025, 1, 1)) == 0
    assert career_trajectory([history_ascending[0]], _date(2025, 1, 1)) == 0

    stats = tenure_stats(
        [
            {"start_date": "2018-01-01", "duration_months": 36},
            {"start_date": "2021-01-01", "duration_months": 24},
            {"start_date": None, "duration_months": 12},  # skipped: no start_date
        ]
    )
    assert stats["num_jobs"] == 2.0
    assert stats["total_career_months"] == 60.0
    assert stats["max_tenure_months"] == 36.0
    assert stats["avg_tenure_months"] == 30.0
    assert tenure_stats([])["num_jobs"] == 0.0

    assert proficiency_multiplier("beginner") == 0.3
    assert proficiency_multiplier("Intermediate") == 0.6
    assert proficiency_multiplier("ADVANCED") == 0.9
    assert proficiency_multiplier("expert") == 1.0
    assert proficiency_multiplier("unknown") == 0.3

    assert normalize_skill_name("HuggingFace") == "hugging face"
    assert normalize_skill_name("  Elastic Search ") == "elasticsearch"
    assert normalize_skill_name("Python") == "python"
    assert normalize_skill_name("sklearn") == "scikit-learn"

    print("✓ core/features/utils.py smoke test passed")


if __name__ == "__main__":
    _smoke_test()
