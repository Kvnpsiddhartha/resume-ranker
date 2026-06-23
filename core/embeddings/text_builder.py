"""Signal-focused text representations for the three candidate embedding facets."""

from __future__ import annotations

from typing import Any


_CONSULTING_MARKERS = ("consult", "professional services", "staffing", "outsourcing")


def _text(value: Any) -> str:
    """Return a safe, whitespace-normalised string for imperfect source records."""
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    # Replacing malformed Unicode makes text construction safe for downstream models.
    value = value.encode("utf-8", errors="replace").decode("utf-8", errors="replace")
    return " ".join(value.split())


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _truncate(value: str, max_chars: int) -> str:
    """Hard truncate without adding synthetic tokens to the embedding input."""
    return value[:max_chars].rstrip()


def build_identity_text(candidate: dict) -> str:
    """Build the <=500 character identity facet for ideal-candidate matching."""
    profile = _mapping(candidate.get("profile"))
    headline = _text(profile.get("headline"))
    title = _text(profile.get("current_title"))
    company = _text(profile.get("current_company"))
    industry = _text(profile.get("current_industry"))
    years = profile.get("years_of_experience")
    location = _text(profile.get("location"))
    country = _text(profile.get("country"))

    parts: list[str] = []
    if headline:
        parts.append(headline)
    role = " at ".join(part for part in (title, company) if part)
    if role:
        parts.append(f"{role} ({industry})" if industry else role)
    if years is not None and _text(years):
        parts.append(f"{_text(years)} years of experience")
    place = " ".join(part for part in (location, country) if part)
    if place:
        parts.append(place)

    prefix = ". ".join(parts)
    summary = _truncate(_text(profile.get("summary")), 300)
    if summary:
        available = 500 - len(prefix) - (2 if prefix else 0)
        if available > 0:
            parts.append(_truncate(summary, available))
    return _truncate(". ".join(parts), 500)


def _is_consulting_entry(entry: dict[str, Any]) -> bool:
    searchable = " ".join(
        _text(entry.get(key)).lower() for key in ("company", "industry", "title")
    )
    return any(marker in searchable for marker in _CONSULTING_MARKERS)


def _career_sort_key(entry: dict[str, Any]) -> tuple[int, str, str]:
    """Best-effort latest-first ordering for source files that are not ordered."""
    return (
        int(bool(entry.get("is_current"))),
        _text(entry.get("end_date")),
        _text(entry.get("start_date")),
    )


def build_work_text(candidate: dict) -> str:
    """Build the <=1200 character work-history facet, prioritising product work."""
    history_raw = candidate.get("career_history")
    history = [_mapping(item) for item in history_raw] if isinstance(history_raw, list) else []
    history = [entry for entry in history if entry]
    history.sort(key=_career_sort_key, reverse=True)

    product_entries = [entry for entry in history if not _is_consulting_entry(entry)]
    selected = (product_entries if product_entries else history)[:4]
    entries: list[str] = []
    for entry in selected:
        title, company, industry = (_text(entry.get(k)) for k in ("title", "company", "industry"))
        description = _truncate(_text(entry.get("description")), 300)
        role = " at ".join(part for part in (title, company) if part)
        if industry:
            role = f"{role} ({industry})" if role else f"({industry})"
        if role and description:
            entries.append(f"{role}: {description}")
        elif role:
            entries.append(role)
        elif description:
            entries.append(description)

    if entries:
        return _truncate(" | ".join(entries), 1200)

    # No work history: preserve the small amount of career signal available.
    profile = _mapping(candidate.get("profile"))
    fallback = ". ".join(
        part for part in (_text(profile.get("headline")), _text(profile.get("summary"))) if part
    )
    return _truncate(fallback, 1200)


def build_skills_text(candidate: dict) -> str:
    """Build the <=400 character advanced/expert technical-vocabulary facet."""
    skills_raw = candidate.get("skills")
    skills = [_mapping(item) for item in skills_raw] if isinstance(skills_raw, list) else []
    allowed = [s for s in skills if _text(s.get("proficiency")).lower() in {"advanced", "expert"}]
    proficiency_rank = {"expert": 0, "advanced": 1}
    allowed.sort(
        key=lambda s: (
            proficiency_rank[_text(s.get("proficiency")).lower()],
            -_number(s.get("endorsements")),
            -_number(s.get("duration_months")),
            _text(s.get("name")).lower(),
        )
    )

    parts = []
    for skill in allowed:
        name = _text(skill.get("name"))
        if name:
            proficiency = _text(skill.get("proficiency")).lower()
            parts.append(f"{name} ({proficiency}, {_number(skill.get('duration_months'))}mo)")

    signals = _mapping(candidate.get("redrob_signals"))
    assessments = _mapping(signals.get("skill_assessment_scores"))
    for skill, score in sorted(assessments.items(), key=lambda pair: _text(pair[0]).lower()):
        try:
            parts.append(f"assessed: {_text(skill)}={float(score):.0f}")
        except (TypeError, ValueError):
            continue
    return _truncate(" | ".join(parts), 400)


def _number(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def batch_build_texts(candidates: list[dict]) -> tuple[list[str], list[str], list[str]]:
    """Build all facets while isolating malformed records to their own row."""
    identity, work, skills = [], [], []
    for candidate in candidates:
        try:
            identity.append(build_identity_text(candidate))
            work.append(build_work_text(candidate))
            skills.append(build_skills_text(candidate))
        except Exception:
            identity.append("")
            work.append("")
            skills.append("")
    return identity, work, skills
