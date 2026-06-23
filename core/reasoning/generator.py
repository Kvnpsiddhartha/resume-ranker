"""Grounded, deterministic explanations for candidate ranking outputs.

This module never calls an LLM: all wording is selected from profile fields
and already-computed features.  That keeps submission explanations auditable
and prevents unsupported claims during manual review.
"""

from __future__ import annotations

from typing import Any, Optional

from loguru import logger


_MAX_REASONING_CHARS = 500


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _text(value: Any, limit: int = 160) -> str:
    if value is None:
        return ""
    text = str(value).encode("utf-8", errors="replace").decode("utf-8", errors="replace")
    return " ".join(text.split())[:limit].rstrip()


def _number(values: dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        return float(values.get(key, default))
    except (AttributeError, TypeError, ValueError):
        return default


def _truthy(values: dict[str, Any], key: str) -> bool:
    value = values.get(key)
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def _format_years(value: Any) -> str:
    try:
        years = max(0.0, float(value))
    except (TypeError, ValueError):
        years = 0.0
    return f"{years:.1f}"


def _build_identity(raw: dict) -> str:
    """Return a factual title / experience / employer identity statement."""
    profile = _mapping(raw.get("profile"))
    title = _text(profile.get("current_title"), 120) or "Engineer"
    years = _format_years(profile.get("years_of_experience"))
    company = _text(profile.get("current_company"), 120)
    industry = _text(profile.get("current_industry"), 100)
    if company and industry:
        return f"{title} with {years} years at {company} ({industry})"
    if company:
        return f"{title} with {years} years at {company}"
    return f"{title} with {years} years of experience"


def _pick_strongest_signal(feats: dict, sim_work: float | None) -> Optional[str]:
    """Choose one evidence-backed technical signal, in descending relevance order."""
    if sim_work is not None:
        try:
            similarity = float(sim_work)
        except (TypeError, ValueError):
            similarity = None
        if similarity is not None and similarity > 0.65:
            return "career history strongly aligned with retrieval and ranking systems"
        if similarity is not None and similarity > 0.55:
            return "career descriptions show relevant ML engineering background"
    production_hits = _number(feats, "prod_vocab_hits")
    if production_hits >= 5:
        return f"career descriptions contain {production_hits:.0f} production deployment signals"
    if production_hits >= 3:
        return "career shows evidence of production ML systems"
    if _number(feats, "relevant_assessment_score") > 0.5:
        return "platform-verified NLP/IR assessment score"
    retrieval_hits = _number(feats, "retrieval_cluster_hits")
    if retrieval_hits >= 3:
        return f"coherent retrieval expertise cluster ({retrieval_hits:.0f} correlated tools)"
    if _number(feats, "github_score") >= 60:
        return f"active GitHub contributor (score: {_number(feats, 'github_score'):.0f})"
    if retrieval_hits >= 2:
        return "strong retrieval tooling background"
    if _number(feats, "embedding_cluster_hits") >= 3:
        return "deep ML embedding stack experience"
    return None


def _build_availability(raw: dict, feats: dict) -> Optional[str]:
    """Mention only unusually good or concerning availability facts."""
    signals = _mapping(raw.get("redrob_signals"))
    days_inactive = _number(feats, "days_inactive")
    open_to_work = bool(signals.get("open_to_work_flag"))
    notice = _number(signals, "notice_period_days")
    response_rate = _number(signals, "recruiter_response_rate")
    has_inactivity = "days_inactive" in feats
    if has_inactivity and days_inactive <= 14 and open_to_work:
        return f"actively available, {notice:.0f}d notice, {response_rate:.0%} recruiter response rate"
    if has_inactivity and days_inactive <= 30 and open_to_work:
        return f"recently active, open to work, {notice:.0f}d notice"
    if has_inactivity and days_inactive > 90:
        return f"inactive {days_inactive:.0f}d — availability uncertain"
    if "response_rate" in feats and response_rate < 0.15 and "recruiter_response_rate" in signals:
        return f"low recruiter response rate ({response_rate:.0%})"
    return None


def _build_location(raw: dict, feats: dict) -> Optional[str]:
    """Return a location statement only when it is an actual ranking signal."""
    profile, signals = _mapping(raw.get("profile")), _mapping(raw.get("redrob_signals"))
    city = _text(profile.get("location"), 100)
    if _truthy(feats, "in_preferred_city") and city:
        return f"located in {city}"
    if bool(signals.get("willing_to_relocate")) and city:
        return f"willing to relocate from {city}"
    return None


def _build_concern(feats: dict, raw: dict) -> Optional[str]:
    """Choose the highest-priority evidence-backed concern for lower ranks."""
    if _truthy(feats, "is_consulting_only"):
        return "career exclusively at IT consulting firms — no product company experience"
    if _truthy(feats, "is_researcher_signal"):
        return "career signals suggest research focus; limited production deployment evidence"
    if _truthy(feats, "title_chaser_flag"):
        return "frequent short-tenure transitions suggest limited depth in recent roles"
    if _number(feats, "yoe_distance") > 3:
        years = _format_years(_mapping(raw.get("profile")).get("years_of_experience"))
        return f"experience ({years}yr) falls materially outside the target range"
    if _number(feats, "days_inactive") > 180:
        return f"inactive for {_number(feats, 'days_inactive'):.0f}d — reachability uncertain"
    return None


def _cap_reasoning(text: str) -> str:
    """Return a non-empty, sentence-terminated explanation within CSV limits."""
    text = text.strip()
    if not text:
        return "Candidate evaluated based on profile signals."
    if len(text) > _MAX_REASONING_CHARS:
        text = text[: _MAX_REASONING_CHARS - 1].rstrip(" ,;:") + "…"
    return text if text.endswith((".", "!", "?", "…")) else text + "."


def generate_reasoning(raw: dict, feats: dict[str, float], sim_work: float, rank: int) -> str:
    """Generate one concise, grounded explanation for a ranked candidate."""
    if not isinstance(raw, dict) or not raw:
        return "Candidate profile unavailable for detailed reasoning."
    feature_values = feats if isinstance(feats, dict) else {}
    try:
        rank_number = int(rank)
    except (TypeError, ValueError):
        rank_number = 999
    parts: list[str] = [_build_identity(raw)]
    signal = _pick_strongest_signal(feature_values, sim_work)
    if signal:
        parts.append(signal)
    availability = _build_availability(raw, feature_values)
    if availability:
        parts.append(availability)
    location = _build_location(raw, feature_values)
    if location:
        parts.append(location)
    if rank_number >= 40:
        concern = _build_concern(feature_values, raw)
        if concern:
            parts.append(f"Note: {concern}")
    return _cap_reasoning(". ".join(part.rstrip(". ") for part in parts if part))


def generate_reasoning_batch(
    candidates_raw: dict[str, dict],
    features_lookup: dict[str, dict],
    sim_work_lookup: dict[str, float],
    ranked_ids: list[str],
) -> dict[str, str]:
    """Generate explanations for ranked IDs, preserving rank order and uniqueness."""
    output: dict[str, str] = {}
    seen: set[str] = set()
    for rank, candidate_id in enumerate(ranked_ids, start=1):
        raw = _mapping(candidates_raw.get(candidate_id))
        feats = _mapping(features_lookup.get(candidate_id))
        reasoning = generate_reasoning(raw, feats, sim_work_lookup.get(candidate_id), rank)
        if reasoning in seen:
            # Candidate ID is source data, so this collision-safe suffix remains factual.
            suffix = f" (candidate {candidate_id})"
            base = reasoning.rstrip(".!?…")
            reasoning = _cap_reasoning(base[: _MAX_REASONING_CHARS - len(suffix) - 1].rstrip() + suffix)
            logger.debug("Disambiguated duplicate reasoning", candidate_id=candidate_id)
        seen.add(reasoning)
        output[candidate_id] = reasoning
    return output
