"""
core/features/extractor.py
============================
Extracts the canonical set of non-semantic, non-LLM structured features for
a single candidate, for consumption by the LightGBM ranker.

This module implements ``extract_features()``, the single entry point used
by both ``precompute/step5_extract_features.py`` (batch, 100K candidates)
and ``rank.py`` (Phase 2, if features are re-derived rather than loaded
from ``artifacts/all_features.pkl``).

Feature contract
----------------
The returned dict's keys are exactly the subset of
``core.features.constants.FEATURE_NAMES`` that excludes the three semantic
similarity features (``sim_identity``, ``sim_work``, ``sim_skills`` — added
later from the embedding matrices) and the five LLM-distilled features
(``llm_*`` — added later from ``artifacts/llm_scores.jsonl`` or defaulted
via ``LLM_FEATURE_DEFAULTS``). That is **50 keys**, matching the locked
``FEATURE_NAMES`` list in ``core/features/constants.py`` (58 total - 3 sim
- 5 llm = 50). All values are ``float``.

Design notes on formulas without an explicit closed-form spec
---------------------------------------------------------------
A few features (``lift_score``, ``cluster_score``, ``availability_composite``,
``signal_incoherence``) are described only qualitatively in the project
brief. The concrete formulas chosen here are documented inline at each
computation site, with the reasoning spelled out so they can be audited
and retuned without reverse-engineering intent from code alone.

Public API
----------
    from core.features.extractor import extract_features

    feats = extract_features(candidate_dict, jd_structure_dict)
"""

from __future__ import annotations

from datetime import date
from typing import Any, Optional

from loguru import logger

from config.settings import pipeline_cfg
from core.features.constants import (
    AI_CERT_BONUS,
    EDU_TIER_SCORE,
    EMBEDDING_CLUSTER,
    EVAL_CLUSTER,
    PROD_VOCAB,
    RESEARCH_VOCAB,
    RETRIEVAL_CLUSTER,
    SKILL_LIFTS,
    STEM_FIELDS,
)
from core.features.utils import (
    career_trajectory,
    company_is_consulting,
    normalize_skill_name,
    proficiency_multiplier,
    safe_parse_date,
    tenure_stats,
    title_is_ai,
    yoe_distance,
)

# ---------------------------------------------------------------------------
# Static lookup tables that don't belong in constants.py (extractor-local)
# ---------------------------------------------------------------------------

#: Skills considered relevant if they appear as Redrob platform-verified
#: assessments, OR if they rank in the JD's top-15 key skills. Lowercased.
NLP_RELEVANT: frozenset[str] = frozenset({
    "nlp", "information retrieval", "vector search", "embeddings", "bert",
    "transformers", "semantic search", "rag", "pytorch", "python",
    "sentence transformers", "fine-tuning", "machine learning",
    "learning to rank", "text classification",
})

#: Job-title tokens that read as a "lateral move within the same employer"
#: rather than a new job, used to suppress title_chaser false positives for
#: candidates who were promoted internally several times at one company.
_PROMOTION_TOKENS: tuple[str, ...] = ("promoted", "internal")


# ---------------------------------------------------------------------------
# Honeypot / behavioral config (from pipeline_config.yaml, with safe
# fallbacks so this module never hard-crashes on a missing config key)
# ---------------------------------------------------------------------------


def _honeypot_cfg() -> dict[str, Any]:
    """Return the ``honeypot`` config block, with conservative defaults."""
    try:
        return pipeline_cfg["pipeline"]["honeypot"]
    except (KeyError, TypeError):
        logger.warning("pipeline_config.yaml missing 'pipeline.honeypot' block; using defaults")
        return {
            "expert_overload_threshold": 8,
            "zero_duration_expert_min": 3,
            "impossible_tenure_tolerance_months": 6,
        }


def _ranking_cfg() -> dict[str, Any]:
    """Return the ``ranking`` config block, with conservative defaults."""
    try:
        return pipeline_cfg["pipeline"]["ranking"]
    except (KeyError, TypeError):
        logger.warning("pipeline_config.yaml missing 'pipeline.ranking' block; using defaults")
        return {
            "behavioral_ghost_multiplier": 0.3,
            "behavioral_base": 0.5,
            "behavioral_avail_weight": 0.6,
            "behavioral_max": 1.1,
        }


# ---------------------------------------------------------------------------
# Section 1 — Experience
# ---------------------------------------------------------------------------


def _extract_experience(profile: dict, jd_structure: dict) -> dict[str, float]:
    """Years-of-experience and distance from the JD's ideal band."""
    yoe = float(profile.get("years_of_experience", 0) or 0)
    try:
        sweet_spot = tuple(jd_structure["experience_range"]["sweet_spot"])
    except (KeyError, TypeError):
        # Degrade gracefully if jd_structure is partially formed: a wide,
        # permissive band means yoe_distance contributes ~0 signal rather
        # than crashing the whole extraction.
        sweet_spot = (0.0, 50.0)
    return {
        "yoe": yoe,
        "yoe_distance": yoe_distance(yoe, sweet_spot),
    }


# ---------------------------------------------------------------------------
# Section 2 — Career quality
# ---------------------------------------------------------------------------


def _is_title_chaser(career_history: list[dict], today: date) -> bool:
    """Flag candidates who hop employers every <12 months, 3+ times recently.

    Heuristic (per spec): more than 2 jobs in the last 36 months, each with
    less than 12 months tenure. To avoid penalizing long-tenured engineers
    who simply hold multiple *titles* at the *same* company (internal
    promotions look like several short "jobs" if naively counted), entries
    are first collapsed by consecutive same-company runs before counting.
    """
    del today  # window is anchored to each entry's own duration, not "now"

    # Collapse consecutive entries at the same company into one tenure block,
    # since internal promotions/transfers should not look like job-hopping.
    collapsed: list[dict] = []
    for entry in career_history or []:
        company = (entry.get("company") or "").strip().lower()
        if collapsed and collapsed[-1]["company"] == company:
            collapsed[-1]["duration_months"] += float(entry.get("duration_months") or 0)
        else:
            collapsed.append({
                "company": company,
                "duration_months": float(entry.get("duration_months") or 0),
            })

    recent_short_stints = sum(
        1 for entry in collapsed
        if 0 <= entry["duration_months"] < 12
    )
    # "Last 36 months" window: with only duration_months (not always a
    # reliable end-date-derived offset) available, we approximate the
    # window by counting short stints among the most recent entries whose
    # cumulative duration is <=36 months — i.e. stints that plausibly fall
    # within the last 3 years of the timeline.
    cumulative = 0.0
    windowed_short_stints = 0
    for entry in reversed(collapsed):
        if cumulative >= 36:
            break
        cumulative += entry["duration_months"]
        if entry["duration_months"] < 12:
            windowed_short_stints += 1

    return windowed_short_stints > 2 or recent_short_stints > 2


def _extract_career_quality(
    career_history: list[dict],
    today: date,
) -> dict[str, float]:
    """Tenure stats, consulting flags, product-experience flag, trajectory."""
    stats = tenure_stats(career_history)

    is_consulting_only = bool(career_history) and all(
        company_is_consulting(entry.get("company", "")) for entry in career_history
    )

    recent_consulting = False
    if career_history:
        # "Most recent" = the entry with the latest start_date that parses;
        # falls back to the last list entry if no dates parse at all.
        dated = [
            (safe_parse_date(e.get("start_date")), e)
            for e in career_history
        ]
        dated_valid = [(d, e) for d, e in dated if d is not None]
        if dated_valid:
            most_recent_entry = max(dated_valid, key=lambda pair: pair[0])[1]
        else:
            most_recent_entry = career_history[-1]
        recent_consulting = company_is_consulting(most_recent_entry.get("company", ""))

    has_product_experience = any(
        not company_is_consulting(entry.get("company", "")) for entry in career_history or []
    )

    trajectory = career_trajectory(career_history, today)

    return {
        "max_tenure_months": stats["max_tenure_months"],
        "avg_tenure_months": stats["avg_tenure_months"],
        "num_jobs": stats["num_jobs"],
        "total_career_months": stats["total_career_months"],
        "title_chaser_flag": float(_is_title_chaser(career_history, today)),
        "is_consulting_only": float(is_consulting_only),
        "recent_consulting": float(recent_consulting),
        "has_product_experience": float(has_product_experience),
        "career_trajectory": float(trajectory),
    }


# ---------------------------------------------------------------------------
# Section 3 — Production signals
# ---------------------------------------------------------------------------


def _extract_production_signals(career_history: list[dict]) -> dict[str, float]:
    """Vocabulary-based production vs. research-orientation signal."""
    full_career_text = " ".join(
        (entry.get("description") or "").lower() for entry in career_history or []
    )
    prod_vocab_hits = sum(1 for v in PROD_VOCAB if v in full_career_text)
    research_hits = sum(1 for v in RESEARCH_VOCAB if v in full_career_text)
    is_researcher_signal = int(research_hits >= 2 and prod_vocab_hits < 3)
    return {
        "prod_vocab_hits": float(prod_vocab_hits),
        "research_hits": float(research_hits),
        "is_researcher_signal": float(is_researcher_signal),
    }


# ---------------------------------------------------------------------------
# Section 4 — Skill signals
# ---------------------------------------------------------------------------


def _duration_multiplier(duration_months: float) -> float:
    """Trust discount for skills claimed with little/no hands-on time.

    A skill listed as "expert" with 0 months of usage is a classic
    keyword-stuffing tell (see honeypot rules below). This multiplier
    scales ``lift_score`` contributions down for short-duration claims and
    saturates at 1.0 once a skill has at least 24 months behind it —
    two years is treated as "fully corroborated" duration for trust
    purposes; additional months add no further multiplier.
    """
    if duration_months <= 0:
        return 0.0
    return min(1.0, duration_months / 24.0)


def _extract_skill_signals(skills: list[dict], career_text: str) -> dict[str, float]:
    """Lift-weighted skill score, corroboration, and cluster bonuses.

    ``lift_score``: For every advanced/expert skill, look up its SKILL_LIFTS
    weight (0 if the skill isn't in the lift table), multiply by the
    proficiency trust multiplier and the duration trust multiplier, and sum.
    This rewards candidates who claim *high-signal* skills (e.g.
    Elasticsearch, PyTorch) at *high proficiency* with *real tenure* behind
    them, while skills with zero duration contribute nothing regardless of
    claimed proficiency — directly undercutting the "expert in 10 skills,
    0 months each" honeypot pattern.

    ``skill_corroboration``: Fraction of advanced/expert skills whose
    (normalized) name also appears as a substring somewhere in the
    candidate's own career-history description text. A candidate who
    *writes about* the skills they claim is more credible than one whose
    skill list and career narrative don't overlap at all.

    ``cluster_score``: For each of the three skill clusters
    (RETRIEVAL_CLUSTER, EMBEDDING_CLUSTER, EVAL_CLUSTER), count how many
    distinct advanced/expert skills the candidate has within that cluster,
    then apply a superlinear bonus ``hits**1.5`` per cluster and sum across
    clusters. The superlinear exponent rewards *breadth within a cluster*
    (e.g. knowing 4 retrieval technologies signals real domain depth, not
    just one lucky keyword match) — a 4-hit cluster scores
    4**1.5 ≈ 8.0, more than 4x a 1-hit cluster's 1.0, which is the
    "superlinear bonus" the verification checklist calls for.
    """
    advanced_plus = [s for s in skills if (s.get("proficiency") or "").lower() in ("advanced", "expert")]

    lift_score = 0.0
    corroborated = 0
    retrieval_hits: set[str] = set()
    embedding_hits: set[str] = set()
    eval_hits: set[str] = set()

    for skill in advanced_plus:
        raw_name = skill.get("name", "")
        norm_name = normalize_skill_name(raw_name)
        proficiency = (skill.get("proficiency") or "").lower()
        duration = float(skill.get("duration_months") or 0)

        lift = SKILL_LIFTS.get(norm_name, 0.0)
        prof_mult = proficiency_multiplier(proficiency)
        dur_mult = _duration_multiplier(duration)
        lift_score += lift * prof_mult * dur_mult

        if norm_name and norm_name in career_text:
            corroborated += 1

        if norm_name in RETRIEVAL_CLUSTER:
            retrieval_hits.add(norm_name)
        if norm_name in EMBEDDING_CLUSTER:
            embedding_hits.add(norm_name)
        if norm_name in EVAL_CLUSTER:
            eval_hits.add(norm_name)

    skill_corroboration = (
        corroborated / len(advanced_plus) if advanced_plus else 0.0
    )

    def _cluster_bonus(hits: set[str]) -> float:
        n = len(hits)
        return (n ** 1.5) if n > 0 else 0.0

    cluster_score = (
        _cluster_bonus(retrieval_hits)
        + _cluster_bonus(embedding_hits)
        + _cluster_bonus(eval_hits)
    )

    total_skills = len(skills)
    expert_count = sum(1 for s in skills if (s.get("proficiency") or "").lower() == "expert")
    advanced_plus_count = len(advanced_plus)
    durations = [float(s.get("duration_months") or 0) for s in skills]
    avg_skill_duration = sum(durations) / len(durations) if durations else 0.0

    return {
        "total_skills": float(total_skills),
        "expert_count": float(expert_count),
        "advanced_plus_count": float(advanced_plus_count),
        "avg_skill_duration": avg_skill_duration,
        "lift_score": lift_score,
        "skill_corroboration": skill_corroboration,
        "cluster_score": cluster_score,
        "retrieval_cluster_hits": float(len(retrieval_hits)),
        "embedding_cluster_hits": float(len(embedding_hits)),
        "eval_cluster_hits": float(len(eval_hits)),
    }


# ---------------------------------------------------------------------------
# Section 5 — Platform-verified (Redrob skill assessments)
# ---------------------------------------------------------------------------


def _extract_platform_verified(
    skill_assessment_scores: dict[str, float],
    jd_structure: dict,
) -> dict[str, float]:
    """Score derived from Redrob's own (platform-administered) assessments.

    Only assessments whose skill name is independently judged "relevant" —
    either via the static ``NLP_RELEVANT`` vocabulary or by appearing in
    the JD's own top-15 ranked skills — contribute. This deliberately
    excludes assessments in irrelevant skills (e.g. a 95/100 "Excel"
    assessment score should not boost an AI-engineer ranking).
    """
    try:
        jd_top_skills = {s.lower() for s in jd_structure.get("key_skills_ranked", [])[:15]}
    except (AttributeError, TypeError):
        jd_top_skills = set()

    relevant_total = 0.0
    has_relevant = False
    for raw_skill_name, score in (skill_assessment_scores or {}).items():
        norm_name = normalize_skill_name(raw_skill_name)
        if norm_name in NLP_RELEVANT or norm_name in jd_top_skills:
            try:
                relevant_total += float(score)
            except (TypeError, ValueError):
                continue
            has_relevant = True

    return {
        "relevant_assessment_score": relevant_total / 100.0,
        "has_relevant_assessment": float(has_relevant),
    }


# ---------------------------------------------------------------------------
# Section 6 — Education
# ---------------------------------------------------------------------------


def _extract_education(education: list[dict]) -> dict[str, float]:
    """Best institution tier and CS/STEM degree flag."""
    if education:
        best_edu_tier = max(
            EDU_TIER_SCORE.get((e.get("tier") or "unknown"), 2) for e in education
        )
    else:
        best_edu_tier = 1  # No education on record scores below "unknown".

    has_cs_degree = any(
        any(sf in (e.get("field_of_study") or "").lower() for sf in STEM_FIELDS)
        for e in education
    )

    return {
        "best_edu_tier": float(best_edu_tier),
        "has_cs_degree": float(has_cs_degree),
    }


# ---------------------------------------------------------------------------
# Section 7 — Certifications
# ---------------------------------------------------------------------------


def _extract_certifications(certifications: list[dict]) -> dict[str, float]:
    """Capped bonus from recognized AI/ML certifications."""
    cert_bonus = min(
        sum(
            AI_CERT_BONUS.get((cert.get("name") or "").strip().lower(), 0)
            for cert in certifications or []
        ),
        15,
    )
    return {"cert_bonus": float(cert_bonus)}


# ---------------------------------------------------------------------------
# Section 8 — Behavioral
# ---------------------------------------------------------------------------


def _extract_behavioral(
    redrob_signals: dict[str, Any],
    today: date,
) -> dict[str, float]:
    """Platform engagement / availability signals, including derived flags.

    ``availability_composite``: a weighted blend of four observable
    availability signals — open_to_work_flag, recency of activity,
    recruiter response rate, and notice period — normalized to roughly
    [0, 1] and combined as:

        0.35 * open_to_work_flag
      + 0.30 * recency_score          (1.0 if active <=30d ago, decaying to 0 by 180d)
      + 0.25 * recruiter_response_rate
      + 0.10 * notice_urgency         (1.0 if notice <=30 days, decaying to 0 by 180d)

    These four weights were chosen to mirror the four bullet points the
    project brief calls out as "observable behavior beyond the profile"
    (responds to messages, logged in recently, available, fast to start),
    each scaled to [0, 1] so the composite itself lands in [0, 1] before
    any multiplicative use downstream.

    ``is_ghost``: per spec, ``days_inactive > 180 AND response_rate < 0.10``.

    ``signal_incoherence``: sum of three boolean "paradox" checks that each
    indicate the platform signals contradict each other (and therefore the
    candidate's overall behavioral picture is suspect/inconsistent):
      1. open_to_work paradox — marked open_to_work=True but has been
         inactive for a long time (>90 days) anyway; claiming availability
         while not actually showing up.
      2. response-rate/response-time paradox — claims a high response rate
         (>=0.7) but takes an implausibly long time to respond on average
         (>=120 hours / 5 days); a fast responder and a slow responder
         can't both be true.
      3. offer/interview paradox — has a strong offer-acceptance history
         (>=0.7, and has offer history at all, i.e. not the -1 sentinel)
         but a poor interview-completion rate (<0.3); accepting most
         offers presupposes actually finishing the interviews that lead
         to them.
    """
    days_inactive = 0.0
    last_active = safe_parse_date(redrob_signals.get("last_active_date"))
    if last_active is not None:
        days_inactive = float(max(0, (today - last_active).days))

    response_rate = float(redrob_signals.get("recruiter_response_rate", 0.0) or 0.0)
    notice_days = float(redrob_signals.get("notice_period_days", 0.0) or 0.0)
    avg_response_time_hours = float(redrob_signals.get("avg_response_time_hours", 0.0) or 0.0)
    open_to_work = bool(redrob_signals.get("open_to_work_flag", False))
    interview_completion = float(redrob_signals.get("interview_completion_rate", 0.0) or 0.0)
    saved_by_recruiters_30d = float(redrob_signals.get("saved_by_recruiters_30d", 0.0) or 0.0)
    profile_complete = float(redrob_signals.get("profile_completeness_score", 0.0) or 0.0)

    raw_github = float(redrob_signals.get("github_activity_score", -1.0) or -1.0)
    has_github = raw_github >= 0
    github_score = max(0.0, raw_github)

    raw_offer_acceptance = float(redrob_signals.get("offer_acceptance_rate", -1.0) or -1.0)
    has_offer_history = raw_offer_acceptance >= 0
    offer_acceptance = max(0.0, raw_offer_acceptance)

    # --- availability_composite ---
    recency_score = max(0.0, 1.0 - (days_inactive / 180.0))
    notice_urgency = max(0.0, 1.0 - (notice_days / 180.0))
    availability_composite = (
        0.35 * float(open_to_work)
        + 0.30 * recency_score
        + 0.25 * response_rate
        + 0.10 * notice_urgency
    )

    # --- is_ghost ---
    is_ghost = days_inactive > 180 and response_rate < 0.10

    # --- signal_incoherence ---
    open_to_work_paradox = open_to_work and days_inactive > 90
    response_paradox = response_rate >= 0.70 and avg_response_time_hours >= 120.0
    offer_interview_paradox = (
        has_offer_history and offer_acceptance >= 0.70 and interview_completion < 0.30
    )
    signal_incoherence = sum([
        int(open_to_work_paradox),
        int(response_paradox),
        int(offer_interview_paradox),
    ])

    return {
        "days_inactive": days_inactive,
        "response_rate": response_rate,
        "notice_days": notice_days,
        "github_score": github_score,
        "has_github": float(has_github),
        "open_to_work": float(open_to_work),
        "availability_composite": availability_composite,
        "interview_completion": interview_completion,
        "offer_acceptance": offer_acceptance,
        "saved_by_recruiters_30d": saved_by_recruiters_30d,
        "profile_complete": profile_complete,
        "is_ghost": float(is_ghost),
        "signal_incoherence": float(signal_incoherence),
    }


# ---------------------------------------------------------------------------
# Section 9 — Location
# ---------------------------------------------------------------------------


def _extract_location(profile: dict, jd_structure: dict, redrob_signals: dict) -> dict[str, float]:
    """JD-location fit score blending city, country, and relocation intent."""
    try:
        preferred = [c.lower() for c in jd_structure["location_preference"]["preferred"]]
    except (KeyError, TypeError):
        preferred = []
    try:
        acceptable = [c.lower() for c in jd_structure["location_preference"]["acceptable"]]
    except (KeyError, TypeError):
        acceptable = []
    del acceptable  # reserved for future use; not currently part of location_score

    location_lower = (profile.get("location") or "").lower()
    country_lower = (profile.get("country") or "").lower()
    willing_to_relocate = bool(redrob_signals.get("willing_to_relocate", False))

    in_preferred_city = any(city in location_lower for city in preferred)
    in_acceptable_country = country_lower == "india"

    location_score = (
        float(in_preferred_city) * 1.0
        + float(in_acceptable_country) * 0.5
        + float(willing_to_relocate) * 0.3
    )

    return {
        "in_preferred_city": float(in_preferred_city),
        "in_acceptable_country": float(in_acceptable_country),
        "willing_to_relocate": float(willing_to_relocate),
        "location_score": location_score,
    }


# ---------------------------------------------------------------------------
# Section 10 — Honeypot flags
# ---------------------------------------------------------------------------


def _extract_honeypot_flags(
    skills: list[dict],
    career_history: list[dict],
    today: date,
    cfg: dict[str, Any],
) -> dict[str, float]:
    """Detect the dataset's three documented honeypot tell patterns.

    ``expert_overload``: candidate claims an implausible number of expert
    skills (>= ``expert_overload_threshold``, default 8) — real engineers
    rarely have true mastery across that many distinct technologies.

    ``zero_expert_skills``: count of skills marked advanced/expert with
    ``duration_months == 0`` — i.e. claimed deep mastery with zero
    hands-on time, the dataset's signature keyword-stuffing tell. The
    *flag* fires when this count reaches ``zero_duration_expert_min``
    (default 3); the *returned feature value* is the raw count, so the
    ranker can see the magnitude rather than only a boolean.

    ``impossible_tenure``: a candidate's *current* job (``is_current``)
    claims a ``duration_months`` that wildly exceeds the number of months
    that have actually elapsed since its own ``start_date`` (beyond an
    ``impossible_tenure_tolerance_months`` grace period for date noise).
    Historical (non-current) entries are deliberately excluded per the
    edge-case note — a finished job's claimed duration vs. its dates is
    not something we re-validate here.

    ``is_honeypot``: ``True`` if any of the three flags above fired.
    """
    expert_overload_threshold = cfg.get("expert_overload_threshold", 8)
    zero_duration_expert_min = cfg.get("zero_duration_expert_min", 3)
    impossible_tenure_tolerance_months = cfg.get("impossible_tenure_tolerance_months", 6)

    expert_count = sum(1 for s in skills if (s.get("proficiency") or "").lower() == "expert")
    expert_overload = expert_count >= expert_overload_threshold

    zero_expert_skills_count = sum(
        1 for s in skills
        if (s.get("proficiency") or "").lower() in ("advanced", "expert")
        and float(s.get("duration_months") or 0) == 0
    )
    zero_expert_skills_flag = zero_expert_skills_count >= zero_duration_expert_min

    impossible_tenure = False
    for entry in career_history or []:
        if not entry.get("is_current"):
            continue
        start = safe_parse_date(entry.get("start_date"))
        if start is None:
            continue
        claimed_months = float(entry.get("duration_months") or 0)
        elapsed_days = (today - start).days
        elapsed_months = elapsed_days / 30.4375  # average days/month
        if claimed_months > elapsed_months + impossible_tenure_tolerance_months:
            impossible_tenure = True
            break

    is_honeypot = expert_overload or zero_expert_skills_flag or impossible_tenure

    return {
        "expert_overload": float(expert_overload),
        "zero_expert_skills": float(zero_expert_skills_count),
        "impossible_tenure": float(impossible_tenure),
        "is_honeypot": float(is_honeypot),
    }


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def extract_features(
    candidate: dict,
    jd_structure: dict,
    today: Optional[date] = None,
) -> dict[str, float]:
    """Extract all non-semantic, non-LLM features for a single candidate.

    Parameters
    ----------
    candidate:
        Raw dict from ``candidates.jsonl`` (NOT a validated Pydantic model —
        this function is deliberately defensive about missing/malformed
        fields so that it never raises on a single bad record during a
        100K-record batch run).
    jd_structure:
        Plain dict loaded from ``artifacts/jd_structure.json`` (matching
        the ``JDStructure`` schema shape).
    today:
        Injectable "current date" for deterministic testing. Defaults to
        ``date.today()``.

    Returns
    -------
    dict[str, float]
        Flat dict with exactly 50 keys, matching
        ``core.features.constants.FEATURE_NAMES`` minus the ``sim_*`` and
        ``llm_*`` entries. Every value is a ``float``.
    """
    if today is None:
        today = date.today()

    profile: dict = candidate.get("profile") or {}
    career_history: list[dict] = candidate.get("career_history") or []
    education: list[dict] = candidate.get("education") or []
    skills: list[dict] = candidate.get("skills") or []
    certifications: list[dict] = candidate.get("certifications") or []
    redrob_signals: dict = candidate.get("redrob_signals") or {}
    skill_assessment_scores: dict = redrob_signals.get("skill_assessment_scores") or {}

    full_career_text = " ".join(
        (entry.get("description") or "").lower() for entry in career_history
    )

    features: dict[str, float] = {}
    features.update(_extract_experience(profile, jd_structure))
    features.update(_extract_career_quality(career_history, today))
    features.update(_extract_production_signals(career_history))
    features.update(_extract_skill_signals(skills, full_career_text))
    features.update(_extract_platform_verified(skill_assessment_scores, jd_structure))
    features.update(_extract_education(education))
    features.update(_extract_certifications(certifications))
    features.update(_extract_behavioral(redrob_signals, today))
    features.update(_extract_location(profile, jd_structure, redrob_signals))
    features.update(_extract_honeypot_flags(skills, career_history, today, _honeypot_cfg()))

    # Defensive cast: guarantee every value is a plain float (no bool, no
    # int, no None) regardless of which branch produced it.
    for key, value in features.items():
        if value is None:
            features[key] = 0.0
        else:
            features[key] = float(value)

    return features


# ---------------------------------------------------------------------------
# Title-related helper retained for ranking/explanation use elsewhere
# ---------------------------------------------------------------------------


def is_ai_titled(current_title: str) -> bool:
    """Convenience re-export: case-insensitive AI-title check.

    Kept here (rather than only in ``utils.py``) since downstream modules
    (e.g. ``precompute/step2_stratified_sample.py``) import title
    classification directly from the extractor module.
    """
    return title_is_ai(current_title)


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------


def _smoke_test() -> None:
    from datetime import date as _date

    today = _date(2026, 6, 23)

    jd_structure = {
        "role_summary": "Senior AI Engineer building production retrieval and ranking.",
        "ideal_candidate_description": "Shipper, not pure researcher.",
        "hard_requirements": ["5+ years ML in production"],
        "soft_requirements": [],
        "explicit_disqualifiers": [],
        "implicit_disqualifiers": [],
        "key_skills_ranked": ["elasticsearch", "python", "pytorch", "faiss", "lightgbm"],
        "company_type_signal": "product",
        "location_preference": {
            "preferred": ["pune", "noida"],
            "acceptable": ["hyderabad", "bangalore", "mumbai"],
            "hard_exclude": [],
        },
        "experience_range": {"min_years": 4.0, "max_years": 12.0, "sweet_spot": (5.0, 9.0)},
        "cultural_signals": ["ownership"],
        "shipper_vs_researcher": "shipper",
    }

    # --- Candidate A: strong, well-corroborated, real production signal ---
    candidate_a = {
        "candidate_id": "CAND_0000001",
        "profile": {
            "anonymized_name": "A",
            "headline": "Senior ML Engineer",
            "summary": "Production ML systems at scale.",
            "location": "Pune, Maharashtra",
            "country": "India",
            "years_of_experience": 7,
            "current_title": "Senior ML Engineer",
            "current_company": "TechCorp",
            "current_company_size": "1001-5000",
            "current_industry": "Technology",
        },
        "career_history": [
            {
                "company": "TechCorp",
                "title": "Senior ML Engineer",
                "start_date": "2021-01-01",
                "end_date": None,
                "duration_months": 65,
                "is_current": True,
                "industry": "Technology",
                "company_size": "1001-5000",
                "description": (
                    "Deployed an elasticsearch-based retrieval system to production "
                    "serving millions of users; owned latency and recall tradeoffs; "
                    "built the offline evaluation pipeline with ndcg and mrr using "
                    "python and pytorch."
                ),
            },
            {
                "company": "StartupX",
                "title": "ML Engineer",
                "start_date": "2018-06-01",
                "end_date": "2020-12-01",
                "duration_months": 30,
                "is_current": False,
                "industry": "Technology",
                "company_size": "51-200",
                "description": "Built recommendation models and search ranking.",
            },
        ],
        "education": [
            {
                "institution": "IIT Bombay",
                "degree": "B.Tech",
                "field_of_study": "Computer Science",
                "start_year": 2012,
                "end_year": 2016,
                "grade": "9.0",
                "tier": "tier_1",
            }
        ],
        "skills": [
            {"name": "Elasticsearch", "proficiency": "expert", "endorsements": 40, "duration_months": 48},
            {"name": "PyTorch", "proficiency": "advanced", "endorsements": 20, "duration_months": 36},
            {"name": "Python", "proficiency": "expert", "endorsements": 50, "duration_months": 70},
        ],
        "certifications": [],
        "languages": [],
        "redrob_signals": {
            "profile_completeness_score": 95.0,
            "signup_date": "2024-01-01",
            "last_active_date": "2026-06-15",
            "open_to_work_flag": True,
            "profile_views_received_30d": 50,
            "applications_submitted_30d": 2,
            "recruiter_response_rate": 0.85,
            "avg_response_time_hours": 6.0,
            "skill_assessment_scores": {"Elasticsearch": 92.0, "Python": 95.0},
            "connection_count": 300,
            "endorsements_received": 110,
            "notice_period_days": 15,
            "expected_salary_range_inr_lpa": {"min": 35.0, "max": 50.0},
            "preferred_work_mode": "hybrid",
            "willing_to_relocate": True,
            "github_activity_score": 70.0,
            "search_appearance_30d": 100,
            "saved_by_recruiters_30d": 5,
            "interview_completion_rate": 0.9,
            "offer_acceptance_rate": 0.8,
            "verified_email": True,
            "verified_phone": True,
            "linkedin_connected": True,
        },
    }

    feats_a = extract_features(candidate_a, jd_structure, today=today)
    assert len(feats_a) == 50, f"expected 50 keys, got {len(feats_a)}: {sorted(feats_a)}"
    assert all(isinstance(v, float) for v in feats_a.values())
    assert feats_a["yoe_distance"] == 0.0
    assert feats_a["is_consulting_only"] == 0.0
    assert feats_a["lift_score"] > 0.0
    assert feats_a["skill_corroboration"] > 0.0
    assert feats_a["is_honeypot"] == 0.0
    assert feats_a["in_preferred_city"] == 1.0
    assert feats_a["in_acceptable_country"] == 1.0

    # --- Candidate B: honeypot — 10 expert skills, 0 duration ---
    candidate_b = dict(candidate_a)
    candidate_b["skills"] = [
        {"name": name, "proficiency": "expert", "endorsements": 1, "duration_months": 0}
        for name in [
            "Elasticsearch", "PyTorch", "TensorFlow", "BERT", "FAISS",
            "Qdrant", "Weaviate", "Milvus", "RAG", "NDCG",
        ]
    ]
    feats_b = extract_features(candidate_b, jd_structure, today=today)
    assert feats_b["is_honeypot"] == 1.0
    assert feats_b["expert_overload"] == 1.0
    assert feats_b["zero_expert_skills"] == 10.0
    # lift_score is heavily discounted (not necessarily zero) since the
    # duration multiplier for 0-month skills is exactly 0.0.
    assert feats_b["lift_score"] == 0.0

    # --- Candidate C: ghost ---
    candidate_c = dict(candidate_a)
    candidate_c["redrob_signals"] = dict(candidate_a["redrob_signals"])
    candidate_c["redrob_signals"]["last_active_date"] = "2025-01-01"  # ~530 days before today
    candidate_c["redrob_signals"]["recruiter_response_rate"] = 0.05
    feats_c = extract_features(candidate_c, jd_structure, today=today)
    assert feats_c["is_ghost"] == 1.0

    # --- Candidate D: missing education, empty career_history, sentinels ---
    candidate_d = {
        "candidate_id": "CAND_0000004",
        "profile": {
            "anonymized_name": "D",
            "headline": "",
            "summary": "",
            "location": "Unknown",
            "country": "Unknown",
            "years_of_experience": 0,
            "current_title": "",
            "current_company": "",
            "current_company_size": "1-10",
            "current_industry": "",
        },
        "career_history": [],
        "education": [],
        "skills": [],
        "certifications": [],
        "languages": [],
        "redrob_signals": {
            "profile_completeness_score": 10.0,
            "signup_date": "2026-01-01",
            "last_active_date": "2026-06-20",
            "open_to_work_flag": False,
            "profile_views_received_30d": 0,
            "applications_submitted_30d": 0,
            "recruiter_response_rate": 0.0,
            "avg_response_time_hours": 0.0,
            "skill_assessment_scores": {},
            "connection_count": 0,
            "endorsements_received": 0,
            "notice_period_days": 0,
            "expected_salary_range_inr_lpa": {"min": 0.0, "max": 0.0},
            "preferred_work_mode": "remote",
            "willing_to_relocate": False,
            "github_activity_score": -1.0,
            "search_appearance_30d": 0,
            "saved_by_recruiters_30d": 0,
            "interview_completion_rate": 0.0,
            "offer_acceptance_rate": -1.0,
            "verified_email": False,
            "verified_phone": False,
            "linkedin_connected": False,
        },
    }
    feats_d = extract_features(candidate_d, jd_structure, today=today)
    assert len(feats_d) == 50
    assert feats_d["has_github"] == 0.0
    assert feats_d["github_score"] == 0.0
    assert feats_d["offer_acceptance"] == 0.0
    assert feats_d["num_jobs"] == 0.0
    assert feats_d["best_edu_tier"] == 1.0

    print(f"Candidate A (strong fit)   : lift_score={feats_a['lift_score']:.2f}, "
          f"cluster_score={feats_a['cluster_score']:.2f}, "
          f"availability_composite={feats_a['availability_composite']:.3f}")
    print(f"Candidate B (honeypot)     : is_honeypot={feats_b['is_honeypot']}, "
          f"zero_expert_skills={feats_b['zero_expert_skills']}")
    print(f"Candidate C (ghost)        : is_ghost={feats_c['is_ghost']}")
    print(f"Candidate D (sparse/empty) : keys={len(feats_d)}, has_github={feats_d['has_github']}")
    print("✓ core/features/extractor.py smoke test passed")


if __name__ == "__main__":
    _smoke_test()
