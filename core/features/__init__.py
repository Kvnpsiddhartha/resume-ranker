"""core/features — Feature engineering constants and extraction."""

from core.features.constants import (
    ACCEPTABLE_CITIES,
    ADJACENT_TITLES,
    AI_CERT_BONUS,
    AI_TITLES,
    CONSULTING_FIRMS,
    EDU_TIER_SCORE,
    EMBEDDING_CLUSTER,
    EVAL_CLUSTER,
    FEATURE_NAMES,
    MODEL_FEATURE_NAMES,
    LLM_FEATURE_DEFAULTS,
    NEGATIVE_SKILL_SIGNALS,
    PREFERRED_CITIES,
    PROD_VOCAB,
    RESEARCH_VOCAB,
    RETRIEVAL_CLUSTER,
    SKILL_LIFTS,
    STEM_FIELDS,
    TRAJECTORY_SCORES,
)
_LAZY_UTILS = {
    "career_trajectory", "company_is_consulting", "normalize_skill_name",
    "proficiency_multiplier", "safe_parse_date", "tenure_stats", "title_is_ai", "yoe_distance",
}


def __getattr__(name: str):
    """Avoid importing extractor/configuration when callers need constants only."""
    if name == "extract_features":
        from core.features.extractor import extract_features
        return extract_features
    if name in _LAZY_UTILS:
        from core.features import utils
        return getattr(utils, name)
    raise AttributeError(name)

__all__ = [
    "ACCEPTABLE_CITIES",
    "ADJACENT_TITLES",
    "AI_CERT_BONUS",
    "AI_TITLES",
    "CONSULTING_FIRMS",
    "EDU_TIER_SCORE",
    "EMBEDDING_CLUSTER",
    "EVAL_CLUSTER",
    "FEATURE_NAMES",
    "MODEL_FEATURE_NAMES",
    "LLM_FEATURE_DEFAULTS",
    "NEGATIVE_SKILL_SIGNALS",
    "PREFERRED_CITIES",
    "PROD_VOCAB",
    "RESEARCH_VOCAB",
    "RETRIEVAL_CLUSTER",
    "SKILL_LIFTS",
    "STEM_FIELDS",
    "TRAJECTORY_SCORES",
    "extract_features",
    "career_trajectory",
    "company_is_consulting",
    "normalize_skill_name",
    "proficiency_multiplier",
    "safe_parse_date",
    "tenure_stats",
    "title_is_ai",
    "yoe_distance",
]
