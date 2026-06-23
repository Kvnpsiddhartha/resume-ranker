"""
core/schemas/jd_structure.py
=============================
Pydantic v2 models for the structured job-description extracted by the LLM
in ``precompute/step1_parse_jd.py``.

Public API
----------
    from core.schemas.jd_structure import JDStructure, parse_jd_structure, jd_to_embedding_text

    jd = parse_jd_structure(json.loads(Path("artifacts/jd_structure.json").read_text()))
    emb_text = jd_to_embedding_text(jd)
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator


# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------

class LocationPreference(BaseModel):
    """Geographic preferences extracted from the JD."""

    model_config = ConfigDict(strict=False)

    preferred: list[str]       # e.g. ["Pune", "Noida"]
    acceptable: list[str]      # e.g. ["Hyderabad", "Bangalore"]
    hard_exclude: list[str] = []   # locations explicitly disallowed

    @field_validator("preferred", "acceptable", "hard_exclude", mode="before")
    @classmethod
    def _normalise_cities(cls, v: list) -> list[str]:
        return [c.strip().lower() for c in v if isinstance(c, str) and c.strip()]


class ExperienceRange(BaseModel):
    """Years-of-experience requirements extracted from the JD."""

    model_config = ConfigDict(strict=False)

    min_years: float
    max_years: float
    sweet_spot: tuple[float, float]    # (ideal_min, ideal_max)

    @field_validator("sweet_spot", mode="before")
    @classmethod
    def _coerce_sweet_spot(cls, v) -> tuple[float, float]:
        if isinstance(v, (list, tuple)) and len(v) == 2:
            return (float(v[0]), float(v[1]))
        raise ValueError(f"sweet_spot must be a 2-element list/tuple; got {v!r}")


# ---------------------------------------------------------------------------
# Top-level JD structure model
# ---------------------------------------------------------------------------

class JDStructure(BaseModel):
    """
    Structured representation of a job description, as extracted by an LLM.

    All list fields default to empty list so that a partially-extracted JD
    (e.g. from a short or ambiguous job posting) does not fail validation.

    Attributes
    ----------
    role_summary:
        2–3 sentence executive summary of the role.
    ideal_candidate_description:
        Free-form prose description of the perfect candidate.
    hard_requirements:
        Non-negotiable must-have qualifications.
    soft_requirements:
        Nice-to-have or preferred qualifications.
    explicit_disqualifiers:
        Factors the JD explicitly rules out.
    implicit_disqualifiers:
        Factors inferred as dealbreakers from context.
    key_skills_ranked:
        Skills in descending importance order.
    company_type_signal:
        ``"product"`` | ``"consulting"`` | ``"any"``
    location_preference:
        Structured location data.
    experience_range:
        Required / preferred years of experience.
    cultural_signals:
        Inferred cultural-fit keywords.
    shipper_vs_researcher:
        ``"shipper"`` | ``"researcher"`` | ``"balanced"``
    """

    model_config = ConfigDict(strict=False)

    role_summary: str
    ideal_candidate_description: str
    hard_requirements: list[str] = []
    soft_requirements: list[str] = []
    explicit_disqualifiers: list[str] = []
    implicit_disqualifiers: list[str] = []
    key_skills_ranked: list[str] = []
    company_type_signal: Literal["product", "consulting", "any"] = "any"
    location_preference: LocationPreference
    experience_range: ExperienceRange
    cultural_signals: list[str] = []
    shipper_vs_researcher: Literal["shipper", "researcher", "balanced"] = "balanced"

    @field_validator("key_skills_ranked", mode="before")
    @classmethod
    def _normalise_skills(cls, v: list) -> list[str]:
        """Normalise and deduplicate skills while preserving priority order."""
        seen: set[str] = set()
        result: list[str] = []
        for s in v:
            if not isinstance(s, str):
                continue
            normalised = s.strip().lower()
            if normalised and normalised not in seen:
                seen.add(normalised)
                result.append(normalised)
        return result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_jd_structure(raw: dict) -> JDStructure:
    """
    Validate and parse a raw dict into a ``JDStructure``.

    Parameters
    ----------
    raw:
        Dict as loaded from ``artifacts/jd_structure.json``.

    Returns
    -------
    JDStructure

    Raises
    ------
    pydantic.ValidationError
        If the raw data is structurally invalid.
    """
    return JDStructure.model_validate(raw)


def jd_to_embedding_text(jd: JDStructure) -> str:
    """
    Build a rich natural-language text from a ``JDStructure`` for embedding.

    This text is encoded by the ``EmbeddingEngine`` to produce the JD
    embedding vector used in cosine similarity at ranking time.  The text
    is ordered to place the most discriminative information first (role
    summary, must-haves, key skills).

    Parameters
    ----------
    jd:
        Validated ``JDStructure`` instance.

    Returns
    -------
    str
        Plain-text embedding input, typically 200–500 words.
    """
    parts: list[str] = []

    # Role summary + ideal candidate
    parts.append(jd.role_summary.strip())
    if jd.ideal_candidate_description:
        parts.append(jd.ideal_candidate_description.strip())

    # Hard requirements — highest signal
    if jd.hard_requirements:
        parts.append("Hard requirements: " + "; ".join(jd.hard_requirements))

    # Key skills — ranked, comma-separated
    if jd.key_skills_ranked:
        parts.append("Key skills: " + ", ".join(jd.key_skills_ranked))

    # Soft requirements
    if jd.soft_requirements:
        parts.append("Preferred: " + "; ".join(jd.soft_requirements))

    # Experience
    er = jd.experience_range
    parts.append(
        f"Experience: {er.min_years}–{er.max_years} years "
        f"(sweet spot {er.sweet_spot[0]}–{er.sweet_spot[1]} years)."
    )

    # Culture + shipper / researcher signal
    if jd.cultural_signals:
        parts.append("Culture: " + ", ".join(jd.cultural_signals))
    parts.append(f"Orientation: {jd.shipper_vs_researcher}.")

    # Company type
    parts.append(f"Company type: {jd.company_type_signal}.")

    # Location
    lp = jd.location_preference
    if lp.preferred:
        parts.append("Preferred locations: " + ", ".join(lp.preferred))
    if lp.acceptable:
        parts.append("Acceptable locations: " + ", ".join(lp.acceptable))

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

def _smoke_test() -> None:
    sample = {
        "role_summary": "Senior AI Engineer to build production-grade semantic search at scale.",
        "ideal_candidate_description": (
            "Someone who has shipped ML systems to millions of users, understands "
            "vector databases, and can own ranking pipelines end-to-end."
        ),
        "hard_requirements": [
            "5+ years ML engineering in production",
            "Experience with vector search (Elasticsearch, FAISS, Qdrant)",
            "Strong Python + PyTorch skills",
        ],
        "soft_requirements": [
            "Familiarity with LightGBM or other gradient boosting",
            "Experience with A/B testing ML systems",
        ],
        "explicit_disqualifiers": ["Pure research roles only", "No Python experience"],
        "implicit_disqualifiers": ["Consulting-only background"],
        "key_skills_ranked": [
            "elasticsearch", "python", "pytorch", "faiss", "lightgbm",
        ],
        "company_type_signal": "product",
        "location_preference": {
            "preferred": ["Pune", "Noida"],
            "acceptable": ["Hyderabad", "Bangalore", "Mumbai"],
            "hard_exclude": [],
        },
        "experience_range": {
            "min_years": 4.0,
            "max_years": 12.0,
            "sweet_spot": [5.0, 9.0],
        },
        "cultural_signals": ["ownership", "bias-for-action", "data-driven"],
        "shipper_vs_researcher": "shipper",
    }

    jd = parse_jd_structure(sample)
    assert jd.company_type_signal == "product"
    assert jd.experience_range.sweet_spot == (5.0, 9.0)
    assert "elasticsearch" in jd.key_skills_ranked

    emb_text = jd_to_embedding_text(jd)
    assert "elasticsearch" in emb_text
    assert len(emb_text) > 100

    print("JD embedding text preview:")
    print(emb_text[:300])
    print("…")
    print("✓ core/schemas/jd_structure.py smoke test passed")


if __name__ == "__main__":
    _smoke_test()
