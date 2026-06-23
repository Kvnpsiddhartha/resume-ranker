"""
core/schemas/candidate.py
==========================
Pydantic v2 models for candidate profiles sourced from candidates.jsonl.

All models use ``ConfigDict(strict=False)`` so that raw JSON data with minor
type mismatches (e.g. int instead of float) is coerced gracefully rather than
rejected.  Validation errors are still raised for structurally invalid data.

Public API
----------
    from core.schemas.candidate import CandidateProfile, parse_candidate

    profile = parse_candidate(raw_dict)
"""

from __future__ import annotations

from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, field_validator


# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------

class Skill(BaseModel):
    """A single skill entry on the candidate's profile."""

    model_config = ConfigDict(strict=False)

    name: str
    proficiency: Literal["beginner", "intermediate", "advanced", "expert"]
    endorsements: int = 0
    duration_months: int = 0

    @field_validator("name")
    @classmethod
    def _normalise_name(cls, v: str) -> str:
        return v.strip().lower()


class CareerEntry(BaseModel):
    """A single position in the candidate's work history."""

    model_config = ConfigDict(strict=False)

    company: str
    title: str
    start_date: date
    end_date: Optional[date] = None
    duration_months: int
    is_current: bool
    industry: str
    company_size: str
    description: str

    @field_validator("duration_months")
    @classmethod
    def _non_negative_duration(cls, v: int) -> int:
        return max(0, v)


class Education(BaseModel):
    """A single education entry."""

    model_config = ConfigDict(strict=False)

    institution: str
    degree: str
    field_of_study: str
    start_year: int
    end_year: int
    grade: Optional[str] = None
    # tier_1 | tier_2 | tier_3 | tier_4 | tier_5 | unknown
    tier: Optional[str] = None

    @field_validator("field_of_study")
    @classmethod
    def _normalise_field(cls, v: str) -> str:
        return v.strip().lower()


class RedrobSignals(BaseModel):
    """
    Platform-specific engagement signals from Redrob.

    All numeric signals that carry a sentinel value of ``-1`` (e.g.
    ``github_activity_score``, ``offer_acceptance_rate``) are preserved as-is;
    feature extractors must handle them explicitly.
    """

    model_config = ConfigDict(strict=False)

    profile_completeness_score: float
    signup_date: date
    last_active_date: date
    open_to_work_flag: bool
    profile_views_received_30d: int
    applications_submitted_30d: int
    recruiter_response_rate: float
    avg_response_time_hours: float
    skill_assessment_scores: dict[str, float]
    connection_count: int
    endorsements_received: int
    notice_period_days: int
    expected_salary_range_inr_lpa: dict[str, float]   # {"min": …, "max": …}
    preferred_work_mode: str
    willing_to_relocate: bool
    github_activity_score: float    # -1 if no GitHub
    search_appearance_30d: int
    saved_by_recruiters_30d: int
    interview_completion_rate: float
    offer_acceptance_rate: float    # -1 if no offers
    verified_email: bool
    verified_phone: bool
    linkedin_connected: bool

    @field_validator("recruiter_response_rate", "interview_completion_rate")
    @classmethod
    def _clamp_rate(cls, v: float) -> float:
        """Rates are [0, 1]; clamp to guard against data quirks."""
        return max(0.0, min(1.0, v))

    @field_validator("profile_completeness_score")
    @classmethod
    def _clamp_profile_completeness(cls, v: float) -> float:
        """The source schema documents completeness as a percentage, [0, 100]."""
        return max(0.0, min(100.0, v))


# ---------------------------------------------------------------------------
# Top-level candidate model
# ---------------------------------------------------------------------------

class CandidateProfile(BaseModel):
    """
    Full candidate profile as parsed from ``candidates.jsonl``.

    Attributes
    ----------
    candidate_id:
        Unique identifier in the form ``CAND_XXXXXXX``.
    profile:
        Dict of anonymised profile fields:
        ``anonymized_name``, ``headline``, ``summary``, ``location``,
        ``country``, ``years_of_experience``, ``current_title``,
        ``current_company``, ``current_company_size``, ``current_industry``.
    career_history:
        Ordered list of positions (most-recent first is not enforced here;
        feature extractor must sort if needed).
    education:
        Education entries; may be empty.
    skills:
        Skill entries; may be empty.
    certifications:
        Raw dicts (provider, name, issued_date, expiry_date, …).
    languages:
        Raw dicts (language, proficiency).
    redrob_signals:
        Platform engagement signals.
    """

    model_config = ConfigDict(strict=False)

    candidate_id: str
    profile: dict
    career_history: list[CareerEntry]
    education: list[Education] = []
    skills: list[Skill] = []
    certifications: list[dict] = []
    languages: list[dict] = []
    redrob_signals: RedrobSignals

    @field_validator("candidate_id")
    @classmethod
    def _validate_id_format(cls, v: str) -> str:
        if not v.startswith("CAND_"):
            raise ValueError(
                f"candidate_id must start with 'CAND_'; got {v!r}"
            )
        return v

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------

    @property
    def advanced_expert_skills(self) -> list[Skill]:
        """Skills at advanced or expert proficiency level."""
        return [s for s in self.skills if s.proficiency in ("advanced", "expert")]

    @property
    def expert_skills(self) -> list[Skill]:
        """Skills at expert proficiency level only."""
        return [s for s in self.skills if s.proficiency == "expert"]

    @property
    def current_role(self) -> CareerEntry | None:
        """Most-recent career entry marked as current, or ``None``."""
        for entry in self.career_history:
            if entry.is_current:
                return entry
        return None


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def parse_candidate(raw: dict) -> CandidateProfile:
    """
    Validate and parse a raw candidate dict into a ``CandidateProfile``.

    Parameters
    ----------
    raw:
        Raw dict as loaded from ``candidates.jsonl``.

    Returns
    -------
    CandidateProfile

    Raises
    ------
    pydantic.ValidationError
        If the raw data is structurally invalid.
    """
    return CandidateProfile.model_validate(raw)


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

def _smoke_test() -> None:
    import json
    from datetime import date as _date

    sample = {
        "candidate_id": "CAND_0000001",
        "profile": {
            "anonymized_name": "Candidate A",
            "headline": "Senior ML Engineer",
            "summary": "10 years in production ML systems.",
            "location": "Hyderabad",
            "country": "India",
            "years_of_experience": 10,
            "current_title": "ML Engineer",
            "current_company": "TechCorp",
            "current_company_size": "1001-5000",
            "current_industry": "Technology",
        },
        "career_history": [
            {
                "company": "TechCorp",
                "title": "ML Engineer",
                "start_date": "2020-01-01",
                "end_date": None,
                "duration_months": 60,
                "is_current": True,
                "industry": "Technology",
                "company_size": "1001-5000",
                "description": "Built and deployed ranking models serving 10M users.",
            }
        ],
        "education": [
            {
                "institution": "IIT Hyderabad",
                "degree": "B.Tech",
                "field_of_study": "Computer Science",
                "start_year": 2010,
                "end_year": 2014,
                "grade": "8.5/10",
                "tier": "tier_1",
            }
        ],
        "skills": [
            {"name": "Python", "proficiency": "expert", "endorsements": 42, "duration_months": 60},
            {"name": "PyTorch", "proficiency": "advanced", "endorsements": 15, "duration_months": 36},
        ],
        "certifications": [],
        "languages": [{"language": "English", "proficiency": "native"}],
        "redrob_signals": {
            "profile_completeness_score": 92.0,
            "signup_date": "2023-01-15",
            "last_active_date": "2024-11-01",
            "open_to_work_flag": True,
            "profile_views_received_30d": 120,
            "applications_submitted_30d": 5,
            "recruiter_response_rate": 0.80,
            "avg_response_time_hours": 4.5,
            "skill_assessment_scores": {"python": 95.0, "ml_fundamentals": 88.0},
            "connection_count": 350,
            "endorsements_received": 60,
            "notice_period_days": 30,
            "expected_salary_range_inr_lpa": {"min": 30.0, "max": 50.0},
            "preferred_work_mode": "hybrid",
            "willing_to_relocate": True,
            "github_activity_score": 82.0,
            "search_appearance_30d": 200,
            "saved_by_recruiters_30d": 8,
            "interview_completion_rate": 0.90,
            "offer_acceptance_rate": 0.75,
            "verified_email": True,
            "verified_phone": True,
            "linkedin_connected": True,
        },
    }

    profile = parse_candidate(sample)
    assert profile.candidate_id == "CAND_0000001"
    assert len(profile.skills) == 2
    assert len(profile.advanced_expert_skills) == 2
    assert profile.current_role is not None
    assert profile.redrob_signals.profile_completeness_score == 92.0
    print(f"candidate_id           = {profile.candidate_id}")
    print(f"advanced+expert skills = {[s.name for s in profile.advanced_expert_skills]}")
    print(f"current_role.title     = {profile.current_role.title!r}")
    print("✓ core/schemas/candidate.py smoke test passed")


if __name__ == "__main__":
    _smoke_test()
