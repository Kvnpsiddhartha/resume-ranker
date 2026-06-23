"""core/schemas — Pydantic v2 data models."""

from core.schemas.candidate import CandidateProfile, CareerEntry, Education, RedrobSignals, Skill, parse_candidate
from core.schemas.jd_structure import ExperienceRange, JDStructure, LocationPreference, jd_to_embedding_text, parse_jd_structure

__all__ = [
    "CandidateProfile",
    "CareerEntry",
    "Education",
    "RedrobSignals",
    "Skill",
    "parse_candidate",
    "ExperienceRange",
    "JDStructure",
    "LocationPreference",
    "jd_to_embedding_text",
    "parse_jd_structure",
]
