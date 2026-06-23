"""
core/features/constants.py
===========================
Domain constants derived from analysis of the 100K candidate dataset.

All values here are data-driven (computed as lift ratios, co-occurrence
counts, or manually curated from domain knowledge).  Do not hardcode magic
numbers elsewhere — import from here to keep a single source of truth.

Sections
--------
1. SKILL_LIFTS          — P(skill | AI-titled) / P(skill | non-AI)
2. NEGATIVE_SKILL_SIGNALS — anti-correlated skills
3. Skill cluster sets   — RETRIEVAL_CLUSTER, EMBEDDING_CLUSTER, EVAL_CLUSTER
4. PROD_VOCAB / RESEARCH_VOCAB — production / research indicator words
5. CONSULTING_FIRMS     — background disqualifiers
6. Title sets           — AI_TITLES, ADJACENT_TITLES
7. Location lists       — PREFERRED_CITIES, ACCEPTABLE_CITIES
8. Education maps       — EDU_TIER_SCORE, STEM_FIELDS
9. AI_CERT_BONUS        — certification bonus scores
10. TRAJECTORY_SCORES   — career trajectory scoring
11. LLM feature defaults — default values for candidates not in scoring sample
12. FEATURE_NAMES       — canonical 57-feature list for LightGBM
"""

from __future__ import annotations

# ===========================================================================
# 1. Skill lift scores: P(skill | AI-titled) / P(skill | non-AI)
#    Higher = stronger signal that candidate belongs in an AI role.
# ===========================================================================
SKILL_LIFTS: dict[str, float] = {
    "elasticsearch": 23.2,
    "python": 22.2,
    "opensearch": 21.8,
    "nlp": 20.1,
    "qdrant": 19.4,
    "pytorch": 18.7,
    "transformers": 17.9,
    "faiss": 17.2,
    "weaviate": 16.8,
    "milvus": 16.5,
    "pinecone": 16.1,
    "sentence transformers": 15.9,
    "bert": 15.4,
    "hugging face": 14.8,
    "vector search": 14.2,
    "semantic search": 13.7,
    "information retrieval": 13.1,
    "learning to rank": 12.6,
    "lightgbm": 12.0,
    "xgboost": 11.3,
    "fine-tuning": 10.8,
    "rag": 10.2,
    "embeddings": 9.7,
    "ndcg": 9.1,
    "a/b testing": 8.4,
    "tensorflow": 7.8,
    "scikit-learn": 7.2,
    "spark": 6.6,
    "kafka": 6.1,
    "redis": 5.5,
    "docker": 4.9,
    "kubernetes": 4.3,
    "aws": 3.8,
    "gcp": 3.4,
    "sql": 3.0,
}

# ===========================================================================
# 2. Negative signals: skills that anti-correlate with ideal candidate.
#    Penalise candidates whose primary background is in these domains.
# ===========================================================================
NEGATIVE_SKILL_SIGNALS: dict[str, float] = {
    "yolo": -5.0,              # Computer-vision detection model (OOD for ranking)
    "computer vision": -3.0,
    "image recognition": -3.0,
    "speech recognition": -3.0,
    "robotics": -4.0,
    "sap": -6.0,               # Enterprise ERP (strongly non-AI)
    "salesforce": -5.0,        # CRM specialist
    "tableau": -2.0,           # BI / dashboarding
    "power bi": -2.0,          # BI / dashboarding
    "microsoft excel": -4.0,   # Data analyst tool (non-engineering)
    "digital marketing": -8.0, # Marketing domain
    "seo": -7.0,               # Marketing domain
    "social media": -8.0,      # Marketing domain
}

# ===========================================================================
# 3. Skill cluster sets (advanced + expert only)
#    Used for cluster_score computation in feature extractor.
# ===========================================================================

#: Core retrieval / vector-search technologies
RETRIEVAL_CLUSTER: frozenset[str] = frozenset({
    "elasticsearch", "opensearch", "faiss", "qdrant", "weaviate",
    "milvus", "pinecone", "bm25", "pgvector", "vector search",
    "semantic search", "information retrieval",
})

#: Embedding model and deep-learning ecosystem
EMBEDDING_CLUSTER: frozenset[str] = frozenset({
    "python", "pytorch", "tensorflow", "sentence transformers",
    "bert", "transformers", "hugging face", "embeddings", "fine-tuning",
})

#: Evaluation, ranking and experimentation
EVAL_CLUSTER: frozenset[str] = frozenset({
    "ndcg", "mrr", "a/b testing", "learning to rank",
    "lightgbm", "xgboost", "ranking", "offline evaluation",
})

# ===========================================================================
# 4. Production and research vocabulary
#    Matched against career description text (lowercased) to compute
#    prod_vocab_hits / research_hits feature signals.
# ===========================================================================

#: Words strongly associated with real production ML deployments
PROD_VOCAB: list[str] = [
    "deployed", "production", "million", "scale", "latency", "throughput",
    "a/b test", "online experiment", "offline evaluation", "ndcg", "mrr",
    "retrieval quality", "embedding drift", "index", "serving", "inference",
    "real users", "vector store", "recall", "precision", "ranking pipeline",
    "feature store", "model serving", "fine-tuned", "learning-to-rank",
    "hybrid search", "semantic search", "cosine similarity", "ann",
    "billion", "warehouse", "stream", "distributed",
]

#: Words associated with a research/academic background
RESEARCH_VOCAB: list[str] = [
    "arxiv", "paper", "dataset curation", "benchmark",
    "research lab", "publication", "citation",
]

# ===========================================================================
# 5. Consulting firms — background disqualifier
#    Candidates whose entire career is at these firms score lower;
#    a recent stint (is_consulting_only) is penalised more severely.
# ===========================================================================
CONSULTING_FIRMS: frozenset[str] = frozenset({
    "tcs", "tata consultancy", "infosys", "wipro", "accenture",
    "cognizant", "capgemini", "hcl", "tech mahindra", "mphasis",
    "hexaware", "mindtree", "l&t infotech", "ltimindtree",
})

# ===========================================================================
# 6. Title sets (exact match, lowercased)
# ===========================================================================

#: Titles that directly indicate an AI/ML background
AI_TITLES: frozenset[str] = frozenset({
    "ml engineer", "ai engineer", "senior ai engineer", "lead ai engineer",
    "data scientist", "senior data scientist", "applied ml engineer",
    "nlp engineer", "machine learning engineer",
    "senior machine learning engineer", "staff machine learning engineer",
    "ai specialist", "ai research engineer",
    "senior software engineer (ml)", "junior ml engineer", "senior nlp engineer",
})

#: Software engineering titles adjacent to AI/ML (lower prior probability)
ADJACENT_TITLES: frozenset[str] = frozenset({
    "software engineer", "backend engineer", "data engineer",
    "devops engineer", "cloud engineer", "site reliability engineer",
    "platform engineer",
})

# ===========================================================================
# 7. Location preferences (all lowercased for case-insensitive matching)
# ===========================================================================

#: JD-preferred city locations (highest location_score)
PREFERRED_CITIES: list[str] = ["pune", "noida"]

#: Tier-1 cities acceptable as working locations
ACCEPTABLE_CITIES: list[str] = [
    "hyderabad", "mumbai", "delhi", "bangalore", "bengaluru", "chennai",
    "gurgaon", "gurugram", "kolkata",
]

# ===========================================================================
# 8. Education tier → score mapping
#    Derived from NIRF / QS rankings for Indian institutions.
# ===========================================================================

#: Maps education tier string to integer score for best_edu_tier feature
EDU_TIER_SCORE: dict[str, int] = {
    "tier_1": 5,    # IIT, IISc, BITS Pilani, top-10 NITs
    "tier_2": 4,    # Remaining NITs, IIIT-H, top private (VIT, Manipal)
    "tier_3": 3,    # Other decent private/state universities
    "tier_4": 2,    # Average institutions
    "tier_5": 1,    # Below-average institutions
    "unknown": 2,   # Neutral score for unrecognised institutions
}

#: Fields of study that count toward has_cs_degree feature
STEM_FIELDS: frozenset[str] = frozenset({
    "computer science", "information technology", "software engineering",
    "electronics", "mathematics", "statistics", "data science", "physics",
    "artificial intelligence", "machine learning",
})

# ===========================================================================
# 9. Certification bonus scores
#    Added to cert_bonus feature; normalised to [0, 10] scale.
# ===========================================================================
AI_CERT_BONUS: dict[str, int] = {
    "google cloud professional machine learning engineer": 8,
    "aws certified machine learning specialty": 8,
    "deep learning specialization": 6,
    "nlp specialization": 7,
    "tensorflow developer certificate": 5,
    "databricks certified machine learning professional": 7,
    "pytorch developer certification": 5,
}

# ===========================================================================
# 10. Career trajectory scoring
#     Assigned after analysing job title progression over time.
# ===========================================================================
TRAJECTORY_SCORES: dict[str, int] = {
    "ascending": 2,    # Regular promotions / increasing seniority
    "lateral": 1,      # Same level across companies (horizontal move)
    "descending": -1,  # Decreasing seniority (red flag)
    "mixed": 0,        # No clear trend
}

# ===========================================================================
# 11. LLM feature defaults
#     Applied to candidates NOT in the ~2000-candidate scoring sample.
#     Chosen to be neutral/conservative — no penalty, no boost.
# ===========================================================================
LLM_FEATURE_DEFAULTS: dict[str, float] = {
    "llm_career_desc_quality": 3.0,   # Mid-point on 1–5 scale
    "llm_is_keyword_stuffer": 0.0,    # Assume not a stuffer
    "llm_is_researcher": 0.0,         # Assume not pure researcher
    "llm_prod_signals_count": 0.0,    # No production signals confirmed
    "llm_disqualifier_hit": 0.0,      # No disqualifier confirmed
}

# ===========================================================================
# 12. Canonical feature list (57 features)
#     Must exactly match model.feature_name() from the trained LightGBM model.
#     Order matters — do not reorder without retraining.
# ===========================================================================
FEATURE_NAMES: list[str] = [
    # Semantic (injected at rank time from embedding matrices)
    "sim_identity", "sim_work", "sim_skills",
    # Experience
    "yoe", "yoe_distance",
    # Career quality
    "max_tenure_months", "avg_tenure_months", "num_jobs", "total_career_months",
    "title_chaser_flag", "is_consulting_only", "recent_consulting",
    "has_product_experience", "career_trajectory",
    # Production signals
    "prod_vocab_hits", "research_hits", "is_researcher_signal",
    # Skill depth
    "total_skills", "expert_count", "advanced_plus_count", "avg_skill_duration",
    "lift_score", "skill_corroboration", "cluster_score",
    "retrieval_cluster_hits", "embedding_cluster_hits", "eval_cluster_hits",
    # Platform-verified
    "relevant_assessment_score", "has_relevant_assessment",
    # Education
    "best_edu_tier", "has_cs_degree",
    # Certifications
    "cert_bonus",
    # Behavioral
    "days_inactive", "response_rate", "notice_days", "github_score", "has_github",
    "open_to_work", "availability_composite", "interview_completion",
    "offer_acceptance", "saved_by_recruiters_30d", "profile_complete",
    "is_ghost", "signal_incoherence",
    # Location
    "in_preferred_city", "in_acceptable_country", "willing_to_relocate", "location_score",
    # Honeypot
    "expert_overload", "zero_expert_skills", "impossible_tenure", "is_honeypot",
    # LLM-distilled
    "llm_career_desc_quality", "llm_is_keyword_stuffer",
    "llm_is_researcher", "llm_prod_signals_count", "llm_disqualifier_hit",
]

assert len(FEATURE_NAMES) == 58, (
    f"FEATURE_NAMES must have exactly 58 entries; got {len(FEATURE_NAMES)}"
)

# Runtime contract: LLM-derived fields are available only for the scored
# training sample, not the entire 100K candidate pool. They remain useful
# audit fields in llm_scores.jsonl, but must not enter the served model.
MODEL_FEATURE_NAMES: list[str] = [name for name in FEATURE_NAMES if not name.startswith("llm_")]
assert len(MODEL_FEATURE_NAMES) == 53


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

def _smoke_test() -> None:
    print(f"SKILL_LIFTS            : {len(SKILL_LIFTS)} entries")
    print(f"NEGATIVE_SKILL_SIGNALS : {len(NEGATIVE_SKILL_SIGNALS)} entries")
    print(f"RETRIEVAL_CLUSTER      : {len(RETRIEVAL_CLUSTER)} entries")
    print(f"EMBEDDING_CLUSTER      : {len(EMBEDDING_CLUSTER)} entries")
    print(f"EVAL_CLUSTER           : {len(EVAL_CLUSTER)} entries")
    print(f"PROD_VOCAB             : {len(PROD_VOCAB)} words")
    print(f"RESEARCH_VOCAB         : {len(RESEARCH_VOCAB)} words")
    print(f"CONSULTING_FIRMS       : {len(CONSULTING_FIRMS)} firms")
    print(f"AI_TITLES              : {len(AI_TITLES)} titles")
    print(f"ADJACENT_TITLES        : {len(ADJACENT_TITLES)} titles")
    print(f"FEATURE_NAMES          : {len(FEATURE_NAMES)} features")
    assert len(SKILL_LIFTS) >= 30, "Expected ≥30 skill lifts"
    assert "elasticsearch" in SKILL_LIFTS
    assert "python" in SKILL_LIFTS
    assert "elasticsearch" in RETRIEVAL_CLUSTER
    assert "pytorch" in EMBEDDING_CLUSTER
    assert "ndcg" in EVAL_CLUSTER
    assert len(FEATURE_NAMES) == 58
    print("✓ core/features/constants.py smoke test passed")


if __name__ == "__main__":
    _smoke_test()
