#!/usr/bin/env python3
"""Interactive, local-only Streamlit demonstration of the candidate ranker."""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="MeritWeave", page_icon="🧶", layout="wide", initial_sidebar_state="expanded")

DEFAULT_JD_TEXT = """Senior AI Engineer to build production retrieval, ranking, and matching systems.
We need hands-on Python, embeddings, vector search, evaluation, and product-shipping experience."""


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


@st.cache_data(show_spinner=False)
def load_sample_candidates() -> list[dict[str, Any]]:
    """Load a bundled JSON-array sample when one is supplied with a deployment."""
    path = ROOT / "data" / "sample_candidates.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, list) else []
    except (OSError, json.JSONDecodeError):
        return []


@st.cache_data(show_spinner=False)
def load_sample_jd() -> str:
    try:
        return (ROOT / "data" / "job_description.txt").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return DEFAULT_JD_TEXT


@st.cache_resource(show_spinner=False)
def load_embedding_model():
    """Cache MiniLM across sessions; no LLM or provider is used by the demo."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2", device="cpu")


def _minimal_jd_structure_from_text(jd_text: str) -> dict[str, Any]:
    """Return the extractor-compatible structure used when no Step 1 artifact is bundled."""
    text = jd_text.lower()
    skills = [skill for skill in ("python", "embeddings", "vector search", "retrieval", "ranking", "pytorch", "evaluation") if skill in text]
    return {
        "role_summary": "AI engineering role focused on production matching, retrieval, and ranking.",
        "ideal_candidate_description": "Product-minded ML engineer with production retrieval and evaluation experience.",
        "hard_requirements": skills or ["python", "production ML"], "soft_requirements": [],
        "explicit_disqualifiers": [], "implicit_disqualifiers": [], "key_skills_ranked": skills,
        "company_type_signal": "product", "location_preference": {"preferred": ["pune", "noida"], "acceptable": ["hyderabad", "mumbai", "delhi", "bangalore"], "hard_exclude": []},
        "experience_range": {"min_years": 4, "max_years": 12, "sweet_spot": [5, 9]},
        "cultural_signals": ["shipper mindset"], "shipper_vs_researcher": "shipper",
    }


def demo_rank_candidates(candidates: list[dict[str, Any]], jd_text: str, mmr_enabled: bool = True) -> list[dict[str, Any]]:
    """Rank ≤100 valid candidates with embeddings plus transparent local rule features."""
    from core.embeddings.text_builder import build_work_text
    from core.features.extractor import extract_features
    from core.reasoning.generator import generate_reasoning

    valid = [candidate for candidate in candidates if isinstance(candidate, dict) and isinstance(candidate.get("candidate_id"), str)]
    if not valid:
        return []
    model = load_embedding_model()
    jd_structure = _minimal_jd_structure_from_text(jd_text)
    work_embeddings = np.asarray(model.encode([build_work_text(candidate) for candidate in valid], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False), dtype=np.float32)
    jd_embedding = np.asarray(model.encode(jd_text[:2_000], normalize_embeddings=True, convert_to_numpy=True), dtype=np.float32)
    similarities = work_embeddings @ jd_embedding
    results: list[dict[str, Any]] = []
    for candidate, similarity in zip(valid, similarities, strict=True):
        try:
            features = extract_features(candidate, jd_structure)
        except Exception:
            continue
        availability = float(features.get("availability_composite", 0.5))
        multiplier = 0.3 if features.get("is_ghost", 0) else min(1.1, 0.5 + availability * 0.6)
        evidence = (float(similarity) * 60 + float(features.get("lift_score", 0)) * .05 + float(features.get("cluster_score", 0)) + float(features.get("prod_vocab_hits", 0)) * 1.5 + float(features.get("relevant_assessment_score", 0)) * 10 + availability * 20)
        profile = _mapping(candidate.get("profile"))
        results.append({"candidate_id": candidate["candidate_id"], "score": 0.0 if features.get("is_honeypot", 0) else evidence * multiplier,
                        "title": profile.get("current_title", "Engineer"), "yoe": profile.get("years_of_experience", 0),
                        "company": profile.get("current_company", ""), "location": profile.get("location", ""), "sim_work": float(similarity),
                        "is_honeypot": bool(features.get("is_honeypot", 0)), "features": features, "raw": candidate})
    results.sort(key=lambda item: (-item["score"], item["candidate_id"]))
    if mmr_enabled and len(results) > 1:
        # Lightweight diversity pass over the leading work-embedding pool.
        from rank import mmr_rerank
        index_by_id = {candidate["candidate_id"]: index for index, candidate in enumerate(valid)}
        for result in results:
            result["idx"] = index_by_id[result["candidate_id"]]
        pool_size = min(30, len(results))
        order = mmr_rerank(results[:pool_size], work_embeddings, top_k=min(10, pool_size), lambda_=0.7)
        results = [results[index] for index in order] + results[pool_size:]
    for rank, result in enumerate(results, 1):
        result["rank"] = rank
        result["reasoning"] = generate_reasoning(result["raw"], result["features"], result["sim_work"], rank)
    return results


def _csv_for_download(results: list[dict[str, Any]]) -> str:
    eligible = [result for result in results if not result["is_honeypot"]][:100]
    maximum = max((result["score"] for result in eligible), default=1.0) or 1.0
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["candidate_id", "rank", "score", "reasoning"])
    for rank, result in enumerate(eligible, 1):
        writer.writerow([result["candidate_id"], rank, f"{max(0, result['score']) / maximum:.6f}", result["reasoning"]])
    return buffer.getvalue()


def display_results(results: list[dict[str, Any]], show_top_n: int) -> None:
    if not results:
        st.warning("No valid candidates were available to rank.")
        return
    eligible = [result for result in results if not result["is_honeypot"]]
    metrics = st.columns(4)
    metrics[0].metric("Eligible candidates", len(eligible))
    metrics[1].metric("Honeypots excluded", len(results) - len(eligible))
    metrics[2].metric("Top work similarity", f"{max(result['sim_work'] for result in results):.3f}")
    metrics[3].metric("Top score", f"{eligible[0]['score']:.1f}" if eligible else "—")
    if not eligible:
        st.warning("All candidates appear to be honeypots or invalid records.")
        return
    for result in eligible[:show_top_n]:
        with st.expander(f"#{result['rank']} · {result['title']} — {result['company']} · {result['score']:.1f}", expanded=result["rank"] <= 3):
            left, right = st.columns([2, 1])
            left.write(f"**{result['candidate_id']}** · {result['yoe']} years · {result['location']}")
            left.caption(result["reasoning"])
            right.json({"work_similarity": round(result["sim_work"], 3), "production_signals": result["features"].get("prod_vocab_hits", 0), "skill_lift": round(result["features"].get("lift_score", 0), 1), "cluster_score": round(result["features"].get("cluster_score", 0), 2), "availability": round(result["features"].get("availability_composite", 0), 2)})
    st.download_button("Download demo ranking CSV", _csv_for_download(results), file_name="submission_demo.csv", mime="text/csv")


def main() -> None:
    with st.sidebar:
        st.title("⚙️ Configuration")
        use_sample = st.checkbox("Use bundled sample data", value=True)
        uploaded = None if use_sample else st.file_uploader("Candidates JSON array (max 100)", type=["json"])
        jd_text = load_sample_jd() if use_sample else st.text_area("Job description", value=DEFAULT_JD_TEXT, height=220)
        mmr = st.checkbox("Enable MMR diversity", value=True)
        show_top_n = st.slider("Results to show", 1, 100, 25)
    st.title("🧶 MeritWeave")
    st.caption("Local demo: work-facet embeddings + transparent structured signals. No LLM/API calls are made.")
    candidates = load_sample_candidates() if use_sample else []
    if uploaded is not None:
        try:
            candidates = json.load(uploaded)
            if not isinstance(candidates, list):
                raise ValueError("Expected a JSON array")
        except (json.JSONDecodeError, ValueError) as exc:
            st.error(f"Invalid candidate upload: {exc}")
            return
    if len(candidates) > 100:
        st.warning("Sandbox input is limited to the first 100 candidates.")
        candidates = candidates[:100]
    if not candidates:
        st.info("No bundled sample is present. Upload a JSON array of candidates to run the demo.")
    elif st.button("Rank candidates", type="primary"):
        try:
            with st.spinner("Embedding work history and calculating local feature signals..."):
                st.session_state["results"] = demo_rank_candidates(candidates, jd_text, mmr)
        except Exception as exc:
            st.error(f"Demo ranking failed: {type(exc).__name__}: {exc}")
    if "results" in st.session_state:
        display_results(st.session_state["results"], show_top_n)
    with st.expander("Architecture", expanded=False):
        st.markdown(
            """**Phase 1:** parse JD, build three profile facets, precompute embeddings/features,
score a representative sample with an LLM, then train LightGBM.

**Phase 2:** load local artifacts, hard-exclude honeypots, calculate cosine similarities,
infer with LightGBM, apply availability and diversity reranking, and write grounded explanations.

The sandbox demonstrates the local embedding + feature portion on at most 100 records."""
        )


if __name__ == "__main__":
    main()
