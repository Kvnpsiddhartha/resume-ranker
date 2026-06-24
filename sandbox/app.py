#!/usr/bin/env python3
"""Interactive, local-only Streamlit demonstration of the candidate ranker."""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path
from typing import Any

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="MeritWeave", page_icon="🧶", layout="wide", initial_sidebar_state="expanded")

RUNTIME_ARTIFACTS = (
    "candidate_ids.json", "honeypot_ids.txt", "all_features.pkl", "lgbm_ranker.txt",
    "emb_identity.npy", "emb_work.npy", "emb_skills.npy", "jd_embedding.npy", "jd_skills_embedding.npy",
)

@st.cache_data(show_spinner=False)
def load_sample_candidates() -> list[dict[str, Any]]:
    """Load a bundled JSON-array sample when one is supplied with a deployment."""
    path = ROOT / "data" / "sample_candidates.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def official_runtime_status() -> tuple[bool, list[str]]:
    """Return whether the deployable artifact-backed runtime is available."""
    required = [ROOT / "data" / "sample_candidates.json", *(ROOT / "sandbox" / "sample_artifacts" / name for name in RUNTIME_ARTIFACTS)]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
    return not missing, missing


@st.cache_resource(show_spinner=False)
def load_runtime_artifacts():
    from rank import load_artifacts
    return load_artifacts(ROOT / "sandbox" / "sample_artifacts")


@st.cache_data(show_spinner=False)
def run_official_ranker(mmr_enabled: bool) -> tuple[list[dict[str, Any]], str]:
    """Run the same artifact-backed runtime path used by the submission command."""
    from config.settings import pipeline_cfg
    from core.reasoning.generator import generate_reasoning_batch
    from rank import compute_scores, mmr_rerank

    artifacts = load_runtime_artifacts()
    ranking_cfg = dict(pipeline_cfg["pipeline"]["ranking"])
    ranking_cfg["jd_coverage_threshold"] = -1.0
    results = compute_scores(artifacts, ranking_cfg, min_eligible=1)
    if mmr_enabled and ranking_cfg.get("mmr_enabled", True):
        pool_size = min(int(ranking_cfg.get("mmr_rerank_pool", 200)), len(results))
        order = mmr_rerank(results[:pool_size], artifacts["emb_work"], top_k=min(10, pool_size), lambda_=float(ranking_cfg.get("mmr_lambda", 0.7)))
        results = [results[index] for index in order] + results[pool_size:]
    ranked = results[:100]
    raw_candidates = {candidate["candidate_id"]: candidate for candidate in load_sample_candidates() if isinstance(candidate, dict) and isinstance(candidate.get("candidate_id"), str)}
    sim_work = {result["id"]: float(artifacts["emb_work"][result["idx"]] @ artifacts["jd_emb"]) for result in ranked}
    reasoning = generate_reasoning_batch(raw_candidates, artifacts["feature_lookup"], sim_work, [result["id"] for result in ranked])
    maximum = max(float(result["score"]) for result in ranked) or 1.0
    previous_score = 1.0 + 1e-8
    rows: list[dict[str, Any]] = []
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["candidate_id", "rank", "score", "reasoning"])
    for rank, result in enumerate(ranked, start=1):
        raw_normalized = min(1.0, max(0.0, float(result["score"]) / maximum))
        floor = 1e-8 * (len(ranked) - rank)
        normalized = max(floor, min(raw_normalized, previous_score - 1e-8))
        previous_score = normalized
        text = reasoning.get(result["id"], f"Candidate {result['id']} evaluated using profile and role-alignment signals.")[:500]
        row = {"candidate_id": result["id"], "rank": rank, "score": normalized, "reasoning": text}
        rows.append(row)
        writer.writerow([row["candidate_id"], row["rank"], f"{row['score']:.9f}", row["reasoning"]])
    return rows, buffer.getvalue()


def display_official_results(results: list[dict[str, Any]], show_top_n: int, csv_text: str) -> None:
    st.success(f"Official artifact-backed ranker produced {len(results)} ranked candidates.")
    metrics = st.columns(3)
    metrics[0].metric("Submission rows", len(results))
    metrics[1].metric("Top score", f"{results[0]['score']:.6f}" if results else "n/a")
    metrics[2].metric("Runtime mode", "CPU / no network")
    for result in results[:show_top_n]:
        with st.expander(f"#{result['rank']} · {result['candidate_id']} · {result['score']:.6f}", expanded=result["rank"] <= 3):
            st.caption(result["reasoning"])
    st.download_button("Download official submission CSV", csv_text, file_name="submission.csv", mime="text/csv")


def main() -> None:
    official_ready, missing_runtime_files = official_runtime_status()
    with st.sidebar:
        st.title("⚙️ Configuration")
        st.caption("Artifact-backed sandbox over the bundled sample.")
        mmr = st.checkbox("Enable MMR diversity", value=True)
        show_top_n = st.slider("Results to show", 1, 100, 25)
    st.title("🧶 MeritWeave")
    st.caption("Artifact-backed runtime: sample-local artifacts + LightGBM + vector similarities. No LLM/API calls are made.")
    if not official_ready:
        st.error("Required sandbox runtime files are missing.")
        with st.expander("Missing files"):
            st.write(missing_runtime_files)
        return
    if st.button("Run artifact-backed ranker", type="primary"):
        try:
            with st.spinner("Loading sample artifacts and ranking bundled candidates..."):
                st.session_state["official_results"], st.session_state["official_csv"] = run_official_ranker(mmr)
        except Exception as exc:
            st.error(f"Ranking failed: {type(exc).__name__}: {exc}")
    if "official_results" in st.session_state and "official_csv" in st.session_state:
        display_official_results(st.session_state["official_results"], show_top_n, st.session_state["official_csv"])
    with st.expander("Architecture", expanded=False):
        st.markdown(
            """**Sandbox mode:** loads a compact slice of the same local artifacts used by
`rank.py`, computes vector similarities and LightGBM scores, applies honeypot exclusion
and MMR, then emits a ranked CSV for the bundled sample.

**Phase 1:** parse JD, build three profile facets, precompute embeddings/features,
score a representative sample with an LLM, then train LightGBM.

**Phase 2:** load local artifacts, hard-exclude honeypots, calculate cosine similarities,
infer with LightGBM, apply availability and diversity reranking, and write grounded explanations.
"""
        )


if __name__ == "__main__":
    main()
