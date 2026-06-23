"""precompute — Offline preprocessing scripts for redrob-ranker.

Scripts in this package are run once before ranking to produce artefacts
that are loaded at runtime by ``rank.py``.

Execution order
---------------
1. ``step1_parse_jd.py``   — LLM decomposition of the job description
2. ``step2_stratified_sample.py`` — Build a stratified candidate sample
3. ``step3_llm_score.py``  — LLM scoring of the sample
4. ``step4_embed.py``      — Embed JD + candidates
5. ``step5_extract_features.py`` — Feature extraction
6. ``step6_train_lgbm.py`` — Train the LightGBM ranking model
"""
"""Offline precomputation stages and pipeline validation helpers."""
