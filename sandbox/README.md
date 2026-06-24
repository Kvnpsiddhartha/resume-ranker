# Redrob Ranker Sandbox

This Streamlit demo ranks a small bundled candidate sample using a compact slice of the same local artifacts used by the full `rank.py` runtime: precomputed embeddings/features plus the LightGBM model. It makes no LLM or provider API calls.

```bash
pip install -r sandbox/requirements.txt
streamlit run sandbox/app.py
```

The deployed app bundles `data/sample_candidates.json` and `sandbox/sample_artifacts/` so organizers can run an artifact-backed sanity check without shipping the private 100K candidate pool.

For a Hugging Face Streamlit Space, include this directory plus the required `core/`, `config/`, `rank.py`, `data/job_description.txt`, and `data/sample_candidates.json` files. Runtime stays offline because embeddings and features are precomputed in `sandbox/sample_artifacts/`.
