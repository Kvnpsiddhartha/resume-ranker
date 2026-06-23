# Redrob Ranker Sandbox

This Streamlit demo ranks at most 100 uploaded candidates using local work-history embeddings and transparent structured features. It makes no LLM or provider API calls.

```bash
pip install -r sandbox/requirements.txt
streamlit run sandbox/app.py
```

Upload a JSON array of candidate objects matching the project schema. A deployment may optionally bundle `data/sample_candidates.json`; without it, the app prompts for an upload.

For a Hugging Face Streamlit Space, include this directory plus the required `core/`, `config/`, and `data/job_description.txt` files. The first embedding-model load may download the MiniLM model unless the Space image has cached it.
