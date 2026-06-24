---
title: MeritWeave
emoji: 🧶
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# MeritWeave — Redrob Intelligent Candidate Ranker

> **Redrob Hackathon — Intelligent Candidate Discovery & Ranking Challenge**  
> Two-phase AI pipeline: LightGBM + three-facet embeddings + LLM oracle labels.

The project ranks a 100K candidate pool against a Senior AI Engineer role. Expensive work happens during precomputation; the judging-time ranker uses only local files, CPU inference, and memory-mapped embeddings.

## Quick Start

### Phase 1: Pre-computation

Install dependencies, configure one LLM provider in `.env`, and run the pipeline once.

```bash
pip install -r requirements.txt
cp .env.example .env
bash precompute/run_all.sh --candidates ./data/candidates.jsonl
```

The LLM scoring stage can take several minutes. Featherless and other OpenAI-compatible providers score requests immediately and persist each result; Anthropic may submit/retrieve an asynchronous batch. `--resume` safely skips completed labels, and `--skip-llm` requires an existing score artifact.

For API-free integration testing only, run `bash precompute/run_all.sh --offline-fixture --candidates ./data/candidates.jsonl --artifacts ./artifacts/offline_full`. Its JD and oracle labels are deterministic fixtures and must not be used for a live submission.

### Phase 2: Ranking

This is the command reproduced by judges. It uses no network calls.

```bash
python rank.py --candidates ./data/candidates.jsonl --out ./submission.csv
```

### Validate

```bash
python validate.py submission.csv --artifacts ./artifacts --candidates ./data/candidates.jsonl
```

## Architecture

```text
                         Phase 1 — precomputation

raw JD (.docx or .txt) ──► structured JD ──► JD embeddings ──────┐
                                                                   │
 candidate JSONL ──► faceted texts ──► identity/work/skills ──────┤
       │                                                          │
       ├──► structured features ──► honeypot IDs ─────────────────┤
       └──► stratified sample ──► LLM oracle labels ──► LightGBM ─┤
                                                                   │
                         Phase 2 — offline runtime                ▼

 local artifacts ──► vector similarities + LightGBM + behavior ─► MMR ─► submission.csv
```

### Why two phases?

The contest permits unlimited precomputation but imposes a five-minute, CPU-only, no-network runtime. Parsing the JD, building three facets for the 100K-candidate pool, embedding profiles, and obtaining oracle labels are therefore performed once. The runtime only reads verified artifacts, computes three dot-product similarity vectors, runs LightGBM, excludes honeypots, and writes ranked CSV rows.

## The AI Brain Design

### 1. JD understanding as intent, not a keyword list

Step 1 decomposes the JD into hard requirements, implied disqualifiers, cultural signals, the experience band, and ranked skills. This gives downstream stages an interpretable representation of what the role means rather than merely repeating its vocabulary.

### 2. Candidate understanding as a person, not one concatenated profile

Each candidate has separate identity, work-history, and skills facets. The work facet is intentionally dominant: a candidate can describe an equivalent retrieval system without using fashionable keywords, while a keyword stuffer can list every tool without credible career evidence.

### 3. Availability as a multiplicative signal, not an additive bonus

Behavioral availability changes the value of every other signal. A technically ideal but inactive candidate should not out-rank an equally strong, reachable candidate merely because their skills list is longer. Ghost profiles receive a constrained multiplier rather than an easily offset additive penalty.

## Pre-computation Steps

| Step | Script                                            | Principal output          | Notes                            |
| ---- | ------------------------------------------------- | ------------------------- | -------------------------------- |
| 1    | `step1_parse_jd.py`                               | `jd_structure.json`       | LLM intent decomposition         |
| 2    | `step2_stratified_sample.py`                      | `scoring_sample_ids.json` | AI/adjacent/rest coverage        |
| 3    | `step3_llm_score.py` / `step3b_retrieve_batch.py` | `llm_scores.jsonl`        | Oracle labels, resumable batches |
| 4    | `step4_embed.py`                                  | `emb_*.npy`               | Three normalized MiniLM facets   |
| 5    | `step5_extract_features.py`                       | `all_features.pkl`        | Structured candidate signals     |
| 6    | `step6_train_lgbm.py`                             | `lgbm_ranker.txt`         | Oracle-score regression          |

Steps 4 and 5 run in parallel inside `precompute/run_all.sh`. Before running Phase 2, use:

```bash
python precompute/check_artifacts.py --artifacts ./artifacts
```

## Feature Engineering

| Group                     | Examples                                        | Design choice                               |
| ------------------------- | ----------------------------------------------- | ------------------------------------------- |
| Semantic alignment        | work, identity, skills similarity               | Three facets avoid conflating signals       |
| Experience                | years, target-band distance, tenure             | Penalizes fit gaps without hard filtering   |
| Career quality            | trajectory, consulting-only, product experience | Captures context around titles              |
| Production evidence       | deployment vocabulary, research signals         | Career evidence beats keyword lists         |
| Skill depth               | expert count, duration, clusters                | Duration discounts unsupported claims       |
| Verified platform signals | assessments, GitHub, recruiter response         | Gives independently observed signals weight |
| Education/certifications  | tier, STEM degree, ML certificates              | Small, bounded contribution                 |
| Availability              | activity, notice, open-to-work                  | Applied multiplicatively at runtime         |
| Location                  | preferred city, relocation                      | Uses actual profile logistics               |
| Integrity                 | honeypot flags                                  | Hard exclusion at runtime                   |
| Oracle distillation       | quality, stuffer, shipper features              | Transfers label-review signal to the model  |

### Skill lift weights

Relevant skills receive data-driven lift weights based on `P(skill | AI-title) / P(skill | non-AI)`. This distinguishes a high-signal retrieval tool from a generic keyword without hand-tuning every score.

### LLM oracle distillation

The oracle does not merely provide a score. It captures production evidence, career-description quality, keyword stuffing, and shipper/researcher orientation, which are normalized into model features during training.

### Honeypot detection

Three deterministic rules identify logically implausible profiles: excessive expert claims, advanced/expert skills with zero duration, and current-job tenure greater than elapsed time plus tolerance. These IDs are persisted and hard-excluded during runtime ranking.

## Runtime Performance and Constraints

| Constraint | Requirement | Implementation                                       |
| ---------- | ----------: | ---------------------------------------------------- |
| Runtime    |  ≤5 minutes | Vectorized CPU inference and local artifacts         |
| Memory     |      ≤16 GB | Memory-mapped embedding matrices                     |
| Compute    |    CPU only | Embedding precompute forces CPU; runtime is CPU-only |
| Network    |        none | Runtime has no provider calls and sets offline flags |
| Output     | top 100 CSV | Internal output validation plus wrapper checks       |

Typical runtime stages are artifact loading, three matrix-vector similarities, LightGBM inference, MMR over a small top pool, reasoning generation for 100 candidates, and CSV writing. Actual time depends on the host and artifact filesystem; the code fails loudly if the five-minute guard is exceeded.

## Setup and Configuration

`requirements.txt` contains the runtime and precompute dependencies.

```bash
pip install -r requirements.txt
cp .env.example .env
```

Non-secret knobs live in `config/pipeline_config.yaml`. API keys and provider selection belong only in `.env` or environment variables.

| Provider    | Use                                                                      | Selection              |
| ----------- | ------------------------------------------------------------------------ | ---------------------- |
| Featherless | Recommended high-quality open-weight oracle; immediate resumable scoring | `PROVIDER=featherless` |
| Anthropic   | Native asynchronous batch scoring                                        | `PROVIDER=anthropic`   |
| OpenRouter  | OpenAI-compatible immediate scoring                                      | `PROVIDER=openrouter`  |
| AI/ML API   | OpenAI-compatible immediate scoring                                      | `PROVIDER=aiml`        |

The ranking command does not instantiate or contact any of these providers.

### Featherless model allocation

The default Featherless configuration uses `openai/gpt-oss-120b` for both the one-off JD parse and the 2,000-candidate oracle-label stage. This deliberately prioritizes label quality over precompute cost. The local MiniLM embeddings, feature extraction, LightGBM model, and runtime ranking do not make LLM calls. If credits become constrained, set either `jd_model` or `scoring_model` in `config/pipeline_config.yaml` to `openai/gpt-oss-20b` manually; the pipeline never downgrades models automatically.

Add `FEATHERLESS_API_KEY` to `.env`, then first run a JD parse and `python precompute/step3_llm_score.py --limit 20 --resume` before the complete precompute job. Afterwards, `bash precompute/run_all.sh --resume` detects that the oracle labels are partial and scores the remaining sample rather than training on the smoke-test subset. Featherless calls use OpenAI-compatible chat completions and run two concurrent 120B requests on a four-unit Feather Pro Plus plan (the model costs two units per request). The 2,048-token completion budget leaves room for gpt-oss reasoning and the final JSON response; malformed responses are retried automatically on the next `--resume` run. Immediate-provider results are persisted every 20 labels, so an interruption loses at most one small chunk; the response cache then avoids paying again for any completed call in that chunk. Exact responses are cached locally in `artifacts/llm_cache/`, so rerunning the same model and prompt does not spend additional credits; delete that directory only when you deliberately want fresh labels.

## Demo Sandbox

The Streamlit sandbox demonstrates local work-facet embedding and structured-signal ranking over at most 100 candidates.

```bash
pip install -r sandbox/requirements.txt
streamlit run sandbox/app.py
```

See [sandbox/README.md](sandbox/README.md) for deployment notes. Add a deployed Space URL to `submission_metadata.yaml` before final submission.

## Project Structure

```text
config/                 settings and non-secret pipeline configuration
core/                   providers, schemas, features, embeddings, reasoning, honeypots
precompute/             offline data, embedding, feature, and model stages
artifacts/              generated model inputs/outputs (not all committed)
data/                   JD plus private candidate pool
sandbox/                Streamlit local demonstration
rank.py                 offline Phase 2 entrypoint
validate.py             official-wrapper plus local submission checks
```

## Development Workflow

The codebase is organized by independently testable pipeline stages. Run the stage-level smoke tests or the artifact checker before starting training, and use `scripts/pre_submit_checklist.sh submission.csv` before upload. The workflow is designed to support incremental, resumable precomputation rather than a one-shot command that hides partial failures.

### Operational notes

- Treat `data/candidates.jsonl` as private input data. It is intentionally excluded from version control.
- Step 1 reads the supplied `data/job_description.docx` directly by default; pass `--jd path/to/file.txt` or `--jd path/to/file.docx` to use another source. DOCX sources are converted in memory to semantic Markdown, retaining headings, lists, emphasis, and tables while ignoring visual-only formatting and images. It never creates or overwrites a text conversion.
- Treat `.env` as secret material. Provider credentials are never loaded by `rank.py`.
- Keep the generated JSON/TXT manifests alongside the binary artifacts when handing the project to a reviewer; they describe row order and model-feature compatibility.
- Do not mix artifacts generated from different candidate-pool versions. `check_artifacts.py` and `rank.py` validate ID and shape alignment to catch this early.
- If an LLM batch is pending, rerun the precompute orchestrator with `--resume`; it detects its manifest and retrieves rather than resubmits it.
- The artifact checker expects the contest-sized 100K pool by default. Pass `--expected-candidates 0` only for intentional local fixture tests.
- The sandbox is a demonstration path, not a replacement for the artifact-backed runtime ranker.

### Troubleshooting

| Symptom                               | Likely cause                                    | Action                                                                       |
| ------------------------------------- | ----------------------------------------------- | ---------------------------------------------------------------------------- |
| `Missing required artifacts`          | Precomputation is incomplete or paths differ    | Run `python precompute/check_artifacts.py --artifacts ./artifacts`           |
| LLM batch remains pending             | Provider batch processing is asynchronous       | Run `python precompute/step3b_retrieve_batch.py --out-dir ./artifacts` later |
| Model feature mismatch                | Features/model came from different runs         | Re-run Step 6 against the current artifact set                               |
| Embedding model load fails in Step 4  | MiniLM is not cached and network is unavailable | Pre-download it during precomputation, then rerun                            |
| Sandbox model fails to load           | Hosted demo has no MiniLM cache                 | Allow model download in the demo environment or pre-bake the cache           |
| Validator cannot find official module | Contest validator was not supplied locally      | Add the unmodified `validate_submission.py` to the repository root           |

### Before submission

```bash
python precompute/check_artifacts.py --artifacts ./artifacts
python rank.py --candidates ./data/candidates.jsonl --out ./submission.csv --offline
python validate.py ./submission.csv --artifacts ./artifacts --candidates ./data/candidates.jsonl
bash scripts/pre_submit_checklist.sh ./submission.csv
```

Review the warnings as well as errors. In particular, any honeypot in the output is worth investigating even when it remains below the disqualification threshold.

## AI Tools Declaration

AI assistance was used for architecture discussion, code review, and drafting prompts for the explicit LLM oracle stage. Candidate ranking itself is implemented as local engineering code. Candidate data is sent to an LLM only during the configured, explicit precomputation oracle-scoring stage; `rank.py` makes no LLM or network calls.

## License

MIT
