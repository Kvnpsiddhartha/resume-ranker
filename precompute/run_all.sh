#!/usr/bin/env bash
# Redrob Ranker — dependency-aware, resumable precompute orchestration.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
CANDIDATES="${CANDIDATES:-./data/candidates.jsonl}"
ARTIFACTS="${ARTIFACTS:-./artifacts}"
JD_FILE="${JD_FILE:-./data/job_description.docx}"
SKIP_LLM=false
RESUME=false
OFFLINE_FIXTURE=false

usage() {
  cat <<'EOF'
Usage: bash precompute/run_all.sh [options]

Options:
  --candidates PATH  Candidate JSONL or JSONL.GZ input (default: data/candidates.jsonl)
  --artifacts PATH   Artifact output directory (default: artifacts)
  --jd PATH          Job description source (.txt or .docx; default: data/job_description.docx)
  --skip-llm         Require existing llm_scores.jsonl; do not submit/retrieve LLM work
  --resume           Skip only fully completed steps
  --offline-fixture  Use deterministic test-only JD/oracle fixtures; no LLM API calls
  -h, --help         Show this help
EOF
}

info() { printf '[INFO] %s\n' "$*"; }
warn() { printf '[WARN] %s\n' "$*" >&2; }
die() { printf '[ERROR] %s\n' "$*" >&2; exit 1; }
require_files() { local path; for path in "$@"; do [[ -s "$path" ]] || return 1; done; }
scores_complete() {
  local sample_ids="$ARTIFACTS/scoring_sample_ids.json"
  local scores="$ARTIFACTS/llm_scores.jsonl"
  [[ -s "$sample_ids" && -s "$scores" ]] || return 1
  "$PYTHON_BIN" - "$sample_ids" "$scores" <<'PY'
import json
import sys

sample_path, scores_path = sys.argv[1:]
try:
    with open(sample_path, encoding="utf-8") as source:
        expected = {str(candidate_id) for candidate_id in json.load(source)}
    actual = set()
    with open(scores_path, encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            candidate_id = record.get("candidate_id")
            if candidate_id is not None and not record.get("parse_error", False):
                actual.add(str(candidate_id))
except (OSError, ValueError, json.JSONDecodeError):
    raise SystemExit(1)
raise SystemExit(0 if expected and expected.issubset(actual) else 1)
PY
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --candidates) [[ $# -ge 2 ]] || die "--candidates requires a path"; CANDIDATES="$2"; shift 2 ;;
    --artifacts) [[ $# -ge 2 ]] || die "--artifacts requires a path"; ARTIFACTS="$2"; shift 2 ;;
    --jd) [[ $# -ge 2 ]] || die "--jd requires a path"; JD_FILE="$2"; shift 2 ;;
    --skip-llm) SKIP_LLM=true; shift ;;
    --resume) RESUME=true; shift ;;
    --offline-fixture) OFFLINE_FIXTURE=true; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; die "Unknown argument: $1" ;;
  esac
done

command -v "$PYTHON_BIN" >/dev/null 2>&1 || die "Python executable not found: $PYTHON_BIN"
"$PYTHON_BIN" -c 'import lightgbm, sentence_transformers, numpy, loguru, tqdm' >/dev/null 2>&1 || die "Dependencies missing. Install requirements.txt first."
[[ -f "$CANDIDATES" ]] || die "Candidates file not found: $CANDIDATES"
[[ -f "$JD_FILE" ]] || die "Job description not found: $JD_FILE"
[[ -f ".env" ]] || warn ".env not found; using environment variables only"
mkdir -p "$ARTIFACTS"

run_step() { info "$1"; shift; "$@"; }
skip_if_complete() {
  [[ "$RESUME" == true ]] || return 1
  if require_files "$@"; then info "Skipping completed step (--resume)"; return 0; fi
  return 1
}

if ! skip_if_complete "$ARTIFACTS/jd_structure.json" "$ARTIFACTS/jd_embedding_text.txt" "$ARTIFACTS/jd_skills_embedding_text.txt"; then
  if [[ "$OFFLINE_FIXTURE" == true ]]; then
    run_step "Step 1: writing mock JD fixture" "$PYTHON_BIN" precompute/step1_parse_jd.py --mock --out-dir "$ARTIFACTS"
  else
    run_step "Step 1: parsing job description" "$PYTHON_BIN" precompute/step1_parse_jd.py --jd "$JD_FILE" --out-dir "$ARTIFACTS"
  fi
fi
require_files "$ARTIFACTS/jd_structure.json" "$ARTIFACTS/jd_embedding_text.txt" "$ARTIFACTS/jd_skills_embedding_text.txt" || die "Step 1 artifacts missing"

if ! skip_if_complete "$ARTIFACTS/scoring_sample_ids.json"; then
  run_step "Step 2: stratified sampling" "$PYTHON_BIN" precompute/step2_stratified_sample.py --candidates "$CANDIDATES" --out-dir "$ARTIFACTS"
fi
require_files "$ARTIFACTS/scoring_sample_ids.json" || die "Step 2 artifact missing"

if [[ "$SKIP_LLM" == true ]]; then
  scores_complete || die "--skip-llm requires complete labels for every sampled candidate"
  info "Skipping LLM scoring by request"
elif ! { [[ "$RESUME" == true ]] && scores_complete; }; then
  if [[ -f "$ARTIFACTS/batch_ids.json" || -f "$ARTIFACTS/batch_id.txt" ]]; then
    info "Found existing LLM batch manifest; retrieving rather than submitting duplicates"
  else
    if [[ "$OFFLINE_FIXTURE" == true ]]; then
      run_step "Step 3: writing mock oracle labels" "$PYTHON_BIN" precompute/step3_llm_score.py --mock --candidates "$CANDIDATES" --sample-ids "$ARTIFACTS/scoring_sample_ids.json" --jd-structure "$ARTIFACTS/jd_structure.json" --out-dir "$ARTIFACTS" --resume
    else
      run_step "Step 3: submitting LLM oracle scoring" "$PYTHON_BIN" precompute/step3_llm_score.py --candidates "$CANDIDATES" --sample-ids "$ARTIFACTS/scoring_sample_ids.json" --jd-structure "$ARTIFACTS/jd_structure.json" --out-dir "$ARTIFACTS" --resume
    fi
  fi
  if [[ -f "$ARTIFACTS/batch_ids.json" || -f "$ARTIFACTS/batch_id.txt" ]]; then
    run_step "Step 3b: retrieving LLM batch results" "$PYTHON_BIN" precompute/step3b_retrieve_batch.py --out-dir "$ARTIFACTS"
  fi
fi
scores_complete || die "Step 3 labels are missing or incomplete"

PIDS=()
if ! skip_if_complete "$ARTIFACTS/emb_identity.npy" "$ARTIFACTS/emb_work.npy" "$ARTIFACTS/emb_skills.npy" "$ARTIFACTS/jd_embedding.npy" "$ARTIFACTS/jd_skills_embedding.npy" "$ARTIFACTS/candidate_ids.json"; then
  info "Launching Step 4 embeddings in background"
  "$PYTHON_BIN" precompute/step4_embed.py --candidates "$CANDIDATES" --out-dir "$ARTIFACTS" >"$ARTIFACTS/step4.log" 2>&1 & PIDS+=("$!")
fi
if ! skip_if_complete "$ARTIFACTS/all_features.pkl" "$ARTIFACTS/honeypot_ids.txt"; then
  info "Launching Step 5 feature extraction in background"
  "$PYTHON_BIN" precompute/step5_extract_features.py --candidates "$CANDIDATES" --jd-structure "$ARTIFACTS/jd_structure.json" --out-dir "$ARTIFACTS" >"$ARTIFACTS/step5.log" 2>&1 & PIDS+=("$!")
fi
for pid in "${PIDS[@]}"; do wait "$pid" || die "Parallel step failed; inspect $ARTIFACTS/step4.log and $ARTIFACTS/step5.log"; done
require_files "$ARTIFACTS/emb_work.npy" "$ARTIFACTS/all_features.pkl" "$ARTIFACTS/honeypot_ids.txt" || die "Steps 4/5 artifacts missing"

if ! skip_if_complete "$ARTIFACTS/lgbm_ranker.txt" "$ARTIFACTS/training_report.json" "$ARTIFACTS/feature_importance.json"; then
  run_step "Step 6: training LightGBM" "$PYTHON_BIN" precompute/step6_train_lgbm.py --artifacts "$ARTIFACTS"
fi
require_files "$ARTIFACTS/lgbm_ranker.txt" || die "Step 6 artifact missing"

run_step "Validating final artifacts" "$PYTHON_BIN" precompute/check_artifacts.py --artifacts "$ARTIFACTS"
info "Precompute complete. Next: $PYTHON_BIN rank.py --candidates $CANDIDATES"
