#!/usr/bin/env bash
# Read-only pre-submission gate. It reports failures without modifying artifacts.
set -u -o pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT_DIR"
PYTHON_BIN="${PYTHON_BIN:-python3}"; CSV="${1:-submission.csv}"; PASS=0; FAIL=0
pass() { printf '  ✓ %s\n' "$1"; PASS=$((PASS + 1)); }
fail() { printf '  ✗ %s\n' "$1"; FAIL=$((FAIL + 1)); }
check() { local text="$1"; shift; if "$@" >/dev/null 2>&1; then pass "$text"; else fail "$text"; fi; }
echo "Redrob pre-submission checklist: $CSV"
check "Submission file exists" test -f "$CSV"
check "Submission passes comprehensive validator" "$PYTHON_BIN" validate.py "$CSV"
check "Artifacts pass integrity checker" "$PYTHON_BIN" precompute/check_artifacts.py --artifacts artifacts
check "Runtime smoke test passes" "$PYTHON_BIN" rank.py --smoke-test
check "README exists" test -f README.md
check "Metadata exists" test -f submission_metadata.yaml
check "Requirements exists" test -f requirements.txt
printf 'Passed: %d | Failed: %d\n' "$PASS" "$FAIL"
[[ "$FAIL" -eq 0 ]]
