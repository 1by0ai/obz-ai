#!/usr/bin/env bash
# Zero-shot baseline of an untrained model on the full FinBen test sets (optional S3 copy: scripts/upload.sh).
# Usage: scripts/baseline.sh <hf_model_id> <name>   e.g. meta-llama/Meta-Llama-3-8B llama3-8b-base
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/workspace.sh"
cd "$(dirname "$0")/.."
OUT="$FTFB_OUTPUT_ROOT/baseline/$2"
mkdir -p "$OUT"
echo "== $(date -Is) baseline $1 -> $OUT"
scripts/eval.sh "$1" "$OUT" 2>&1 | tee "$OUT/eval.log"
scripts/env_snapshot.sh "$OUT"
scripts/upload.sh "$OUT" "baseline/$2"
echo "== $(date -Is) done"
