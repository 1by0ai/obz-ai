#!/usr/bin/env bash
# Evaluate a model on all visible GPUs (one vLLM process per GPU), then merge + score.
# Usage: scripts/eval.sh <model_id_or_dir> <out_dir> [extra evaluate.py args, e.g. --lora DIR --limit 50]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/workspace.sh"
cd "$(dirname "$0")/.."
MODEL="$1"; OUT="$2"; shift 2
NGPU=$(nvidia-smi -L | wc -l)
mkdir -p "$OUT"
pids=()
for i in $(seq 0 $((NGPU-1))); do
  CUDA_VISIBLE_DEVICES=$i python -m ftfb.evaluate --model "$MODEL" --out "$OUT" \
    --shard $i --num-shards $NGPU "$@" > "$OUT/gen_shard$i.log" 2>&1 &
  pids+=($!)
done
fail=0; for p in "${pids[@]}"; do wait $p || fail=1; done
[ $fail -eq 0 ] || { echo "a generation shard failed; see $OUT/gen_shard*.log"; tail -30 "$OUT"/gen_shard*.log; exit 1; }
python -m ftfb.evaluate --model "$MODEL" --out "$OUT" --merge "$@"
