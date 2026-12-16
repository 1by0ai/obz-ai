#!/usr/bin/env bash
# Serving comparison, as in our results: the same client, prompts and settings for three models.
#   1. Claude Haiku 5.5  on Amazon Bedrock (thinking disabled)
#   2. Claude Sonnet 5.5 on Amazon Bedrock (thinking between_tools: Sonnet 5.5 rejects "disabled";
#      no tools are sent, so it does not think)
#   3. Llama 3 8B + a LoRA adapter (rank <= 16), served by vLLM on this machine's GPU
# Run on one GPU machine after setup_env.sh and the Hugging Face login, with AWS credentials that may call
# Bedrock (bedrock:InvokeModel on the two inference profiles). Bedrock requests are billed to your account.
#
# Usage: ADAPTER=<LoRA adapter dir> \
#        REGION=us-west-2 bash scripts/serving_run.sh
# Options: OUT (default $FTFB_OUTPUT_ROOT/serving), MODELS (default "haiku55 sonnet55 lora"),
#          FTFB_S3_URI (optional copy of the results, see scripts/upload.sh).
# Afterwards: python -m scripts.serving_rescore "$OUT" <prices.json>
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/workspace.sh"
cd "$(dirname "$0")/.." || exit 1
source "$VENV/bin/activate"
REGION="${REGION:-us-west-2}"
OUT="${OUT:-$FTFB_OUTPUT_ROOT/serving}"
MODELS="${MODELS:-haiku55 sonnet55 lora}"
BENCH_ARGS=(--concurrency 1 8 32 --sweep-n 300 --full-concurrency 32)
say() { echo "== $(date -Is) $*"; }

bedrock() {  # <run name> <inference profile> <thinking setting>
  say "$1 start ($2, $REGION)"
  python -m scripts.serving_bench --backend bedrock --model "$2" --thinking "$3" --region "$REGION" \
    "${BENCH_ARGS[@]}" --out "$OUT/$1"
  say "$1 done rc=$?"
  bash scripts/upload.sh "$OUT/$1" "serving/$1"
}

lora() {
  : "${ADAPTER:?set ADAPTER to the LoRA adapter dir}"
  local name=llama3_8b_lora log="$FTFB_WORKSPACE/logs/vllm_server.log"
  # bound to localhost: the benchmark runs on the same machine, and the server has no authentication
  say "start vLLM server (meta-llama/Meta-Llama-3-8B + adapter $ADAPTER)"
  vllm serve meta-llama/Meta-Llama-3-8B --dtype bfloat16 --max-model-len 2048 --gpu-memory-utilization 0.90 \
    --enable-lora --lora-modules finben="$ADAPTER" --max-lora-rank 16 --seed 0 --host 127.0.0.1 --port 8000 \
    > "$log" 2>&1 &
  local server=$!
  for _ in $(seq 1 120); do curl -sf http://127.0.0.1:8000/health >/dev/null && break; sleep 5; done
  curl -sf http://127.0.0.1:8000/health >/dev/null || { say "vLLM server failed to start"; tail -40 "$log"; kill $server; return 1; }
  say "$name start"
  python -m scripts.serving_bench --backend vllm --model finben --base-url http://127.0.0.1:8000 \
    "${BENCH_ARGS[@]}" --out "$OUT/$name"
  say "$name done rc=$?"
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv > "$OUT/$name/nvidia-smi.txt"
  cp "$log" "$OUT/$name/"
  kill $server; wait $server 2>/dev/null
  bash scripts/upload.sh "$OUT/$name" "serving/$name"
}

for m in $MODELS; do
  case $m in
    haiku55)  bedrock haiku55  us.anthropic.claude-haiku-5-5  disabled ;;
    sonnet55) bedrock sonnet55 us.anthropic.claude-sonnet-5-5 between_tools ;;
    lora)     lora ;;
    *) say "unknown model $m (expected haiku55, sonnet55 or lora)"; exit 2 ;;
  esac
done
say "done: results in $OUT"
