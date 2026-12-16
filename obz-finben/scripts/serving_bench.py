"""Serving benchmark: latency, throughput, tokens and accuracy on the FinBen test prompts.

Sends FinBen's raw `query` prompts to one backend and records every request:
  --backend vllm     our model behind a vLLM OpenAI-compatible server (/v1/completions,
                     raw prompt, no chat template, greedy) - e.g. Llama 3 8B + LoRA adapter
  --backend bedrock  a model on Amazon Bedrock through the Converse API (e.g. Claude Haiku 5.5)

Phases (same for every backend, so results are comparable):
  1. warm-up      20 requests, discarded
  2. sweep        a fixed, seeded sample of --sweep-n rows (spread over the 3 tasks), sent at each
                  concurrency in --concurrency (1 = one user at a time; higher = a busy service)
  3. full         every test row at --full-concurrency -> accuracy (FinBen scoring code),
                  sustained throughput and token counts

Writes <out>/<phase>_c<concurrency>.jsonl (one line per request) and <out>/summary.json
(latency p50/p95/mean, requests per second, tokens, errors, accuracy). Cost is computed
afterwards from these numbers (scripts/serving_rescore.py), so prices are never baked in here.

Usage (from the obz-finben folder; scripts/serving_run.sh runs all three models of our comparison):
  python -m scripts.serving_bench --backend vllm --model finben --base-url http://localhost:8000 --out DIR
  python -m scripts.serving_bench --backend bedrock --model us.anthropic.claude-haiku-5-5 \
      --region us-west-2 --out DIR
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ftfb.data import load_split
from ftfb.evaluate import MAX_NEW_TOKENS, score_task

TASKS = ["fpb", "fiqasa", "headlines"]


# ---------------------------------------------------------------- backends
class VLLM:
    """vLLM OpenAI-compatible server; raw completion (no chat template), greedy, like ftfb.evaluate."""

    def __init__(self, base_url: str, model: str) -> None:
        import httpx

        self.url = base_url.rstrip("/") + "/v1/completions"
        self.model = model
        self.local = threading.local()
        self.httpx = httpx

    def _client(self):  # one connection pool per thread
        if not hasattr(self.local, "c"):
            self.local.c = self.httpx.Client(timeout=120)
        return self.local.c

    def __call__(self, prompt: str, max_tokens: int) -> dict:
        r = self._client().post(self.url, json={"model": self.model, "prompt": prompt,
                                                "max_tokens": max_tokens, "temperature": 0})
        r.raise_for_status()
        j = r.json()
        return {"output": j["choices"][0]["text"], "in_tokens": j["usage"]["prompt_tokens"],
                "out_tokens": j["usage"]["completion_tokens"], "server_ms": None}


class Bedrock:
    """Bedrock Converse API. The FinBen prompt is sent as the user message, unchanged.
    For Claude models thinking is turned off (one-word classification; thinking tokens are
    billed as output and add latency) - recorded in summary.json. How to turn it off depends on
    the model: Haiku 5.5 takes {"type": "disabled"}; Sonnet 5.5 rejects that and takes
    {"type": "between_tools"} (no tools here, so no thinking at all)."""

    def __init__(self, model: str, region: str, profile: str | None, thinking: str) -> None:
        import boto3
        from botocore.config import Config

        session = boto3.Session(profile_name=profile) if profile else boto3.Session()
        self.client = session.client("bedrock-runtime", region_name=region,
                                     config=Config(max_pool_connections=128, retries={"max_attempts": 8,
                                                                                    "mode": "adaptive"}))
        self.model = model
        self.extra = None if thinking == "model-default" else {"thinking": {"type": thinking}}

    def __call__(self, prompt: str, max_tokens: int) -> dict:
        kw = {"modelId": self.model, "messages": [{"role": "user", "content": [{"text": prompt}]}],
              "inferenceConfig": {"maxTokens": max_tokens}}
        if self.extra:
            kw["additionalModelRequestFields"] = self.extra
        r = self.client.converse(**kw)
        text = "".join(c.get("text", "") for c in r["output"]["message"]["content"])
        return {"output": text, "in_tokens": r["usage"]["inputTokens"], "out_tokens": r["usage"]["outputTokens"],
                "server_ms": r.get("metrics", {}).get("latencyMs"), "stop": r.get("stopReason")}


# ---------------------------------------------------------------- running
def load_rows() -> list[dict]:
    rows = []
    for task in TASKS:
        for r in load_split(task, "test"):
            rows.append({"task": task, "id": r["id"], "query": r["query"], "gold": r["gold"],
                         "choices": r["choices"], "label_type": r.get("label_type")})
    return rows


def sweep_sample(rows: list[dict], n: int, seed: int = 0) -> list[dict]:
    """Equal share per task, seeded, so every backend gets exactly the same prompts."""
    rng = random.Random(seed)
    out = []
    for task in TASKS:
        pool = [r for r in rows if r["task"] == task]
        out += rng.sample(pool, min(n // len(TASKS), len(pool)))
    rng.shuffle(out)
    return out


def run(call, rows: list[dict], concurrency: int, path: Path | None) -> dict:
    results: list[dict] = [None] * len(rows)  # type: ignore[list-item]

    def one(i: int) -> None:
        r = rows[i]
        t0 = time.perf_counter()
        rec = {"task": r["task"], "id": r["id"]}
        try:
            rec |= call(r["query"], MAX_NEW_TOKENS[r["task"]])
            rec["ok"] = True
        except Exception as e:  # recorded, not fatal: error rate is part of the result
            rec |= {"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
        rec["latency_s"] = time.perf_counter() - t0
        results[i] = rec

    t0 = time.perf_counter()
    with ThreadPoolExecutor(concurrency) as ex:
        list(ex.map(one, range(len(rows))))
    wall = time.perf_counter() - t0
    if path:
        with path.open("w") as f:
            f.writelines(json.dumps(x) + "\n" for x in results)
    ok = [x for x in results if x["ok"]]
    lat = sorted(x["latency_s"] for x in ok)
    q = lambda p: lat[min(len(lat) - 1, int(p * len(lat)))] if lat else None  # noqa: E731
    return {"concurrency": concurrency, "n": len(rows), "errors": len(rows) - len(ok), "wall_s": wall,
            "requests_per_s": len(ok) / wall, "latency_p50_s": q(0.50), "latency_p95_s": q(0.95),
            "latency_mean_s": statistics.mean(lat) if lat else None,
            "in_tokens": sum(x["in_tokens"] for x in ok), "out_tokens": sum(x["out_tokens"] for x in ok),
            "results": results}


def accuracy(rows: list[dict], results: list[dict]) -> dict:
    by_id = {(x["task"], x["id"]): x for x in results}
    out = {}
    for task in TASKS:
        preds = []
        for r in rows:
            if r["task"] != task:
                continue
            res = by_id[(task, r["id"])]
            preds.append({**r, "output": res.get("output", "") if res["ok"] else ""})
        m = score_task(task, preds)
        m.pop("per_label_type_f1", None)
        out[task] = m
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["vllm", "bedrock"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--region", default="us-east-1", help="bedrock: AWS region")
    ap.add_argument("--profile", default=None, help="AWS profile (default: instance role / env)")
    ap.add_argument("--thinking", choices=["disabled", "between_tools", "model-default"], default="disabled",
                    help="bedrock: Claude thinking setting sent as thinking.type (Haiku 5.5: disabled; "
                         "Sonnet 5.5: between_tools); model-default sends no thinking field")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--sweep-n", type=int, default=300)
    ap.add_argument("--full-concurrency", type=int, default=32)
    ap.add_argument("--skip-full", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="smoke test: only N rows per phase")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    call = (VLLM(args.base_url, args.model) if args.backend == "vllm"
            else Bedrock(args.model, args.region, args.profile, thinking=args.thinking))
    rows = load_rows()
    sample = sweep_sample(rows, args.sweep_n)
    full = rows
    if args.limit:
        sample, full = sample[: args.limit], sweep_sample(rows, args.limit, seed=1)

    summary: dict = {"backend": args.backend, "model": args.model,
                     "region": None if args.backend == "vllm" else args.region,
                     "thinking": None if args.backend == "vllm" else args.thinking,
                     "max_new_tokens": MAX_NEW_TOKENS, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    run(call, sample[:20], 4, None)                                   # warm-up, discarded
    summary["sweep"] = []
    for c in args.concurrency:
        res = run(call, sample, c, out / f"sweep_c{c}.jsonl")
        res.pop("results")
        summary["sweep"].append(res)
        print(f"[bench] sweep c={c}: {json.dumps(res)}", flush=True)
    if not args.skip_full:
        res = run(call, full, args.full_concurrency, out / f"full_c{args.full_concurrency}.jsonl")
        summary["full"] = {k: v for k, v in res.items() if k != "results"}
        summary["full"]["accuracy"] = accuracy(full, res["results"])
        print(f"[bench] full: {json.dumps(summary['full'])}", flush=True)
    summary["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
