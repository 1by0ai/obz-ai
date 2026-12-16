"""Re-score serving-benchmark outputs two ways and summarise latency, throughput, tokens and cost.

Accuracy is computed on each run's full test pass (full_c32.jsonl) two ways:
  strict      FinBen's own scoring (as in summary.json).
  first_word  only the first word of the answer counts: leading markdown (* _ # > `) and anything after
              the first word are dropped, so "**Positive**\\n\\nThe statement..." and "Yes." count as
              Positive / Yes. A sensitivity check for chat models that explain their answer; it does not
              change the fine-tuned model's score, which answers in one word.

Cost per 1,000 requests comes from prices.json, never from this code:
  API models    {"usd_per_mtok_in": x, "usd_per_mtok_out": y}  x tokens per request
  a GPU server  {"usd_per_hour": z}                             / requests per second (each concurrency)

Usage (from the obz-finben folder):
  python -m scripts.serving_rescore <bench_dir> <prices.json>     -> writes <bench_dir>/comparison.json
  <bench_dir> holds one sub-folder per run written by scripts/serving_bench.py; prices.json maps each
  sub-folder name to its price entry.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from ftfb.evaluate import score_task
from scripts.serving_bench import TASKS, load_rows

FULL_RUN_FILE = "full_c32.jsonl"


def first_word(text: str | None) -> str:
    """'**Positive**\\n\\nBecause...' -> 'Positive'; 'Yes.' -> 'Yes'; '' -> ''."""
    t = re.sub(r"^[\s*_#>`]+", "", text or "")
    m = re.match(r"[A-Za-z]+", t)
    return m.group(0) if m else t.strip()


def score_run(rows: list[dict], results: dict[tuple[str, str], dict]) -> dict[str, dict]:
    """Table 3 metric per task (FPB / FiQA-SA weighted F1, Headlines AvgF1), strict and first-word."""
    acc = {}
    for task in TASKS:
        task_rows = [r for r in rows if r["task"] == task]
        outputs = [results[(task, r["id"])].get("output", "") for r in task_rows]
        strict = score_task(task, [{**r, "output": o} for r, o in zip(task_rows, outputs)])
        fw = score_task(task, [{**r, "output": first_word(o)} for r, o in zip(task_rows, outputs)])
        key = "avg_f1" if task == "headlines" else "f1"
        acc[task] = {"strict": strict[key], "first_word": fw[key], "n": len(task_rows)}
    return acc


def cost_per_1k(summary: dict, tokens_in: float, tokens_out: float, price: dict) -> dict[str, float]:
    if "usd_per_mtok_in" in price:
        usd = 1000 * (tokens_in * price["usd_per_mtok_in"] + tokens_out * price["usd_per_mtok_out"]) / 1e6
        return {"usd_per_1k_requests": usd}
    if "usd_per_hour" in price:
        per_request = lambda rps: 1000 * price["usd_per_hour"] / 3600 / rps  # noqa: E731
        cost = {f"usd_per_1k_requests_at_{x['concurrency']}_parallel": per_request(x["requests_per_s"])
                for x in summary["sweep"]}
        cost["usd_per_1k_requests_full_run"] = per_request(summary["full"]["requests_per_s"])
        return cost
    return {}


def main(bench: Path, prices: dict) -> dict:
    rows = load_rows()
    out = {}
    for run in sorted(p.name for p in bench.iterdir() if (p / "summary.json").exists()):
        s = json.loads((bench / run / "summary.json").read_text())
        lines = (bench / run / FULL_RUN_FILE).read_text().splitlines()
        results = {(r["task"], r["id"]): r for r in map(json.loads, lines)}
        full = s["full"]
        n_ok = full["n"] - full["errors"]
        tokens_in, tokens_out = full["in_tokens"] / n_ok, full["out_tokens"] / n_ok
        price = prices.get(run, {})
        out[run] = {
            "model": s["model"],
            "region": s["region"],
            "thinking": s.get("thinking"),
            "sweep": [{k: x[k] for k in ("concurrency", "errors", "latency_p50_s", "latency_p95_s", "requests_per_s")}
                      for x in s["sweep"]],
            "full": {k: full[k] for k in ("n", "errors", "wall_s", "requests_per_s", "latency_p50_s", "latency_p95_s")},
            "tokens_per_request": {"in": tokens_in, "out": tokens_out},
            "accuracy": score_run(rows, results),
            "cost": cost_per_1k(s, tokens_in, tokens_out, price),
            "price_basis": price,
        }
    (bench / "comparison.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main(Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()))
