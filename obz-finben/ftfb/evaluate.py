"""Generate answers with vLLM and score them with FinBen's metrics.

Generation mirrors FinBen's harness: the raw `query` prompt (no chat template),
greedy decoding, stop only at EOS. Max new tokens:
  - fpb / fiqasa: 1024, as in the FinBen paper's settings.
  - headlines: 32. Lossless for this metric: a prediction counts as 'Yes' only if
    the whole stripped output equals 'Yes', so any output longer than 32 tokens
    is 'No' whether or not it is cut off.

Multi-GPU: run one process per GPU with --shard i --num-shards N (each writes its
own predictions file), then run once with --merge to compute metrics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ftfb.data import load_split
from ftfb.metrics import (
    classification_metrics,
    headlines_avg_f1,
    parse_classification,
    parse_headlines,
)

MAX_NEW_TOKENS: dict[str, int] = {"fpb": 1024, "fiqasa": 1024, "headlines": 32}


def generate(args: argparse.Namespace) -> None:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        max_model_len=2048,
        gpu_memory_utilization=args.gpu_mem,
        enable_lora=bool(args.lora),
        max_lora_rank=64,
        seed=0,
    )
    lora = LoRARequest("ft", 1, args.lora) if args.lora else None
    out_dir = Path(args.out)
    for task in args.tasks:
        ds = load_split(task, args.split)
        if args.limit and args.limit < len(ds):
            # Splits are sorted by label, so "first N" would be one class; spread instead.
            step = 1 if args.limit_first else len(ds) / args.limit
            ds = ds.select([int(i * step) for i in range(args.limit)])
        idx = list(range(args.shard, len(ds), args.num_shards))
        rows = [ds[i] for i in idx]
        params = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS[task])
        outs = llm.generate([r["query"] for r in rows], params, lora_request=lora)
        task_dir = out_dir / task
        task_dir.mkdir(parents=True, exist_ok=True)
        with (task_dir / f"predictions.shard{args.shard}.jsonl").open("w") as f:
            for r, o in zip(rows, outs):
                rec = {
                    "id": r["id"],
                    "gold": r["gold"],
                    "choices": r["choices"],
                    "label_type": r.get("label_type"),
                    "output": o.outputs[0].text,
                    "n_gen_tokens": len(o.outputs[0].token_ids),
                }
                f.write(json.dumps(rec) + "\n")
        print(f"[ftfb] {task}: wrote {len(rows)} predictions (shard {args.shard})", flush=True)


def score_task(task: str, preds: list[dict[str, object]]) -> dict[str, object]:
    if task == "headlines":
        return headlines_avg_f1(
            [str(p["label_type"]) for p in preds],
            [parse_headlines(str(p["output"])) for p in preds],
            [int(p["gold"]) for p in preds],  # type: ignore[arg-type]
        )
    parsed = [parse_classification(str(p["output"]), p["choices"]) for p in preds]  # type: ignore[arg-type]
    golds = [p["choices"][p["gold"]].lower() for p in preds]  # type: ignore[index]
    return classification_metrics(parsed, golds)


def merge(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    all_metrics: dict[str, object] = {"model": args.model, "lora": args.lora, "split": args.split}
    for task in args.tasks:
        task_dir = out_dir / task
        preds: list[dict[str, object]] = []
        for shard_file in sorted(task_dir.glob("predictions.shard*.jsonl")):
            preds.extend(json.loads(line) for line in shard_file.read_text().splitlines())
        preds.sort(key=lambda p: str(p["id"]))
        with (task_dir / "predictions.jsonl").open("w") as f:
            f.writelines(json.dumps(p) + "\n" for p in preds)
        for shard_file in task_dir.glob("predictions.shard*.jsonl"):
            shard_file.unlink()
        metrics = score_task(task, preds)
        metrics["hit_max_tokens"] = sum(
            1 for p in preds if int(p["n_gen_tokens"]) >= MAX_NEW_TOKENS[task]  # type: ignore[arg-type]
        )
        (task_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
        all_metrics[task] = metrics
        print(f"[ftfb] {task}: {json.dumps({k: v for k, v in metrics.items() if k != 'per_label_type_f1'})}")
    (out_dir / "metrics.json").write_text(json.dumps(all_metrics, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF model id or local model dir")
    ap.add_argument("--lora", default=None, help="optional LoRA adapter dir, served on top of --model")
    ap.add_argument("--tasks", nargs="+", default=["fpb", "fiqasa", "headlines"])
    ap.add_argument("--split", choices=["valid", "test"], default="test")
    ap.add_argument("--limit", type=int, default=None, help="N evenly spaced rows (smoke tests)")
    ap.add_argument("--limit-first", action="store_true", help="with --limit: first N rows instead")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--merge", action="store_true", help="combine shards and compute metrics")
    args = ap.parse_args()
    if args.merge:
        merge(args)
    else:
        generate(args)


if __name__ == "__main__":
    main()
