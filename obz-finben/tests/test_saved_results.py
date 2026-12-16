"""Optional regression check against results from real runs: the current scoring code must reproduce the
saved metrics exactly. Point it at your own outputs; skipped when the variables are not set.

  FTFB_RESULTS_DIR  an outputs folder containing predictions.jsonl + metrics.json pairs (scripts/eval.sh)
  FTFB_BENCH_DIR    a serving-benchmark folder with comparison.json and its prices.json (scripts/serving_run.sh)
"""

from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path

import pytest

from ftfb.evaluate import score_task


def close(a: object, b: object) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)  # type: ignore[arg-type]
    return a == b


def eval_dirs() -> list[Path]:
    root = os.environ.get("FTFB_RESULTS_DIR")
    if not root:
        return []
    return sorted(p.parent for p in Path(root).glob("**/predictions.jsonl") if (p.parent / "metrics.json").exists())


@pytest.mark.skipif(not os.environ.get("FTFB_RESULTS_DIR"), reason="FTFB_RESULTS_DIR not set")
@pytest.mark.parametrize("task_dir", eval_dirs(), ids=lambda p: f"{p.parent.parent.name}/{p.name}")
def test_saved_predictions_rescore_identically(task_dir: Path) -> None:
    preds = [json.loads(x) for x in (task_dir / "predictions.jsonl").read_text().splitlines()]
    saved = json.loads((task_dir / "metrics.json").read_text())
    saved.pop("hit_max_tokens", None)
    assert close(score_task(task_dir.name, preds), saved)


@pytest.mark.data
@pytest.mark.skipif(not os.environ.get("FTFB_BENCH_DIR"), reason="FTFB_BENCH_DIR not set")
@pytest.mark.usefixtures("finben_available")
def test_serving_comparison_reproduces(tmp_path: Path) -> None:
    from scripts import serving_rescore

    src = Path(os.environ["FTFB_BENCH_DIR"])
    for run in (p for p in src.iterdir() if (p / "summary.json").exists()):
        (tmp_path / run.name).mkdir()
        for name in ("summary.json", serving_rescore.FULL_RUN_FILE):
            shutil.copy(run / name, tmp_path / run.name / name)
    prices = json.loads((src / "prices.json").read_text())
    new = serving_rescore.main(tmp_path, prices)
    old = json.loads((src / "comparison.json").read_text())
    for run in old:  # region was recorded for every backend before; compare everything else
        old[run].pop("region"), new[run].pop("region")
    assert close(json.loads(json.dumps(new)), old)
