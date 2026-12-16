"""FinBen metrics, reimplemented line-for-line from the official harness.

Source: https://github.com/The-FinAI/PIXIU/blob/main/src/tasks/flare.py
  - Classification.process_results / weighted_f1 / macro_f1 / matthews_corrcoef
  - Headlines.process_results / label_avg
Any change here breaks comparability with FinBen Table 3, so keep it identical.

Adapted from PIXIU, MIT License, Copyright (c) 2023 乾阜资产; full notice in NOTICE.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, matthews_corrcoef

MISSING = "missing"


def parse_classification(output: str, choices: list[str]) -> str:
    """Lower-case, then return the FIRST choice (in dataset order) that appears
    anywhere in the output as a substring; 'missing' if none does."""
    text = output.strip().lower()
    for choice in choices:
        if choice.lower() in text:
            return choice.lower()
    return MISSING


def classification_metrics(preds: list[str], golds: list[str]) -> dict[str, float]:
    """acc, missing rate, weighted F1 (Table 3's 'F1'), macro F1 and MCC."""
    labels = list(set(golds))
    p, g = np.array(preds), np.array(golds)
    label_ids = {label: i for i, label in enumerate(labels)}
    return {
        "acc": float(np.mean(p == g)),
        "missing": float(np.mean(p == MISSING)),
        "f1": float(f1_score(g, p, average="weighted", labels=labels)),
        "macro_f1": float(f1_score(g, p, average="macro", labels=labels)),
        "mcc": float(
            matthews_corrcoef(
                [label_ids.get(x, -1) for x in golds], [label_ids.get(x, -1) for x in preds]
            )
        ),
        "n": len(golds),
    }


def parse_headlines(output: str) -> int:
    """FinBen: prediction is 0 ('Yes') only if the stripped output is exactly 'Yes'."""
    return int(output.strip() != "Yes")


def headlines_avg_f1(label_types: list[str], preds: list[int], golds: list[int]) -> dict[str, float]:
    """Table 3's 'AvgF1': weighted F1 per label_type (labels [0, 1]), then the mean."""
    lt, p, g = np.array(label_types), np.array(preds), np.array(golds)
    per_type = {
        str(t): float(f1_score(g[lt == t], p[lt == t], average="weighted", labels=[0, 1]))
        for t in sorted(set(label_types))
    }
    return {
        "avg_f1": float(np.mean(list(per_type.values()))),
        "acc": float(np.mean(p == g)),
        "n": len(golds),
        "per_label_type_f1": per_type,  # type: ignore[dict-item]
    }
