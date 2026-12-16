"""FinBen metric code (ftfb/metrics.py) on small, hand-checked inputs."""

from __future__ import annotations

import pytest

from ftfb.evaluate import score_task
from ftfb.metrics import (
    MISSING,
    classification_metrics,
    headlines_avg_f1,
    parse_classification,
    parse_headlines,
)

CHOICES = ["positive", "neutral", "negative"]


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        (" positive", "positive"),
        ("Negative.", "negative"),
        ("**Neutral**\n\nThe sentence...", "neutral"),
        # FinBen returns the first choice in dataset order that appears anywhere, not the first in the text
        ("negative, not positive", "positive"),
        ("I cannot tell", MISSING),
        ("", MISSING),
    ],
)
def test_parse_classification(output: str, expected: str) -> None:
    assert parse_classification(output, CHOICES) == expected


@pytest.mark.parametrize(("output", "expected"), [("Yes", 0), (" Yes\n", 0), ("yes", 1), ("Yes.", 1), ("No", 1)])
def test_parse_headlines_needs_exact_yes(output: str, expected: int) -> None:
    assert parse_headlines(output) == expected


def test_classification_metrics_perfect_and_missing() -> None:
    golds = ["positive", "neutral", "negative", "neutral"]
    perfect = classification_metrics(golds, golds)
    assert perfect["acc"] == perfect["f1"] == perfect["macro_f1"] == perfect["mcc"] == 1.0
    assert perfect["missing"] == 0.0 and perfect["n"] == 4

    m = classification_metrics(["positive", "neutral", MISSING, "neutral"], golds)
    assert m["acc"] == 0.75
    assert m["missing"] == 0.25
    # per-class F1: positive 1, neutral 1, negative 0 -> weighted by support (1, 2, 1) = 3/4
    assert m["f1"] == pytest.approx(0.75)
    assert m["macro_f1"] == pytest.approx(2 / 3)


def test_headlines_avg_f1_averages_label_types() -> None:
    types = ["A", "A", "B", "B"]
    golds = [0, 1, 0, 1]
    m = headlines_avg_f1(types, [0, 1, 1, 1], golds)  # type A all right, type B one wrong
    assert m["per_label_type_f1"]["A"] == 1.0
    assert m["per_label_type_f1"]["B"] == pytest.approx(1 / 3)  # weighted F1 of [1,1] vs gold [0,1]
    assert m["avg_f1"] == pytest.approx((1 + 1 / 3) / 2)
    assert m["acc"] == 0.75


def test_score_task_uses_gold_index_and_choices() -> None:
    preds = [
        {"output": " positive", "gold": 0, "choices": CHOICES},
        {"output": " negative", "gold": 2, "choices": CHOICES},
    ]
    assert score_task("fpb", preds)["f1"] == 1.0
    heads = [
        {"output": "Yes", "gold": 0, "label_type": "A"},
        {"output": "No", "gold": 1, "label_type": "A"},
    ]
    assert score_task("headlines", heads)["avg_f1"] == 1.0
