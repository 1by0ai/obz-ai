"""Loading the FinBen evaluation splits (downloads the public datasets)."""

from __future__ import annotations

import pytest

from ftfb.data import load_split

pytestmark = [pytest.mark.data, pytest.mark.usefixtures("finben_available")]

SPLIT_SIZES = {
    "fpb": {"valid": 776, "test": 970},
    "fiqasa": {"valid": 188, "test": 235},
    "headlines": {"valid": 10269, "test": 20547},
}


@pytest.mark.parametrize("task", SPLIT_SIZES)
def test_split_sizes(task: str) -> None:
    for split, n in SPLIT_SIZES[task].items():
        assert len(load_split(task, split)) == n, (task, split)


def test_prompts_end_with_answer_and_labels_are_choices() -> None:
    for task in ("fpb", "fiqasa"):
        ds = load_split(task, "test")
        assert all(q.rstrip().endswith("Answer:") for q in ds["query"])
        assert all(c[g] for c, g in zip(ds["choices"], ds["gold"]))


def test_only_evaluation_splits_are_exposed() -> None:
    with pytest.raises(KeyError):
        load_split("fpb", "train")
