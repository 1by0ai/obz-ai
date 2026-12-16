"""Load the FinBen evaluation splits.

Prompts are used exactly as FinBen's harness sends them (the dataset's `query`
field, no chat template).
"""

from __future__ import annotations

from datasets import Dataset, load_dataset

# Public, ungated copies of the FinBen/FLARE datasets (same schema as TheFinAI/*).
DATASET_IDS: dict[str, str] = {
    "fpb": "ChanceFocus/en-fpb",
    "fiqasa": "ChanceFocus/flare-fiqasa",
    "headlines": "ChanceFocus/flare-headlines",
}
_SPLIT_ALIASES: dict[str, list[str]] = {
    "valid": ["valid", "validation"],
    "test": ["test"],
}


def load_split(task: str, split: str) -> Dataset:
    """Load one evaluation split ('valid' or 'test') of one task."""
    dsd = load_dataset(DATASET_IDS[task])
    for name in _SPLIT_ALIASES[split]:
        if name in dsd:
            return dsd[name]
    raise KeyError(f"{task}: no split {split!r}; available: {list(dsd.keys())}")
