"""Shared fixtures for the quick checks.

Tests marked `data` load the three public FinBen datasets from Hugging Face. When they cannot be loaded
(no network and no local cache) those tests are skipped, unless FTFB_REQUIRE_DATA=1 (set in CI), which
turns a failed download into a failure.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def finben_available() -> None:
    from ftfb.data import load_split

    try:
        for task in ("fpb", "fiqasa", "headlines"):
            load_split(task, "test")
    except Exception as e:  # network or cache problem, not a code problem
        if os.environ.get("FTFB_REQUIRE_DATA") == "1":
            raise
        pytest.skip(f"FinBen datasets not available: {type(e).__name__}: {e}")
