"""Shell scripts parse and pass shellcheck; the S3 copy is off by default."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from .conftest import ROOT

SHELL_SCRIPTS = sorted((ROOT / "scripts").glob("*.sh"))


@pytest.mark.parametrize("script", SHELL_SCRIPTS, ids=lambda p: p.name)
def test_shell_syntax(script: Path) -> None:
    subprocess.run(["bash", "-n", str(script)], check=True)


@pytest.mark.skipif(shutil.which("shellcheck") is None, reason="shellcheck not installed")
def test_shellcheck() -> None:
    subprocess.run(["shellcheck", "--severity=error", *map(str, SHELL_SCRIPTS)], check=True)


def test_upload_is_off_by_default(tmp_path: Path) -> None:
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    r = subprocess.run(["bash", str(ROOT / "scripts/upload.sh"), str(tmp_path), "baseline/x"], env=env,
                       capture_output=True, text=True, check=True)
    assert "FTFB_S3_URI" in r.stdout
