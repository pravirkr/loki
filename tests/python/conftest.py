from __future__ import annotations

import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from loki import libloki


def _head_commit() -> str | None:
    """HEAD as cmake/LokiGitCommit.cmake names it, or None outside a checkout."""
    git = shutil.which("git")
    root = Path(__file__).resolve().parents[2]
    if git is None or not (root / ".git").exists():
        return None
    result = subprocess.run(  # noqa: S603
        [git, "-C", str(root), "describe", "--always", "--abbrev=12"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def pytest_sessionstart() -> None:
    """Refuse to test an extension built from another commit than HEAD."""
    head = _head_commit()
    built = libloki.git_commit.removesuffix("-dirty")
    if head is None or built == "unknown":
        return
    if built != head:
        msg = f"libloki was built from {built}, not from HEAD {head}: rebuild it"
        raise pytest.UsageError(msg)


@pytest.fixture(scope="module")
def mock_data() -> tuple[np.ndarray, np.ndarray]:
    nsamps = 2**23
    rng = np.random.default_rng(42)
    ts_e = rng.normal(size=nsamps).astype(np.float32)
    ts_v = rng.normal(size=nsamps).astype(np.float32)
    # Shared by the tests of a module: none may write to it.
    ts_e.flags.writeable = False
    ts_v.flags.writeable = False
    return ts_e, ts_v


@pytest.fixture
def default_params() -> dict[str, Any]:
    return {
        "nbins": 64,
        "tsamp": 0.000064,
        "nsamps": 2**23,
        "bseg_brute": 1024,
    }


@pytest.fixture(autouse=True)
def _restore_output_settings() -> Iterator[None]:
    """Each test may change loki's log level and progress mode freely."""
    level = libloki.get_log_level()
    mode = libloki.get_progress_mode()
    yield
    libloki.set_log_level(level)
    libloki.set_progress_mode(mode)
