"""One loki per run: the first unit records it; a unit with another one stops."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

import h5py
import pytest

from loki_survey.rundir import LokiChangedError, RunDir, atomic_write_json
from loki_survey.unit import loki_identity, pin_loki

if TYPE_CHECKING:
    from pathlib import Path

OLD = {"loki_commit": "aaaa1111", "libloki_sha256": "11" * 32}
NEW = {"loki_commit": "bbbb2222", "libloki_sha256": "22" * 32}


def run_dir(tmp_path: Path) -> RunDir:
    run = RunDir.at(tmp_path / "run")
    run.out_dir.mkdir(parents=True)
    return run


def finish(
    run: RunDir,
    unit_id: str,
    code: dict[str, str],
    *,
    in_summary: bool = True,
) -> None:
    """Write a finished unit; its loki is in its summary or, as before, its output."""
    summary = {"unit": unit_id}
    if in_summary:
        summary["loki"] = loki_identity(code)
    atomic_write_json(run.unit_summary(unit_id), summary)
    with h5py.File(run.unit_output(unit_id), "w") as handle:
        handle.create_group("survey").attrs["versions"] = json.dumps(code)


def test_identity_is_the_commit_or_the_library() -> None:
    assert loki_identity(OLD) == "loki aaaa1111"
    for commit in ("unknown", "aaaa1111-dirty"):
        assert (
            loki_identity({**OLD, "loki_commit": commit})
            == f"libloki sha256 {'11' * 32}"
        )


def test_the_first_unit_records_the_run_loki(tmp_path: Path) -> None:
    run = run_dir(tmp_path)
    pin_loki(run, "u1", OLD)
    recorded = json.loads(run.loki_json.read_text())
    assert recorded["loki"] == "loki aaaa1111"
    assert recorded["unit"] == "u1"
    pin_loki(run, "u2", OLD)  # the same loki searches on


def test_a_unit_with_another_loki_refuses(tmp_path: Path) -> None:
    run = run_dir(tmp_path)
    pin_loki(run, "u1", OLD)
    with pytest.raises(LokiChangedError) as err:
        pin_loki(run, "u2", NEW)
    words = str(err.value)
    assert "loki bbbb2222" in words
    assert "loki aaaa1111" in words
    assert "by unit u1" in words
    assert str(run.loki_json) in words


def test_units_finished_before_the_record_count(tmp_path: Path) -> None:
    # A run started before loki.json existed: its finished units tell their loki.
    run = run_dir(tmp_path)
    finish(run, "old1", OLD, in_summary=False)
    with pytest.raises(LokiChangedError, match="finished unit old1"):
        pin_loki(run, "u2", NEW)
    assert not run.loki_json.exists()
    pin_loki(run, "u2", OLD)
    assert json.loads(run.loki_json.read_text())["loki"] == "loki aaaa1111"


def test_writing_the_new_loki_accepts_it(tmp_path: Path) -> None:
    run = run_dir(tmp_path)
    finish(run, "old1", OLD)
    pin_loki(run, "u2", OLD)
    with pytest.raises(LokiChangedError) as err:
        pin_loki(run, "u3", NEW)
    # The message names the edit that accepts this loki; making it lets the unit search.
    assert '{"loki": "loki bbbb2222"}' in str(err.value)
    run.loki_json.write_text('{"loki": "loki bbbb2222"}')
    pin_loki(run, "u3", NEW)
    with pytest.raises(
        LokiChangedError,
        match=re.escape(f"recorded in {run.loki_json.name})"),
    ):
        pin_loki(run, "u4", OLD)
