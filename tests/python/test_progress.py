"""Progress bar control from Python."""

from __future__ import annotations

import pytest

from loki import libloki


def test_set_progress_mode_round_trips() -> None:
    for mode in ("rich", "plain", "off", "auto"):
        libloki.set_progress_mode(mode)
        assert libloki.get_progress_mode() == mode


def test_set_progress_mode_rejects_unknown_names() -> None:
    previous = libloki.get_progress_mode()
    with pytest.raises(ValueError, match="Unknown progress mode"):
        libloki.set_progress_mode("fancy")
    assert libloki.get_progress_mode() == previous
