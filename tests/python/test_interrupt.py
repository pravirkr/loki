"""Ctrl-C and the GIL during long calls (DynamicThresholdScheme.solve)."""

from __future__ import annotations

import os
import signal
import threading
import time
from collections.abc import Iterator

import numpy as np
import pytest

from loki import libloki


@pytest.fixture
def safe_sigint() -> Iterator[list[int]]:
    """A SIGINT that lands outside a loki call is recorded, not raised, so a
    slow machine cannot abort the test session."""
    stray: list[int] = []
    previous = signal.signal(signal.SIGINT, lambda signum, _frame: stray.append(signum))
    try:
        yield stray
    finally:
        signal.signal(signal.SIGINT, previous)


def _long_scheme() -> libloki.thresholds.DynamicThresholdScheme:
    # Far longer than the signal delay below.
    return libloki.thresholds.DynamicThresholdScheme(
        np.full(60, 2.0, dtype=np.float32),
        ref_ducy=0.1,
        nbins=256,
        options=libloki.thresholds.DescentOptions(
            passes=[(1 << 17, 0.3, 0.1, 1 << 20, 1)], nsignal=1 << 17
        ),
        seed=3,
        nthreads=2,
    )


def test_ctrl_c_stops_a_solve_and_releases_the_gil(safe_sigint: list[int]) -> None:
    scheme = _long_scheme()
    ticks = 0
    done = threading.Event()

    def spin() -> None:
        nonlocal ticks
        while not done.is_set():
            ticks += 1
            time.sleep(0.01)

    spinner = threading.Thread(target=spin, daemon=True)
    spinner.start()
    timer = threading.Timer(0.5, os.kill, args=(os.getpid(), signal.SIGINT))
    timer.start()
    start = time.monotonic()
    try:
        with pytest.raises(KeyboardInterrupt):
            scheme.solve()
        elapsed = time.monotonic() - start
    finally:
        done.set()
        timer.cancel()
        spinner.join()
    assert safe_sigint == []  # the signal reached the solve
    # Stopped promptly, and Python threads ran while it was computing.
    assert elapsed < 5.0
    assert ticks > 10
    # The handler in place before the call is back.
    os.kill(os.getpid(), signal.SIGINT)
    assert safe_sigint == [signal.SIGINT]


def test_solves_from_a_worker_thread_leave_sigint_alone() -> None:
    errors: list[BaseException] = []

    def work() -> None:
        try:
            libloki.thresholds.DynamicThresholdScheme(
                np.full(4, 2.0, dtype=np.float32), ref_ducy=0.1, nbins=32, seed=3
            ).solve()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    before = signal.getsignal(signal.SIGINT)
    worker = threading.Thread(target=work)
    worker.start()
    worker.join()
    assert errors == []
    assert signal.getsignal(signal.SIGINT) is before
