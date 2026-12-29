"""Smoke tests for the pure-Python helpers in src/loki (they need pyloki)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pyloki")

from pyloki.io.timeseries import TimeSeries  # noqa: E402

from loki.libloki.configs import FFASearchConfig  # noqa: E402
from loki.search import ffa_search  # noqa: E402


def test_ffa_search_returns_plan_and_periodogram() -> None:
    nsamps, tsamp = 1 << 12, 1.0e-3
    ts_e = np.random.default_rng(1).normal(size=nsamps).astype(np.float32)
    tseries = TimeSeries(ts_e, np.ones(nsamps, dtype=np.float32), tsamp)
    cfg = FFASearchConfig(
        nsamps=nsamps,
        tsamp=tsamp,
        nbins=16,
        eta=1.0,
        param_limits=np.array([[5.0, 10.0]]),
    )
    plan, pgram = ffa_search(tseries, cfg, quiet=True, backend="cpu", device=0)
    assert pgram.snrs.shape == (*plan.param_counts[-1], cfg.n_scoring_widths)
    assert 5.0 <= pgram.find_best_params()["freq"] <= 10.0
