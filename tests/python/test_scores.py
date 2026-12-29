"""The scoring and FFA bindings: argument types, shapes and defaults."""

from __future__ import annotations

import threading

import numpy as np
import pytest

from loki import libloki

NBINS = 32


def _folds(nprofiles: int) -> np.ndarray:
    folds = np.random.default_rng(3).normal(size=(nprofiles, 2, NBINS))
    folds[:, 1] = 1.0
    return folds.astype(np.float32)


def test_matched_filter_scores_every_profile() -> None:
    widths = np.array([1, 2, 4], dtype=np.uint64)
    profiles = _folds(3)[:, 0]
    out = libloki.scores.MatchedFilter(widths, 3, NBINS).compute(profiles)
    assert out.shape == (3, 3)
    one = libloki.scores.MatchedFilter(widths, 1, NBINS)
    assert one.templates.shape == (3, NBINS)
    for profile, expected in zip(profiles, out, strict=True):
        np.testing.assert_allclose(one.compute(profile)[0], expected, rtol=1e-5)
    with pytest.raises(ValueError, match="size does not match"):
        one.compute(profiles)


def test_boxcar_scores_check_the_fold_shape() -> None:
    widths = libloki.scores.generate_box_width_trials(NBINS)
    np.testing.assert_array_equal(
        widths, libloki.scores.generate_box_width_trials(NBINS, 0.2, 1.5)
    )
    for score in (libloki.scores.snr_boxcar_3d, libloki.scores.snr_boxcar_3d_max):
        assert score(_folds(4), widths).shape[0] == 4
        with pytest.raises(RuntimeError, match="nprofiles, 2, nbins"):
            score(_folds(4)[:, :1], widths)
    with pytest.raises(RuntimeError, match="1-dimensional"):
        libloki.scores.snr_boxcar_1d(np.ones((2, 32), np.float32), widths)


def test_boxcar_scores_run_in_parallel_threads() -> None:
    folds = _folds(64)
    widths = libloki.scores.generate_box_width_trials(NBINS)
    expected = libloki.scores.snr_boxcar_3d_max(folds, widths)
    results: list[np.ndarray] = []
    threads = [
        threading.Thread(
            target=lambda: results.append(
                libloki.scores.snr_boxcar_3d_max(folds, widths)
            )
        )
        for _ in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(results) == 4
    for result in results:
        np.testing.assert_array_equal(result, expected)


def test_ffa_takes_an_ffa_config() -> None:
    limits = np.array([[10.0, 12.0]])
    cfg = libloki.configs.FFASearchConfig(4096, 1e-3, 16, 1.0, limits, nthreads=1)
    for engine in (libloki.ffa.FFATime, libloki.ffa.FFAFourier):
        assert engine(cfg, show_progress=False).plan is not None
