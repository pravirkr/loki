"""Python binding tests for WLSE score modes (oup4 / ush6) and pluggable hooks."""

from __future__ import annotations

import numpy as np
import pytest

from loki import libloki

configs = libloki.configs
scores = libloki.scores
thresholds = libloki.thresholds

# Exact T78 (column C from EP_joint_pruning.zip tables/weights.csv) for
# N=64, SNR=10.0, ducy_max=0.3, wtsp=1.5
T78_64 = [
    0.20722397,
    0.16279410,
    0.05134252,
    0.11784199,
    0.07282970,
    0.03912630,
    0.06293716,
    0.09859448,
    0.06023920,
    0.12707058,
]


def test_wlse_score_mode_enum_and_parsing() -> None:
    assert (
        scores.parse_score_mode("boxcar_wlse_oup4") == scores.ScoreMode.BoxcarWlseOup4
    )
    assert (
        scores.parse_score_mode("boxcar_wlse_ush6") == scores.ScoreMode.BoxcarWlseUsh6
    )
    assert (
        scores.score_mode_to_string(scores.ScoreMode.BoxcarWlseOup4)
        == "boxcar_wlse_oup4"
    )
    assert (
        scores.score_mode_to_string(scores.ScoreMode.BoxcarWlseUsh6)
        == "boxcar_wlse_ush6"
    )
    assert scores.is_wlse_score_mode(scores.ScoreMode.BoxcarWlseOup4)
    assert scores.is_wlse_score_mode(scores.ScoreMode.BoxcarWlseUsh6)
    assert not scores.is_wlse_score_mode(scores.ScoreMode.BoxcarGlrt)
    assert not scores.is_wlse_score_mode(scores.ScoreMode.DoubleBoxcarGlrt)


def test_wlse_config_hooks_and_guards() -> None:
    limits = np.array([[-10.0, 10.0], [140.0, 142.0]], dtype=np.float64)
    cfg = configs.PulsarSearchConfig(
        nsamps=32768,
        tsamp=64e-6,
        nbins=64,
        eta=1.0,
        param_limits=limits,
        ducy_max=0.3,
        wtsp=1.5,
        nsegments=8,
        score_mode="boxcar_wlse_oup4",
        wlse_tau_scale=0.78,
        wlse_priors=T78_64,
    )
    assert cfg.score_mode == scores.ScoreMode.BoxcarWlseOup4
    assert cfg.wlse_tau_scale == pytest.approx(0.78)
    np.testing.assert_allclose(cfg.wlse_priors, T78_64, rtol=1e-6)

    cfg_reset = cfg.with_wlse_priors([]).with_wlse_tau_scale(1.0)
    assert len(cfg_reset.wlse_priors) == 0
    assert cfg_reset.wlse_tau_scale == pytest.approx(1.0)

    # Non-WLSE configs reject WLSE overrides.
    cfg_glrt = configs.PulsarSearchConfig(
        nsamps=32768,
        tsamp=64e-6,
        nbins=64,
        eta=1.0,
        param_limits=limits,
    )
    with pytest.raises(ValueError):
        cfg_glrt.with_wlse_tau_scale(0.78)
    with pytest.raises(ValueError):
        cfg_glrt.with_wlse_priors(T78_64)

    # FFA TOML and single-stage snr_boxcar_3d_max reject WLSE cleanly.
    toml_cfg = configs.FFATomlConfig()
    toml_cfg.nsamps = 32768
    toml_cfg.tsamp = 64e-6
    toml_cfg.f_min = 140.0
    toml_cfg.f_max = 142.0
    toml_cfg.nbins = 64
    toml_cfg.score_mode = scores.ScoreMode.BoxcarWlseOup4
    with pytest.raises(ValueError):
        toml_cfg.to_search_config()

    folds = np.ones((2, 2, 64), dtype=np.float32)
    widths = scores.generate_box_width_trials(64, 0.3, 1.5)
    with pytest.raises(ValueError):
        scores.snr_boxcar_3d_max(folds, widths, score_mode="boxcar_wlse_oup4")


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
@pytest.mark.parametrize(
    "label,mode,tau_scale,priors",
    [
        ("O", "boxcar_wlse_oup4", 1.0, []),
        ("O_cool", "boxcar_wlse_oup4", 0.78, []),
        ("T78", "boxcar_wlse_oup4", 0.78, T78_64),
        ("ush6", "boxcar_wlse_ush6", 1.0, []),
    ],
)
def test_wlse_dts_variants(
    backend: str,
    label: str,
    mode: str,
    tau_scale: float,
    priors: list[float],
) -> None:
    if backend == "cuda" and "cuda" not in libloki.available_backends():
        pytest.skip("CUDA unavailable")

    bp = np.full(15, 1.8, dtype=np.float32)
    dts = thresholds.DynamicThresholdScheme(
        bp,
        ref_ducy=0.1,
        nbins=64,
        ntrials=256,
        nprobs=10,
        prob_min=0.1,
        snr_final=8.0,
        nthresholds=40,
        ducy_max=0.3,
        wtsp=1.5,
        mode="descent",
        nthreads=1,
        seed=42,
        backend=backend,
        batch_size=64,
        min_pd=0.2,
        descent_nsignal=2048,
        descent_passes=[(1024, 0.3, 0.1, 15, 1)],
        score_mode=mode,
        wlse_tau_scale=tau_scale,
        wlse_priors=priors,
    )
    sol = dts.solve()
    assert len(sol["thresholds"]) == len(bp), label
    assert np.all(np.isfinite(sol["thresholds"]))
    assert sol["pd"] > 0.05
    assert sol["c"] > 0.0

    states = thresholds.evaluate_scheme(
        sol["thresholds"],
        bp,
        ref_ducy=0.1,
        nbins=64,
        ntrials=512,
        snr_final=8.0,
        ducy_max=0.3,
        wtsp=1.5,
        seed=99,
        score_mode=mode,
        wlse_tau_scale=tau_scale,
        wlse_priors=priors,
    )
    assert len(states) == len(bp)
    assert states["complexity_cumul"][-1] > 0.0
