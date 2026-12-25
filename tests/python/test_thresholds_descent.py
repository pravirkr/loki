"""Tests for DynamicThresholdScheme (CPU and CUDA)."""

from __future__ import annotations

import numpy as np
import pytest

from loki import libloki

BACKENDS = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            "cuda" not in libloki.available_backends(),
            reason="CUDA backend not built",
        ),
    ),
]
BRANCHING = np.array([2, 3, 1, 2, 1, 1, 2, 1, 3, 1, 1, 2], dtype=np.float32)
MIN_PD = 0.3
KW = {"ref_ducy": 0.1, "nbins": 32, "snr_final": 8.0, "ducy_max": 0.3, "wtsp": 1.5}
# Small samples keep the tests fast; the defaults are larger.
PASSES = [
    (1024, 0.4, 0.2, 1 << 20, 1),
    (2048, 0.3, 0.1, 1 << 20, 1),
    (2048, 0.2, 0.05, 4, 1),
]


OPTION_NAMES = {
    "pd_policy",
    "fap",
    "final_threshold",
    "passes",
    "nsignal",
    "start",
    "start_zscores",
}


def _scheme(
    backend: str, seed: int = 7, pattern: np.ndarray = BRANCHING, **kwargs
) -> libloki.thresholds.DynamicThresholdScheme:
    """The small test design; DescentOptions fields go to its options."""
    opts = {"passes": PASSES, "nsignal": 8192}
    opts |= {k: kwargs.pop(k) for k in OPTION_NAMES & kwargs.keys()}
    return libloki.thresholds.DynamicThresholdScheme(
        pattern,
        options=libloki.thresholds.DescentOptions(**opts),
        seed=seed,
        backend=backend,
        nthreads=2,
        **{"min_pd": MIN_PD, **KW, **kwargs},
    )


def _last_thresholds(backend: str, **kwargs) -> np.ndarray:
    """The last threshold of eight designs that differ in their seed."""
    return np.array(
        [_scheme(backend, seed=s, **kwargs).solve()["thresholds"][-1] for s in range(8)]
    )


def _judge(judge, thresholds: np.ndarray, seed: int = 991) -> tuple[float, float]:
    """Pd by a direct count of fresh signal trials, cost on fresh noise."""
    scores = judge.simulate_h1_scores(1 << 15, seed)
    pd = float(np.mean(np.all(scores > thresholds[:, None], axis=0)))
    last = judge.evaluate(thresholds, 1 << 14, seed + 1)[-1]
    return pd, float(last["complexity_cumul"]) + float(last["complexity"])


@pytest.mark.parametrize("backend", BACKENDS)
def test_descent_delivers_the_target_pd(backend: str) -> None:
    scheme = _scheme(backend)
    assert scheme.solution() is None
    sol = scheme.solve()
    thresholds = sol["thresholds"]
    assert thresholds.shape == (scheme.nstages,)
    assert sol["delivery"] in ("met", "within_tolerance")
    assert sol["pd_trials"] == 1 << 17
    assert 0.97 * MIN_PD <= sol["pd"] <= 1.05 * MIN_PD
    pd, cost = _judge(scheme, thresholds)
    assert pd == pytest.approx(sol["pd"], rel=0.05)
    assert cost == pytest.approx(sol["c"], rel=0.1)
    assert sol["diagnostics"]["descent_moves"] > 0
    last = sol["eval_states"][-1]
    assert sol["c"] == pytest.approx(
        float(last["complexity_cumul"]) + float(last["complexity"])
    )
    assert sol["cost"] == pytest.approx(sol["c"] / sol["pd"])
    # solution() keeps the last result
    kept = scheme.solution()
    assert kept.keys() == sol.keys()
    np.testing.assert_array_equal(kept["thresholds"], thresholds)
    assert kept["pd"] == sol["pd"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_scheme_describes_its_problem(backend: str) -> None:
    scheme = _scheme(backend, nbins=50)
    assert scheme.nstages == len(BRANCHING)
    np.testing.assert_array_equal(scheme.branching_pattern, BRANCHING)
    assert scheme.profile.shape == (50,)
    np.testing.assert_array_equal(
        scheme.box_score_widths,
        libloki.scores.generate_box_width_trials(50, KW["ducy_max"], KW["wtsp"]),
    )
    scores = scheme.simulate_h1_scores(1024, 9)
    assert scores.shape == (scheme.nstages, 1024)
    assert np.all(np.diff(scores.mean(axis=1)) > 0)


def test_descent_options_keep_their_settings() -> None:
    default = libloki.thresholds.DescentOptions()
    assert default.pd_policy == "pin"
    assert default.fap == 0.0
    assert default.final_threshold == 0.0
    assert default.passes == []
    assert default.nsignal == 1 << 15
    assert default.start == []
    assert not default.start_zscores
    opts = libloki.thresholds.DescentOptions(
        pd_policy="free",
        fap=1e-10,
        final_threshold=5.0,
        passes=[(1024, 0.5, 0.25, 8, 2)],
        nsignal=4096,
        start=[1.0, 2.0],
        start_zscores=True,
    )
    assert opts.pd_policy == "free"
    assert opts.fap == 1e-10
    assert opts.final_threshold == 5.0
    assert opts.passes == [(1024, 0.5, 0.25, 8, 2)]
    assert opts.nsignal == 4096
    assert opts.start == [1.0, 2.0]
    assert opts.start_zscores
    with pytest.raises(TypeError):
        libloki.thresholds.DescentOptions("free")
    with pytest.raises(ValueError, match="unknown pd_policy"):
        libloki.thresholds.DescentOptions(pd_policy="bogus")


def test_evaluate_scheme_is_the_evaluate_of_a_scheme() -> None:
    thresholds = np.linspace(1.5, 4.0, len(BRANCHING), dtype=np.float32)

    def run(seed: int) -> np.ndarray:
        return libloki.thresholds.evaluate_scheme(
            thresholds, BRANCHING, ntrials=512, seed=seed, **KW
        )

    np.testing.assert_array_equal(run(7), run(7))
    assert not np.array_equal(run(7), run(8))
    np.testing.assert_array_equal(run(7), _scheme("cpu").evaluate(thresholds, 512, 7))


@pytest.mark.parametrize("backend", BACKENDS)
def test_descent_takes_one_stage_and_a_high_snr(backend: str) -> None:
    one = _scheme(backend, pattern=np.array([2.0], dtype=np.float32)).solve()
    assert one["thresholds"].shape == (1,)
    assert one["delivery"] in ("met", "within_tolerance")
    assert np.isfinite(one["thresholds"][0])
    assert 0.97 * MIN_PD <= one["pd"] <= 1.05 * MIN_PD
    bright = _scheme(backend, snr_final=400.0).solve()
    assert bright["delivery"] in ("met", "within_tolerance")
    assert bright["thresholds"].shape == (len(BRANCHING),)


@pytest.mark.parametrize("backend", BACKENDS)
def test_descent_pd_policy_pin_vs_free(backend: str) -> None:
    pinned = _scheme(backend, pd_policy="pin").solve()
    assert 0.97 * MIN_PD <= pinned["pd"] <= 1.05 * MIN_PD
    # Short low-cost tree with high S/N: free policy settles at an interior
    # Pd > min_pd and achieves lower L = C / Pd than pinning at min_pd.
    short_bp = np.array([1, 2, 1, 2, 1, 2, 1, 2], dtype=np.float32)
    kw = {"snr_final": 8.5, "ducy_max": 0.2, "min_pd": 0.2, "passes": []}
    pin_s = _scheme(backend, pattern=short_bp, pd_policy="pin", **kw).solve()
    free_s = _scheme(backend, pattern=short_bp, pd_policy="free", **kw).solve()
    assert 0.97 * 0.2 <= pin_s["pd"] <= 1.05 * 0.2
    assert free_s["pd"] > 0.35
    assert free_s["cost"] < pin_s["cost"]
    # A bright signal: nothing is gained by losing any of it.
    bright_bp = np.array([1.0, 3.0, 3.143, 1.0, 1.606, 5.604, 1.0], dtype=np.float32)
    kw |= {"snr_final": 16.0, "min_pd": 0.1}
    bright = _scheme(backend, pattern=bright_bp, pd_policy="free", **kw).solve()
    assert bright["delivery"] == "met"
    assert bright["pd"] > 0.98


@pytest.mark.parametrize("backend", BACKENDS)
def test_descent_is_deterministic_per_seed(backend: str) -> None:
    first = _scheme(backend, seed=11).solve()
    again = _scheme(backend, seed=11).solve()
    other = _scheme(backend, seed=12).solve()
    np.testing.assert_array_equal(first["thresholds"], again["thresholds"])
    assert first["pd"] == again["pd"]
    assert not np.array_equal(first["thresholds"], other["thresholds"])


# Schedules of the exhaustive grid search that the descent replaced, as a fixed
# yardstick: the cheapest C / Pd at Pd >= min_pd on a grid of 100 thresholds and
# 40 Pd bins (1024 trials per cell, seed 7) for the settings of KW.
# fmt: off
GRID_SHORT = np.array([
    3.097, 3.228, 3.488, 3.618, 3.755, 4.140, 4.280, 4.534, 4.794, 4.841, 4.925, 5.212,
], dtype=np.float32)
GRID_MID = np.array([
    2.706, 2.837, 2.967, 2.838, 3.097, 3.098, 3.102, 3.358, 3.490, 3.618, 3.749, 4.010,
    4.140, 4.140, 4.139, 4.151, 4.272, 4.400, 4.401, 4.401, 4.338, 4.532, 4.534, 4.663,
    4.791, 4.830, 4.869, 4.911, 4.959, 4.991, 5.080, 5.055, 5.190, 5.224, 5.207, 5.260,
    5.392, 5.478, 5.610, 5.531,
], dtype=np.float32)
GRID_DEEP = np.array([
    1.664, 1.535, 1.534, 1.796, 2.185, 2.186, 2.315, 2.448, 2.706, 2.837, 2.968, 3.227,
    3.227, 3.358, 3.490, 3.618, 3.749, 3.750, 3.749, 3.628, 3.622, 3.879, 3.880, 3.634,
    3.644, 3.756, 3.760, 3.879, 3.879, 3.888, 3.883, 3.880, 3.894, 3.801, 4.010, 3.912,
    4.012, 4.011, 3.888, 3.983, 4.013, 4.143, 4.034, 4.166, 4.271, 4.285, 4.275, 4.273,
    4.155, 4.208, 4.232, 4.270, 4.242, 4.211, 4.234, 4.404, 4.285, 4.278, 4.384, 4.363,
    4.413, 4.346, 4.422, 4.352, 4.445, 4.542, 4.553, 4.593, 4.614, 4.573, 4.546, 4.691,
    4.661, 4.650, 4.653, 4.598, 4.641, 4.709, 4.705, 4.770, 4.852, 4.785, 4.658, 4.694,
    4.718, 4.814, 4.923, 5.016, 5.189, 5.195, 5.099, 5.283, 5.185, 5.133, 5.067, 5.112,
    5.201, 5.191, 5.112, 5.161, 5.246, 5.291, 5.345, 5.273, 5.379, 5.397, 5.399, 5.448,
    5.449, 5.450, 5.340, 5.492, 5.558, 5.482, 5.642, 5.721, 5.839, 5.840, 5.900, 5.818,
    5.879, 5.833, 5.805, 5.842, 5.892, 5.917, 5.952,
], dtype=np.float32)
# fmt: on


def _mid_pattern() -> np.ndarray:
    """40 stages: early jumps, then a tail towards 1."""
    tail = 1.0 + 0.8 * np.exp(-np.arange(32) / 8.0)
    return np.r_[[1, 3, 1, 2, 1, 2, 1, 1], tail].astype(np.float32)


def _deep_pattern() -> np.ndarray:
    """A 127-stage pattern shaped like the planner's: early 3s, a tail near 1."""
    tail = 1.0 + 0.6 * np.exp(-np.arange(118) / 10.0)
    bp = np.r_[[1, 3, 1, 1, 1, 3, 1, 1, 1], tail].astype(np.float32)
    bp[[17, 40, 77]] = [4.0, 2.0, 2.0]
    return bp


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("pattern", "nbins", "grid"),
    [
        (BRANCHING, 32, GRID_SHORT),
        (_mid_pattern(), 32, GRID_MID),
        (_deep_pattern(), 16, GRID_DEEP),
    ],
    ids=["short", "mid", "deep"],
)
def test_descent_is_not_costlier_than_the_grid_search(
    backend: str, pattern: np.ndarray, nbins: int, grid: np.ndarray
) -> None:
    """At the grid schedule's own Pd, the default descent costs no more."""
    judge = _scheme(backend, seed=991, pattern=pattern, nbins=nbins)
    pd_grid, cost_grid = _judge(judge, grid)
    sol = _scheme(
        backend,
        pattern=pattern,
        nbins=nbins,
        min_pd=pd_grid,
        passes=[],
        nsignal=1 << 15,
    ).solve()
    pd, cost = _judge(judge, sol["thresholds"])
    assert pd == pytest.approx(pd_grid, rel=0.05)
    assert cost <= 1.05 * cost_grid


@pytest.mark.parametrize("backend", BACKENDS)
def test_descent_keeps_the_last_threshold_above_a_floor(backend: str) -> None:
    free = _scheme(backend).solve()
    # a floor below the free last threshold changes nothing
    low = _scheme(backend, final_threshold=1.0).solve()
    np.testing.assert_array_equal(low["thresholds"], free["thresholds"])
    floor = float(free["thresholds"][-1]) + 0.5
    fixed = _scheme(backend, final_threshold=floor).solve()
    # Never below the floor. A design may end a little above it, but not every one.
    last = _last_thresholds(backend, final_threshold=floor)
    assert np.all(last >= np.float32(floor) - 1e-5)
    assert last.min() == pytest.approx(np.float32(floor), abs=1e-4)
    assert 0.0 < fixed["diagnostics"]["pd_ceiling"] < 1.0
    assert 0.95 * MIN_PD <= fixed["pd"] <= 1.05 * MIN_PD
    # an active floor cannot improve L = C / Pd beyond sampling noise
    assert fixed["cost"] >= 0.9 * free["cost"]
    # fap: Q^-1(fap / (nbins x widths)), one-sided Gaussian tail
    by_fap = _scheme(backend, fap=1e-10).solve()
    assert by_fap["thresholds"][-1] > 6.5


@pytest.mark.skipif(
    "cuda" not in libloki.available_backends(), reason="CUDA backend not built"
)
def test_descent_fap_floor_counts_the_true_bins() -> None:
    """At 121 bins the CUDA profile is padded to 124: the fap floor counts 121
    start bins per width on both backends, so it binds at the same value."""
    free = _scheme("cpu", nbins=121).solve()
    last = {
        backend: float(_last_thresholds(backend, nbins=121, fap=1e-12).min())
        for backend in ("cpu", "cuda")
    }
    assert last["cpu"] > float(free["thresholds"][-1])  # the floor binds
    assert last["cuda"] == pytest.approx(last["cpu"], abs=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_descent_default_plan_chooses_its_start(backend: str) -> None:
    sol = _scheme(backend, passes=[]).solve()
    assert sol["delivery"] in ("met", "within_tolerance")
    assert 0.97 * MIN_PD <= sol["pd"] <= 1.05 * MIN_PD
    diag = sol["diagnostics"]
    # the cost of the smooth start over the flat one, on one noise sample
    assert diag["start_cost_ratio"] > 0.0
    # three levels (four from the flat start), each run once or twice
    nlevels = 4 if diag["start_cost_ratio"] >= 1.0 else 3
    assert nlevels <= diag["descent_passes"] <= 2 * nlevels
    assert diag["descent_moves"] > 0
    assert diag["start_kind"] in (0.0, 1.0, 2.0)
    assert diag["audit_ran"] in (0.0, 1.0)
    assert diag["audit_accepted"] in (0.0, 1.0)
    assert diag["audit_accepted"] <= diag["audit_ran"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_descent_handles_zero_terminal_weight(backend: str) -> None:
    sol = _scheme(backend, w_terminal=0.0).solve()
    assert sol["delivery"] in ("met", "within_tolerance")
    assert np.all(np.isfinite(sol["thresholds"]))
    assert 0.97 * MIN_PD <= sol["pd"] <= 1.05 * MIN_PD


@pytest.mark.parametrize("backend", BACKENDS)
def test_descent_starts_from_a_given_schedule(backend: str) -> None:
    cold = _scheme(backend).solve()
    # another seed's solution, shifted: a start that is near but not on target
    donor = _scheme(backend, seed=3).solve()["thresholds"] + np.float32(0.2)
    warm = _scheme(backend, start=donor, passes=PASSES[1:]).solve()
    assert warm["delivery"] in ("met", "within_tolerance")
    judge = _scheme(backend, seed=991)
    pd_w, cost_w = _judge(judge, warm["thresholds"])
    pd_c, cost_c = _judge(judge, cold["thresholds"])
    assert pd_w >= 0.95 * MIN_PD
    assert (cost_w / pd_w) <= 1.15 * (cost_c / pd_c)
    with pytest.raises(ValueError, match="one value per stage"):
        _scheme(backend, start=donor[:-1])


def test_descent_starts_from_zscores_of_another_bin_count() -> None:
    donor = _scheme("cpu", seed=3).solve()
    assert donor["zscores"].shape == donor["thresholds"].shape
    cold = _scheme("cpu", nbins=64).solve()
    warm = _scheme(
        "cpu",
        nbins=64,
        passes=PASSES[1:],
        start=donor["zscores"],
        start_zscores=True,
    ).solve()
    assert warm["delivery"] in ("met", "within_tolerance")
    assert 0.97 * MIN_PD <= warm["pd"] <= 1.05 * MIN_PD
    assert warm["cost"] <= 1.15 * cold["cost"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_descent_at_production_depth(backend: str) -> None:
    """127 stages with the default passes and sample (the planner's shape)."""
    sol = _scheme(
        backend,
        pattern=_deep_pattern(),
        nbins=16,
        min_pd=0.1,
        passes=[],
        nsignal=1 << 15,
    ).solve()
    assert sol["thresholds"].shape == (127,)
    assert sol["delivery"] in ("met", "within_tolerance")
    assert 0.97 * 0.1 <= sol["pd"] <= 1.05 * 0.1
    assert sol["diagnostics"]["descent_moves"] > 0


@pytest.mark.skipif(
    "cuda" not in libloki.available_backends(), reason="CUDA backend not built"
)
def test_descent_at_256_bins_on_cuda() -> None:
    """Above 128 bins the CUDA design runs the warp scorer and pruned H1."""
    scheme = _scheme("cuda", nbins=256, passes=[], nsignal=1 << 15)
    sol = scheme.solve()
    assert sol["delivery"] in ("met", "within_tolerance")
    assert 0.97 * MIN_PD <= sol["pd"] <= 1.05 * MIN_PD
    scores = scheme.simulate_h1_scores(1 << 15, 991)
    pd = float(np.mean(np.all(scores > sol["thresholds"][:, None], axis=0)))
    assert pd == pytest.approx(sol["pd"], rel=0.05)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("min_pd", [1e-3, 0.999])
def test_descent_at_the_edges_of_min_pd(backend: str, min_pd: float) -> None:
    """The pin aims at min_pd + 2 SE on one 2^17-trial bank and the report
    counts Pd on another: Pd within 2 SE +/- 4 sqrt(2) SE of min_pd."""
    sol = _scheme(backend, min_pd=min_pd).solve()
    assert sol["delivery"] in ("met", "within_tolerance")
    se = np.sqrt(min_pd * (1.0 - min_pd) / sol["pd_trials"])
    assert min_pd - 4.0 * se <= sol["pd"] <= min_pd + 8.0 * se
    assert np.all(np.isfinite(sol["thresholds"]))


def test_descent_reports_the_pin_shift_it_applies() -> None:
    # One stage with the floor just below its free threshold: the pin would
    # cross the floor, so the threshold rests on it and nothing else can
    # shift. The reported shift is the one applied (none), not a sentinel.
    def one_stage(**opts):
        pattern = np.array([2.0], dtype=np.float32)
        return _scheme("cpu", seed=5, pattern=pattern, **opts).solve()

    free = one_stage()
    assert free["diagnostics"]["pin_shift"] < 0.0
    floor = float(free["thresholds"][0]) + 0.002
    sol = one_stage(final_threshold=floor)
    assert sol["delivery"] == "met"
    assert sol["thresholds"][0] == np.float32(floor)
    assert sol["diagnostics"]["pin_shift"] == 0.0


def test_descent_reports_an_unreachable_target() -> None:
    sol = _scheme("cpu", final_threshold=9.0).solve()
    assert sol["delivery"] == "short"
    assert len(sol["thresholds"]) == 0
    assert sol["pd"] == pytest.approx(sol["diagnostics"]["pd_ceiling"])
    assert sol["pd"] < MIN_PD


BAD_SETTINGS = [
    ({"min_pd": 0.0}, "min_pd"),
    ({"min_pd": 1.0}, "min_pd"),
    ({"fap": -0.1}, "fap"),
    ({"fap": 1.0}, "fap"),
    ({"fap": float("nan")}, "fap"),
    ({"fap": 1e-9, "score_mode": "double_boxcar_glrt"}, "boxcar_glrt"),
    ({"fap": 1e-9, "score_mode": "boxcar_wlse_oup4"}, "boxcar_glrt"),
    ({"final_threshold": float("nan")}, "final_threshold"),
    ({"final_threshold": -1.0}, "final_threshold"),
    ({"nsignal": 0}, "nsignal"),
    ({"passes": [(0, 0.3, 0.1, 8, 1)]}, "ntrials"),
    ({"passes": [(1 << 21, 0.3, 0.1, 8, 1)]}, "ntrials"),
    ({"passes": [(1024, 0.0, 0.1, 8, 1)]}, "margin"),
    ({"passes": [(1024, float("nan"), 0.1, 8, 1)]}, "margin"),
    ({"passes": [(1024, 0.3, 0.0, 8, 1)]}, "step"),
    ({"passes": [(1024, 0.1, 0.3, 8, 1)]}, "below margin"),
    ({"passes": [(1024, 0.3, 0.1, 1, 8)]}, "min_block"),
    ({"passes": [(1024, 0.3, 0.1, 8, 0)]}, "min_block"),
    ({"passes": [(1024, 0.025, 0.0125, 8, 1)]}, "margin - step"),
    ({"w_terminal": float("nan")}, "w_terminal"),
    ({"w_terminal": -1.0}, "w_terminal"),
    ({"nbins": 2000}, "nbins"),
    ({"ref_ducy": 0.0}, "ref_ducy"),
    ({"wtsp": 0.0}, "wtsp"),
    ({"snr_final": float("nan")}, "finite"),
    ({"start": [1.0] * (len(BRANCHING) - 1)}, "one value per stage"),
    ({"start": [float("nan")] * len(BRANCHING)}, "finite"),
]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(("opts", "match"), BAD_SETTINGS)
def test_descent_rejects_bad_settings_at_construction(
    backend: str, opts: dict, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _scheme(backend, **opts)


@pytest.mark.parametrize("backend", BACKENDS)
def test_descent_reads_a_strided_branching_pattern(backend: str) -> None:
    """A view with a stride, and another dtype, give the same design."""
    padded = np.full(2 * len(BRANCHING), 7.0, dtype=np.float32)
    padded[::2] = BRANCHING
    expected = _scheme(backend).solve()["thresholds"]
    for pattern in (padded[::2], BRANCHING[::-1][::-1], BRANCHING.astype(np.float64)):
        view = _scheme(backend, pattern=pattern)
        np.testing.assert_array_equal(view.branching_pattern, BRANCHING)
        np.testing.assert_array_equal(view.solve()["thresholds"], expected)


def test_descent_rejects_a_two_dimensional_schedule() -> None:
    """One value per stage: a 2-D array must not pass as a longer schedule."""
    square = np.ones((2, len(BRANCHING)), dtype=np.float32)
    with pytest.raises(ValueError, match="branching_pattern must be one-dim"):
        _scheme("cpu", pattern=square)
    with pytest.raises(ValueError, match="thresholds must be one-dim"):
        _scheme("cpu").evaluate(square, 64)


DOUBLE_PROFILE = {"sep": 0.45, "amp_ratio": 0.7, "ducy1": 0.05, "ducy2": 0.08}


@pytest.mark.parametrize("backend", BACKENDS)
def test_descent_with_the_double_boxcar_score(backend: str) -> None:
    opts = {"score_mode": "double_boxcar_glrt", "nbins": 64}
    scheme = _scheme(backend, double_profile=DOUBLE_PROFILE, **opts)
    sol = scheme.solve()
    assert sol["delivery"] in ("met", "within_tolerance")
    assert 0.97 * MIN_PD <= sol["pd"] <= 1.05 * MIN_PD
    # The tuple (sep, amp_ratio, ducy1, ducy2) and the dict are the same spec.
    same = _scheme(backend, double_profile=tuple(DOUBLE_PROFILE.values()), **opts)
    np.testing.assert_array_equal(same.profile, scheme.profile)
    np.testing.assert_array_equal(same.solve()["thresholds"], sol["thresholds"])
    # Without a spec the signal is the single peak of ref_ducy.
    single = _scheme(backend, **opts)
    assert not np.array_equal(single.profile, scheme.profile)


@pytest.mark.parametrize(
    ("profile", "match"),
    [
        ({"sep": 0.0}, "sep"),
        ({"amp_ratio": -1.0}, "amp_ratio"),
        ({"ducy1": 1.5}, "ducy"),
        ({"separation": 0.5}, "unknown key"),
        ((0.5, 1.0, 0.05), "4"),
    ],
)
def test_descent_rejects_a_bad_double_profile(profile, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _scheme("cpu", double_profile=profile)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("nbins", [121, 512, 1000, 1024])
def test_descent_at_large_and_unpadded_bin_counts(backend: str, nbins: int) -> None:
    scheme = _scheme(backend, nbins=nbins, passes=PASSES[:1], nsignal=4096)
    assert scheme.profile.shape == (nbins,)
    sol = scheme.solve()
    assert sol["thresholds"].shape == (len(BRANCHING),)
    assert np.all(np.isfinite(sol["thresholds"]))
    assert np.all(np.isfinite(sol["zscores"]))
    assert sol["pd"] == pytest.approx(MIN_PD, rel=0.1)
