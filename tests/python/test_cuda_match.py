"""Test CUDA implementations match CPU implementations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import h5py
import numpy as np
import pytest

from loki import libloki

if "cuda" not in libloki.available_backends():
    pytest.skip("CUDA backend not built", allow_module_level=True)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

# Jerk, acceleration and frequency around 143.5 Hz over 2^23 samples.
JERK_LIMITS = [
    (-1.0, 1.0),
    (-318.435456, 218.435456),
    (143.47632976887957, 143.52367023112043),
]


@pytest.mark.parametrize(
    ("kind", "decimal"),
    [("time", 5), ("fourier", 1)],
)
def test_brute_fold_variants_cuda(
    mock_data: tuple[np.ndarray, np.ndarray],
    default_params: dict[str, Any],
    kind: str,
    decimal: int,
) -> None:
    """Test CUDA brute fold matches CPU version."""
    ts_e, ts_v = mock_data
    freqs_arr = np.linspace(140, 145, 50)
    segment_len = default_params["nsamps"] // 2**13
    t_ref = 0.0
    fold_fn: Callable = (
        libloki.fold.compute_brute_fold_time
        if kind == "time"
        else libloki.fold.compute_brute_fold_fourier
    )
    out_cpp = fold_fn(
        ts_e,
        ts_v,
        freqs_arr,
        segment_len=segment_len,
        nbins=default_params["nbins"],
        tsamp=default_params["tsamp"],
        t_ref=t_ref,
        nthreads=1,
    )
    out_cuda = fold_fn(
        ts_e,
        ts_v,
        freqs_arr,
        segment_len=segment_len,
        nbins=default_params["nbins"],
        tsamp=default_params["tsamp"],
        t_ref=t_ref,
        backend="cuda",
        device=0,
    )
    np.testing.assert_array_almost_equal(out_cuda, out_cpp, decimal=decimal)


@pytest.mark.parametrize(("use_fourier"), [False, True])
def test_ffa_freq_cuda(
    mock_data: tuple[np.ndarray, np.ndarray],
    default_params: dict[str, Any],
    *,
    use_fourier: bool,
) -> None:
    ts_e, ts_v = mock_data
    param_limits = [(143.0, 144.0)]
    cfg = libloki.configs.PulsarSearchConfig(
        eta=1,
        param_limits=param_limits,
        use_fourier=use_fourier,
        nthreads=1,
        **default_params,
    )
    if use_fourier:
        out_cpu, _ = libloki.ffa.compute_ffa_fourier(ts_e, ts_v, cfg, quiet=True)
        out_cuda, _ = libloki.ffa.compute_ffa_fourier(
            ts_e,
            ts_v,
            cfg,
            quiet=True,
            backend="cuda",
            device=0,
        )
        np.testing.assert_allclose(out_cuda, out_cpu, atol=5.0)
    else:
        out_cpu, _ = libloki.ffa.compute_ffa_time(ts_e, ts_v, cfg, quiet=True)
        out_cuda, _ = libloki.ffa.compute_ffa_time(
            ts_e,
            ts_v,
            cfg,
            quiet=True,
            backend="cuda",
            device=0,
        )
        np.testing.assert_array_almost_equal(out_cuda, out_cpu, decimal=3)


def test_ffa_freq_fourier_return_to_time_cuda(
    mock_data: tuple[np.ndarray, np.ndarray],
    default_params: dict[str, Any],
) -> None:
    ts_e, ts_v = mock_data
    param_limits = [(143.0, 144.0)]
    cfg = libloki.configs.PulsarSearchConfig(
        eta=1,
        param_limits=param_limits,
        use_fourier=True,
        nthreads=1,
        **default_params,
    )
    out_cpu, _ = libloki.ffa.compute_ffa_fourier_return_to_time(
        ts_e,
        ts_v,
        cfg,
        quiet=True,
    )
    out_cuda, _ = libloki.ffa.compute_ffa_fourier_return_to_time(
        ts_e,
        ts_v,
        cfg,
        quiet=True,
        backend="cuda",
        device=0,
    )
    np.testing.assert_allclose(out_cuda, out_cpu, rtol=0.05, atol=1.0)


@pytest.mark.parametrize(("use_fourier"), [False, True])
def test_ffa_accel_cuda_vs_cpu(
    mock_data: tuple[np.ndarray, np.ndarray],
    default_params: dict[str, Any],
    *,
    use_fourier: bool,
) -> None:
    """Test CUDA FFA matches CPU for acceleration search."""
    ts_e, ts_v = mock_data
    param_limits = [(-50.0, 50.0), (143.5, 144.0)]
    cfg = libloki.configs.PulsarSearchConfig(
        eta=2,
        param_limits=param_limits,
        use_fourier=use_fourier,
        nthreads=1,
        **default_params,
    )
    if use_fourier:
        out_cpu, _ = libloki.ffa.compute_ffa_fourier(ts_e, ts_v, cfg, quiet=True)
        out_cuda, _ = libloki.ffa.compute_ffa_fourier(
            ts_e,
            ts_v,
            cfg,
            quiet=True,
            backend="cuda",
            device=0,
        )
        np.testing.assert_allclose(out_cuda, out_cpu, atol=5.0)
    else:
        out_cpu, _ = libloki.ffa.compute_ffa_time(ts_e, ts_v, cfg, quiet=True)
        out_cuda, _ = libloki.ffa.compute_ffa_time(
            ts_e,
            ts_v,
            cfg,
            quiet=True,
            backend="cuda",
            device=0,
        )
        np.testing.assert_array_almost_equal(out_cuda, out_cpu, decimal=3)


def test_ffa_accel_fourier_return_to_time_cuda(
    mock_data: tuple[np.ndarray, np.ndarray],
    default_params: dict[str, Any],
) -> None:
    ts_e, ts_v = mock_data
    param_limits = [(-50.0, 50.0), (143.5, 144.0)]
    cfg = libloki.configs.PulsarSearchConfig(
        eta=2,
        param_limits=param_limits,
        use_fourier=True,
        nthreads=1,
        **default_params,
    )
    out_cpu, _ = libloki.ffa.compute_ffa_fourier_return_to_time(
        ts_e,
        ts_v,
        cfg,
        quiet=True,
    )
    out_cuda, _ = libloki.ffa.compute_ffa_fourier_return_to_time(
        ts_e,
        ts_v,
        cfg,
        quiet=True,
        backend="cuda",
        device=0,
    )
    np.testing.assert_allclose(out_cuda, out_cpu, rtol=0.05, atol=1.0)


@pytest.mark.parametrize(("use_fourier"), [False, True])
def test_ffa_jerk_cuda(
    mock_data: tuple[np.ndarray, np.ndarray],
    default_params: dict[str, Any],
    *,
    use_fourier: bool,
) -> None:
    ts_e, ts_v = mock_data
    param_limits = JERK_LIMITS
    # eta 2 covers the same paths as eta 1 with an 8x smaller grid; at eta 1
    # comparing the 0.7G-element folds dominated the suite's runtime.
    cfg = libloki.configs.PulsarSearchConfig(
        eta=2,
        param_limits=param_limits,
        use_fourier=use_fourier,
        nthreads=1,
        **default_params,
    )
    if use_fourier:
        out_cpu, _ = libloki.ffa.compute_ffa_fourier(ts_e, ts_v, cfg, quiet=True)
        out_cuda, _ = libloki.ffa.compute_ffa_fourier(
            ts_e,
            ts_v,
            cfg,
            quiet=True,
            backend="cuda",
            device=0,
        )
        np.testing.assert_allclose(out_cuda, out_cpu, atol=5.0)
    else:
        out_cpu, _ = libloki.ffa.compute_ffa_time(ts_e, ts_v, cfg, quiet=True)
        out_cuda, _ = libloki.ffa.compute_ffa_time(
            ts_e,
            ts_v,
            cfg,
            quiet=True,
            backend="cuda",
            device=0,
        )
        np.testing.assert_array_almost_equal(out_cuda, out_cpu, decimal=3)


def test_ffa_jerk_fourier_return_to_time_cuda(
    mock_data: tuple[np.ndarray, np.ndarray],
    default_params: dict[str, Any],
) -> None:
    ts_e, ts_v = mock_data
    param_limits = JERK_LIMITS
    cfg = libloki.configs.PulsarSearchConfig(
        eta=4,
        param_limits=param_limits,
        use_fourier=True,
        nthreads=1,
        **default_params,
    )
    out_cpu, _ = libloki.ffa.compute_ffa_fourier_return_to_time(
        ts_e,
        ts_v,
        cfg,
        quiet=True,
    )
    out_cuda, _ = libloki.ffa.compute_ffa_fourier_return_to_time(
        ts_e,
        ts_v,
        cfg,
        quiet=True,
        backend="cuda",
        device=0,
    )
    np.testing.assert_allclose(out_cuda, out_cpu, atol=1.0)


@pytest.mark.parametrize("use_fourier", [False, True])
def test_ffa_scores_cuda_vs_cpu(
    mock_data: tuple[np.ndarray, np.ndarray],
    default_params: dict[str, Any],
    *,
    use_fourier: bool,
) -> None:
    """Test CUDA compute_ffa_scores matches CPU."""
    ts_e, _ = mock_data
    ts_v = np.ones_like(ts_e)
    param_limits = [(143.0, 144.0)]
    cfg = libloki.configs.PulsarSearchConfig(
        eta=1,
        param_limits=param_limits,
        use_fourier=use_fourier,
        nthreads=1,
        **default_params,
    )
    scores_cpu, _ = libloki.ffa.compute_ffa_scores(
        ts_e,
        ts_v,
        cfg,
        quiet=True,
        backend="cpu",
    )
    scores_cuda, _ = libloki.ffa.compute_ffa_scores(
        ts_e,
        ts_v,
        cfg,
        quiet=True,
        backend="cuda",
        device=0,
    )
    # The GPU validation measured < 1e-4 absolute difference (time and Fourier).
    np.testing.assert_allclose(scores_cuda, scores_cpu, rtol=1e-3, atol=1e-2)


def test_snr_boxcar_2d_cuda_vs_cpu() -> None:
    """Test 2D boxcar scoring CPU vs CUDA parity."""
    np.random.seed(42)
    folds = np.random.randn(32, 64).astype(np.float32)
    widths = np.array([1, 2, 4, 8], dtype=np.uint64)

    # Per-width
    scores_cpu = libloki.scores.snr_boxcar_2d(folds, widths, backend="cpu")
    scores_cuda = libloki.scores.snr_boxcar_2d(folds, widths, backend="cuda", device=0)
    np.testing.assert_allclose(scores_cuda, scores_cpu, rtol=1e-4, atol=1e-4)

    # Max
    max_cpu = libloki.scores.snr_boxcar_2d_max(folds, widths, backend="cpu")
    max_cuda = libloki.scores.snr_boxcar_2d_max(folds, widths, backend="cuda", device=0)
    np.testing.assert_allclose(max_cuda, max_cpu, rtol=1e-4, atol=1e-4)


def test_snr_boxcar_3d_cuda_vs_cpu() -> None:
    """Test 3D boxcar scoring CPU vs CUDA parity."""
    np.random.seed(42)
    # 3D folds shape: (nprofiles, 2, nbins) where channel 0 is signal, channel 1 is positive variance
    signal = np.random.randn(16, 64).astype(np.float32)
    variance = np.ones((16, 64), dtype=np.float32)
    folds = np.stack([signal, variance], axis=1)
    widths = np.array([1, 2, 4, 8], dtype=np.uint64)

    # Per-width
    scores_cpu = libloki.scores.snr_boxcar_3d(folds, widths, backend="cpu")
    scores_cuda = libloki.scores.snr_boxcar_3d(folds, widths, backend="cuda", device=0)
    np.testing.assert_allclose(scores_cuda, scores_cpu, rtol=1e-4, atol=1e-4)

    # Max
    max_cpu = libloki.scores.snr_boxcar_3d_max(folds, widths, backend="cpu")
    max_cuda = libloki.scores.snr_boxcar_3d_max(folds, widths, backend="cuda", device=0)
    np.testing.assert_allclose(max_cuda, max_cpu, rtol=1e-4, atol=1e-4)


def test_snr_boxcar_3d_max_score_mode_cuda_vs_cpu() -> None:
    """The double-boxcar score_mode of snr_boxcar_3d_max matches across backends."""
    rng = np.random.default_rng(7)
    signal = rng.standard_normal((16, 64)).astype(np.float32)
    variance = np.ones((16, 64), dtype=np.float32)
    folds = np.stack([signal, variance], axis=1)
    widths = np.array([1, 2, 4, 8, 12], dtype=np.uint64)
    single = libloki.scores.snr_boxcar_3d_max(folds, widths, backend="cpu")
    same = libloki.scores.snr_boxcar_3d_max(
        folds, widths, score_mode="boxcar_glrt", backend="cpu"
    )
    np.testing.assert_array_equal(same, single)
    dbl_cpu = libloki.scores.snr_boxcar_3d_max(
        folds, widths, score_mode="double_boxcar_glrt", double_c2=0.0, backend="cpu"
    )
    dbl_cuda = libloki.scores.snr_boxcar_3d_max(
        folds,
        widths,
        score_mode="double_boxcar_glrt",
        double_c2=0.0,
        backend="cuda",
        device=0,
    )
    np.testing.assert_allclose(dbl_cuda, dbl_cpu, rtol=1e-5, atol=1e-5)
    assert np.all(dbl_cpu >= single - 1e-5)
    big = libloki.scores.snr_boxcar_3d_max(
        folds, widths, score_mode="double_boxcar_glrt", double_c2=1e6, backend="cpu"
    )
    np.testing.assert_allclose(big, single, atol=1e-5)


def test_snr_boxcar_more_bins_than_shared_memory() -> None:
    """Profiles too long for the shared memory of a block score as on the CPU."""
    rng = np.random.default_rng(11)
    nbins = 1 << 15
    signal = rng.standard_normal((5, nbins)).astype(np.float32)
    variance = rng.uniform(0.5, 1.5, (5, nbins)).astype(np.float32)
    folds = np.stack([signal, variance], axis=1)
    widths = np.array([1, 100, 20000], dtype=np.uint64)
    calls = (
        lambda b: libloki.scores.snr_boxcar_2d(signal, widths, backend=b),
        lambda b: libloki.scores.snr_boxcar_3d(folds, widths, backend=b),
        lambda b: libloki.scores.snr_boxcar_3d_max(
            folds, widths, score_mode="double_boxcar_glrt", backend=b
        ),
    )
    for call in calls:
        np.testing.assert_allclose(call("cuda"), call("cpu"), rtol=1e-3)


@pytest.mark.parametrize("use_fourier", [False, True])
def test_ffa_accel_sweep_cuda_vs_cpu(tmp_path: Path, *, use_fourier: bool) -> None:
    """Both backends keep the same hits of a chunk: those of its own band."""
    rng = np.random.default_rng(3)
    ts_e = rng.normal(size=2**19).astype(np.float32)
    ts_v = np.ones_like(ts_e)
    cfg = libloki.configs.PulsarSearchConfig(
        nsamps=ts_e.size,
        tsamp=64e-6,
        nbins=54,
        eta=0.5,
        param_limits=np.array([[-9000.0, 9000.0], [99.0, 101.0]]),
        ducy_max=0.2,
        wtsp=1.2,
        use_fourier=use_fourier,
        nthreads=1,
        max_process_memory_gb=4.0,
        snr_min=4.5,
    )
    found = {}
    for backend in ("cpu", "cuda"):
        sweep = libloki.ffa.FFAFreqSweep(cfg, show_progress=False, backend=backend)
        sweep.execute(ts_e, ts_v, str(tmp_path), backend)
        with h5py.File(tmp_path / f"{backend}_ffa_results.h5", "r") as handle:
            hits = handle["detections"]
            keys = np.column_stack([hits["param_sets"][:], hits["width"][:]])
            order = np.lexsort(keys.T)
            found[backend] = (keys[order], hits["snr"][:][order])
    assert len(found["cpu"][1]) > 0
    np.testing.assert_array_equal(found["cuda"][0], found["cpu"][0])
    np.testing.assert_allclose(found["cuda"][1], found["cpu"][1], rtol=1e-5)
