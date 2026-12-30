"""CI-sized EP injection-recovery harness (1 thread, multiple bands/frequencies)."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from loki import libloki

NSAMPS = 1 << 16
DT = 64e-6
T_REF = 0.5 * NSAMPS * DT


def _cuda_built() -> bool:
    return "cuda" in libloki.available_backends()


def _white_noise(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    ts_e = rng.standard_normal(NSAMPS).astype(np.float32)
    ts_v = np.ones(NSAMPS, dtype=np.float32)
    return ts_e, ts_v


def _read_traces(result_h5: Path) -> list[np.ndarray]:
    traces = []
    with h5py.File(result_h5, "r") as h:
        for chunk in h["chunks"].values():
            for run in chunk["runs"].values():
                assert "injection_trace" in run
                traces.append(run["injection_trace"][:])
    return traces


def test_pulse_inject_linear_in_snr() -> None:
    ts_v = np.ones(NSAMPS, dtype=np.float32)
    ts_v[5000:8000] = 0.0
    e1 = np.zeros(NSAMPS, dtype=np.float32)
    e2 = np.zeros(NSAMPS, dtype=np.float32)
    mod = libloki.simulation.ModulatorParams()
    mod.acc = 12.0
    cfg1 = libloki.simulation.PulseSignalConfig(
        1.0 / 142.3, DT, NSAMPS, 10.0, 0.1, "derivative", mod, T_REF, 3
    )
    cfg2 = libloki.simulation.PulseSignalConfig(
        1.0 / 142.3, DT, NSAMPS, 25.0, 0.1, "derivative", mod, T_REF, 3
    )
    s1 = cfg1.inject(e1, ts_v, nbins=32)
    s2 = cfg2.inject(e2, ts_v, nbins=32)
    assert s2 == pytest.approx(2.5 * s1, rel=1e-5)
    assert np.all(e1[5000:8000] == 0.0)
    np.testing.assert_allclose(e2, 2.5 * e1, atol=1e-5)


def test_pulse_inject_refuses_a_copy() -> None:
    # inject writes ts_e in place: a float64 or strided array must raise
    # rather than receive the pulse in a converted copy.
    ts_v = np.ones(NSAMPS, dtype=np.float32)
    mod = libloki.simulation.ModulatorParams()
    cfg = libloki.simulation.PulseSignalConfig(
        1.0 / 142.3, DT, NSAMPS, 10.0, 0.1, "derivative", mod, T_REF, 3
    )
    with pytest.raises(TypeError):
        cfg.inject(np.zeros(NSAMPS, dtype=np.float64), ts_v, nbins=32)
    with pytest.raises(TypeError):
        cfg.inject(np.zeros(2 * NSAMPS, dtype=np.float32)[::2], ts_v, nbins=32)


@pytest.mark.parametrize("freq", [141.7, 143.9])
@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_ep_injection_harness_accel_band(
    tmp_path: Path, freq: float, backend: str
) -> None:
    """Tracks a bright accel pulse across levels at two frequencies (1 thread)."""
    if backend == "cuda" and not _cuda_built():
        pytest.skip("CUDA backend not built")
    ts_e, ts_v = _white_noise(seed=11)
    mod = libloki.simulation.ModulatorParams()
    mod.acc = 5.0
    pcfg = libloki.simulation.PulseSignalConfig(
        1.0 / freq, DT, NSAMPS, 16.0, 0.1, "derivative", mod, T_REF, 11
    )
    pcfg.inject(ts_e, ts_v, nbins=32)

    truth = libloki.prune.InjectionTruth()
    truth.freq = freq
    truth.t_ref = T_REF
    truth.snr = 16.0
    truth.ducy = 0.1
    truth.acc = 5.0
    truth.cell_tol = 1.5

    limits = np.array([[-10.0, 10.0], [140.0, 145.0]], dtype=np.float64)
    cfg = libloki.configs.PulsarSearchConfig(
        nsamps=NSAMPS,
        tsamp=DT,
        nbins=32,
        eta=1.0,
        param_limits=limits,
        ducy_max=0.3,
        use_fourier=False,
        nthreads=1,
        max_process_memory_gb=4.0,
        bseg_brute=1024,
        nsegments=8,
        prune_poly_order=2,
    )
    assert not cfg.use_boxcar_kadane
    sweep = libloki.prune.EPFreqSweep(
        cfg,
        min_pd=0.5,
        show_progress=False,
        ref_segs=[2, 4],
        backend=backend,
    )
    sweep.set_injection_truth(truth)
    sweep.execute(ts_e, ts_v, str(tmp_path), f"acc_{backend}_{freq}")
    traces = _read_traces(tmp_path / f"acc_{backend}_{freq}_ep_results.h5")
    assert len(traces) == 2
    recovered = sum(
        int(tr[-1]["level"] == 7 and tr[-1]["n_in_box"] > 0) for tr in traces
    )
    assert recovered == 2
    for tr in traces:
        assert len(tr) == 8
        assert tr[-1]["in_box_score"] > 10.0


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_late_archive_top_k_config_and_rescue(tmp_path: Path, backend: str) -> None:
    """Greedy top-K late archive rescues late-pruned signals and disables at 0."""
    if backend == "cuda" and not _cuda_built():
        pytest.skip("CUDA backend not built")
    ts_e, ts_v = _white_noise(seed=77)
    mod = libloki.simulation.ModulatorParams()
    mod.acc = 4.0
    pcfg = libloki.simulation.PulseSignalConfig(
        1.0 / 142.3, DT, NSAMPS, 18.0, 0.1, "derivative", mod, T_REF, 77
    )
    pcfg.inject(ts_e, ts_v, nbins=32)

    limits = np.array([[-10.0, 10.0], [140.0, 145.0]], dtype=np.float64)
    base_cfg = libloki.configs.PulsarSearchConfig(
        nsamps=NSAMPS,
        tsamp=DT,
        nbins=32,
        eta=1.0,
        param_limits=limits,
        ducy_max=0.3,
        use_fourier=False,
        nthreads=1,
        max_process_memory_gb=4.0,
        bseg_brute=1024,
        nsegments=8,
        prune_poly_order=2,
    )
    assert base_cfg.late_archive_top_k == 64
    assert base_cfg.with_late_archive_top_k(0).late_archive_top_k == 0

    spike = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 99.0, 7.0], dtype=np.float32)

    def _run(top_k: int) -> np.ndarray:
        cfg = base_cfg.with_late_archive_top_k(top_k)
        out = tmp_path / f"{backend}_k{top_k}"
        out.mkdir()
        ep = libloki.prune.EPMultiPassTime(
            cfg,
            spike,
            ref_segs=[4],
            max_sugg=1 << 14,
            batch_size=1024,
            show_progress=False,
            backend=backend,
        )
        ep.execute(ts_e, ts_v, str(out), "la")
        with h5py.File(out / "la_pruning_nstages_8_results.h5", "r") as h:
            return h["runs/004_00/scores"][:]

    assert len(_run(0)) == 0
    rescued = _run(16)
    assert len(rescued) > 0
    assert float(rescued.max()) > 12.0


@pytest.mark.parametrize("freq", [141.5, 144.1])
def test_ep_injection_harness_circular_band(tmp_path: Path, freq: float) -> None:
    """Tracks a 5-parameter circular-band injection at two frequencies (1 thread)."""
    ts_e, ts_v = _white_noise(seed=17)
    orbit = {"p_orb_min": 1000.0 * NSAMPS * DT, "m_c_max": 0.05, "m_p_min": 1.2}
    p_orb = 1500.0 * NSAMPS * DT
    x_orb = libloki.prune.InjectionTruth.circular_x_orb(p_orb, 0.04, 1.4, 1.0)
    mod = libloki.simulation.ModulatorParams()
    mod.p_orb = p_orb
    mod.x_orb = x_orb
    mod.psi = 0.4
    pcfg = libloki.simulation.PulseSignalConfig(
        1.0 / freq, DT, NSAMPS, 18.0, 0.1, "circular", mod, T_REF, 17
    )
    pcfg.inject(ts_e, ts_v, nbins=32)

    truth = libloki.prune.InjectionTruth()
    truth.freq = freq
    truth.t_ref = T_REF
    truth.snr = 18.0
    truth.ducy = 0.1
    truth.circular = True
    truth.p_orb = p_orb
    truth.x_orb = x_orb
    truth.psi = 0.4
    truth.cell_tol = 1.5

    limits = libloki.configs.circular_param_limits(140.0, 145.0, poly_order=5, **orbit)
    cfg = libloki.configs.PulsarSearchConfig(
        nsamps=NSAMPS,
        tsamp=DT,
        nbins=32,
        eta=1.0,
        param_limits=limits,
        ducy_max=0.3,
        use_fourier=False,
        nthreads=1,
        max_process_memory_gb=4.0,
        bseg_brute=1024,
        nsegments=8,
        prune_poly_order=5,
        **orbit,
    )
    sweep = libloki.prune.EPFreqSweep(
        cfg, min_pd=0.5, show_progress=False, ref_segs=[4], backend="cpu"
    )
    sweep.set_injection_truth(truth)
    sweep.execute(ts_e, ts_v, str(tmp_path), f"circ_{freq}")
    traces = _read_traces(tmp_path / f"circ_{freq}_ep_results.h5")
    assert len(traces) == 1
    tr = traces[0]
    assert len(tr) == 8
    assert tr[-1]["n_in_box"] > 0
    assert tr[-1]["in_box_score"] > 10.0


def test_ep_injection_harness_records_pruned_loss(tmp_path: Path) -> None:
    """A sub-threshold pulse is tracked until pruned and reports deepest < M-1."""
    ts_e, ts_v = _white_noise(seed=23)
    mod = libloki.simulation.ModulatorParams()
    mod.acc = 5.0
    pcfg = libloki.simulation.PulseSignalConfig(
        1.0 / 142.3, DT, NSAMPS, 1.5, 0.1, "derivative", mod, T_REF, 23
    )
    pcfg.inject(ts_e, ts_v, nbins=32)

    truth = libloki.prune.InjectionTruth()
    truth.freq = 142.3
    truth.t_ref = T_REF
    truth.snr = 1.5
    truth.ducy = 0.1
    truth.acc = 5.0
    truth.cell_tol = 1.5

    limits = np.array([[-10.0, 10.0], [140.0, 145.0]], dtype=np.float64)
    cfg = libloki.configs.PulsarSearchConfig(
        nsamps=NSAMPS,
        tsamp=DT,
        nbins=32,
        eta=1.0,
        param_limits=limits,
        ducy_max=0.3,
        use_fourier=False,
        nthreads=1,
        max_process_memory_gb=4.0,
        bseg_brute=1024,
        nsegments=8,
        prune_poly_order=2,
    )
    sweep = libloki.prune.EPFreqSweep(
        cfg, min_pd=0.5, show_progress=False, ref_segs=[4], backend="cpu"
    )
    sweep.set_injection_truth(truth)
    sweep.execute(ts_e, ts_v, str(tmp_path), "weak")
    traces = _read_traces(tmp_path / "weak_ep_results.h5")
    assert len(traces) == 1
    tr = traces[0]
    # Present in seeds (level 0), pruned before final level 7.
    assert tr[0]["n_in_box"] > 0
    in_box_levels = [int(r["level"]) for r in tr if r["n_in_box"] > 0]
    assert max(in_box_levels) < 7
