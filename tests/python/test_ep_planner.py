from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from loki import libloki


def _search_config(
    nthreads: int, target_snr: float | None = None, snr_min: float = 7.0
) -> libloki.configs.PulsarSearchConfig:
    return libloki.configs.PulsarSearchConfig(
        nsamps=1 << 16,
        tsamp=64e-6,
        nbins=32,
        eta=1.0,
        param_limits=np.array([[-10.0, 10.0], [140.0, 145.0]], dtype=np.float64),
        ducy_max=0.3,
        use_fourier=False,
        nthreads=nthreads,
        max_process_memory_gb=4.0,
        bseg_brute=1024,
        nsegments=8,
        prune_poly_order=2,
        target_snr=target_snr,
        snr_min=snr_min,
    )


def _pd_upper(min_pd: float, pd_se: float) -> float:
    """Highest Pd a "pin" design plausibly reports: it pins at min_pd + 2 SE
    on one bank and counts Pd on another of the same size (pd_se), so
    2 SE + 4 sqrt(2) SE above min_pd."""
    return min_pd + 8.0 * pd_se


def test_ep_region_planner_accepts_workers_and_rfi_config() -> None:
    cfg = _search_config(nthreads=2)
    rfi = libloki.prune.PruneRFIConfig(harvest_scheme=[5.0], max_harvests=64)
    planner = libloki.prune.EPRegionPlannerTime(cfg, rfi_config=rfi, n_workers=1)
    assert planner.nchunks >= 1
    assert 0.0 < planner.stats.max_memory_gb <= 4.0
    for chunk in planner.chunk_cfgs:
        assert chunk.chunk_memory_gb <= planner.stats.max_memory_gb
        assert chunk.ffa_transient_bytes == 0
        # An ample limit prunes every seed of a run at once.
        assert list(chunk.seed_slice_edges) == []
        assert chunk.held_final_leaves == 0
    assert all(c.n_seed_slices == 1 for c in planner.stats.chunk_stats)


@pytest.mark.skipif(
    "cuda" not in libloki.available_backends(),
    reason="CUDA backend not built",
)
def test_ep_region_planner_cuda_rejects_the_impulsive_veto() -> None:
    cfg = _search_config(nthreads=1)
    rfi = libloki.prune.PruneRFIConfig(impulsive_veto=True)
    with pytest.raises(ValueError):  # noqa: PT011
        libloki.prune.EPRegionPlannerTime(cfg, rfi_config=rfi, backend="cuda")


def _cuda_built() -> bool:
    return "cuda" in libloki.available_backends()


@pytest.mark.skipif(not _cuda_built(), reason="CUDA backend not built")
def test_ep_region_planner_cuda_fits_the_device_budget(tmp_path: Path) -> None:
    cfg = _search_config(nthreads=4)
    planner = libloki.prune.EPRegionPlannerTime(cfg, backend="cuda", device=0)
    assert planner.nchunks >= 1
    stats = planner.stats
    assert 0.0 < stats.max_memory_gb <= stats.memory_limit_gb <= 4.0
    for chunk in planner.chunk_cfgs:
        assert chunk.chunk_memory_gb <= stats.memory_limit_gb
        assert chunk.ffa_transient_bytes > 0
        assert len(chunk.threshold_scheme) > 0

    # A plan written on CUDA loads on the CUDA backend and on the CPU: the peak
    # is rechecked with the policy of the backend that loads it.
    cache = tmp_path / "plan_cuda.h5"
    planner.save_cache(str(cache))
    reloaded = libloki.prune.EPRegionPlannerTime(
        cfg,
        plan_cache_file=str(cache),
        backend="cuda",
    )
    assert reloaded.nchunks == planner.nchunks
    for chunk, cached in zip(planner.chunk_cfgs, reloaded.chunk_cfgs, strict=True):
        assert cached.pd == chunk.pd
        assert cached.pd_se == chunk.pd_se
    on_cpu = libloki.prune.EPRegionPlannerTime(cfg, plan_cache_file=str(cache))
    assert on_cpu.nchunks == planner.nchunks
    for cpu_chunk, cuda_chunk in zip(
        on_cpu.chunk_cfgs, planner.chunk_cfgs, strict=True
    ):
        assert cpu_chunk.predicted_live == cuda_chunk.predicted_live
        assert cpu_chunk.max_sugg >= cpu_chunk.predicted_live
        assert cpu_chunk.max_sugg < cuda_chunk.max_sugg


def test_ep_region_planner_rejects_unknown_backend() -> None:
    cfg = _search_config(nthreads=1)
    with pytest.raises(ValueError, match="backend"):
        libloki.prune.EPRegionPlannerTime(cfg, backend="tpu")


@pytest.mark.skipif(not _cuda_built(), reason="CUDA backend not built")
def test_ep_freq_sweep_cuda_runs_and_rejects_the_veto(tmp_path: Path) -> None:
    cfg = _search_config(nthreads=1)
    rng = np.random.default_rng(0)
    ts_e = rng.standard_normal(1 << 16).astype(np.float32)
    ts_v = np.ones(1 << 16, dtype=np.float32)

    sweep = libloki.prune.EPFreqSweep(
        cfg,
        show_progress=False,
        ref_segs=[4],
        backend="cuda",
    )
    sweep.execute(ts_e, ts_v, str(tmp_path), "py_cuda")
    assert (tmp_path / "py_cuda_ep_results.h5").exists()

    rfi = libloki.prune.PruneRFIConfig(impulsive_veto=True)
    with pytest.raises(ValueError, match="impulsive_veto"):
        libloki.prune.EPFreqSweep(cfg, rfi_config=rfi, backend="cuda")


def test_ep_planner_seeded_forecast_and_run_aware_cache(tmp_path: Path) -> None:
    cfg = _search_config(nthreads=1)
    planner = libloki.prune.EPRegionPlannerTime(cfg, ref_segs=[0])
    second = libloki.prune.EPRegionPlannerTime(cfg, ref_segs=[0])
    assert planner.nchunks == second.nchunks
    for first, other in zip(planner.chunk_cfgs, second.chunk_cfgs, strict=True):
        assert first.max_sugg == other.max_sugg
        assert first.predicted_peak == other.predicted_peak
        assert first.predicted_live == other.predicted_live
        assert first.batch_size == other.batch_size
        assert first.pd == other.pd
        assert first.threshold_scheme == other.threshold_scheme
        # The ring is sized in multiples of 1024 leaves, not powers of two.
        assert first.max_sugg % 1024 == 0
        assert first.max_sugg > first.predicted_live
    cache = tmp_path / "run_plan.h5"
    planner.save_cache(str(cache))
    with pytest.raises(ValueError, match="ref_segs"):
        libloki.prune.EPRegionPlannerTime(cfg, ref_segs=[4], plan_cache_file=cache)


@pytest.mark.parametrize("kwargs", [{"n_runs": 9}, {"ref_segs": [8]}])
def test_ep_sweep_rejects_invalid_runs_at_construction(kwargs: dict) -> None:
    cfg = _search_config(nthreads=1)
    with pytest.raises((ValueError, RuntimeError), match="n_runs|ref_segs"):
        libloki.prune.EPFreqSweep(cfg, **kwargs)


def test_ep_target_snr_is_independent_and_invalidates_cache(tmp_path: Path) -> None:
    cfg = _search_config(nthreads=1)
    assert cfg.snr_min == 7.0
    assert cfg.target_snr == 8.5
    cache = tmp_path / "snr_plan.h5"
    libloki.prune.EPRegionPlannerTime(cfg, ref_segs=[0]).save_cache(str(cache))
    changed = _search_config(nthreads=1, target_snr=12.0)
    with pytest.raises(ValueError, match="target_snr"):
        libloki.prune.EPRegionPlannerTime(changed, ref_segs=[0], plan_cache_file=cache)
    # snr_min filters post-ascend candidates at output, not the pruning plan, so
    # changing snr_min reuses the cached plan without invalidation.
    lowered = _search_config(nthreads=1, snr_min=6.0)
    reloaded = libloki.prune.EPRegionPlannerTime(
        lowered, ref_segs=[0], plan_cache_file=cache
    )
    assert reloaded.nchunks > 0


def _capacity(live: int, factor: float, batch: int, branch_max: int) -> int:
    """docs/memory.md, Ring capacity: round_up(ceil(f live) + batch branch_max + 1, 1024)."""
    need = math.ceil(factor * live) + batch * branch_max + 1
    return -(-need // 1024) * 1024


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_ep_tree_capacity_factor_sizes_the_tree_and_keys_the_cache(
    tmp_path: Path, backend: str
) -> None:
    import h5py

    if backend == "cuda" and not _cuda_built():
        pytest.skip("CUDA backend not built")

    # A band wide enough that the forecast, not the batch allowance, sets the
    # capacity of a chunk, and a limit the plan does not reach.
    base = libloki.configs.PulsarSearchConfig(
        nsamps=1 << 16,
        tsamp=64e-6,
        nbins=32,
        eta=1.0,
        param_limits=np.array([[-200.0, 200.0], [100.0, 200.0]], dtype=np.float64),
        ducy_max=0.3,
        use_fourier=False,
        nthreads=1,
        max_process_memory_gb=4.0,
        bseg_brute=1024,
        nsegments=8,
        prune_poly_order=2,
    )
    assert base.tree_capacity_factor == 1.0
    doubled = base.with_tree_capacity_factor(2.0)
    assert doubled.tree_capacity_factor == 2.0
    assert base.tree_capacity_factor == 1.0
    with pytest.raises(ValueError, match="tree_capacity_factor"):
        base.with_tree_capacity_factor(0.5)
    plans = {}
    for factor, cfg in ((1.0, base), (2.0, doubled)):
        planner = libloki.prune.EPRegionPlannerTime(
            cfg, min_pd=0.5, ref_segs=[0], backend=backend
        )
        assert planner.stats.max_memory_gb <= planner.stats.memory_limit_gb
        for chunk in planner.chunk_cfgs:
            assert chunk.max_sugg == _capacity(
                chunk.predicted_live, factor, chunk.batch_size, chunk.branch_max
            )
        plans[factor] = planner
    # The factor scales the capacity, not the forecast; the larger tree costs
    # memory, which is what narrows chunks under a binding limit.
    pairs = list(zip(plans[1.0].chunk_cfgs, plans[2.0].chunk_cfgs, strict=True))
    for one, two in pairs:
        assert two.predicted_live == one.predicted_live
        assert two.predicted_peak == one.predicted_peak
        assert two.max_sugg >= one.max_sugg
        assert two.chunk_memory_gb >= one.chunk_memory_gb
    grown = [(one, two) for one, two in pairs if two.max_sugg > one.max_sugg]
    assert grown
    assert all(two.chunk_memory_gb > one.chunk_memory_gb for one, two in grown)

    cache = tmp_path / "doubled.h5"
    plans[2.0].save_cache(str(cache))
    with pytest.raises(ValueError, match="tree_capacity_factor"):
        libloki.prune.EPRegionPlannerTime(
            base, min_pd=0.5, ref_segs=[0], backend=backend, plan_cache_file=cache
        )
    again = libloki.prune.EPRegionPlannerTime(
        doubled, min_pd=0.5, ref_segs=[0], backend=backend, plan_cache_file=cache
    )
    assert [c.max_sugg for c in again.chunk_cfgs] == [
        c.max_sugg for c in plans[2.0].chunk_cfgs
    ]
    # A cache written before the setting existed was planned at 1.
    old = tmp_path / "before.h5"
    plans[1.0].save_cache(str(old))
    with h5py.File(old, "r+") as f:
        del f.attrs["tree_capacity_factor"]
    reloaded = libloki.prune.EPRegionPlannerTime(
        base, min_pd=0.5, ref_segs=[0], backend=backend, plan_cache_file=old
    )
    assert [c.max_sugg for c in reloaded.chunk_cfgs] == [
        c.max_sugg for c in plans[1.0].chunk_cfgs
    ]
    with pytest.raises(ValueError, match="tree_capacity_factor 1"):
        libloki.prune.EPRegionPlannerTime(
            doubled, min_pd=0.5, ref_segs=[0], backend=backend, plan_cache_file=old
        )


@pytest.mark.skipif(not _cuda_built(), reason="CUDA backend not built")
def test_ep_cuda_plan_cache_is_keyed_on_rfi_control(tmp_path: Path) -> None:
    # A pulsar mask adds device buffers to a CUDA plan, harvest or not.
    cfg = _search_config(nthreads=1)
    window = libloki.prune.ParamWindow(141.0, 142.0)
    mask = libloki.prune.PruneRFIConfig(pulsar_mask=[window])
    cache = tmp_path / "rfi_plan.h5"
    libloki.prune.EPRegionPlannerTime(cfg, backend="cuda").save_cache(str(cache))
    with pytest.raises(ValueError, match="rfi_active"):
        libloki.prune.EPRegionPlannerTime(
            cfg, rfi_config=mask, plan_cache_file=str(cache), backend="cuda"
        )
    # A CPU plan does not count them.
    cpu_cache = tmp_path / "rfi_plan_cpu.h5"
    libloki.prune.EPRegionPlannerTime(cfg, ref_segs=[0]).save_cache(str(cpu_cache))
    reloaded = libloki.prune.EPRegionPlannerTime(
        cfg, rfi_config=mask, ref_segs=[0], plan_cache_file=str(cpu_cache)
    )
    assert reloaded.nchunks >= 1


def test_ep_plan_cache_is_keyed_on_ffa_segmentation(tmp_path: Path) -> None:
    cfg = _search_config(nthreads=1)
    cache = tmp_path / "segmentation_plan.h5"
    libloki.prune.EPRegionPlannerTime(cfg, ref_segs=[0]).save_cache(str(cache))
    args = dict(
        nsamps=1 << 16,
        tsamp=64e-6,
        nbins=32,
        eta=1.0,
        param_limits=np.array([[-10.0, 10.0], [140.0, 145.0]], dtype=np.float64),
        ducy_max=0.3,
        use_fourier=False,
        nthreads=1,
        max_process_memory_gb=4.0,
        prune_poly_order=2,
    )
    for changed in (
        dict(bseg_brute=512, nsegments=8),
        dict(bseg_brute=1024, nsegments=16),
    ):
        other = libloki.configs.PulsarSearchConfig(**args, **changed)
        with pytest.raises(ValueError, match="bseg"):
            libloki.prune.EPRegionPlannerTime(
                other, ref_segs=[0], plan_cache_file=cache
            )


@pytest.mark.parametrize(
    "nparams,expected", [(1, 8.5), (2, 8.5), (3, 9.2), (4, 9.8), (5, 10.0)]
)
def test_ep_target_snr_defaults_and_override(nparams: int, expected: float) -> None:
    args = dict(
        nsamps=1 << 16,
        tsamp=64e-6,
        nbins=32,
        eta=1.0,
        param_limits=np.array([[0.0, 0.0]] * (nparams - 1) + [[140.0, 145.0]]),
        bseg_brute=1024,
        nsegments=8,
        prune_poly_order=3,
    )
    assert libloki.configs.EPSearchConfig(**args).target_snr == expected
    assert (
        libloki.configs.EPSearchConfig(**args, target_snr=None).target_snr == expected
    )
    overridden = libloki.configs.EPSearchConfig(**args, target_snr=11.0, snr_min=6.0)
    assert overridden.target_snr == 11.0
    assert overridden.snr_min == 6.0


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_ep_planner_accepts_best_available_path(tmp_path: Path, backend: str) -> None:
    if backend == "cuda" and not _cuda_built():
        pytest.skip("CUDA backend not built")
    cfg = _search_config(nthreads=1)
    cache = tmp_path / "approximate_pd.h5"
    planner = libloki.prune.EPRegionPlannerTime(
        cfg, min_pd=1.0, ref_segs=[0], plan_cache_file=cache, backend=backend
    )
    assert planner.nchunks > 0
    assert cache.exists()
    import h5py

    with h5py.File(cache) as saved:
        assert saved.attrs["min_pd"] == 1.0
        # The threshold pipeline is part of the plan; snr_min is not.
        assert saved.attrs["dts_algorithm"] == "descent-chained-v2"
        assert saved.attrs["dts_pd_policy"] == "pin"
        assert saved.attrs["dts_mode"] == "descent"
        assert "dts_final_threshold" not in saved.attrs
        assert saved.attrs["dts_w_terminal"] == 1.0
    # Reloading preserves the user's requested constraint and chosen scheme.
    reloaded = libloki.prune.EPRegionPlannerTime(
        cfg, min_pd=1.0, ref_segs=[0], plan_cache_file=cache, backend=backend
    )
    assert reloaded.nchunks == planner.nchunks


def test_ep_plan_cache_rejects_stale_dts_version_and_policy(tmp_path: Path) -> None:
    import h5py

    cfg = _search_config(nthreads=1)
    cache = tmp_path / "stale_plan.h5"
    libloki.prune.EPRegionPlannerTime(cfg, ref_segs=[0]).save_cache(str(cache))

    for attr, bad_val, match in (
        ("ep_plan_cache_version", "1.23.0", "has version"),
        ("dts_algorithm", "descent-chained", "dts_algorithm"),
        ("dts_pd_policy", "free", "dts_pd_policy"),
    ):
        copy = tmp_path / f"bad_{attr}.h5"
        copy.write_bytes(cache.read_bytes())
        with h5py.File(copy, "r+") as f:
            f.attrs[attr] = bad_val
        with pytest.raises((ValueError, RuntimeError), match=match):
            libloki.prune.EPRegionPlannerTime(cfg, ref_segs=[0], plan_cache_file=copy)


@pytest.mark.parametrize("min_pd", [0.0, -0.1, 1.1, float("nan"), float("inf")])
def test_ep_planner_rejects_invalid_min_pd(min_pd: float) -> None:
    with pytest.raises(ValueError, match="min_pd must be in"):
        libloki.prune.EPRegionPlannerTime(_search_config(1), min_pd=min_pd)


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_frequency_only_ep_is_rejected_before_planning(backend: str) -> None:
    cfg = libloki.configs.PulsarSearchConfig(
        nsamps=1 << 16,
        tsamp=64e-6,
        nbins=32,
        eta=1.0,
        param_limits=np.array([[140.0, 145.0]]),
        bseg_brute=1024,
        nsegments=8,
    )
    with pytest.raises(ValueError, match="frequency-only EP"):
        libloki.prune.EPRegionPlannerTime(cfg, backend=backend)
    with pytest.raises(ValueError, match="frequency-only EP"):
        libloki.prune.EPMultiPassTime(cfg, [1.0] * 7, backend=backend)


@pytest.mark.parametrize("nbins,nbins_max", [(1024, 1025), (2048, 2048)])
def test_ep_rejects_bins_above_1024(nbins: int, nbins_max: int) -> None:
    # The config also serves FFA searches, which keep larger folds.
    cfg = libloki.configs.PulsarSearchConfig(
        nsamps=1 << 16,
        tsamp=64e-6,
        nbins=nbins,
        nbins_max=nbins_max,
        eta=1.0,
        param_limits=np.array([[-10.0, 10.0], [140.0, 145.0]]),
        bseg_brute=1024,
        nsegments=8,
    )
    with pytest.raises(ValueError, match="nbins_max must be <= 1024"):
        libloki.prune.EPRegionPlannerTime(cfg)
    with pytest.raises(ValueError, match="nbins_max must be <= 1024"):
        libloki.prune.EPMultiPassTime(cfg, [1.0] * 7)


@pytest.mark.skipif(not _cuda_built(), reason="CUDA backend not built")
@pytest.mark.parametrize("limit_gb", [1.0, 0.6])
def test_cuda_threshold_design_fits_the_budget(limit_gb: float) -> None:
    # The design runs at 1024 bins with samples sized to the limit.
    cfg = libloki.configs.PulsarSearchConfig(
        nsamps=1 << 16,
        tsamp=64e-6,
        nbins=1024,
        eta=1.0,
        param_limits=np.array([[-10.0, 10.0], [0.75, 1.5]]),
        ducy_max=0.3,
        wtsp=1.2,
        nthreads=1,
        max_process_memory_gb=limit_gb,
        bseg_brute=1024,
        nsegments=8,
    )
    planner = libloki.prune.EPRegionPlannerFourier(cfg, backend="cuda")
    assert planner.nchunks > 0


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_ep_planner_runs_region_designs(backend: str) -> None:
    """Every chunk runs its region's design, and the plan fits."""
    if backend == "cuda" and not _cuda_built():
        pytest.skip("CUDA backend not built")
    cfg = libloki.configs.PulsarSearchConfig(
        nsamps=1 << 16,
        tsamp=64e-6,
        nbins=32,
        eta=1.0,
        param_limits=np.array([[-10.0, 10.0], [100.0, 145.0]], dtype=np.float64),
        ducy_max=0.3,
        use_fourier=False,
        nthreads=1,
        max_process_memory_gb=1.0,
        bseg_brute=1024,
        nsegments=8,
        prune_poly_order=2,
    )
    planner = libloki.prune.EPRegionPlannerTime(
        cfg, min_pd=0.5, ref_segs=[0], backend=backend
    )
    stats = planner.stats
    assert 0.0 < stats.max_memory_gb <= stats.memory_limit_gb
    for chunk in planner.chunk_cfgs:
        assert len(chunk.threshold_scheme) == len(chunk.branching_pattern)
        assert 0.0 < chunk.pd <= 1.0
        assert chunk.pd_se >= 0.0
        assert chunk.max_sugg >= chunk.predicted_live
        # The planner designs under pd_policy "pin": Pd sits at min_pd.
        assert 0.5 - 6.0 * chunk.pd_se <= chunk.pd <= _pd_upper(0.5, chunk.pd_se)
    # One design per region (the regions here differ only in nbins).
    designs = {
        (chunk.cfg.nbins, tuple(chunk.threshold_scheme)) for chunk in planner.chunk_cfgs
    }
    assert len(designs) == len({chunk.cfg.nbins for chunk in planner.chunk_cfgs})


def test_ep_planner_is_reproducible_and_chains_its_regions() -> None:
    """Two plans of one configuration hold the same thresholds."""
    cfg = libloki.configs.PulsarSearchConfig(
        nsamps=1 << 16,
        tsamp=64e-6,
        nbins=32,
        eta=1.0,
        param_limits=np.array([[-10.0, 10.0], [50.0, 145.0]], dtype=np.float64),
        ducy_max=0.3,
        use_fourier=False,
        nthreads=2,
        max_process_memory_gb=1.0,
        bseg_brute=1024,
        nsegments=8,
        prune_poly_order=2,
    )
    plans = [
        libloki.prune.EPRegionPlannerTime(cfg, min_pd=0.3, ref_segs=[0])
        for _ in range(2)
    ]
    schemes = [
        [np.asarray(chunk.threshold_scheme) for chunk in plan.chunk_cfgs]
        for plan in plans
    ]
    assert len({chunk.cfg.nbins for chunk in plans[0].chunk_cfgs}) >= 2
    assert len(schemes[0]) == len(schemes[1])
    for first, second in zip(schemes[0], schemes[1], strict=True):
        np.testing.assert_array_equal(first, second)
    for chunk in plans[0].chunk_cfgs:
        assert 0.3 - 6.0 * chunk.pd_se <= chunk.pd <= _pd_upper(0.3, chunk.pd_se)


def test_ep_planner_designs_thresholds_independently_of_snr_min() -> None:
    """snr_min acts only on post-ascend candidates, never on pruning schedules."""
    low = libloki.prune.EPRegionPlannerTime(
        _search_config(nthreads=1, target_snr=6.0, snr_min=5.0),
        min_pd=0.9,
        ref_segs=[0],
    )
    high = libloki.prune.EPRegionPlannerTime(
        _search_config(nthreads=1, target_snr=6.0, snr_min=9.0),
        min_pd=0.9,
        ref_segs=[0],
    )
    assert low.nchunks == high.nchunks > 0
    for a, b in zip(low.chunk_cfgs, high.chunk_cfgs, strict=True):
        np.testing.assert_array_equal(a.threshold_scheme, b.threshold_scheme)
        assert 0.9 * 0.9 <= a.pd <= _pd_upper(0.9, a.pd_se)


def test_ep_plan_cache_made_on_cuda_serves_cpu(tmp_path: Path) -> None:
    """A CUDA plan is reused on the CPU under the CPU's own memory limit."""
    if not _cuda_built():
        pytest.skip("CUDA backend not built")

    def config(nthreads: int, memory_gb: float) -> libloki.configs.PulsarSearchConfig:
        return libloki.configs.PulsarSearchConfig(
            nsamps=1 << 16,
            tsamp=64e-6,
            nbins=32,
            eta=1.0,
            param_limits=np.array([[-10.0, 10.0], [100.0, 145.0]], dtype=np.float64),
            ducy_max=0.3,
            use_fourier=False,
            nthreads=nthreads,
            max_process_memory_gb=memory_gb,
            bseg_brute=1024,
            nsegments=8,
            prune_poly_order=2,
        )

    cache = str(tmp_path / "plan.h5")
    gpu = libloki.prune.EPRegionPlannerTime(
        config(1, 1.0), min_pd=0.5, ref_segs=[0], plan_cache_file=cache, backend="cuda"
    )
    cpu = libloki.prune.EPRegionPlannerTime(
        config(2, 4.0), min_pd=0.5, ref_segs=[0], plan_cache_file=cache, backend="cpu"
    )
    assert cpu.nchunks == gpu.nchunks
    for a, b in zip(gpu.chunk_cfgs, cpu.chunk_cfgs, strict=True):
        assert a.nominal_f_start == b.nominal_f_start
        assert a.nominal_f_end == b.nominal_f_end
        assert list(a.threshold_scheme) == list(b.threshold_scheme)
        assert a.pd == b.pd
        assert b.max_sugg >= b.predicted_live
    assert 0.0 < cpu.stats.max_memory_gb <= cpu.stats.memory_limit_gb
    # On the same backend the limit is part of the plan.
    with pytest.raises(ValueError, match="max_process_memory_gb"):
        libloki.prune.EPRegionPlannerTime(
            config(1, 2.0),
            min_pd=0.5,
            ref_segs=[0],
            plan_cache_file=cache,
            backend="cuda",
        )


def test_ep_toml_and_plan_active_segments_bindings() -> None:
    doc = (
        "[input]\n"
        "nsamps = 1048576\n"
        "tsamp = 0.000064\n"
        "[search]\n"
        "f_min = 140.0\n"
        "f_max = 142.0\n"
        "acc_min = -10.0\n"
        "acc_max = 10.0\n"
        "nbins = 32\n"
        "[ep]\n"
        "n_runs = 2\n"
        "[performance]\n"
        "nthreads = 1\n"
    )
    ep_toml = libloki.configs.EPTomlConfig.from_string(doc)
    assert ep_toml.nsegments is None
    ep_cfg = ep_toml.to_ep_search_config()
    assert ep_cfg.nsegments == 128
    assert ep_cfg.bseg_ffa == 1048576 // 128

    ep_from_str = libloki.configs.EPSearchConfig.from_toml_string(doc)
    assert ep_from_str.bseg_ffa == ep_cfg.bseg_ffa
    default_toml = libloki.configs.EPSearchConfig.default_toml_string()
    assert "# nsegments = 128" in default_toml
    assert "bseg_ffa" not in default_toml

    np2_cfg = libloki.configs.PulsarSearchConfig(
        nsamps=36000,
        tsamp=64e-6,
        nbins=32,
        eta=1.0,
        param_limits=np.array([[-10.0, 10.0], [140.0, 142.0]], dtype=np.float64),
        bseg_brute=1024,
        nsegments=8,
    )
    # bseg_brute 1024 is a minimum: 32 brute segments of 1125 samples, so the
    # 8 EP segments of 4500 samples all hold data.
    assert np2_cfg.bseg_brute == 1125
    assert np2_cfg.bseg_ffa == 4500
    plan = libloki.plans.FFAPlanTime(np2_cfg)
    assert plan.nsegments_active == 8
    assert plan.nsegments_ref_pool(8, False) == 8

    cand_opts = libloki.configs.CandidateOptions()
    cand_opts.max_candidates = 10
    sweep = libloki.prune.EPFreqSweep(
        _search_config(1),
        cand_opts,
        show_progress=False,
        ref_segs=[0],
        backend="cpu",
        device=0,
    )
    assert sweep is not None

    ffa_planner = libloki.plans.FFARegionPlannerTime(
        _search_config(1), backend="cpu", device=0
    )
    assert ffa_planner.nregions >= 1

    cons_cfg = libloki.configs.PulsarSearchConfig(
        nsamps=1 << 16,
        tsamp=64e-6,
        nbins=32,
        eta=1.0,
        param_limits=np.array(
            [[-1.0, 1.0], [-10.0, 10.0], [140.0, 145.0]], dtype=np.float64
        ),
        bseg_brute=1024,
        nsegments=8,
        use_conservative_tile=True,
    )
    cons_plan = libloki.plans.FFAPlanTime(cons_cfg)
    with pytest.raises(ValueError, match="Conservative tile"):
        cons_plan.get_branching_pattern("chebyshev", 0)
    with pytest.raises(ValueError, match="Conservative tile"):
        cons_plan.get_branching_pattern_approx("chebyshev", 0, 1000)

    ep_toml_py = libloki.configs.EPTomlConfig()
    ep_toml_py.overflow_keep_fraction = 0.25
    assert ep_toml_py.overflow_keep_fraction == pytest.approx(0.25)
    assert ep_toml_py.tree_capacity_factor == 1.0
    ep_toml_py.tree_capacity_factor = 2.0
    assert ep_toml_py.tree_capacity_factor == 2.0
    assert ep_toml_py.eta_ladder is True
    ep_toml_py.f_min = 10.0
    ep_toml_py.f_max = 20.0
    ep_toml_py.acc_min = -100.0
    ep_toml_py.acc_max = 100.0
    assert ep_toml_py.to_ep_search_config(1 << 16, 64e-6).eta_schedule == pytest.approx(
        [2**-0.5, 0.5]
    )
    ep_toml_py.eta_ladder = False
    assert ep_toml_py.eta_ladder is False
    assert ep_toml_py.to_ep_search_config(1 << 16, 64e-6).eta_schedule == []

    ffa_toml_py = libloki.configs.FFATomlConfig()
    assert ffa_toml_py.eta_ladder is True
    ffa_toml_py.f_min = 10.0
    ffa_toml_py.f_max = 20.0
    ffa_toml_py.acc_min = -100.0
    ffa_toml_py.acc_max = 100.0
    assert ffa_toml_py.to_search_config(1 << 16, 64e-6).eta_schedule == pytest.approx(
        [1.0, 1.0, 2**-0.5, 0.5, 2**-1.5, 0.25]
    )
    ffa_toml_py.eta_ladder = False
    assert ffa_toml_py.to_search_config(1 << 16, 64e-6).eta_schedule == []


def _jerk_config(nsegments: int) -> libloki.configs.PulsarSearchConfig:
    return libloki.configs.PulsarSearchConfig(
        nsamps=1 << 18,
        tsamp=64e-6,
        nbins=32,
        eta=1.0,
        param_limits=np.array(
            [[-1e5, 1e5], [-10.0, 10.0], [140.0, 145.0]], dtype=np.float64
        ),
        ducy_max=0.3,
        use_fourier=False,
        nthreads=1,
        max_process_memory_gb=4.0,
        bseg_brute=1024,
        nsegments=nsegments,
        prune_poly_order=3,
    )


def test_ep_planner_refuses_an_ffa_seed_grid_over_jerk() -> None:
    # EP seeds pruning on the FFA's acceleration x frequency grid. A jerk range
    # wider than one segment-level step gives the FFA several jerk points, so
    # the planner refuses it; more segments shorten the step until one fits.
    few, more = _jerk_config(nsegments=4), _jerk_config(nsegments=8)
    assert libloki.plans.FFAPlanBase(few).param_counts[-1][0] > 1
    with pytest.raises(ValueError, match="use more segments"):
        libloki.prune.EPRegionPlannerTime(few, n_workers=1)
    assert libloki.plans.FFAPlanBase(more).param_counts[-1][0] == 1
    assert libloki.prune.EPRegionPlannerTime(more, n_workers=1).nchunks >= 1
