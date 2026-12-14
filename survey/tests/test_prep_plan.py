from __future__ import annotations

import math
import tomllib
from importlib import resources
from typing import TYPE_CHECKING

import numpy as np
import pytest

from loki import libloki
from loki_survey.cli import main
from loki_survey.config import Box, Orbit, Region, parse_survey, resolve
from loki_survey.plan import (
    Unit,
    band_edges,
    check_nyquist,
    load_planned_units,
    param_limits,
    plan_key,
    search_config,
    write_units,
)
from loki_survey.prep import (
    MANIFEST,
    downsample,
    inf_off_ranges,
    preprocess_options,
    truncated_length,
)
from loki_survey.rundir import RunDir, read_json
from loki_survey.unit import keeps_raw, loki_identity, versions

from .conftest import write_site
from .test_end_to_end import DT, NSAMPS, SURVEY

if TYPE_CHECKING:
    from pathlib import Path

# loki's red-noise statuses as it writes them in /processing/red_noise.
RED_NOISE_STATUSES = {
    "whitened",
    "gate closed",
    "bound guard",
    "gate unavailable",
    "insufficient data",
    "design failed",
}


def region(**kw: object) -> Region:
    base = {
        "name": "r",
        "f_min": 10.0,
        "f_max": 1000.0,
        "nbins": 32,
        "downsample": 1,
        "ducy_max": 0.2,
        "bands": 1,
    }
    return Region(**{**base, **kw})


def box(**kw: object) -> Box:
    base = {
        "name": "b",
        "kind": "ep",
        "order": "jerk",
        "limits": {"jerk": [-1.0, 1.0], "accel": [-5.0, 5.0]},
        "orbit": None,
        "regions": ("r",),
        "use_fourier": None,
        "segments": None,
        "bseg_brute": None,
        "ref_segs": None,
    }
    return Box(**{**base, **kw})


def test_bands_are_log_uniform_and_cover_the_region() -> None:
    edges = band_edges(region(bands=2))
    assert edges[0][0] == 10.0
    assert edges[-1][1] == 1000.0
    assert edges[0][1] == pytest.approx(100.0)
    assert math.log(edges[0][1] / edges[0][0]) == pytest.approx(
        math.log(edges[1][1] / edges[1][0]),
    )


def test_explicit_limits_in_loki_row_order() -> None:
    assert param_limits(box(), 100.0, 200.0) == [
        [-1.0, 1.0],
        [-5.0, 5.0],
        [100.0, 200.0],
    ]


def test_orbit_limits_come_from_loki() -> None:
    rows = param_limits(
        box(limits={}, orbit=Orbit(p_orb_min=3600.0, m_c_max=0.5, m_p_min=1.2)),
        100.0,
        200.0,
    )
    assert len(rows) == 3
    # loki widens the band by the orbit's largest Doppler shift.
    assert rows[-1][0] < 100.0
    assert rows[-1][1] > 200.0
    assert rows[0][0] == -rows[0][1]


def test_nyquist_check() -> None:
    unit = Unit(
        id="u",
        series="s",
        region="r",
        band=0,
        box="b",
        kind="ffa",
        order="freq",
        downsample=1,
        nsamps=1024,
        tsamp=1e-3,
        f_min=10.0,
        f_max=100.0,
        nbins=32,
        ducy_max=0.2,
        param_limits=[[10.0, 100.0]],
        use_fourier=None,
        segments=None,
        bseg_brute=None,
        ref_segs=None,
        orbit=None,
        plan_key=None,
    )
    with pytest.raises(ValueError, match="sampling interval"):
        check_nyquist(unit)


def ep_unit(**kw: object) -> Unit:
    base = {
        "id": "u",
        "series": "s",
        "region": "r",
        "band": 0,
        "box": "b",
        "kind": "ep",
        "order": "jerk",
        "downsample": 1,
        "nsamps": 4096,
        "tsamp": 1e-3,
        "f_min": 10.0,
        "f_max": 100.0,
        "nbins": 32,
        "ducy_max": 0.2,
        "param_limits": [[-1.0, 1.0], [-5.0, 5.0], [10.0, 100.0]],
        "use_fourier": None,
        "segments": None,
        "bseg_brute": None,
        "ref_segs": None,
        "orbit": None,
        "plan_key": None,
    }
    return Unit(**{**base, **kw})


def test_tree_capacity_factor_reaches_loki_and_the_plan_key(tmp_path: Path) -> None:
    files = resources.files("loki_survey.templates")
    for name in ("survey.toml", "site.toml"):
        (tmp_path / name).write_text(files.joinpath(name).read_text())
    run = RunDir.at(tmp_path)
    resolved = resolve(run)
    plain, given = ep_unit(), ep_unit(tree_capacity_factor=2.0)
    assert search_config(resolved, plain).tree_capacity_factor == 1.0
    assert search_config(resolved, given).tree_capacity_factor == 2.0
    assert plan_key(resolved, plain) != plan_key(resolved, given)

    # units.jsonl stores the factor only when set, so a list planned before the
    # setting existed reads back unchanged; both read back as written.
    write_units(run, [plain, given])
    lines = run.units_jsonl.read_text().splitlines()
    assert "tree_capacity_factor" not in lines[0]
    assert '"tree_capacity_factor":2.0' in lines[1].replace(" ", "")
    assert load_planned_units(run) == [plain, given]


def test_downsample_keeps_the_sufficient_statistics() -> None:
    rng = np.random.default_rng(1)
    e = rng.normal(size=16).astype(np.float32)
    v = rng.uniform(0.5, 2.0, size=16).astype(np.float32)
    de, dv = downsample(e, v, 4)
    assert de.shape == (4,)
    assert de.sum() == pytest.approx(e.sum(), rel=1e-6)
    assert dv.sum() == pytest.approx(v.sum(), rel=1e-6)


def test_truncation() -> None:
    assert truncated_length(35_840_000, "pow2") == 1 << 25
    assert truncated_length(1 << 20, "pow2") == 1 << 20
    assert truncated_length(1000, "none") == 1000


def test_inf_off_ranges(tmp_path: Path) -> None:
    dat = tmp_path / "s.dat"
    dat.write_bytes(b"")
    (tmp_path / "s.inf").write_text(
        " On/Off bin pair #  1      =  0         , 999\n"
        " On/Off bin pair #  2      =  1500      , 1899\n",
    )
    assert inf_off_ranges(dat, 2000) == [(1000, 1500), (1900, 2000)]


def with_preprocess(table: str) -> str:
    """Return the end-to-end survey with a [preprocess] table."""
    return f"{SURVEY}\n[preprocess]\n{table}\n"


@pytest.mark.parametrize(
    ("key", "value", "member"),
    [
        ("method", "zscore", "ZScore"),
        ("gain_model", "multiplicative", "Multiplicative"),
        ("red_noise", "power_law", "PowerLaw"),
        ("zap_mode", "phase_kept", "PhaseKept"),
        ("quantisation", "off", "Off"),
    ],
)
def test_preprocess_enums_take_loki_toml_names(
    key: str,
    value: str,
    member: str,
) -> None:
    survey = parse_survey(tomllib.loads(with_preprocess(f'{key} = "{value}"')))
    assert getattr(preprocess_options(survey), key).name == member


@pytest.mark.parametrize(
    ("table", "message"),
    [
        (
            'red_noise = "PowerLaw"',
            r"red_noise: expected one of \['off', 'power_law'\]",
        ),
        ("red_noise_model = { f_knee = 1.0 }", "red_noise_model: loki does not take"),
        ("no_such_option = 1", "no preprocessing option 'no_such_option'"),
    ],
)
def test_preprocess_refuses_what_loki_does_not_take(table: str, message: str) -> None:
    survey = parse_survey(tomllib.loads(with_preprocess(table)))
    with pytest.raises(ValueError, match=message):
        preprocess_options(survey)


def test_prep_records_what_loki_preprocessing_did(
    tmp_path: Path,
    unit_python: str,
) -> None:
    run = tmp_path / "run"
    (run / "data").mkdir(parents=True)
    rng = np.random.default_rng(1)
    # Integer-valued, as summed 8-bit samples are, with the noise only a few
    # steps wide: loki finds the lattice and reports its step.
    ts = np.round(2.0 * rng.standard_normal(NSAMPS) + 20.0).astype(np.float32)
    libloki.io.TimeSeries(ts, np.ones_like(ts), DT).write(str(run / "data" / "int.dat"))
    (run / "survey.toml").write_text(with_preprocess('red_noise = "power_law"'))
    write_site(run, unit_python)
    for step in ("check", "prep"):
        assert main([step, str(run)]) == 0
    manifest = read_json(RunDir.at(run).prep_dir / "int" / MANIFEST)
    assert manifest["loki"] == loki_identity(versions())
    assert manifest["preprocess"]["red_noise"] == "PowerLaw"
    assert manifest["preprocess"]["quantisation"] == "Auto"
    report = manifest["preprocess_report"]
    assert report["quantisation_step"] == 1.0
    assert report["red_noise"]["status"] in RED_NOISE_STATUSES


def test_raw_sample_is_fixed_and_near_the_fraction() -> None:
    ids = [f"unit{i}" for i in range(4000)]
    kept = [i for i in ids if keeps_raw(i, 0.25)]
    assert kept == [i for i in ids if keeps_raw(i, 0.25)]
    assert 0.2 < len(kept) / len(ids) < 0.3
    assert not any(keeps_raw(i, 0.0) for i in ids)
