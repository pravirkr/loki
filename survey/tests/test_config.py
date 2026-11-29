from __future__ import annotations

import tomllib
from importlib import resources
from typing import TYPE_CHECKING

import pytest

from loki_survey.config import (
    ConfigError,
    Resolved,
    analysis_sha256,
    load_resolved,
    load_resolved_analysis,
    parse_analysis,
    parse_site,
    parse_survey,
    resolve,
    resolved_dict,
    science_dict,
    science_sha256,
)
from loki_survey.plan import (
    candidate_options,
    loki_candidate_defaults,
    options_record,
)
from loki_survey.rundir import RunDir, atomic_write_json

if TYPE_CHECKING:
    from pathlib import Path

SURVEY = """
[survey]
name = "t"
[data]
series = "data/*.dat"
[search]
snr_min = 7.0
[[search.region]]
name = "high"
f_hz = [100.0, 400.0]
nbins = 32
bands = 2
[[search.box]]
name = "jerk"
kind = "ep"
order = "jerk"
limits = { jerk = [-1.0, 1.0], accel = [-50.0, 50.0] }
"""


def survey(text: str = SURVEY) -> object:
    return parse_survey(tomllib.loads(text))


def test_templates_parse() -> None:
    files = resources.files("loki_survey.templates")
    parse_survey(tomllib.loads(files.joinpath("survey.toml").read_text()))
    parse_site(tomllib.loads(files.joinpath("site.toml").read_text()))


def test_defaults_are_loki_defaults() -> None:
    s = survey()
    assert s.eta == 1.0
    assert s.min_pd == 0.1
    assert s.region("high").ducy_max == 0.2
    assert s.region("high").downsample == 1
    assert s.box("jerk").derivatives == ("jerk", "accel")
    assert s.box("jerk").nparams == 3


def test_hash_ignores_formatting_but_not_science() -> None:
    a = science_sha256(survey())
    b = science_sha256(survey(SURVEY.replace("snr_min = 7.0", "snr_min   =   7.0")))
    c = science_sha256(survey(SURVEY.replace("snr_min = 7.0", "snr_min = 7.5")))
    assert a == b
    assert a != c


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("snr_min = 7.0", "", "'snr_min' is required"),
        ("nbins = 32", "nbins = 0", "positive integer"),
        ("f_hz = [100.0, 400.0]", "f_hz = [400.0, 100.0]", "min < max"),
        ('kind = "ep"', 'kind = "fft"', "kind"),
        ('order = "jerk"', 'order = "freq"', "EP boxes support"),
        ('kind = "ep"', 'kind = "ep"\nsegments = 6', "power of two"),
        ('kind = "ep"', 'kind = "ffa"\nsegments = 8', "EP settings"),
        (
            'kind = "ep"',
            'kind = "ep"\ntree_capacity_factor = 0.5',
            "loki needs at least 1",
        ),
        ('kind = "ep"', 'kind = "ep"\ntree_capacity_factor = "2"', "positive number"),
        ('kind = "ep"', 'kind = "ffa"\ntree_capacity_factor = 2.0', "is an EP setting"),
        ("jerk = [-1.0, 1.0], ", "", "'jerk' is required"),
        ("snr_min = 7.0", "snr_min = 7.0\nsnr_mn = 6.0", "unknown keys"),
        ('name = "t"', 'name = "t"\n[candidates]\nmemory_gb = 2.0', "set by loki"),
    ],
)
def test_invalid_survey(old: str, new: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        survey(SURVEY.replace(old, new))


def test_tree_capacity_factor_is_recorded_only_when_given(tmp_path: Path) -> None:
    given_text = SURVEY.replace(
        'kind = "ep"',
        'kind = "ep"\ntree_capacity_factor = 2.0',
    )
    plain, given = survey(), survey(given_text)
    assert plain.box("jerk").tree_capacity_factor is None
    assert given.box("jerk").tree_capacity_factor == 2.0
    # Left to loki, the box is recorded and hashed as before the setting existed.
    assert "tree_capacity_factor" not in science_dict(plain)["boxes"][0]
    assert science_dict(given)["boxes"][0]["tree_capacity_factor"] == 2.0
    assert science_sha256(plain) != science_sha256(given)

    run = RunDir.at(tmp_path)
    (tmp_path / "survey.toml").write_text(given_text)
    site = resources.files("loki_survey.templates").joinpath("site.toml").read_text()
    (tmp_path / "site.toml").write_text(site)
    resolved = resolve(run)
    atomic_write_json(run.resolved_json, resolved_dict(resolved, {}))
    assert load_resolved(run).survey.box("jerk").tree_capacity_factor == 2.0


def test_limits_or_orbit_not_both() -> None:
    text = SURVEY.replace(
        "limits = {",
        "orbit = { p_orb_min_s = 3600.0 }\nlimits = {",
    )
    with pytest.raises(ConfigError, match="not both"):
        survey(text)


def test_site_unit_must_fit() -> None:
    doc = tomllib.loads(
        """
[executor]
kind = "local"
max_memory_gb = 4.0
max_threads = 4
[unit]
memory_gb = 8.0
overhead_gb = 1.0
threads = 2
""",
    )
    with pytest.raises(ConfigError, match="exceeds"):
        parse_site(doc)


SITE = """
[executor]
kind = "local"
max_memory_gb = 8.0
max_threads = 4
[unit]
memory_gb = 4.0
overhead_gb = 1.0
threads = 2
"""


def test_candidate_memory_is_reserved_within_the_loki_budget() -> None:
    site = parse_site(tomllib.loads(SITE + "candidate_memory_gb = 2.0\n"))
    assert site.candidate_memory_gb == 2.0
    assert parse_site(tomllib.loads(SITE)).candidate_memory_gb is None
    with pytest.raises(ConfigError, match="candidate_memory_gb must be below"):
        parse_site(tomllib.loads(SITE + "candidate_memory_gb = 3.0\n"))


def resolved_with(table: str, site: str = SITE) -> Resolved:
    s = survey(SURVEY + f"[candidates]\n{table}\n")
    return Resolved(s, parse_site(tomllib.loads(site)), science_sha256(s))


@pytest.mark.parametrize(
    ("table", "kind", "message"),
    [
        ("max_per_cel = 1", "ffa", "no candidate option 'max_per_cel'"),
        ("max_per_cell = 1", "ffa", "cell_bins or cell_log_width"),
        ('max_per_cell = "one"', "ep", r"\[candidates\]\.max_per_cell"),
        # EP units already have a cell width: a second one needs cell_bins = 0.
        ("max_per_cell = 1\ncell_log_width = 2e-4", "ep", "EP defaults: .*cell_bins"),
    ],
)
def test_candidate_options_are_loki_options(
    table: str,
    kind: str,
    message: str,
) -> None:
    with pytest.raises(ConfigError, match=message):
        candidate_options(resolved_with(table), kind)


def test_each_kind_starts_from_loki_defaults() -> None:
    resolved = resolved_with('grouping = "anchored"')
    for kind in ("ffa", "ep"):
        options = candidate_options(resolved, kind)
        loki = options_record(loki_candidate_defaults(kind))
        assert options_record(options) == {**loki, "grouping": "anchored"}
    ep, ffa = (options_record(loki_candidate_defaults(k)) for k in ("ep", "ffa"))
    assert ep["max_per_cell"] > 0
    assert ffa["max_per_cell"] == 0


def test_candidate_options_take_both_files() -> None:
    table = "max_per_cell = 1\ncell_bins = 0\ncell_log_width = 2e-4"
    s = survey(SURVEY + f"[candidates]\n{table}\n")
    resolved = resolved_with(table, SITE + "candidate_memory_gb = 2.0\n")
    for kind in ("ffa", "ep"):
        options = candidate_options(resolved, kind)
        assert (options.max_per_cell, options.cell_log_width) == (1, 2e-4)
        assert options.memory_gb == 2.0
    # The candidate step is science: it changes what a unit writes.
    assert science_sha256(s) != science_sha256(survey())


def test_analysis_has_its_own_hash() -> None:
    plain = tomllib.loads(SURVEY)
    tuned = tomllib.loads(SURVEY + "[collect]\nmax_candidates = 50\n")
    assert science_sha256(parse_survey(plain)) == science_sha256(parse_survey(tuned))
    assert analysis_sha256(parse_analysis(plain)) != analysis_sha256(
        parse_analysis(tuned),
    )
    assert parse_analysis(tuned).collect.max_candidates == 50


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ("[collect]\nradius = 2.0\n", "unknown keys"),
        ("[collect]\nremove_harmonics = true\nharmonic_max = 0\n", "harmonic_max"),
        ("[collect]\ndrop_undispersed = 1\n", "true or false"),
        ("[evaluate]\nline_fap = 1.5\n", "probability"),
        ("[evaluate]\ndoppler = -1e-4\n", ">= 0"),
        ("[evaluate]\nobservation = 3\n", "expected a regular expression"),
        ('[evaluate]\nobservation = "("\n', "not a regular expression"),
        ('[evaluate]\nobservation = "(a)_(b)"\n', "name the observation"),
    ],
)
def test_invalid_analysis(extra: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        parse_analysis(tomllib.loads(SURVEY + extra))


def test_resolved_keeps_the_analysis(tmp_path: Path) -> None:
    run = RunDir.at(tmp_path)
    (tmp_path / "survey.toml").write_text(
        SURVEY + '[evaluate]\ncatalogue = "cat.csv"\n[collect]\nsnr_min = 8.0\n',
    )
    site = resources.files("loki_survey.templates").joinpath("site.toml").read_text()
    (tmp_path / "site.toml").write_text(site)
    resolved = resolve(run)
    atomic_write_json(run.resolved_json, resolved_dict(resolved, {}))
    again = load_resolved(run)
    assert again.analysis == resolved.analysis
    assert again.analysis.evaluate.catalogue == "cat.csv"
    assert again.analysis_sha256 == resolved.analysis_sha256

    # A run directory resolved by a loki-survey that read survey.toml otherwise.
    old = {**resolved_dict(resolved, {}), "schema_version": 1}
    atomic_write_json(run.resolved_json, old)
    with pytest.raises(ConfigError, match="start a new run directory"):
        load_resolved(run)


def test_analysis_stages_refuse_an_edit_made_after_check(tmp_path: Path) -> None:
    run = RunDir.at(tmp_path)
    (tmp_path / "survey.toml").write_text(SURVEY + "[collect]\nsnr_min = 8.0\n")
    site = resources.files("loki_survey.templates").joinpath("site.toml").read_text()
    (tmp_path / "site.toml").write_text(site)
    atomic_write_json(run.resolved_json, resolved_dict(resolve(run), {}))
    assert load_resolved_analysis(run).analysis.collect.snr_min == 8.0

    # A comment or a science edit leaves the analysis as resolved.
    (tmp_path / "survey.toml").write_text(
        "# tuned\n"
        + SURVEY.replace("snr_min = 7.0", "snr_min = 6.5")
        + "[collect]\nsnr_min = 8.0\n",
    )
    assert load_resolved_analysis(run).analysis.collect.snr_min == 8.0

    # [collect] edited without 'check': collect would use the old rules.
    (tmp_path / "survey.toml").write_text(SURVEY + "[collect]\nsnr_min = 9.0\n")
    with pytest.raises(ConfigError, match="run 'loki-survey check' again"):
        load_resolved_analysis(run)
    assert load_resolved(run).analysis.collect.snr_min == 8.0
