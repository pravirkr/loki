import h5py
import numpy as np
import pytest

from loki import libloki

io = libloki.io


def _write(
    path,
    dm,
    start_mjd,
    rows,
    barycentric=None,
    ra=None,
    dec=None,
    telescope=None,
    n_trials=None,
):
    with h5py.File(path, "w") as h:
        h.attrs["schema_version"] = "1.0"
        h.attrs["complete"] = 1
        if n_trials is not None:
            h.create_group("search").attrs["n_trials"] = float(n_trials)
        obs = h.create_group("observation")
        if barycentric is not None:
            obs.attrs["barycentric"] = np.bool_(barycentric)
        if ra is not None:
            obs.attrs["ra"] = ra
        if dec is not None:
            obs.attrs["dec"] = dec
        if telescope is not None:
            obs.attrs["telescope"] = telescope
        obs.attrs["dm"] = dm
        obs.attrs["start_mjd"] = start_mjd
        obs.attrs["reference_mjd"] = start_mjd + 500.0 / 86400.0
        obs.attrs["tobs"] = 1000.0
        c = h.create_group("candidates")
        c["f0"] = np.array([r[0] for r in rows], dtype=np.float64)
        c["f1"] = np.zeros(len(rows))
        c["snr"] = np.array([r[1] for r in rows], dtype=np.float32)
        c["duty_cycle"] = np.full(len(rows), 0.1)
        c["id"] = np.arange(len(rows), dtype=np.uint64)


def test_sift_groups_over_dm(tmp_path) -> None:
    files = []
    for dm, snr in ((10.0, 9.0), (20.0, 12.0), (30.0, 9.0)):
        path = tmp_path / f"dm{dm:g}.h5"
        _write(path, dm, 60000.0, [(100.0, snr), (200.0, snr - 2)])
        files.append(str(path))
    result = io.sift(files)
    assert result.n_candidates == 6
    assert len(result.groups) == 2
    psr, harmonic = result.groups
    assert psr.members[0].snr == pytest.approx(12.0)
    assert [dm for dm, _ in psr.dm_curve] == [10.0, 20.0, 30.0]
    assert psr.edge_ratio == pytest.approx(0.75)
    assert (harmonic.harmonic_of, harmonic.harmonic_numerator) == (0, 2)
    options = io.SiftOptions()
    options.snr_min = 11.0
    assert len(io.sift(files, options).groups) == 1


def test_sift_matches_a_catalogue(tmp_path) -> None:
    from loki import sift as loki_sift  # noqa: PLC0415

    files = []
    for dm in (10.0, 20.0):
        path = tmp_path / f"dm{dm:g}.h5"
        _write(path, dm, 60000.0, [(100.001, 12.0), (50.0005, 9.0), (77.0, 8.0)])
        files.append(str(path))
    catalog = tmp_path / "cat.csv"
    catalog.write_text("name,f0,p0_ms,dm,doppler\nA,100.0,,15,1e-5\nB,,25.0,30,\n")
    known = loki_sift.load_catalog(catalog)
    assert known[1].f0 == pytest.approx(40.0)
    result = io.sift(files)
    matches = loki_sift.match_groups(result, known)
    by_freq = {
        round(g.members[0].freq): m for g, m in zip(result.groups, matches, strict=True)
    }
    assert by_freq[100].name == "A"
    assert by_freq[100].ratio == 1
    assert by_freq[50].ratio == loki_sift.Fraction(1, 2)
    assert by_freq[77] is None
    # Without its orbital tolerance, A matches only after the Earth Doppler
    # shift of 1e-5 is divided out.
    isolated = [loki_sift.KnownPulsar("A", 100.0)]
    assert loki_sift.match_groups(result, isolated, tolerance=1e-7)[0] is None
    shifted = loki_sift.match_groups(
        result, isolated, doppler=lambda _mjd: 1e-5, tolerance=1e-7
    )
    assert shifted[0] is not None
    assert shifted[0].name == "A"
    assert loki_sift.main([*files, "--catalog", str(catalog), "--top", "2"]) == 0


def test_sift_match_leaves_barycentric_files_unshifted(tmp_path) -> None:
    from loki import sift as loki_sift  # noqa: PLC0415

    topo = tmp_path / "topo.h5"
    bary = tmp_path / "bary.h5"
    _write(topo, 10.0, 60000.0, [(100.001, 12.0)], barycentric=False)
    _write(bary, 10.0, 60000.0, [(100.001, 12.0)], barycentric=True)
    unknown = tmp_path / "unknown.h5"
    _write(unknown, 10.0, 60000.0, [(100.001, 12.0)])
    isolated = [loki_sift.KnownPulsar("A", 100.0)]
    shift = 1e-5
    for path, barycentric in ((topo, False), (bary, True), (unknown, None)):
        result = io.sift([str(path)])
        assert result.files[0].barycentric is barycentric
        # A Doppler shift of 1e-5 divided out matches A; a barycentric file's
        # frequencies are already barycentric and are left as they are.
        match = loki_sift.match_groups(
            result, isolated, doppler=lambda _mjd: shift, tolerance=1e-7
        )[0]
        assert (match is None) == (barycentric is True)


def test_sift_reads_ra_dec_telescope_and_resolves_doppler(tmp_path) -> None:
    from loki import sift as loki_sift  # noqa: PLC0415

    assert loki_sift.resolve_site("50.5,6.8,319") == (50.5, 6.8, 319.0)
    with pytest.raises(ValueError, match="lat,lon,height"):
        loki_sift.resolve_site("Effelsberg")

    topo = tmp_path / "topo.h5"
    _write(
        topo,
        25.5,
        60000.25,
        [(100.001, 12.0)],
        barycentric=False,
        ra="12:34:56.78",
        dec="-12:34:56.70",
        telescope="Effelsberg",
    )
    bare = tmp_path / "bare.h5"
    _write(bare, 25.5, 60000.25, [(100.001, 12.0)], barycentric=False)

    res_topo = io.sift([str(topo)])
    f_topo = res_topo.files[0]
    assert f_topo.ra == "12:34:56.78"
    assert f_topo.dec == "-12:34:56.70"
    assert f_topo.telescope == "Effelsberg"

    res_bare = io.sift([str(bare)])
    assert res_bare.files[0].ra is None
    assert res_bare.files[0].dec is None
    assert res_bare.files[0].telescope is None

    seen: list[tuple[str, str, tuple[float, ...]]] = []

    def fake_factory(ra: str, dec: str, *site: float):
        seen.append((ra, dec, site))
        return lambda _mjd: 1e-5

    isolated = [loki_sift.KnownPulsar("A", 100.0)]
    resolver = loki_sift.metadata_doppler(doppler_factory=fake_factory)
    matched = loki_sift.match_groups(
        res_topo, isolated, doppler_for_file=resolver, tolerance=1e-7
    )
    assert matched[0] is not None
    assert matched[0].name == "A"
    # The telescope name is metadata only: the default observer is the
    # geocentre, and --site gives an exact one.
    assert seen == [("12:34:56.78", "-12:34:56.70", ())]
    at_site = loki_sift.metadata_doppler(
        site="10.0,20.0,1000", doppler_factory=fake_factory
    )
    assert (
        loki_sift.match_groups(
            res_topo, isolated, doppler_for_file=at_site, tolerance=1e-7
        )[0]
        is not None
    )
    assert seen[-1] == ("12:34:56.78", "-12:34:56.70", (10.0, 20.0, 1000.0))

    # Without metadata, non-strict resolver leaves frequencies unshifted.
    unmatched = loki_sift.match_groups(
        res_bare, isolated, doppler_for_file=resolver, tolerance=1e-7
    )
    assert unmatched[0] is None
    assert loki_sift.files_without_position(res_bare) == 1
    assert (
        loki_sift.files_without_position(res_bare, ra="12:34:56.78", dec="-12:34:56.70")
        == 0
    )
    assert loki_sift.files_without_position(res_topo) == 0


def test_sift_match_cli_uses_observation_metadata(tmp_path, capsys) -> None:
    pytest.importorskip("astropy")
    from loki import sift as loki_sift  # noqa: PLC0415

    ra, dec = "12:34:56.78", "-12:34:56.70"
    start_mjd = 60000.25
    ref_mjd = start_mjd + 500.0 / 86400.0
    shift = loki_sift.astropy_doppler(ra, dec)(ref_mjd)
    f_bary = 200.0
    f_topo = f_bary * (1.0 + shift)

    path = tmp_path / "obs.h5"
    _write(
        path,
        25.5,
        start_mjd,
        [(f_topo, 12.0)],
        barycentric=False,
        ra=ra,
        dec=dec,
        telescope="Effelsberg",
    )
    catalog = tmp_path / "cat.csv"
    catalog.write_text(f"name,f0,dm\nA,{f_bary:.8f},25.5\n")

    assert (
        loki_sift.main([str(path), "--catalog", str(catalog), "--match-tol", "1e-7"])
        == 0
    )
    assert "A:1" in capsys.readouterr().out

    assert (
        loki_sift.main(
            [
                str(path),
                "--catalog",
                str(catalog),
                "--match-tol",
                "1e-7",
                "--no-doppler",
            ]
        )
        == 0
    )
    assert "A:1" not in capsys.readouterr().out

    # A file without RA/Dec is matched unshifted, with one warning.
    bare = tmp_path / "bare.h5"
    _write(bare, 25.5, start_mjd, [(f_topo, 12.0)], barycentric=False)
    assert (
        loki_sift.main([str(bare), "--catalog", str(catalog), "--match-tol", "1e-7"])
        == 0
    )
    captured = capsys.readouterr()
    assert "1 of 1 file(s) have no RA/Dec" in captured.err
    assert "A:1" not in captured.out


def test_sift_match_high_order_harmonics_dm_tol_glob_and_csv(tmp_path, capsys) -> None:
    from loki import sift as loki_sift  # noqa: PLC0415

    # Subharmonic 1/9 and 1/15 of a 221.15 Hz pulsar (masked fundamental).
    f_psr = 221.15
    sub1 = tmp_path / "seg_1"
    sub2 = tmp_path / "seg_2"
    sub1.mkdir()
    sub2.mkdir()
    _write(
        sub1 / "res.h5",
        25.5,
        60000.1,
        [(f_psr / 9.0, 10.0), (f_psr / 15.0, 8.5)],
        barycentric=True,
        n_trials=5e11,
    )
    _write(
        sub2 / "res.h5",
        25.5,
        60000.2,
        [(f_psr / 9.0, 9.5)],
        barycentric=True,
        n_trials=5e11,
    )
    catalog = tmp_path / "cat.csv"
    catalog.write_text(f"name,f0,dm\nPSR_B,{f_psr:.6f},25.55\n")
    csv_out = tmp_path / "matched.csv"

    pattern = str(tmp_path / "seg_*" / "res.h5")
    assert (
        loki_sift.main(
            [
                pattern,
                "--catalog",
                str(catalog),
                "--dm-tol",
                "0.5",
                "--csv",
                str(csv_out),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "PSR_B:1/9" in out
    assert "PSR_B:1/15" in out
    assert "FAP" in out
    csv_text = csv_out.read_text()
    assert "match_name,match_ratio,match_dm" in csv_text
    assert "PSR_B,1/9,25.55" in csv_text
    assert "PSR_B,1/15,25.55" in csv_text

    # Tight --dm-tol excludes the catalogue entry; --mmax 8 excludes 1/9 & 1/15.
    res = io.sift([str(sub1 / "res.h5")])
    assert res.total_trials == pytest.approx(5e11)
    assert res.groups[0].fap is not None
    assert res.groups[0].fap < 1e-10
    known = loki_sift.load_catalog(catalog)
    assert loki_sift.match_groups(res, known, dm_tolerance=0.01) == [None, None]
    assert loki_sift.match_groups(res, known, nmax=8, mmax=8) == [None, None]
