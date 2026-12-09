"""Match the groups of ``loki sift`` to known pulsars.

``libloki.io.sift`` (``loki sift`` on the command line) groups the candidates
of many result files. This module adds the catalogue step: each group's best
frequency, corrected for the Earth's Doppler shift at its file's reference
MJD, is compared with low-order ratios ``n/m`` of the catalogue frequencies.

The catalogue is a CSV file with a ``name`` column, the frequency as ``f0``
(Hz) or the period as ``p0_ms``, and optionally ``dm`` and ``doppler`` (the
largest fractional orbital Doppler shift of a binary, added to the
tolerance).

The Earth's Doppler shift needs the source position and the observatory;
:func:`astropy_doppler` builds it with astropy (an optional dependency).
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING

from . import libloki

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


@dataclass(frozen=True)
class KnownPulsar:
    name: str
    f0: float
    dm: float = math.nan
    doppler: float = 0.0


@dataclass(frozen=True)
class Match:
    name: str
    ratio: Fraction
    dm: float


def load_catalog(path: str | Path) -> list[KnownPulsar]:
    """Read a catalogue CSV (``name``, ``f0`` or ``p0_ms``, ``dm``, ``doppler``)."""
    out = []
    with Path(path).open(newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("f0"):
                f0 = float(row["f0"])
            elif row.get("p0_ms"):
                f0 = 1000.0 / float(row["p0_ms"])
            else:
                msg = f"catalogue row {row.get('name', '?')} has no f0 or p0_ms"
                raise ValueError(msg)
            out.append(
                KnownPulsar(
                    name=row["name"],
                    f0=f0,
                    dm=float(row["dm"]) if row.get("dm") else math.nan,
                    doppler=float(row["doppler"]) if row.get("doppler") else 0.0,
                ),
            )
    return out


# Geodetic (latitude deg, longitude deg, height m) for standard pulsar
# observatories, matching psrio's SIGPROC telescope names and common aliases.
OBSERVATORIES: dict[str, tuple[float, float, float]] = {
    "arecibo": (18.3442, -66.7528, 497.0),
    "1": (18.3442, -66.7528, 497.0),
    "askap": (-26.6970, 116.6314, 361.0),
    "ata": (40.8178, -121.4733, 1008.0),
    "chime": (49.3207, -119.6237, 545.0),
    "20": (49.3207, -119.6237, 545.0),
    "effelsberg": (50.5248, 6.8836, 319.0),
    "8": (50.5248, 6.8836, 319.0),
    "effelsberg lofar": (50.5248, 6.8836, 319.0),
    "9": (50.5248, 6.8836, 319.0),
    "emerlin": (53.2367, -2.3071, 78.0),
    "82": (53.2367, -2.3071, 78.0),
    "fast": (25.6529, 106.8567, 1110.0),
    "21": (25.6529, 106.8567, 1110.0),
    "gbt": (38.4331, -79.8398, 824.0),
    "green bank": (38.4331, -79.8398, 824.0),
    "6": (38.4331, -79.8398, 824.0),
    "gmrt": (19.0965, 74.0497, 650.0),
    "ugmrt": (19.0965, 74.0497, 650.0),
    "7": (19.0965, 74.0497, 650.0),
    "i-lofar": (53.0947, -7.9215, 75.0),
    "1916": (53.0947, -7.9215, 75.0),
    "jodrell": (53.2367, -2.3071, 78.0),
    "jodrell bank": (53.2367, -2.3071, 78.0),
    "lovell": (53.2367, -2.3071, 78.0),
    "5": (53.2367, -2.3071, 78.0),
    "kat-7": (-30.7211, 21.4110, 1054.0),
    "65": (-30.7211, 21.4110, 1054.0),
    "lofar": (52.9151, 6.8698, 15.0),
    "11": (52.9151, 6.8698, 15.0),
    "meerkat": (-30.7130, 21.4430, 1054.0),
    "64": (-30.7130, 21.4430, 1054.0),
    "mwa": (-26.7033, 116.6708, 377.0),
    "30": (-26.7033, 116.6708, 377.0),
    "nancay": (47.3765, 2.1998, 150.0),
    "3": (47.3765, 2.1998, 150.0),
    "ooty": (11.3806, 76.6667, 2150.0),
    "2": (11.3806, 76.6667, 2150.0),
    "parkes": (-32.9984, 148.2635, 415.0),
    "murriyang": (-32.9984, 148.2635, 415.0),
    "4": (-32.9984, 148.2635, 415.0),
    "srt": (39.4931, 9.2452, 650.0),
    "sardinia": (39.4931, 9.2452, 650.0),
    "10": (39.4931, 9.2452, 650.0),
    "utmost": (-35.3707, 149.4247, 732.0),
    "molonglo": (-35.3707, 149.4247, 732.0),
    "vla": (34.0787, -107.6183, 2124.0),
    "12": (34.0787, -107.6183, 2124.0),
    "wsrt": (52.9147, 6.6033, 15.0),
    "westerbork": (52.9147, 6.6033, 15.0),
}


def resolve_site(site: str) -> tuple[float, float, float]:
    """Parse ``lat,lon,height`` or look up a known radio observatory name."""
    text = site.strip()
    if "," in text:
        parts = text.split(",")
        if len(parts) != 3:
            msg = f"site '{site}' must be 'lat,lon,height' or a telescope name"
            raise ValueError(msg)
        lat, lon, height = (float(x) for x in parts)
        if not all(math.isfinite(x) for x in (lat, lon, height)):
            msg = f"site coordinates must be finite: '{site}'"
            raise ValueError(msg)
        return lat, lon, height
    coords = OBSERVATORIES.get(text.lower())
    if coords is None:
        msg = f"unknown observatory '{site}'; pass --site lat,lon,height"
        raise ValueError(msg)
    return coords


def astropy_doppler(
    ra: str,
    dec: str,
    lat_deg: float,
    lon_deg: float,
    height_m: float,
) -> Callable[[float], float]:
    """Return ``mjd -> f_topo / f_bary - 1`` for a source and an observatory."""
    try:
        import astropy.units as u  # noqa: PLC0415
        from astropy.coordinates import EarthLocation, SkyCoord  # noqa: PLC0415
        from astropy.time import Time  # noqa: PLC0415
    except ImportError as exc:
        msg = "the Earth Doppler correction needs astropy"
        raise ImportError(msg) from exc
    site = EarthLocation(
        lat=lat_deg * u.deg,
        lon=lon_deg * u.deg,
        height=height_m * u.m,
    )
    source = SkyCoord(ra, dec, unit=(u.hourangle, u.deg))
    cache: dict[float, float] = {}

    def doppler(mjd: float) -> float:
        key = round(mjd, 3)
        if key not in cache:
            v = source.radial_velocity_correction(
                kind="barycentric",
                obstime=Time(key, format="mjd"),
                location=site,
            )
            cache[key] = v.to(u.m / u.s).value / 299792458.0
        return cache[key]

    return doppler


def metadata_doppler(
    *,
    ra: str | None = None,
    dec: str | None = None,
    site: str | None = None,
    doppler_factory: Callable[
        [str, str, float, float, float],
        Callable[[float], float],
    ] = astropy_doppler,
    strict: bool = False,
) -> Callable[[libloki.io.SiftFile], float | None]:
    """Build a per-file Earth Doppler resolver from CLI overrides and metadata."""
    fixed_site = resolve_site(site) if site is not None else None
    cache: dict[tuple[str, str, float, float, float], Callable[[float], float]] = {}
    warned_sites: set[str] = set()
    warned_astropy = False

    def resolve(file: libloki.io.SiftFile) -> float | None:
        nonlocal warned_astropy
        if file.barycentric or file.reference_mjd is None:
            return None
        file_ra = ra or file.ra
        file_dec = dec or file.dec
        if fixed_site is not None:
            coords = fixed_site
        elif file.telescope:
            try:
                coords = resolve_site(file.telescope)
            except ValueError:
                if strict:
                    raise
                if file.telescope not in warned_sites:
                    warned_sites.add(file.telescope)
                    print(  # noqa: T201
                        f"loki-sift-match: unknown telescope '{file.telescope}'; "
                        "matching unshifted (pass --site lat,lon,height)",
                        file=sys.stderr,
                    )
                return None
        else:
            coords = None
        if not (file_ra and file_dec and coords is not None):
            if strict:
                msg = (
                    "Earth Doppler correction needs RA, Dec and site "
                    "(from /observation metadata or --ra/--dec/--site)"
                )
                raise ValueError(msg)
            return None
        key = (file_ra, file_dec, coords[0], coords[1], coords[2])
        fn = cache.get(key)
        if fn is None:
            try:
                fn = doppler_factory(*key)
            except ImportError:
                if strict:
                    raise
                if not warned_astropy:
                    warned_astropy = True
                    print(  # noqa: T201
                        "loki-sift-match: astropy not installed; "
                        "matching observed frequencies without Doppler correction",
                        file=sys.stderr,
                    )
                return None
            cache[key] = fn
        return fn(file.reference_mjd)

    return resolve


def _ratios(nmax: int, mmax: int) -> list[Fraction]:
    return sorted(
        {Fraction(n, m) for n in range(1, nmax + 1) for m in range(1, mmax + 1)},
        key=lambda q: (q.numerator * q.denominator, q),
    )


def _expand_patterns(patterns: Sequence[str]) -> list[str]:
    out: list[str] = []
    for pat in patterns:
        if "*" in pat or "?" in pat:
            path = Path(pat)
            if path.is_absolute():
                base = Path(path.anchor)
                rel = str(path.relative_to(path.anchor))
            else:
                base = Path()
                rel = pat
            matched = sorted(str(p) for p in base.glob(rel) if p.is_file())
            if not matched:
                msg = f"no file matches '{pat}'"
                raise ValueError(msg)
            out.extend(matched)
        else:
            out.append(pat)
    return out


def _write_csv(
    path: Path,
    result: libloki.io.SiftResult,
    matches: Sequence[Match | None],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "index",
                "snr",
                "freq",
                "fdot",
                "dm",
                "n_segments",
                "edge_ratio",
                "extrapolation_bins",
                "fap",
                "match_name",
                "match_ratio",
                "match_dm",
            ],
        )
        for i, (group, match) in enumerate(zip(result.groups, matches, strict=True)):
            best = group.members[0]
            dm = result.files[best.file].dm
            writer.writerow(
                [
                    i,
                    best.snr,
                    best.freq,
                    best.fdot,
                    "" if dm is None else dm,
                    len(group.segments),
                    "" if group.edge_ratio is None else group.edge_ratio,
                    ""
                    if group.extrapolation_bins is None
                    else group.extrapolation_bins,
                    "" if group.fap is None else group.fap,
                    "" if match is None else match.name,
                    "" if match is None else str(match.ratio),
                    "" if match is None or math.isnan(match.dm) else match.dm,
                ],
            )


def match_groups(
    result: libloki.io.SiftResult,
    catalog: Sequence[KnownPulsar],
    *,
    doppler: Callable[[float], float] | None = None,
    doppler_for_file: Callable[[libloki.io.SiftFile], float | None] | None = None,
    tolerance: float = 1e-5,
    nmax: int = 16,
    mmax: int = 16,
    dm_tolerance: float | None = None,
) -> list[Match | None]:
    """Match each group's best frequency to ``n/m`` times a catalogue frequency.

    With ``doppler`` (or ``doppler_for_file``) the frequency is divided by
    ``1 + shift`` of the best member's file first, unless that file's sample
    times were already barycentric. The simplest ratio wins; a binary's
    ``doppler`` widens its tolerance. When ``dm_tolerance`` is given, catalogue
    entries with a known DM further away than ``dm_tolerance`` from the file's
    DM are skipped.
    """
    if nmax < 1 or mmax < 1:
        msg = "nmax and mmax must be >= 1"
        raise ValueError(msg)
    if dm_tolerance is not None and (
        not math.isfinite(dm_tolerance) or dm_tolerance < 0.0
    ):
        msg = "dm_tolerance must be finite and >= 0"
        raise ValueError(msg)
    ratios = _ratios(nmax, mmax)
    out: list[Match | None] = []
    for group in result.groups:
        best = group.members[0]
        freq = best.freq
        file = result.files[best.file]
        mjd = file.reference_mjd
        if doppler is not None and mjd is not None and not file.barycentric:
            freq /= 1.0 + doppler(mjd)
        elif doppler_for_file is not None and not file.barycentric:
            shift = doppler_for_file(file)
            if shift is not None:
                freq /= 1.0 + shift
        found = None
        for q in ratios:
            for psr in catalog:
                if (
                    dm_tolerance is not None
                    and file.dm is not None
                    and not math.isnan(psr.dm)
                    and abs(file.dm - psr.dm) > dm_tolerance
                ):
                    continue
                target = float(q) * psr.f0
                if abs(freq - target) <= (psr.doppler + tolerance) * target:
                    found = Match(psr.name, q, psr.dm)
                    break
            if found is not None:
                break
        out.append(found)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="loki-sift-match",
        description="Group result files with loki sift and match the groups "
        "to a catalogue of known pulsars.",
    )
    ap.add_argument("files", nargs="+")
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--snr-min", type=float, default=7.0)
    ap.add_argument("--tol", type=float, default=2e-4, help="grouping tolerance")
    ap.add_argument("--match-tol", type=float, default=1e-5)
    ap.add_argument(
        "--nmax",
        type=int,
        default=16,
        help="maximum numerator p in p/q harmonic matching",
    )
    ap.add_argument(
        "--mmax",
        type=int,
        default=16,
        help="maximum denominator q in p/q harmonic matching",
    )
    ap.add_argument(
        "--dm-tol",
        type=float,
        default=None,
        help="maximum |DM - catalog_DM| to accept a catalogue match",
    )
    ap.add_argument("--min-segs", type=int, default=1)
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--csv", type=Path, help="write every matched group to CSV")
    ap.add_argument(
        "--ra",
        help="override source RA (hh:mm:ss) for the Earth Doppler shift",
    )
    ap.add_argument("--dec", help="override source Dec (dd:mm:ss)")
    ap.add_argument(
        "--site",
        help="override observatory name or latitude,longitude (deg),height (m)",
    )
    ap.add_argument(
        "--no-doppler",
        action="store_true",
        help="match observed frequencies without Earth Doppler correction",
    )
    a = ap.parse_args(argv)
    explicit = bool(a.ra or a.dec or a.site)
    if a.no_doppler and explicit:
        ap.error("--no-doppler cannot be combined with --ra, --dec or --site")
    try:
        expanded = _expand_patterns(a.files)
    except ValueError as exc:
        ap.error(str(exc))
    options = libloki.io.SiftOptions()
    options.snr_min = a.snr_min
    options.tolerance = a.tol
    options.min_segments = a.min_segs
    result = libloki.io.sift(expanded, options)
    try:
        doppler_for_file = (
            None
            if a.no_doppler
            else metadata_doppler(
                ra=a.ra,
                dec=a.dec,
                site=a.site,
                strict=explicit,
            )
        )
        matches = match_groups(
            result,
            load_catalog(a.catalog),
            doppler_for_file=doppler_for_file,
            tolerance=a.match_tol,
            nmax=a.nmax,
            mmax=a.mmax,
            dm_tolerance=a.dm_tol,
        )
    except ValueError as exc:
        ap.error(str(exc))
    if a.csv is not None:
        _write_csv(a.csv, result, matches)
    print(  # noqa: T201
        f"{result.n_candidates} candidates from {len(result.files)} files in "
        f"{result.n_segments} segments: {len(result.groups)} groups",
    )
    print(  # noqa: T201
        f"{'#':>4} {'S/N':>7} {'f (Hz)':>14} {'DM':>8} {'segs':>5} "
        f"{'edge':>5} {'FAP':>8}  match",
    )
    for i, (group, match) in enumerate(zip(result.groups, matches, strict=True)):
        if i >= a.top:
            break
        best = group.members[0]
        dm = result.files[best.file].dm
        edge = group.edge_ratio
        fap = group.fap
        print(  # noqa: T201
            f"{i:>4} {best.snr:7.2f} {best.freq:14.8f} "
            f"{'-' if dm is None else f'{dm:8.2f}':>8} {len(group.segments):>5} "
            f"{'-' if edge is None else f'{edge:5.2f}':>5} "
            f"{'-' if fap is None else f'{fap:8.1e}':>8}  "
            f"{'' if match is None else f'{match.name}:{match.ratio}'}",
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
