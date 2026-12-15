"""Calibrate the double-boxcar penalty table kDoubleC2Table.

lib/detection/double_boxcar.hpp holds c2(nbins) for score_mode
"double_boxcar_glrt". This script regenerates it. For each nbins it scores
N_H0 independent noise profiles (e ~ N(0, 1), v = 1) with the search's
scorer, twice: the single-boxcar GLRT Z1 and the double-boxcar GLRT with no
penalty, T0 = sqrt(max(Z1+^2, S2)). Then

    c2(p) = max(0, Q_{1-p}(T0^2) - Q_{1-p}(Z1+^2)),

the penalty that keeps the double branch's upper quantile at the single
boxcar's, at p = 1e-4 (single-stage: FFA, refold) and p = 1e-1 (multi-stage:
EP, DTS). Q_{1-p} is the order statistic floor((1 - p) N_H0).

Noise is drawn with numpy's PCG64 from SeedSequence((seed, nbins)), so a run
is reproducible for a seed and backend whatever the batch size (the CPU and
CUDA scorers differ at float rounding, which can move an order statistic in
the last digit). The table is
calibrated on ducy_max = 0.2, wtsp = 1.5 (the search defaults); --ducy-max
measures the drift at other width grids.

    python calibrate_double_c2.py                       # the table, CUDA
    python calibrate_double_c2.py --seed 2 --seed 3     # seed-to-seed scatter
    python calibrate_double_c2.py --ducy-max 0.05 --ducy-max 0.5
"""

from __future__ import annotations

import math

import click
import numpy as np
from loki.libloki import scores

DEFAULT_SEED = 20261215
NBINS = (16, 32, 64, 128, 256, 512, 1024)
FAPS = (1e-4, 1e-1)


def upper_quantile(x: np.ndarray, p: float) -> float:
    k = min(x.size - 1, math.floor((1.0 - p) * x.size))
    return float(np.partition(x, k)[k])


def calibrate(
    nbins: int,
    ducy_max: float,
    wtsp: float,
    nh0: int,
    seed: int,
    batch: int,
    backend: str,
) -> dict[float, float]:
    widths = np.asarray(scores.generate_box_width_trials(nbins, ducy_max, wtsp))
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence((seed, nbins))))
    z1_sq = np.empty(nh0, dtype=np.float64)
    t0_sq = np.empty(nh0, dtype=np.float64)
    for start in range(0, nh0, batch):
        n = min(batch, nh0 - start)
        folds = np.ones((n, 2, nbins), dtype=np.float32)
        folds[:, 0, :] = rng.standard_normal((n, nbins), dtype=np.float32)
        z1 = scores.snr_boxcar_3d_max(folds, widths, backend=backend)
        t0 = scores.snr_boxcar_3d_max(
            folds,
            widths,
            backend=backend,
            score_mode="double_boxcar_glrt",
            double_c2=0.0,
        )
        z1_sq[start : start + n] = np.square(np.maximum(z1, 0.0))
        t0_sq[start : start + n] = np.square(t0)
    return {
        p: max(0.0, upper_quantile(t0_sq, p) - upper_quantile(z1_sq, p)) for p in FAPS
    }


@click.command()
@click.option("--nh0", default=1_000_000, show_default=True)
@click.option("--seed", "seeds", multiple=True, type=int, default=(DEFAULT_SEED,))
@click.option(
    "--ducy-max", "ducys", multiple=True, type=float, default=(0.2,), show_default=True
)
@click.option("--wtsp", default=1.5, show_default=True)
@click.option("--batch", default=1 << 16, show_default=True)
@click.option("--backend", default="cuda", show_default=True)
def main(
    nh0: int,
    seeds: tuple[int, ...],
    ducys: tuple[float, ...],
    wtsp: float,
    batch: int,
    backend: str,
) -> None:
    for ducy in ducys:
        for seed in seeds:
            click.echo(f"# ducy_max={ducy} wtsp={wtsp} N_H0={nh0} seed={seed}")
            click.echo("# nbins  c2(1e-4) ffa  c2(1e-1) ep")
            rows = []
            for nbins in NBINS:
                c2 = calibrate(nbins, ducy, wtsp, nh0, seed, batch, backend)
                rows.append((nbins, c2[1e-4], c2[1e-1]))
                click.echo(f"{nbins:7d}  {c2[1e-4]:13.4f}  {c2[1e-1]:12.4f}")
            click.echo("# kDoubleC2Table:")
            for nbins, ffa, ep in rows:
                click.echo(
                    f"    {{.log2_nb = {math.log2(nbins):.1f}, "
                    f".ffa = {ffa:.2f}F, .ep = {ep:.2f}F}},"
                )


if __name__ == "__main__":
    main()
