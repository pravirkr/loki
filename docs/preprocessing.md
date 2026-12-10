# Preprocessing

`loki::io::preprocess()` turns a raw dedispersed timeseries `T` into the two
arrays every fold and score kernel consumes:

```text
ts_e[n] = c * (T[n] - mu[n]) * g[n] / sigma[n]^2
ts_v[n] = c^2 * g[n]^2 / sigma[n]^2
```

- `mu` is the local baseline and `sigma^2` the local noise variance.
- `g` is the gain model. It is `1` for additive noise, and `mu` when the
  signal scales with the baseline (multiplicative).
- Masked or clipped samples get `ts_e = ts_v = 0`.
- `c` normalises the median nonzero `ts_v` to 1. A folded profile is scored
  per bin as `P_e / sqrt(P_v)`, which does not depend on `c`.

These are the sufficient statistics of a matched filter under heteroscedastic
Gaussian noise. Folding them with the existing kernels gives inverse-variance
weighting and exact masking, with no change to the fold or score math.

The search CLI runs it in `load_search_timeseries`: it reads the raw series
and calls `io::SearchSeries::preprocess` with the `[preprocessing]` table on
the search's backend. On CUDA the raw series is uploaded once, preprocessed
on the device and searched there; the folding inputs never return to the
host. Library users get the same with `SearchSeries::preprocess` and the
sweeps' `execute(const io::SearchSeries&, ...)` (Python:
`io.SearchSeries.preprocess` and `sweep.execute(series, ...)`); `io::preprocess`
and the span overloads of `execute` stay for host arrays.

## Methods

| `method` | Output | Use |
| --- | --- | --- |
| `"robust"` (default) | dual arrays, as above | searches |
| `"zscore"` | legacy running-median detrend, one global z-score, `ts_v = 1` | backup and verification. It reproduces the pre-robust pipeline bit for bit. |

## Robust algorithm

All passes are `O(N)` and run in parallel over fixed blocks. The output does
not depend on the thread count.

### Backends

`preprocess` takes an `Exec`. The CLI preprocesses on the search's backend,
so a CUDA search does not spend its single host core on it.

- **CPU** (`lib/cpu/preprocess_cpu.cpp`): OpenMP over blocks.
- **CUDA** (`lib/cuda/preprocess_cuda.cu`): the per-sample passes run on the
  device:
  - block medians and variances (radix selection);
  - the running median over block values;
  - whitening, the bad-block sums and the output pass;
  - the spectral zap and its self-check: the whole-series transforms on
    cuFFT (`docs/fft.md`), the local mean power with the same block
    medians and running median, the flags, the gap passes and the fill.

  The block-level steps (running means, flag decisions, normalisation, the
  gap retention of the zap) run on the host for both backends
  (`lib/io/preprocess_robust.cpp`). Selections are exact, and the
  interpolation uses the same IEEE double operations, so without a zap the
  output is bit-identical to the CPU's on the reference build. With a zap
  it is not: cuFFT and pocketfft round differently, so the spectra, the
  local mean power and the output differ at float level, and a bin within
  about 1e-6 of the threshold can flip. The noise fill draws the same
  numbers for the same seed and bin on both backends. Measured on
  synthetic series (2^20 samples, lines, gaps, every mode): the same
  zapped bins and mask, output RMS difference 2-4e-6 of the noise, band
  ratios within 1e-4. A CUDA run is deterministic on one GPU and toolkit.
  The zap needs about 20 bytes per Fourier bin of device memory on top of
  the series, plus the cuFFT work area: the whole preprocessing peaked at
  3.2 GB at 2^27 samples (`docs/memory.md`). Without that room it fails with
  an error; it never falls back to the CPU.
  The z-score method has no GPU kernels; on a GPU `Exec` it runs on the
  CPU with `Exec::nthreads`.

1. **Geometry.**
   - The baseline window `W` is in seconds; see "Baseline window" below.
   - Statistics blocks have `B = W / window_blocks` samples (at least 32).
     Each running filter therefore works on about `window_blocks` block
     values, not on `N` samples.
2. **Statistics.**
   - Block medians over valid samples feed a masked running median over
     `window_blocks` blocks, then a short running mean. The mean removes the
     staircase that a running median leaves on a drifting baseline.
   - A block needs at least 3 valid samples (and `min_good_fraction`) to
     count. The series' last block can be shorter; with one or two samples
     it takes its baseline from its neighbours instead.
   - The result is interpolated linearly between block centres.
   - Edges use point reflection, so a linear trend has no edge bias.
   - The variance per block is the squared MAD, with a small-sample
     correction. It is averaged over the variance window and floored at
     `1e-6` times the median variance.
3. **Bad blocks.** These are computed on whitened residuals
   `z = (T - mu) / sigma`.
   - At each `block_scales` length, each block is scored on two statistics:
     - its mean, `sqrt(n) * mean(z)`;
     - its variance, the Wilson–Hilferty cube-root transform of
       `mean(z^2)`.
   - Single-sample outliers (`|z| > clip_sigma`) are left out of these
     statistics, so they are clipped rather than masked.
   - Each statistic is converted to a robust z-score across all blocks of
     that scale (median, 1.4826 MAD).
   - A block is masked when either z-score exceeds `block_sigma`, or when
     its valid fraction is below `min_good_fraction`.
   - Stages 2 and 3 are repeated `n_iter` times, so the baseline and the
     mask converge together.
4. **Periodic zap** (optional).
   - The valid `z` is Fourier transformed (lengths with prime factors above 7
     are zero-padded to the next even 7-smooth length with the padded tail
     masked as a gap and discarded after the inverse transform, on both CPU
     and GPU).
   - The power is whitened by its running median over `zap_whiten_bins`
     (divided by `ln 2`, so it follows Exp(1)).
   - Flagged bins are those above the Gaussian-equivalent `zap_sigma`,
     plus the `birdies`.
   - `zap_mode` sets how a flagged bin is replaced:
     - `"noise"` (default): complex Gaussian noise of the local mean power.
       The mean leaves the birdie windows out, so a bright window never
       raises the fill. The noise comes from a stream per bin, seeded by a
       hash of the input series (or `zap_seed`). Reruns on the same data
       give the same output for any thread count.
     - `"phase_kept"`: a bin above the local mean is scaled down to it and
       keeps its phase. A strong line leaves a coherent residual at the
       noise level, which folding can still pick up.
     - `"zero"`: the bin is set to zero.
   - Masked samples are zero in `z`, and they put part of a removed line
     back into the valid samples (about the masked fraction). With masked
     samples, `"noise"` and `"zero"` therefore remove the flagged bins three
     times, re-zeroing the masked samples in between, and only then fill.
     The fill level comes from that cleaned spectrum. Zeroing the masked
     samples after the fill removes part of the fill too: between the
     fraction f of masked samples (long gaps) and 2f - f^2 (gaps short
     against 1 / window width). The fill is raised by the amount that the
     spectrum of the mask predicts for each window. Each pass costs one
     more FFT pair.
   - The cleaned series goes back through stage 2.
   - Self-check: after the output stage the output is transformed again. Per
     band (edges 0, 10, 20, 50, 100, ... Hz), the report gives the mean
     whitened power of the flagged bins (birdie windows and threshold bins)
     over that of the other bins. On noise, `"noise"` leaves about 1,
     `"zero"` about 0 and `"phase_kept"` about 1 - 1/e = 0.63. The CLI logs every band, and warns when a noise zap
     with at least 64 bins in a band is off by more than
     max(0.1, 3 / sqrt(bins)).
     On real data the lowest band (0-10 Hz) can read a few percent low with
     a correct fill. There the unflagged bins also carry red noise and weak
     lines the zap leaves alone, which raise their mean above the noise
     level that the fill follows. On one such series the band read 0.92,
     while the zapped bins sat at 1.01 of their whitened neighbourhood and
     the unflagged bins averaged 1.05 (1.11 at 1-3 Hz).
5. **Output.**
   - Samples with `|T - mu| > clip_sigma * sigma` are zeroed.
   - Masked samples are zeroed.
   - All other samples get the formulas above.

## Configuration (`[preprocessing]`)

| Key | Default | Meaning |
| --- | --- | --- |
| `preprocess` | `true` | `false` folds the raw series with `ts_v = 1` |
| `method` | `"robust"` | `"robust"` or `"zscore"` |
| `gain_model` | `"additive"` | `"additive"` or `"multiplicative"`. Multiplicative needs a positive baseline. |
| `filter_window` | `1.0` | baseline window, in s. `0` means one baseline for the whole series. |
| `min_window_periods` | `10.0` | the effective window is at least this divided by `f_min`. `0` disables this. |
| `variance_window` | `0.0` | robust: variance window in s. `0` means the effective baseline window. |
| `window_blocks` | `101` | robust: statistics blocks per baseline window |
| `fast_median` | `true` | zscore: block-averaged running median |
| `fast_median_min_points` | `101` | zscore: short-series width of `fast_median` |
| `n_iter` | `2` | robust: rounds of statistics followed by bad-block flagging |
| `block_scales` | `[0.016, 0.065, 0.26, 1.05]` | robust: bad-block lengths, in s. `[]` disables masking. |
| `block_sigma` | `6.0` | robust: robust z-score threshold for flagging a block |
| `min_good_fraction` | `0.3` | robust: blocks with fewer valid samples than this fraction are masked |
| `clip_sigma` | `6.0` | robust: per-sample clip, in local sigmas. `0` disables it. |
| `zap_periodic` | `false` | robust: threshold zap of the whitened spectrum |
| `zap_sigma` | `8.0` | robust: zap threshold, as a Gaussian-equivalent significance |
| `zap_whiten_bins` | `1001` | robust: running-median width of the spectrum, in bins |
| `birdies` | `[]` | robust: `[[freq_hz, width_hz], ...]` or `[[freq_hz, width_hz, n_harmonics[, width_grows]], ...]` (`n_harmonics = 0` zaps all harmonics up to Nyquist; `width_grows = true` scales width as `k * width_hz`), always zapped |
| `birdies_file` | unset | robust: path to a whitespace-separated birdies file, merged with `birdies`: `freq_hz width_hz [n_harmonics [grow [bary]]]` (PRESTO `.birds`; `n_harmonics` at least 1), or a PRESTO `.zaplist` (`freq_hz width_hz`, centre and full width). Barycentric lines (`bary` = 1, a `.zaplist` `B` line) and `.birds` pulsar lines (`P`) are skipped with one warning, since the series is topocentric. A relative path is relative to the configuration file. A search reads the file once, before the data, and records its birdies in `config_effective` (with `birdies_file` removed), so `refold` and `publish` use the birdies the search zapped |
| `zap_mode` | `"noise"` | robust: replacement of zapped bins: `"noise"`, `"phase_kept"` or `"zero"` |
| `zap_seed` | unset | robust: seed of the `"noise"` fill; unset hashes the input series |

Moved keys are rejected with a hint. The old `[input]` keys `preprocess`,
`filter_window`, `fast_median` and `fast_median_min_points` must now be
written in `[preprocessing]`.

The CLI flags are `--preprocess/--no-preprocess`, `--preproc-method
robust|zscore`, `--filter-window`, `--fast-median/--no-fast-median` and
`--fast-median-min-points`. Every other key is set in the TOML file.

## Guidance

- **Baseline window.**
  - A running median of width `W` absorbs any periodic signal with period
    comparable to `W`.
  - `min_window_periods = 10` keeps `W >= 10 / f_min`. With the default
    `f_min = 0.5 Hz`, a 1 s request becomes 20 s.
  - Raise the window when red noise is weak. Lower `min_window_periods`
    only when slow pulsars are not of interest.
- **Periodic zap.**
  - Leave `zap_periodic` off when searching for bright pulsars. Their
    harmonics are strong, narrow lines and can exceed `zap_sigma`.
  - Prefer `birdies` for known mains and instrumental lines. Candidates at
    `p/q` (p, q <= 4) of a birdie window are flagged `in_zap_window`
    (`docs/candidates.md`).
  - Keep `zap_mode = "noise"`. With `"phase_kept"`, a pulsar-like RFI line
    in a birdie window can still be folded to a detection.
- **Masking scales.**
  - `block_scales` should bracket the RFI durations you expect.
  - Scales shorter than 8 samples, or with fewer than 8 blocks in the
    series, are skipped.
- **Red noise.**
  - Wander slower than the variance window is absorbed by the baseline.
  - Wander faster than it shows up as sub-window offsets. Very strong
    red noise can therefore get masked; lengthen `filter_window` or raise
    `block_sigma` if the report's masked fraction is high.
- **Report.**
  - The CLI logs the effective windows, the masked percentage, the clipped
    sample count, the zapped bins and the longest masked run, plus the zap
    self-check per band (`PreprocessReport::zap_bands`).
  - `io::PreprocessReport` also holds the per-block baseline, sigma and
    valid fraction.

## Validity contract

The fold and score kernels assume finite inputs, and `P_v > 0` in every fold
bin that they score. They do not check this. Preprocessing guarantees, once at
load time:

- the outputs are finite and `ts_v >= 0`;
- only masked or clipped samples have `ts_v = 0`, and they have `ts_e = 0`;
- the variance is floored relative to the global variance;
- an all-masked or constant series throws.

`TimeSeries` checks the same rules on construction.

A fold bin can still have zero weight if a masked run covers almost a whole
scoring segment (`bseg_ffa` in an EP pruning search, or the whole series in an
FFA search). The CLI warns when the longest masked run reaches half that length.
