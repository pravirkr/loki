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
- **CUDA** (`lib/cuda/preprocess_cuda.cu`): the series is uploaded once and
  every pass runs on the device:
  - block medians and variances (radix selection);
  - the block-level steps: running medians and means, hole filling, the
    bad-block decisions, the normalisation, and the red-noise octave
    variances, block means and low-pass;
  - whitening, the bad-block sums and the output pass;
  - the spectral zap and its self-check: the whole-series transforms on
    cuFFT (`docs/fft.md`), the local mean power with the same block
    medians and running median, the flags, the gap passes and the fill.

  The sequence of steps is the same code for both backends
  (`lib/io/preprocess_robust.cpp`); only scalars (medians, counts, the
  fitted model) and the final report reach the host, plus, with a zap, the
  gap counts of its retention estimate. Each block step uses the same
  operations in the same order on both backends: selections are exact,
  running sums are sequential, and the low-pass is a fixed chunked scan
  (below). So without a zap the output is bit-identical to the CPU's on the
  reference build, at any CPU thread count. With a zap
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

### Quantised input

Integer-valued series (for example 8-bit filterbank sums) sit on a lattice
of values. When the step is not small against the noise, medians and MADs
of such a series are biased. With `QuantisationMode::kAuto` (the default;
`PreprocessOptions::quantisation`, Python `io.QuantisationMode`; the CLI
always uses it) the robust method looks for a lattice in the first
differences of the input:

- if found, the statistics (baseline, variance, flags) see the series plus a
  keyed uniform dither of one step; the output is built from the undithered
  series;
- the block variances lose the rounding variance `q^2 / 12` (never below a
  quarter of their value);
- `PreprocessReport::quantisation_step` gives the step (0 for continuous
  data).

Continuous series are unchanged. On quantised series the output differs
from loki versions before this handling; `QuantisationMode::kOff` restores
it bit for bit.

### Red-noise whitening

`red_noise = "power_law"` (Python `io.RedNoiseMode.PowerLaw`) adds stages to
the robust method for series whose noise rises at low frequency, modelled
as `S(f) = 1 + (f_knee / f)^alpha` in white units. It needs `method =
"robust"` and `gain_model = "additive"`: the whitening models red noise
added to the signal, not a gain that scales it. The default is `"off"`,
which runs the robust method above (bad-block variance statistics use a
shared `portable_cbrt` within 3 ULP of `std::cbrt` so CPU and CUDA match).

1. **First pass.** Two rounds of baseline and first-difference sigma, with
   flags that are blind to slow wander. Then the baseline `mu` and the
   first-difference sigma are frozen, and `z = (T - mu) / sigma_d`.
2. **Octave statistics.** Second differences `[1, -2, 1]` of the valid `z`
   at dyadic scales up to `W / 8` (plus one check scale at `W / 4`), on
   validity-weighted pair means, normalised by their median variance.
3. **Gate.** Whitening runs only when all of these hold:
   - the white-noise statistic of the octaves exceeds the built-in
     threshold for the number of octaves `K` (12 to 20) and the length `N`
     (`max(2^18, 48 * 2^(K - 1))` to `2^27` samples). The thresholds are
     99th percentiles of white noise; on independent white draws they
     pass 0.8-1.2 % of series at `2^27` and at `N = 1e8` samples;
   - a profiled power-law fit gives `alpha` inside (0.52, 4.58);
   - the coarsest octaves rise without a collapse after a peak, and their
     slope is significant (this rejects a slow bright pulsar and a shallow
     spectral tilt);
   - the predicted null standard deviation of a folded boxcar at
     `f_hp = 3 / W` exceeds 1.45 (whitening must be worth it).
4. **Low-pass.** Block means of `z` on blocks of `B` samples (the largest
   power of two with a block rate of at least 244 Hz) are filtered forward
   and back with six biquads fitted at run time to the power-law model
   between `f_hp` and the block Nyquist frequency (largest response error
   below 2 %, the design error). The filter runs as a scan over chunks of
   1024 blocks: each chunk from rest, then the true start states carried
   chunk to chunk, then each chunk again. The chunks depend on the series
   length only, so every CPU thread count gives the same bits (and CUDA
   matches on the reference build);
   against a plain sequential filter the low-pass differs by about 1e-11 of
   its RMS. The result, interpolated linearly between block centres, is
   subtracted from `z`. No transform of the series is used.
5. The bad-block flags of step 3 then run on the whitened residual, its
   residual variance `var_w` is estimated with `mu` frozen, and step 5 clips
   and scales the output using the per-block product `var_d * var_w`
   interpolated between block centres.

Listed birdies and `zap_periodic`, if set, still use their whole-series FFT,
on the whitened series between steps 4 and 5.

The report (`PreprocessReport::red_noise`, logged by the CLI) gives the
status, the gate statistic and threshold, the table version, the fitted
`f_knee` and `alpha`, `B`, `f_hp`, the design error, the samples the first
pass excluded, and the octave variances. Statuses other than `whitened`
leave the series unwhitened:

| Status | Meaning |
| --- | --- |
| `whitened` | the low-pass was subtracted |
| `gate closed` | the series reads as white, or fails the shape or benefit check |
| `bound guard` | the fitted `alpha` is on a bound: not a power law |
| `gate unavailable` | no threshold for this geometry (`K` outside 12-20, or `N` outside the table) |
| `insufficient data` | a sample rate below 244 Hz, fewer than 3 blocks of `B`, or fewer than 4 octaves |
| `design failed` | the low-pass missed its accuracy bound |

With the mode on and the series unwhitened, the flags still run on the
first-pass residual, so the mask can differ from `"off"`.

A search that whitens stores the report in its results file as the group
`/processing/red_noise` (attributes and octave datasets;
`search::read_red_noise_report`); `loki publish` copies it. `loki refold`
preprocesses from the result file's `config_effective`, so it fits the
same model again; it warns when its fit or status differs from the stored
one, or when only one of the two whitened.

CPU and CUDA give bit-identical output on the reference build (without a
zap; with one, as above).

**Validated range and limits** (synthetic red noise, `dt` 1 ms and
real 64 and 49.152 µs series; numbers in `docs/performance.md`):

- Validated: power-law red noise with `alpha` 3 at `W` = 20 and 100 s,
  and `alpha` 4 at `W = 20 s` or with `f_knee` near 1 Hz at `W = 100 s`:
  folded noise keeps the standard deviation of white noise (mean within
  0.95-1.02 over 48-96 realisations) at every tested width. `alpha` 2
  passed the same test in smaller runs (24 realisations at `W = 100 s`).
  Series of up to `2^27` samples; white noise at that length is whitened
  in none of 768 draws.
- `alpha >= 4` with `W >= 100 s` is outside the validated range: folded
  noise in 0.1-0.4 Hz keeps a standard deviation of 1.03-1.05 (1.00 for
  white noise).
- Below `10 / W` (for example `0.1-0.4 Hz` at `W = 20 s`, where
  `f_hp = 0.15 Hz` sits inside the band), folded noise can be slightly
  compressed: at `alpha = 2`, `f_knee = 1 Hz`, `W = 20 s` (64 seeds) the
  `0.1-0.4 Hz` standard deviation is `0.950 +- 0.006` against `0.968` for
  an ideal FFT whitener, with zero trials above 7 sigma and sensitivity
  within 1 % of that ceiling.
- Spectra with a hump (a narrow excess on top of the power law) are not
  modelled: the power-law filter leaves the hump (an EP search then ends
  with 53-65 times the final candidates of white noise).
- A very bright slow pulsar (input S/N about 300, at or below 1 Hz)
  biases the fit: it keeps 0.59-0.71 of its ideal S/N, against 0.87-0.89
  when the true model is used (still detected).
- Near `alpha = 1` the gate stays closed on noise whose null standard
  deviation is 1.02-1.07; there are no trials above 7 sigma there.
- Correlated adjacent samples (lag-1 correlation 0.3-0.5, for example
  from smoothing upstream) are outside the model. Whitening leaves folded
  noise at 1.03-1.07 in the lowest band and up to 1.39 above it, with
  trials above 7 sigma; the same correlation in white noise gives
  1.25-1.42, so the excess is the correlation itself.
- `K = 11` octaves or fewer (for example `W = 10 s` at 1 ms) have no gate
  threshold, so the series is not whitened.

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
| `red_noise` | `"off"` | robust, additive gain: `"off"` or `"power_law"` (see "Red-noise whitening") |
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
  - `red_noise = "power_law"` whitens power-law red noise (see "Red-noise
    whitening"); without it:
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
