# Performance work: rules, what was tried, what not to retry

This page is the memory of Loki's optimisation cycles. Read it before
starting one. It records the contract every performance change must meet,
the engineering rules that came out of past cycles, the ideas that were
measured and rejected (with the number that rejected them), and the items
that were deferred with a reason. An idea listed under "do not retry" needs a
new argument or a new measurement before it is tried again, not a new
implementation.

Benchmark and validation scripts live in `bench/scripts/` (see its README for
the FFA and EP workloads and the comparison tools).

## Numerics contract

- Freeze golden runs with injected pulses before a cycle. The harness
  (`bench/scripts/golden_runs/`: `run_golden.sh` runs seeded FFA and EP
  searches on cpu and cuda, `compare_h5.py` compares two output trees object
  by object) overflows the EP world tree in two cases: a circular search,
  compared by invariants on CUDA, and a Taylor search with exact score ties at
  the trimming cutoff, compared bit for bit.
- A change that keeps the arithmetic (layout, fusion with identical
  operations, host work, memory model) **must stay bit-exact**, proven by a
  unit test.
- A change that moves floats (phases, FFTs, summation order) is acceptable
  when: the top-N candidates are identical; the Jaccard overlap at the
  production threshold is at least 99.9 %; matched scores agree within 1e-5
  relative (Fourier: within the CPU–GPU spread); an injected pulse's S/N moves
  by under 0.1 %.
- A change that moves chunk widths or parameter trials needs an injection
  study at 2^25 samples.
- CUDA FFA folds, scores, and candidate sets are bit-reproducible run to run
  (within-chunk candidate row order in `FFAFreqSweep` uses atomic slot
  claiming); so is the CUDA EP search, also when its tree overflows
  (`docs/architecture.md`).
- Kernel math, RNG streams and output formats never change as a side effect
  of a layout or API change.

## Engineering rules

- Portable gains only: work reduction and algorithmic or design fixes. No
  per-device tuning of block sizes, unrolls or carveouts.
- Prefer explicit kernel loops over abstraction unless a gain is measured.
  The CPU Chebyshev transform structs and the fused circular
  resolve-and-transform were reverted for this reason.
- Try a tiled loop that the compiler can vectorize before writing intrinsics.
  Intrinsics shared across kernels live in `lib/cpu/simd_utils.hpp`; those with
  one user stay next to it. Either way there is a feature guard and a portable
  fallback, and a test against a plain scalar version.
- When a kernel is refactored, time every scorer path and compare its register
  count, not only its output bits.
- GPU runs get one CPU core (`nthreads = 1`). Fix host bottlenecks by doing
  less work or removing synchronisations, not by adding host threads.
- Measure in `Release` only (`cmake --preset release`, `ctest --preset
  release`, `PYTHONPATH=src pytest -n auto tests/python`). Debug builds are
  far too slow for the test suites.
- CUDA and x86 SIMD checks run on the cluster, never on GitHub Actions.
- Every time budget needs a split: when the production bench reports one
  total, a 50 s host stage can hide behind a 0.4 s GPU sweep (see "Candidate
  clustering" below).

## Do not retry (measured, no gain, or rejected by design)

### EP planner and segment layout

| Idea | Why not |
|---|---|
| Sub-octave chunk splitting, cost-model driven | Each EP chunk pays a fixed FFA initialisation, threshold and tree setup, and `2 · max_drift · f` of frequency overlap at every boundary. Filling one chunk to `max_process_memory_gb` beats splitting octaves. Seed slices are a different lever: they split a chunk's tree, not its FFA, and add no overlap ("Seed slices of a run"). |
| Padding a non-power-of-two `nsamps` to a power-of-two segment count | Up to 2× FFA cost (2^23 + 1 samples became 2^24). Replaced by equal-length segments (`docs/segments.md`). |
| An uneven last EP segment (longer or shorter tail) | Breaks the equal-signal assumption the calibrated thresholds rest on. EP truncates to whole segments instead (fewer than 1 / `bseg_brute` of the series; S/N cost about half that). |
| Sharing one FFA plan between a trial chunk's geometry and its seed-slice forecast, or fusing their two branching simulations | The second simulation was 1.3 % of planning and an FFA plan takes 7 us to build. With the simulation over runs of cells ("Planning under a tight memory limit") both are 3 ms of an 84 ms plan. |
| Evaluating the planner's trial chunks in parallel | A trial's simulation takes about 0.1 ms (5 ms for a crackle search with very large leaf counts), and GPU jobs plan on one core. |
| Loading the plan cache once instead of two or three times per command, or building fewer FFA plans per chunk in the CUDA sweep | 2 ms per load, 7 us per plan. |

### EP on CUDA

| Idea | Result |
|---|---|
| Larger cuFFT batches | No gain |
| Shift-add coefficient table | DRAM-bound, no gain |
| Dual write of folds | No gain |
| Register accumulation in the ascend step | No gain |
| Thrust → CUB in the world tree | 13 ms, not worth the code |
| Batch size 2^17 | No gain |
| One-batch branch lookahead | No gain |
| FP64 removal alone | No gain |
| Ping-pong world tree | No gain |
| One warp per parent's children | No gain |
| Occupancy tuning | Rejected by the portability rule |
| Writing 3-D `folds_out` for non-direct batches | At production scale (2^25, jerk, 16 runs) all 2219 batches were direct and none non-direct |
| Several runs (reference segments) of a chunk at once on one GPU | The GPU idles 35-70 us per batch: 9-22 % of the prune window with the boxcars and 20-31 % with `use_boxcar_kadane` on real acceleration and overloading circular searches, 47-63 % in sweeps under 1 s (wtsp 1.2, 128 segments). Two runs at once, emulated by two sweeps with half the runs each, less the repeated FFA: 8-18 % shorter with twice the memory, but from 12 % shorter to 4 % longer at the same 16 GB, because plans already fill the limit and a second tree makes the chunks smaller. Three were mostly slower than two; on one CPU core 0-3 %. |
| Fusing two EP stages (one score for two segments) where the second branches by at most 1.01 and the first keeps at least 0.9 of the noise | A prototype (wtsp 1.2, 128 segments) changed the acceleration sweeps of two real fields by -4 to +4 %: such pairs hold 2-3 % of the leaves. Sweeps under 0.6 s gained 5-19 %, partly because fewer levels were archived, and an overflowing circular search 5-19 %. Without the limit on the noise, and with the thresholds solved again, 5-22 % (1.5 % in a wide jerk search), but 1.35 +- 0.66 points fewer pulsars at 256 bins with one threshold design. About 500-700 lines. |
| FP16 signal in the tree folds (V in FP32, one scale per tree) | Measured 2026-12-30 (RTX 6000 Ada, driver 550.54, CUDA 12.4; wtsp 1.2, 128 segments) with FP16 really stored on CUDA: sweeps 0-4 % slower, the fused kernel 2-13 %. No memory saved in 134 of 163 acceleration and jerk plans, because the tree folds share the FFA buffer; 15 % in circular ones, which got no fewer chunks. S/N in the tree moves by 1e-4 to 2e-4 (median) and 0.1-0.5 % of the survivors change. Recovery is the same (2080 against 2081 of 3360 weak pulsars). BF16 was not measured |
| Removing duplicate leaves before an overflowing tree is trimmed (also on the CPU) | None in jerk trees (4 dumps of 56,000-240,000 leaves). In an overflowing circular search 0-23 % of the leaves have the same parameters as another, about 8 % on average over 12 dumps. The tree is full with or without them, so this saves no time and only adds that much room |
| Keeping exactly the K best leaves of an overflowing tree (`overflow_keep_fraction = 1`, also 0.9) | With the pruning floor, 1 finds 4 of 280 and 1 of 240 more simulated weak pulsars next to a bright one in jerk searches than 0.5, and 0.9 finds 5 and 1, with 4-5 times more trims. On a real overflowing circular search (S/N 105) the sweep goes from 57 to 74 s at 0.9 and to 97 s at 1, with the same S/N of the pulsar |
| Accepting a leaf from a few boxcars around its parent's best one before scanning all of them | Measured 2026-12-30 (RTX 6000 Ada, driver 550.54, CUDA 12.4; wtsp 1.2, 128 segments, 16 runs) with an extra launch in which 63 % of the leaves take one window of 3 widths and 32 phases: at best 5.7 and 3.3 % of a wide-band sweep at 64 and 256 bins, 5.8 and 0 % in narrow bands. The prefix sums are needed either way. It also needs the parent's best window stored per leaf, and gives only a lower bound of the score, which the pruning floor, the trim and the late archive read. `use_boxcar_kadane` saves 26 % |
| Pruning with the plain boxcar score after the first overflow of the tree in the `boxcar_wlse_*` modes | Measured 2026-12-31 (RTX 6000 Ada, driver 550.54, CUDA 12.4; wtsp 1.2, 128 segments, 16 runs, 2^25 samples, a simulated pulsar of S/N 20-100): 1-7 % faster in jerk searches at 256 bins and S/N 30 or more, otherwise 2.6 % faster to 0.6 % slower. The plain score throughout is no faster (-2 to +8 %): the time goes into the number of leaves around the source, which the score does not change. The pruning floor does, and now runs in these modes too |
| Hoisting `PruneCUDAImpl` across chunks | Constructor 0.4–1.4 ms per chunk against 90–330 ms of pruning; it also depends on the chunk's grid and steps, so a hoist needs a re-initialise API |
| Clamping the late archive's score histogram to the level threshold | No use: the first pass already collected in all 527 histogram selections of two searches |
| Per-chunk CUDA batch ladder (halve only the batch of a chunk whose minimum width does not fit; the planner halves one batch cap for every chunk) | Plans that fit were unchanged, and a circular search that the global ladder took to batch 8 kept 51 of 54 chunks at their default batch. But a lowered chunk stops at the first batch at which its minimum width fits, so it is barely wider than the minimum: a full-band jerk search (2^26 samples, 1.5 GB) planned 191 chunks at batches 4096-32768 against 98 at 4096, and pruned in 37.6 s against 30.0 s (wall 46.1 against 35.8 s); a tighter circular plan had 531 chunks against 110 and planned in 1297 s against 297 s. Narrow chunks repeat the per-chunk setup and the `2 · max_drift · f` overlap. A fix needs the batch and the width chosen together from the search cost (deferred) |

### EP on CPU

| Idea | Result |
|---|---|
| Non-temporal survivor stores | No gain |
| Software prefetch | No gain |
| AVX-512 16-column transpose in `BoxcarScorer3D::score_group` | 1–4 % **slower** than 8×8 blocks on Zen 4 (nbins 64–256, bit-identical, repeatable). Removed. Intel AVX-512 was not measured. `simd_utils::transpose16x16` stays for the lane FFT. |
| Reusing the index vectors of the circular branch, resolve and transform steps between batches | Not worth it |
| Building each child leaf in a small array and copying it out | Branching up to 1.8 times slower |
| Threads inside one EP run | Rejected by design: one CPU per run gives the most parallelism. Workers are `min(nthreads, n_runs)`; use more runs or more jobs to fill a node |

### FFA

2^25 samples, wtsp 1.2; CPU searches with 8 threads on an EPYC 9654, CUDA on an
RTX 6000 Ada.

| Idea | Result |
|---|---|
| CPU: direct Fourier brute fold with the frequencies in the outer loop over blocks of segments | Brute fold 8-24 % slower at 64 bins and 29-44 % slower at 32 (133-200 Hz), no gain at 10-15 Hz. The planner picks segments of 32-64 samples with 1-5 frequencies, so the phasor tables (about 50 KB) already stay in cache |
| CPU: store the parents of the fused final level once (time domain) and split the shifted add at the wrap | 4 % at 64 bins, 1 % at 256 (acceleration search, 50 m/s^2 either way). The bound arithmetic is 71-78 % of that level, the second copy 4-5 % |
| CPU: expect gigabytes from the shared prefix sums of a cone band | They are only built below about 2^17 samples per thread (2 MiB scratch budget), so they never exceed about one budget per thread |
| CUDA: size the brute-fold tables once from the plan | All allocations inside a sweep take under 1 ms; the GPU is 97-99 % busy |
| CUDA: send an overflowed chunk straight to the scoring in ranges | No chunk overflowed in a frequency-only sweep with 97 million detections in 10 chunks |
| CUDA: pin the host arrays that receive the detections | All copies to the host take 34 ms of a 32.5 s sweep with 97 million detections; writing them is the cost |
| CUDA: coordinates of the final level of a jerk search from tables per row instead of stored ones | It works: 3.5-4.4 times faster at 64 bins, 1.6 at 256, a third or less of the memory, rows identical (2026-12-31, RTX 6000 Ada, `wtsp` 1.2). Not built, because jerk searches are the task of EP, not of the FFA |
| Finer low levels (`eta_ladder`) in time-domain FFA acceleration searches, with merges of four segments | Measured 2027-01-01, CUDA, 2^24 samples, 576 injections: 403 found instead of 368, but `eta = 0.4` instead of 0.5 on all levels also finds 403 and takes 0.5-0.6 s instead of 0.8-0.9 s per search (default 0.4 s) |
| Z-score preprocessing on the device | Measured 2027-01-01: 0.37 s on the host for 2^27 samples, while the robust method takes 2.0 s on the device. |
| A shift allowance per range of harmonics in the CPU's Fourier parent bound | Measured 2027-01-01: 4 % off an acceleration sweep at 256 bins, nothing at fewer bins. |
| CUDA frequency-only search with the brute fold and the first merges in one kernel (time domain) | Measured 2027-01-01, kernel time: -5 % at 64 bins, -2 % at 32, no clear gain at 256, +6 % at 1024. |
| CPU direct Fourier brute fold inside the first cone band | Measured 2027-01-01: at most 2-4 % of a sweep at 32-64 bins. |
| Smaller CPU fold buffers of a frequency-only search by not storing its final level | Measured 2027-01-01: no memory saved. |
| Reading 8 samples at once in the CUDA brute fold by phase bin | Measured 2027-01-01: 457 against 462 ms at 1024 bins. |
| A second CUDA time-domain fold, a block per segment in shared memory, at 256 bins | Measured 2027-01-01, 2^25 samples, 0.1-2 Hz: 1.05 s of kernel time against 1.43 s at 256 bins, but the search takes 12 s instead of 7.0 at 1024. Keeping both means two kernels chosen by the number of bins. |
| `loki refold` on CUDA | Measured 2027-01-01, 2^25 samples, 8 threads: 0.96 s for one target and 9 ms for each further one; the rest is loading and preprocessing the series. |
| Signals of `loki simulate` and `loki inject` on CUDA | Measured 2027-01-01, 2^25 samples, 8 threads: 0.64 s, of which 0.30 s is the noise, whose random stream is fixed. An injection is followed by a whole search. |
| CUDA: z-score preprocessing on the device | Measured 2027-01-01, 2^27 samples: 0.37 s on the host (8 threads); the robust method takes 2.0 s on the device |
| CPU: in the parent bound of Fourier searches, the allowance for shifts between grid points per range of widths instead of one for all | Measured 2027-01-01: 4 % at 256 bins, nothing at 64, for 40 more lines. At 256 bins the sums of the source profiles rule out 6 % of a sample with the single allowance and would rule out 90 % without any |
| CUDA: one thread per row of V in the totals of the parent bound | 2.5 -> 3.4 s of a 31 s search |
| CUDA: the measured unevenness of V in the parent bound instead of its largest value | No gain: V is nearly flat in real data |
| CUDA: parent bound that reads only E, with the mean taken off beforehand | At most 3 %, and a pass to write those rows costs more |
| CUDA: rotations of the parent bound from a table; all width ranges in one scan of a row | 2 % and 15 % slower in the bound |
| CUDA: sort the hits of a chunk before they are written | 175 -> 133 s without a cell cap (1.7e8 hits), nothing with the cap applied in the sweep |
| CUDA: twice the memory (32 instead of 16 GB) | No gain: the 32-bit score index limits the chunks |
| CUDA: merges of four segments that visit the accel rows in tiles | No gain |
| `eta` 0.55 with merges of four segments | Another 16-18 % faster and as many weak injections as 0.5 with merges of two, but the strongest real signals lose 3-4 % |
| Bin counts with small prime factors only, other accel lattices, harmonic decimation in the tree | No gain at equal recovery |

### Host FFT

| Idea | Result |
|---|---|
| pocketfft → ducc0 | Port worked (427/427 tests with `ducc0_0_42_0`) but measured 0.6× on 16384 × 16–64 rows and about 0.5× on repeated prime lengths on ARM. Reverted. Only an x86 benchmark (Zen 4 AVX-512 and AVX2) can reopen it, and only if a profile shows pocketfft as a measurable share of CPU time. If retried: never define `DUCC0_NO_LOWLEVEL_THREADING`; call `ducc0::resize_thread_pool(1)` once, outside OpenMP. |

### Red-noise whitening (`[preprocessing] red_noise`)

| Idea | Why not |
|---|---|
| Whole-series FFT PSD whitening as the primary path | Rejected by design: a transform of the whole series and about 2 GB of device memory at 2^27 samples. The time-domain power-law filter has no transform. |
| Small-FFT fallback (PSD of the block series, IIR times a 1023-tap FIR for the residual), climbed when the power-law fit misfits | Removed. Correlated adjacent samples (lag-1 0.3-0.5 in red noise) tripped its misfit trigger every time and it then left a lowest-band null of 1.6-2.7 and 406-888 FFA trials above 7 sigma, against 1.04-1.07 for the power-law filter on the same fit. A short-lag contrast to guard it alerts on 8 of 19 real 64 µs survey series and on all four 49 µs series tested, so the guard would block most real data. What it gave, and the power-law filter does not: narrow spectral humps and very bright slow pulsars (see `docs/preprocessing.md`). |
| Segmented power-law fit (100-300 s segments, blended IIR) | Fixed a synthetic drifting knee, but failed a 49 µs series with a 50-1000 Hz plateau and series with spectral humps. |
| Autoregressive (Burg) or rational fit of the spectrum | Its poles land on a bright pulsar's harmonics: it fits lines. |
| Block-rate conjugate-gradient gap inpainting | Condition number 4.5e2 / 4.6e3 / 3.7e4 for a 5 s gap at alpha 2 / 3 / 4, 41-51 iterations per gap; Jacobi preconditioning does nothing. Anchored linear fill of block means is enough. |
| Standardising with the block MAD sigma before whitening | At alpha 4 the null standard deviation is 1.40 against 1.02 with the first-difference sigma; a 2x sigma step loses 5-10 % of clean samples against under 0.5 %. |
| Re-estimating the baseline after whitening (as the zap path does) | Null standard deviation in 0.1-0.4 Hz of 1.20 at alpha 2 and 5.3 at alpha 3: a second baseline puts back up to a quarter of the raw red noise near `f ~ 1 / W`. The baseline stays frozen after the first pass; only sigma is re-estimated. |
| IIR cascade forced to unit gain at Nyquist | At least 18.5 % response error at `f_knee = 20 Hz`, `alpha = 0.5`, 244 Hz block rate. Free-gain six-biquad fit: 0.6 % worst case. |
| Three FP32 prefix sums for difference-of-boxcar scoring | Cancellation: up to 8.2 (serial) and 16.4 (warp) S/N error at 1024 bins. |
| Difference of quadratic B-splines as a second scorer | Dominated by a shifted single B-spline at half the passes. That scorer itself gains about 4 percentage points of detections at 1 % false-alarm rate only for steep red noise (alpha about 3) and nothing on real series (alpha 1.0-1.3); parked. |
| Parallel (tree) prefix sums for the block running means on the GPU | Rejected by design (not tried): it changes the default path's bits, since the CPU sums in order. The one-thread kernels cost about 16 ms at 2^27. |
| Chunked IIR with a warm-up overlap instead of the exact scan | Approximate, and the poles sit near 1: about 30k blocks of warm-up at `W = 100 s`. The exact chunked scan costs twice the IIR arithmetic and no approximation. |
| Per-region empirical calibration of the folded-score variance for EP | Not needed: whitened EP keeps survivors per level within 2 % of white noise at the peak levels, with no ring overloads. |

## Kept after measurement

- `BranchOffsetOutIter` (CUDA): an end-to-end A/B is below noise (2^25 jerk
  sweep 0.37–0.38 s), but by count it removes two device-to-host copies per
  branch call, about 9–13 ms (2–3 %) of the sweep.
- Pre-sized CUDA brute-fold tables: the tables grew lazily inside the chunk
  loop (a `cudaMalloc`, an implicit sync, and thrust holding old plus new
  storage). `ep_cuda_brute_table_sizes` is now the single source for the
  memory model and the allocation.

- Compressed per-run tables in result files: on an EP acceleration search
  of 2^24 samples (8 chunks of 32 runs, CUDA), `level_stats` (one row per
  pruning level, mostly small integers) was 2.9 MB of a 5.4 MB result, and
  the HDF5 headers of about 2,100 small objects another 1.2 MB. Deflate with
  byte shuffle shrinks `level_stats` and `snail_scheme` about sevenfold. A
  compressed dataset needs a chunk index, which in the oldest HDF5 file
  format cost more metadata than compression saved; written in the 1.10
  format (one chunk, no index B-tree) the result is 2.3 MB (-58 %), and the
  `--no-candidates` file 26.2 instead of 29.1 MB. Writing the 512 tables
  costs about 66 ms more (104 to 170 ms); the search took 34 s. Values are
  identical.
- Baseline floor for standalone `loki refold` (no search configuration):
  the default 1 s baseline window subtracted most of a slow, wide pulse.
  A 0.25 Hz pulse with duty cycle 0.3 (2^16 samples of 4 ms) refolded at
  S/N 11.7 against 35.1 without preprocessing; with the window raised to 10
  periods of the lowest `--f`, as the searches raise it, S/N 28.7.
- One meaning of `eta` for every FFA search: the grid step bounds the phase
  drift from the segment centre, so `eta = 1` samples harmonic `nbins / 2`
  at its Nyquist rate. Frequency-only searches measured it from the segment
  start, which gave them a grid twice as dense at the same `eta`. Only the
  step changed: the frequency-only merge keeps its tail-anchored shifts (a
  constant phase common to both children costs no S/N), and the new `eta`
  equals the old `2 * eta` bit for bit (grids at 3 lengths including
  non-dyadic ones, both fold domains; golden FFA runs identical apart from
  the `eta` attributes on CPU and CUDA). At the default `eta = 1` a
  frequency-only search now has half the trials and keeps less S/N for
  narrow pulses (noise-free, nbins 64, 2^23 samples: S/N² kept 0.45 / 0.65 /
  0.94 → 0.29 / 0.45 / 0.78 at duty cycle 0.01 / 0.02 / 0.05; golden run
  best S/N 29.1 → 28.2). `eta = 0.5` reproduces the old default.
- Finer lower FFA levels in Fourier acceleration searches (default,
  `[search] eta_ladder`, `FFASearchConfig::with_eta_schedule`): the top three
  levels keep `eta`, the levels below are 2^(-1/2) finer each down to
  `eta / 4`. Each merge snaps to its level's grid and the phase errors add
  over the levels; the lower levels are cheap, so a finer grid there buys
  S/N without touching the final grid (same trials, same threshold).
  Measured on 2^23–2^25 samples of 64 µs, 50–150 Hz, ±300 m/s², nbins 64,
  RTX 6000 Ada:
  - full `FFAFreqSweep`, 24 injected pulsars (S/N 25, duty 0.03): mean S/N
    19.7 → 23.1 (2^23), 19.2 → 22.5 (2^25), for +6 % GPU time at 2^25 (78
    chunks either way, two runs each); on the CPU (8 threads) +14 % at 2^23
    (13.0 → 14.8 s) and none measurable at 2^25 (842 → 838 s, one run
    each); nbins 32 14.8 → 17.4, nbins 96 22.0 → 24.0, ±40 m/s² 19.9 →
    23.2;
  - S/N kept against an exact proper-time fold at the truth (noise-free,
    2^21–2^22 samples, ±60–150 m/s²): uniform 0.79 / 0.78, ladder 0.87 /
    0.85 at duty 0.03 (2^21 / 2^22); at duty 0.01 (2^21) 0.69 → 0.80;
  - issue #9 (one bright pulsar per range; `snr_min` 5 at ±40 and 10 at
    ±300 m/s²): on a uniform grid the pulsar (S/N about 750–790) leaks into
    a true alias at 2 % of its S/N; with the ladder the strongest unrelated
    cluster is 0.7–1.4 % and not an alias, and unrelated clusters drop from
    885–1060 to 32–239. Period-only searches (no ladder) keep the 2 % alias;
  - noise: the null maximum is unchanged (paired −0.002 ± 0.013), and the
    detection probability of narrow pulses (duty 0.02) at a 5 % false alarm
    is 0.22 / 0.43 / 0.67 → 0.48 / 0.70 / 0.89 at injected S/N 6 / 7 / 8;
  - noise-free swept truths (acceleration up to ±270 m/s², nbins 32–128):
    the full ladder below gives the S/N of uniform `eta / 2` at every duty
    cycle.
  Not kept: the ladder from the level below the top gains a little more
  (S/N 24.1 at 2^25) but makes the levels that set the chunk memory finer:
  588 chunks with 58 % overlap, 2.6× the GPU time, and no minimum chunk at a
  16 GB budget. Gentler floors (`eta / 2`, `eta / 2^(1/2)`) cost as much and
  gain less. Uniform `eta / 2` costs 7–10× for the same S/N. The time-domain
  fold gains ≤ 0.03 in S/N² (its loss is the shifts rounded to whole bins),
  and frequency-only searches spend the same on every level, so both keep a
  uniform `eta`; Fourier EP uses its own two-step ladder below the EP FFA top
  (see "EP FFA tolerance ladder" below).
  Reaching `eta / 4` two levels sooner (`[1, 1, 0.555, 2^(-3/2), 1/4]`,
  same peak memory) gains +2–5 % S/N² for +6 % time and nothing at
  nbins 96. Least-squares interpolation of the final grid from 3 nodes,
  read out at the true parameters (an upper bound), adds 0.00–0.03 to the
  S/N kept on the ladder, against 0.03–0.04 when the ladder starts one
  level below the top: not worth a denser final readout. Finer lower levels
  on the frequency axis only (acceleration keeping the default) cost +16–39
  % GPU time at 2^25 for +0.2–0.6 S/N, no better than starting the ladder
  one level higher on both axes. Explicit longer brute segments gain
  nothing with the ladder (2^23: S/N 22.9–23.1 against 23.05 for the
  automatic 32–128 samples, up to 2.4× the time); without it, 16384-sample
  segments give +1.3 S/N for +40 % time.
  Result files record the schedule in `eta_schedule` (`{1}` = uniform).
- **CUDA brute fold by phase bin** (2027-01-01, shared RTX 6000 Ada): one
  thread adds the samples of one phase bin in index order, found in a table of
  the first sample of every bin. The order is fixed, so repeated runs are
  bit-identical (float atomics, used before 2026-12, moved S/N by up to 2e-5).
  Until now one thread per frequency walked a whole segment, which was 90-98 %
  of the GPU time of searches of slow pulsars. Searches of 2^25 samples at
  0.1-2 Hz with `wtsp` 1.2 in the time domain: 0.27 -> 0.22 s at 64 bins,
  0.79 -> 0.37 at 256, 3.65 -> 0.89 at 1024; in the Fourier domain 1.30, 2.15
  and 4.17 times faster; unchanged at 20-480 Hz, same bits. `BruteFold` folds
  few long segments in parts, summed in a fixed order.
- **CPU slow pulsars, frequency-only, time domain** (2027-01-01): base segments
  too long for a cone band are folded first and the bands start from that
  level. 1.3-2.3 times faster from 256 bins (2^25 samples, 0.1-0.5 Hz: 0.287
  -> 0.174 s at 256, 2.10 -> 0.91 at 1024). `FFA::execute` uses the bands in
  the Fourier domain too, 2.2-2.6 times faster.
- **CPU EP sweeps** (2027-01-01, 2^22 samples, 8 threads, `wtsp` 1.2, 16 runs):
  every run goes straight into the result file, not through a file per run and
  per chunk: 6.6 -> 3.5 s for 6 chunks on a network file system. The folds of
  the first workers' trees lie in the idle internal FFA buffer: peak 1.08 ->
  0.84 GB (jerk, 64 bins), 1.85 -> 1.44 GB (256 bins). Passing folds go
  straight into the tree with `[ep.rfi]` too: 1.60 -> 1.37 s of pruning at 64
  bins, 4.42 -> 3.93 s at 256.
- **CUDA Fourier EP kernel with the mixed-radix FFT of the FFA** (2027-01-01,
  shared RTX 6000 Ada): 0.67-0.99 of the kernel time in jerk searches of 2^24
  samples (48-256 bins); with Kadane 0.59 at 144 bins, 0.95 at 256. A
  micro-benchmark of 4000 leaves at 64 bins takes 1.15 times longer.
- **Means out of the chirp transforms**: largest relative S/N error at 23 bins
  5.5e-5 -> 1.7e-6, at 221, 365 and 1009 bins up to 2.1e-5 -> 7e-7.

- The bound that skips final CPU FFA tiles is a true upper bound. With the
  last two levels fused, a tile is merged and scored only if a bound from its
  two parents reaches the threshold. The earlier bound took the variance as
  uniform across a profile and lost pulses in bins of low variance (N = 4:
  bound 8.66 for a score of 9.84). It now takes each variance factor at the
  corner of the tile's variance range that is worst for the sign of its sum,
  and applies to `boxcar_glrt` only. On 2^20 samples of white noise with one
  pulsar, 80-160 Hz, `|a| <= 400 m/s^2`, 64 bins, one core of an EPYC 9654,
  the detections are the same and fewer of the 1.43 M final profiles are
  scored: 0.23 M against 0.39 M in the Fourier domain (0.74 s against 0.80
  s), 128 against 33,000 in the time domain (0.30 s in both).
  `std::max({a, b, c})` instead of two pairwise calls in the innermost loop
  cost 25%.
- Late archive of a CUDA EP run, replayed on the device: the replay kept its
  frontier on the host and copied all leaves and folds both ways at every
  level, and the recording and the replay allocated their device buffers per
  level. The frontier now stays in two device buffers that take turns (at most
  4096 rows; longer replays, or a device without room, pass through the same
  buffers in batches), and all buffers are kept from run to run. The host still
  picks the winner of each parent, so ties resolve as before and results are
  bit-identical. RTX 6000 Ada, EPYC 9654, driver 550.54, CUDA 12.4, 16 runs of
  128 segments, one chunk, `late_archive_top_k = 64`: sweep 0.85 to 0.57 s
  (2^25 samples, jerk, 64 bins; 0.43 s without the archive) and 0.99 to 0.46 s
  (2^24, acceleration, 256 bins; 0.30 s without). Reusing the buffers alone
  gave 0.74 and 0.89 s. Device allocations fell from about 5000 to 110, and
  host copies from 2.0 and 6.0 GB to 0.2 and 0.3 GB. At 1024 bins the archive
  adds 65 MB to the peak instead of 86 MB. The memory model counts these
  buffers (docs/memory.md).
- Planning under a tight memory limit: a sweep that has to be replanned to fit
  evaluates thousands of trial chunks, and 98 % of that time was the branching
  simulation of each trial, cell by cell over up to 128,000 frequency cells and
  127 stages. Building the FFA plan took 0.02 %. A branching factor is a
  non-decreasing step function of frequency, so the simulation now follows runs
  of cells that branch alike and searches only for the steps. Leaf counts are
  integers with exact sums; a stage whose sums are too large to be exact is
  added cell by cell, and a factor within rounding of its next step sends the
  forecast back to the cell-by-cell simulation, so plans are identical to the
  last bit. EPYC 9654, one thread, the whole `--plan-only` command: an
  acceleration search of 85.5M samples at 5-300 Hz under 16 GB (147 chunks)
  1105 to 5.6 s; a jerk search under 8 GB 10.2 to 0.66 s; a crackle search
  under 3 GB (945 chunks, up to 22 seed slices) 254 to 7.0 s. A plan that fits
  at once is unchanged (0.42 s).
- Prefix sums of the CPU brute fold in one layout: the bottom band of a
  frequency-only search built them per segment, zero-filled, and copied them
  into groups of four, but read only one of the two. Built once in the layout
  that is read, they take 16 instead of 32 bytes per sample and about half the
  time. The older fused fold, which time-domain searches of slow pulsars use
  (segments too long for a cone band, below about 0.8 Hz at 64 us and 64 bins),
  now folds four segments at a time and is 1.7-2 times faster. The brute fold
  no longer clears its output first. 2^25 samples, wtsp 1.2, 8 threads, EPYC
  9654: brute fold 1.15 to 1.00 s (Fourier, 64 bins), 0.70 to 0.63 s (time,
  64), 2.72 to 2.63 s (Fourier, 256), 1.44 to 1.31 s (time, 256); the whole
  search is 1-4 % faster, about the size of the noise between two links of one
  program, and acceleration searches are unchanged. Bit-identical.
- Timers and work counts on CUDA: the timers of the FFA sweep are host time.
  "ffa" is queueing the GPU's work and waiting for it (folds, merges and
  scores together), "io" is copying and writing candidates. They add up to the
  wall time (33.9 of 33.9 s for an acceleration search of 99 chunks, where
  6.8 s was reported before). The brute fold and the scores have no time of
  their own, because timing a queued kernel needs a synchronisation; for the
  same reason EP on CUDA reports no time per step. One formula gives the GFLOP
  number of an EP run on both backends. CUDA numbers from before this change
  are higher (89.2 against 65.5 at 64 bins) and must not be compared with new
  ones. The progress bars use counts the host already has and cost nothing
  measurable (16-run EP search, medians of 12: 568 against 567-576 ms at 64
  bins, 459 against 455-461 ms at 256; scatter 4-11 ms).
- The input series counts once in the plan of a CPU FFA sweep. It was part of
  the modelled memory and also taken off the limit, so a search of 2^27 samples
  gave away 1 GB. Only plans that the limit binds change, to fewer and wider
  chunks. Of 48 acceleration searches (2^25 samples, 24 pulsars, 0.8 to 1.25
  times the pulsar's frequency, 100 m/s^2 either way, time and Fourier, wtsp
  1.2), 5 move at 8 GB and 19 at 4 GB (3430 to 2576 chunks in all 48); the two
  largest, near 160 Hz at 4 GB, take 283 instead of 419 s (time) and 514
  instead of 673 s (Fourier), 8 threads. S/N of injected pulsars in the
  searches that move: -0.06 +- 0.08 (these 24), -0.04 +- 0.03 (153 more, of
  other pulsars; mean S/N 9.5, median change 0; single pulsars move by -1.2
  to +1.4 with the trial grid). The sweep times were taken with other jobs on
  other cores. The peak memory of six searches at their
  limit (2^25 and 2^27 samples) is at most 0.02 GB above the plan and at least
  0.5 GB below the limit.
- **One branching kernel for all leaf bases** (2026-12, CPU; EPYC 9654, 1 thread,
  1024 leaves, 64 bins, 31 levels; bit-identical): `lib/cpu/branch_leaves.hpp`
  replaced seven copies. The branch step takes 0.222, 0.333 and 0.364 ms instead of
  0.246, 0.391 and 0.420 ms for 2, 3 and 4 Taylor parameters, 0.492 instead of
  0.598 ms for circular orbits, and 0.260, 0.370 and 0.426 ms instead of 0.294,
  0.418 and 0.512 ms in the Chebyshev basis. Whole searches take as long as before.
  It computes all steps of a leaf before it stores any; storing them one by one
  was slower.

## Deferred, with the reason

| Item | Why deferred |
|---|---|
| Device-driven GPU batches (persistent kernel or CUDA graphs) | Large change for 0.2–0.3 s of a 1.5 s prune window; the whole GPU sweep is 0.38 s at 2^25 |
| CUDA seed index list in the memory model (4 B per FFA coordinate, allocated by sliced or masked runs; counted only with RFI control) | About 100 kB per chunk at 25k coordinates, inside the 0.5 GiB unmodelled reserve. Counting it moves chunk edges wherever the limit binds (2026-11-26, 8 CUDA configs: identical at 30 GB; at 4 GB 8 and 11 of 27 chunks of two wide searches moved, edges by up to 3.7 Hz). Add it with the next memory-model version bump. |
| S/N lost to grid snapping in the FFA tree (issue #9, issue #39, "long brute segments bias accelerated signals by about 2.5 bins") | Measured and reduced for Fourier acceleration FFA searches and Fourier multi-parameter EP searches (see EP FFA tolerance ladder below, with residual retention and grid-free DTS `P_d` measurements for issue #39). Open: period-only searches (a bright pulsar still leaks 2 % into an alias); the 2.5-bin figure has no recorded reproduction. |
| CUDA: E and V of the stored FFA folds in half precision | Measured 2026-12-31 (RTX 6000 Ada, driver 550.54, CUDA 12.4; wtsp 1.2) with copies of the kernels that store FP16. The merges of acceleration searches are limited by the memory (670 GB/s of stored folds, measured peak 820) and take half the time. Upper limits: 23-31 % of the sweep in acceleration searches at 64 and 256 bins or in wide bands with `region_growth_factor = 2.0`, 12-17 % in wide bands with 1.5, 10-14 % in frequency-only searches, 7-14 % in jerk searches, 10-11 % at 1024 bins. The halved memory gives at most 5.5 % from a limit of 4 GB on. Reading only the last stored level in FP16 already moves the S/N by 3e-5 to 1.3e-4 (median), above the 1e-5 of the numerics contract. That is what rounding to 11 bits predicts for one level (3e-5); all levels in FP16 would give about 1e-4. With the parent bound at every bin count, jerk rows resolved from tables and the first levels fused (prototypes), halving the time of all merges saves 11-23 %. Closed: the error is above the contract |
| CUDA: three final FFA levels merged on chip instead of two | Upper limit measured 2026-12-31 (same machine; wtsp 1.2): the merge it removes takes 6-16 % of an acceleration sweep in the Fourier domain and 25 % in the time domain (64 bins), before the parent bound reads twice as many rows. The stored folds shrink about four times, but a chunk where the bound does not pay would need the larger buffer again. Memory limits above 4 GB cost at most 5.5 %. Not built. Measured before acceleration searches merged four segments at once, which store fewer levels |

## Measured production profile (2026-11, L40, 2^25 samples, jerk, 16 runs)

| Stage | `main` (`b6ca7ef`) | `ep_pipeline` with the fix (`fdbb20e`) |
|---|---|---|
| GPU EP sweep | 0.37 s | 0.38 s |
| Candidate post-processing (14,685 detections, 197 clusters) | about 50.7 s | 2.21 s |
| Whole run (`loki search ep`, `ep_production_cuda.toml`) | 51.1 s | 3.2 s |

Measured 2026-11-09 on an L40 node (AMD host, `nthreads = 1`), CLI
pair from `bench/scripts/ep/ep_production_cuda.py`'s docstring. The
candidate stage is the `Candidate postprocessing complete in ... s` log
line; before the fix it is the wall time less the sweep. Detections,
clusters and candidates are bit-identical between the two builds. The
candidate stage is still about 70 % of the run; clustering steps that move
floats (a 2-D index, closed-form roots) are the next option if that
matters. On 4965 trials of one source the clustering went from 1.40 s to 0.043 s on an
M-series laptop, bit-identical.

`ep_production_cuda.py` reports the split (`sweep_s`, `post_sweep_s`) and
runs the candidate stage with the CLI's default `[candidates]`. It feeds
raw samples where the CLI preprocesses (robust normalisation), so its
detection counts differ from the CLI's (15,142 detections, 225 clusters;
candidate stage 2.29 s of a 2.8 s run); the best leaf has the same
parameters (score 11.51 against the CLI's 11.48).

### Candidate clustering

Clustering is host work after the search. With one bright source seen in
14,685 trials, the frequency-window prefilter of the transitive clusterer
selects nearly every node, and every pair not yet in one component ran the
full phase-span computation: a recursive root finder with a heap allocation
at every recursion level and a 64-step bisection per sign change. The fix
(bit-exact, see `lib/search/candidates.cpp`): fixed-size stack storage for
the polynomials, and a lower bound on the span from the endpoint values that
rejects most pairs before any root is found. The lower bound never changes a
link decision. `tests/cpp/api/candidates_t.cpp` checks the result against
the full pairwise graph. The bit-identity to the previous implementation
was verified by fingerprint when the fix was made; that pattern is platform-
specific (it differs on a no-FMA clang build), so it is not asserted in CI.

Harmonic flagging (`CandidateClusterer::flag_harmonic_families`) keeps the
roots in a frequency-ordered index and looks up, for each representative and
each reduced ratio `p/q` (simplest first), only the roots whose frequency
can pass: the Doppler window, or the track window from Markov's inequality (a
degree-n phase polynomial with p(0) = 0 spans at least |p'(0)| / n^2), so
the phase-track span is computed for few pairs. Measured 2026-11-14 on
synthetic unrelated representatives over 5-720 Hz (T = 5000 s, orders up to
16, CPU): the pairwise loop over every root and every q took 10.5 s for 10^4
(6.2 s with the span's early rejection, 3.9 s with the Markov bound before
it); the index takes 0.19 s for 10^4 and 4.2 s for 10^5, with the same
flags.

Publishing on one core, measured 2026-12-29 (EPYC 9654; files from an RTX 6000
Ada, driver 550.54, CUDA 12.4). `loki publish` no longer reduces runs that the
search already reduced with the same options, when its own cell cap drops
nothing: the second pass compared every pair and absorbed none. It sorts in
memory within a quarter of `memory_gb`, and otherwise merges sorted files of
that size. A reduced file with 57,259 leaves went from 3.30 to 0.56 s; a
24-leaf file from 0.24 to 0.19 s on a network file system and unchanged on a
local one. Reading and sorting 4.9 million trials went from 25.5 to 1.95 s.
Other jobs ran on other cores meanwhile.

The dominance test asks how many samples a boxcar must hold, and stops at the
first width that holds them or that would need more than all of them: 1.64 to
0.32 us per pair of noise trials, with the same decision on 32 million random
and near-threshold pairs. A search with 1.7 million final leaves went from 27.7
to 21.4 s. Vectorizing the evaluation of the samples gained nothing (316 against
327 ns per pair): the sort and the width loop were the cost.

Transitive grouping builds its graph once all tracks are known (2026-12-30, EPYC
9654, one core; lists of an S/N 80 pulsar from an RTX 6000 Ada). The phase
difference of a linked pair spans at most the link limit, so the phases that the
two tracks gain from the start of the observation to any later time differ by no
more. In cells of that phase at six times, the neighbors of a track are in its
own cell or an adjacent one, for every search order. Without a cell cap, 150,000
acceleration trials went from 339 to 0.33 s, 100,000 jerk trials from 384 to
0.42 s and 200,000 crackle trials from 1452 to 2.2 s, with the same clusters;
4.9 million acceleration trials take 22 s. Ordinary lists take as long as before.
Cells of frequency and its first derivative stay quadratic from jerk up: 77 s
against 1.2 s for 200,000 trials. The charge per distinct track went from 3,968
to 1,680 bytes (measured peak 1,136).

Harmonic parents are looked up by the phase a track gains over the observation.
It differs by no more than the phase limit, whatever the shape of the tracks: a
window in frequency had to be 36 times wider and missed harmonics on more than
25 orbits per observation. The flags of 33,406 clusters around one bright source
take 0.6 s with the grouping, before 11.5 s, and are the same.

Circular candidates are compared along their orbits, not along the fifth-order
polynomial of their derivatives. A simulated S/N 60 pulsar with an orbit of 0.36
of the observation goes from 91 clusters to 1, two such pulsars from 154 to 2.
With an orbit of 1 to 2 observations the gain is small (5,685 to 5,280
clusters in a real search): the remaining trials follow the pulse for part of the orbit only.
Taking the phase difference modulo one turn in the dominance test explains only
3 % of them. Grouping 2.5 million circular trials takes 51 instead of 44 s, and
the per-run reduction of that search 0.37-0.48 instead of 0.14 s.

### Per-run reduction of EP final leaves

A bright source, or interference, leaves a large EP search with millions
of final leaves above `snr_min`, nearly all of them responses to one pulse.
Before the reduction every leaf was written to the spool, read back, sorted
and grouped, and the run groups were copied into the result, so the
candidate stage could write as much as the search. The reduction
(`docs/candidates.md`, "Keeping the strongest trials per frequency cell")
keeps the strongest leaves of each frequency cell of each run, absorbs
leaves a stronger leaf of the run explains, and runs as each run is written.
Measured 2026-11-12 on an L40 node (`--threads 4`, CUDA):

| Search | Final leaves | Before | After |
|---|---|---|---|
| Circular orbit, bright pulsar, 2^26 samples, 32 runs | 83.5 M | 10 GB spool; candidate stage killed after more than 10 min (reading and sorting 15 of 32 runs took 393 s) | 1.5 MB spool and result; candidate stage 0.26 s; whole run 67 s; peak RSS 1.13 GB |
| Acceleration, 2^27 samples, 128 runs (publish only) | 0.73 M above `snr_min` | did not finish in 30 min | 1.3 s, 0.10 GB, 6,823 detections |
| Jerk, 2^26 samples, 224 runs (publish only) | 0.15 M above `snr_min` | | 0.4 s, 2,874 detections |

Every known pulsar in these observations kept its best S/N and every run
that detected it; the reduction with `max_per_cell = 0` is bit-identical
to the unreduced product, and a search that reduces as it writes gives the
same product as reducing its full spool at publication (CPU, exact).

`loki publish` runs the same candidate stage as the search. Measured
2026-11-14 on an L40 node (bright pulsar, acceleration, 2^23 samples,
32 runs, CUDA, 0.34 M final leaves, 0.30 M above `snr_min`): publishing the
full `--no-candidates` file (26 MB, written by a 2.2 s search) took 0.18 s
with the EP defaults, the 112 candidates of the search that reduced as it
wrote. With `max_per_cell = 0` it took 79 s at `memory_gb = 4` against
65 s for the same stage inside the search (465 candidates both ways), and
both fail at `memory_gb = 1`. The cost is in grouping every leaf, not in
publishing a spool.

A Taylor search without candidates (`--no-candidates`) now reduces its runs
as the search with candidates does (`max_per_cell = 0` keeps every leaf).
Measured 2026-11-25 on an L40 node (injected accelerated pulse,
acceleration, 2^24 samples, 16 runs in 2 chunks, CUDA): 9.77 M final leaves
became 1,202; the raw result went from 743 MB to 495 kB and the run from
6.8 to 3.8 s (search 5.7 to 3.2 s, the time spent writing leaves). `loki
publish` of the reduced raw result took 0.2 s and gave the product of the
search with candidates: the same 490 candidates and 1,202 detections, with
scores within the CUDA run-to-run jitter (at most 8e-7 relative, against
1e-6 between two searches with candidates). Publishing the full 743 MB raw
result at the default `memory_gb = 1` failed after 124 s (the transitive
track index exceeded the host memory budget).

A CPU search reduces one run at a time (its workers take turns), so one
`memory_gb` covers them all. Measured 2026-11-25 on an L40 node (CPU,
4 threads, 8 runs, bright accelerated pulse, 0.17 M final leaves): 3.22,
2.84 and 3.25 s against 3.23, 3.24 and 3.26 s without the turn-taking. A
bound for heavier runs: reducing costs at most 0.63 us per leaf (19.3 M
leaves above `snr_min` read and reduced in 12.1 s by `loki publish`), while
CPU pruning spends about 30 us of thread time per final leaf (1.3 s x 4
threads for those 0.17 M), so a serialised reduction is a few percent of a
run's work at most.

Measured and rejected: pooling every run's leaves into the same frequency
cells (as first proposed). The strongest runs of a source fill its cell, so
its detections in weaker runs are dropped: with 32 leaves per cell, sources
lost many of the runs that detected them (for example 21 to 12, and
16 to 7), although every best S/N survived. Cells are per run.

### Region growth factor (`region_growth_factor`)

The planners split the period range into regions whose period grows by
`region_growth_factor`; nbins and eta grow with the period, so the grid's
phase tolerance, `eta / nbins` turns at f_max, is the same in every region
(the duty-cycle resolution of the search, written as `phase_tolerance`). The
factor only sets how far a region's bins widen in time from its fast end to
its slow end. Full-band jerk search (10-720 Hz, 2^26 samples, nbins 16,
eta 1, 32 runs, CUDA), 28 injected jerk pulsars per series:

| Factor | Regions | S/N vs 2.0, duty 1/16 (48 below 600 Hz) | Search | Plan CUDA / CPU |
|---|---|---|---|---|
| 2.0 | 7 | - | 5.6 s | 18 s / 313 s |
| 1.5 | 11 | +2.5 +- 1.9 % | 8.3 s | 26 s / 452 s |
| 1.2 | 24 | +4.2 +- 1.8 % | 11.7 s | 56 s / 1080 s |

A single source's S/N moves by about 12 % (rms) between factors, even
where nbins is the same: the chunk extent changes the seed grid and the
thresholds. Pulses narrower than the phase tolerance are lost at every
factor (a 0.25 ms pulse below 100 Hz); lower eta, or split the band into
searches with their own nbins, to search narrower duty cycles. Default 1.5.

FFA acceleration sweep (2^25 samples, 50–150 Hz, ±300 m/s², nbins 64,
finer lower levels, 40 GB, RTX 6000 Ada, 24 injected pulsars at S/N 25,
duty 0.03): mean S/N 22.17 / 22.50 / 22.44 and GPU wall 97 / 86 / 49 s
at factor 1.25 / 1.5 / 2.0. The factor sets the time resolution across a
region, not the duty-cycle resolution, and stays a user setting.

### Red-noise whitening runtime (`[preprocessing] red_noise = "power_law"`)

Measured 2026-12-13 on an RTX 6000 Ada node (driver 550.54, AMD EPYC 9654),
synthetic red noise (`f_knee = 2 Hz`, `alpha = 2`) at 49.152 µs, `W = 20 s`,
CLI wall time, median of 5 (CUDA, 1 host thread) or 3 (CPU, 8 threads)
runs. FFA: 0.5-500 Hz, `nbins = 32` (a cheap sweep, so the largest share).
EP: 10-100 Hz, acceleration ±5 m/s², 8 runs, `min_pd = 0.7`.

| Backend | Series | Search | Off | On | Added |
|---|---|---|---|---|---|
| CUDA | 2^27 | FFA | 4.11 s | 4.36 s | +6.2 % |
| CUDA | 2^27 | EP | 15.20 s | 15.29 s | +0.6 % |
| CUDA | 2^24 | FFA / EP | 1.58 / 3.87 s | 1.58 / 3.91 s | +0.1 / +0.8 % |
| CPU | 2^27 | FFA | 21.13 s | 23.03 s | +9.0 % |
| CPU | 2^24 | FFA | 3.37 s | 3.57 s | +5.8 % |
| CPU | 2^24 | EP | 6.80 s | 7.02 s | +3.3 % |

The default path (`"off"`) runs in the same time as at the commit before
these two fixes (within the run-to-run spread). Preprocessing alone at 2^27 on CUDA: 312 ms off, 644-650 ms on; on
the CPU (8 threads) at 2^24: 159 ms off, 406 ms on, and 873 / 2274 ms on
one thread. Two fixes, both bit-identical:

- The CUDA octave kernel skips the three weight divisions and the square
  root when all three samples of a second difference are valid (the
  weights are then exactly 1, so the denominator is `sqrt(6)`). FP64
  division is slow on this GPU class: the kernel had taken 234 ms of the
  756 ms preprocessing at 2^27, which is now 644-650 ms.
- The CPU whitening steps (first-pass medians and clip, octave statistics,
  low-pass subtraction) ran on one thread whatever `nthreads` was: +12 s
  at 2^27 on 8 threads. They now run over the blocks in parallel, and the
  octave median is an exact parallel selection (a 16-bit key histogram,
  then `nth_element` on the one bucket that holds the middle rank). The
  results are the same for every thread count.

The 12-section IIR on the block means, then on the host, has since moved
to the device as a chunked scan (next section).

### Device-resident robust preprocessing (CUDA)

The CUDA backend uploads the series once and keeps every block array on the
device; the block steps run as kernels with the host's operation order, and
the low-pass IIR runs as a chunked scan (`docs/preprocessing.md`). Measured
2026-12-14 on an RTX 6000 Ada node (driver 550.54, AMD EPYC 9654), against
the commit before (both CLIs built with the release preset), the same
inputs and configs as the table above, interleaved runs:

| Measure | Before | After |
|---|---|---|
| `io.preprocess`, CUDA, off, 2^23 / 2^24 / 2^27 samples (median of 9, upload and result download included) | 43 / 60 / 323 ms | 44 / 59 / 269 ms |
| same, on | 65 / 102 / 631 ms | 58 / 80 / 451 ms |
| Device-to-host copies during preprocessing passes, CLI FFA 2^27, off | 55 copies, 29.4 MB | 80 scalars, 1 KB (+ ~400 KB final report) |
| same, on | 115 copies, 102.9 MB | 123 scalars, 1 KB (+ ~400 KB final report) |
| Peak device memory of `io.preprocess` above the context, 2^27 off / on | 1160 / 1168 MiB | 1186 / 1282 MiB |

CLI wall times (CUDA FFA and EP at 2^24 and 2^27, CPU 8 threads FFA and EP
at 2^24, CPU 1 thread FFA at 2^24 on) are unchanged within the run-to-run
spread (9 repeats on CUDA; FFA at 2^27 on 4.24 to 4.05 s); search
outputs are identical with `"off"`, and identical with
`"on"` apart from float-level per-level pruning statistics of EP. On the
CPU the scan does twice the IIR arithmetic but runs over the chunks in
parallel; one thread is unchanged (2.3 s preprocessing at 2^24).

Thrust's sorts, selections and scans take their scratch from the
stream's memory pool (`cudaMallocAsync`): with plain `cudaMalloc` /
`cudaFree` every call synchronised the device, about 26 ms per call of
`io.preprocess` at 2^23, which made short series slower than before.

Two running means of the default path (sequential double prefix sums, so
the bits match the CPU's) run as one-thread kernels: about 16 ms of the
106 ms of kernel time at 2^27 off.

### Red-noise whitening: validation

Measured 2026-12-13 on the same node, CPU and CUDA (bit-identical
red-noise output). "Null" is the standard deviation of folded noise
relative to white noise (pass: mean 0.95-1.02 with its 2-sigma interval
inside 0.94-1.03).

| Test | Result |
|---|---|
| Gate table closure, white noise | 98.6-99.2 % kept closed at its 99 % point, up to `N = 2^27` and `N = 1e8` |
| White noise whitened (all geometries, 300-384 draws each) | 0 of 768 at 2^27; 0 in every cell elsewhere |
| White, 8-bit and 3 %-masked white input | 0 of 288 whitened |
| `alpha` near 1 (gate dead zone) | gate stays closed; folded noise 1.02-1.07 left unwhitened (whitening with the true model: 0.98-1.00); no trials above 7 sigma |
| Null, `alpha` 3-4, `W` 20 and 100 s, 48-96 draws | pass in every cell except `alpha = 4`, `f_knee = 2 Hz`, `W = 100 s` (1.02-1.05) |
| Ceiling comparison, 64 draws (`W` 20 and 100 s) | pass on white, `W = 20 s` `alpha = 3`, and `W = 100 s` `alpha = 4` (1.015 vs 1.037 for the FFT ceiling); `W = 20 s`, `alpha = 2`, `f_knee = 1 Hz` compresses `0.1-0.4 Hz` (below `10 / W`) to `0.950 +- 0.006` (FFT ceiling 0.968), 0 trials above 7 sigma |
| 19 real 8-bit 64 µs survey series | all whitened; pulsar S/N over the local 99.9th noise percentile: median gain 1.09 (`W = 20 s`) and 1.26 (`W = 100 s`); same on the half not used for tuning (1.07, 1.28) |
| 11 real series without red noise | none whitened |
| Millisecond pulsars (180 Hz real, 200 Hz injected) | 180 Hz gains 7-18 %; injected: mean change -0.8 % to +0.1 % per case (worst single phase -2.8 %) |
| EP, whitened red noise, 16 seeds | survivors per level 0.7-0.9 of white noise, no ring overloads; 336 of 336 injected accelerated pulsars at rank 1 |
| Lag-1 correlated samples (0.3-0.5) | not modelled: see `docs/preprocessing.md` |

### Spectral zap modes

`zap_mode = "noise"` (`docs/preprocessing.md`) replaces every birdie-window
bin with Gaussian noise. With masked samples (gaps), one removal leaves
about the masked fraction of a line in the valid samples: a bright binary
pulsar at S/N above 100 still folded to S/N 9.5 after a single pass,
2.5 % of the series masked. The hard modes therefore repeat the removal
three times (re-zeroing the gaps in between) when at least 1e-4 of the
samples are gaps, and take the fill level from the cleaned spectrum.
Measured 2026-11-12 on a cluster node, 4 threads, 1,219 birdie windows
(2.2 M bins), whole preprocessing:

| Series | No zap | `phase_kept` | `noise` / `zero` |
|---|---|---|---|
| 2^27 samples, 40 masked bursts (3 removal passes) | 3.9 s | 13.5 s | 24.0 s |
| 2^27 samples, no gaps (1 pass) | 4.0 s | 13.0 s | 12.8 s |

Each further pass costs one FFT pair, about 2 s at 2^26 and 5.6 s at
2^27. On the bright-binary series, 1, 2, 3, 5 and 8 passes left the
pulsar's best S/N at 9.5, 7.2, 7.1, 7.0 and 7.0, against 6.7 for the same
search on an externally hard-zapped copy; the strongest unrelated
candidate in that search is 7.4. Three passes are kept. The removal is
alternating projection: it converges fast while gap length times window
width is well below 1, and slowly for long gaps in wide windows (a
least-squares solve would converge faster, and is deferred until a series
needs it).

Zeroing the gaps after the fill also removes part of the fill, and the
removal passes strip the leakage that genuine gapped noise would put into
a window. Uncorrected, the zapped bins came out at about (1 - f)^2 of
their neighbours' power for short gaps (0.72 at f = 0.15, gaps of 0.2 s);
a flat 1 / (1 - f) correction gave 0.85. The fill is now raised by the
retention that the mask's spectrum predicts for each window: zapped over
other power is 0.95-1.02 for f up to 0.15, and 0.995-1.011 above 10 Hz
on the bright-binary series. `phase_kept` (the previous zap) is
bit-identical to before.

### Spectral zap on the GPU

A CUDA search used to run the whole preprocessing on the CPU as soon as the
zap was on (the zap had no GPU code). The zap now runs on the device, with
the whole-series transforms on cuFFT (`docs/fft.md`). Measured 2026-11-18,
L40, `loki.libloki.io.preprocess` with 4 CPU threads, synthetic series with
lines, a pulsar and bursts (0.04-0.08 % masked, so three removal passes),
`zap_periodic` on and 1,200 narrow birdie windows, `noise` mode; times
include the host-device copies. A job preprocesses once, so the first CUDA
call of the process (which also plans cuFFT) is the figure that counts; a
repeated call is given in brackets:

| Series | CPU, no zap | CPU, zap | CUDA, no zap | CUDA, zap |
|---|---|---|---|---|
| 2^26 samples | 1.8 s | 8.1 s | 0.24 s | 0.72 s (0.58 s) |
| 2^27 samples | 3.5 s | 23.6 s | 0.44-0.48 s | 1.11 s (0.95 s) |

Both backends zapped the same bins (10,419 and 20,771) and masked the same
samples; the outputs differ by 3.7e-6 of the noise RMS. On smaller cases
(2^20 samples, every mode, with and without gaps, even and odd lengths) the
zapped bins and masks were identical and the self-check ratios within 1e-4.

On a real 2^26-sample series with a bright binary pulsar, 1,219 birdie
windows and a 7.5 s masked run (CUDA EP search, 80-95 Hz, acc +-40), the
GPU zap against the CPU zap of the previous build: the same zapped bins in
all three modes (1,108,234 for `noise` and `zero`, 410,947 for
`phase_kept`), self-check ratios equal to three decimals, and the same
candidates (117, 634 and 147) with S/N differing by less than 0.001.
Preprocessing took 0.6-0.7 s instead of 5.1 s (`phase_kept`) and 8.3 s
(`noise`), the whole run 1.5 s instead of 11.6 s (`noise`), and the peak
host RSS fell from 2.5 to 1.2 GB. On a real 2^27-sample series (CUDA EP
acceleration search, 1.7 % masked, 2,539,819 zapped bins, warm plan cache)
preprocessing took 1.1 s instead of 24.5 s and the whole job 9.8 s instead
of 33.4 s (peak host RSS 2.2 instead of 4.9 GB); the zapped bins, the
self-check and the 117 candidates matched, S/N within 0.001.

### Device-resident search input (`io::SearchSeries`)

With the zap on the GPU, a CUDA search still copied the preprocessed
`ts_e`, `ts_v` back to the host and the sweep uploaded them again. The CLI
now keeps them on the device (`io::SearchSeries`) and drops the raw host
series after preprocessing. Measured 2026-11-18, L40, CUDA EP searches,
against the previous build: on the real 2^26-sample series above (all three
zap modes) preprocessing took 0.5-0.6 s instead of 0.6-0.8 s and the peak
host RSS fell from 1.15-1.19 to 0.77 GB, with bit-identical result files.
On the real 2^27-sample series, preprocessing took 1.0 s instead of 1.2 s,
the job 9.6-9.7 s instead of 9.9 s, and the peak host RSS fell from 2.23 to
1.52 GB; preprocessing and the 117 candidates (top S/N 16.76) matched, and
the result files differed only as much as two runs of the previous build
differ from each other (Fourier-domain EP jitter, `docs/architecture.md`).
The saving is host memory more than time: the round trip of 1 GB costs
about 0.2 s.

### RFI control of the EP pruning (`[ep.rfi]`, CPU)

A 2^24-sample series with a bright pulsar (S/N about 275) and four
injected accelerated pulsars (final S/N 12-16), 60-130 Hz,
|a| <= 400 m/s^2, 16 runs, 4 threads, 16 GB (max_sugg 2^18.7, 2 chunks in
every case):

| Input | Overloads | Runs (of 16) keeping each injection | Final leaves | Search |
|---|---|---|---|---|
| Raw, no RFI control | 130, every run | 0 / 0 / 0 / 0 | 5.2 M | - |
| Raw, `harvest = true`, `harvest_min_snr = 15` | 0 | 14 / 11 / 12 / 12 | 78 k | 13.5 s |
| Bright pulsar hard-zapped, no RFI control | 0 | 13 / 10 / 12 / 13 | 75 k | - |

Harvesting with a floor of 15 removed the bright pulsar (388
harvests in 32 runs, at most 22 per run) and recovered the injections as
well as an external hard zap did. Planning (the CPU threshold design)
dominated wall time in these runs (40-60 s).

The harvest threshold `max(15, threshold + 10)` is about 16.5
at the late levels of a 128-segment jerk search, so an RFI line of final
S/N 12 is never harvested; `harvest_offset = 3` with
`harvest_min_snr = 9` harvested it once per run in 15 of 32 runs and
removed all of its detections, as a frequency mask did. Such a low
threshold also harvests real pulsars. On a survey observation with
several known binary pulsars, `harvest_offset = 6` harvested one of them
in 30 runs (final S/N 18.7 to 7.0), offsets 3-4 removed three others
completely, and even offset 10 harvested a bright one in one
run, while the observation's strongest line needed offset 3. Brightness
alone does not separate lines from pulsars, so the default offset stays
high. A harvest threshold below a source's partial S/N removes the
source: in a test, a weak injected pulsar was harvested along with the
bright ones.

Harvest windows and fractional harmonics, on a survey segment (2^24
samples, 60-130 Hz, |a| <= 35 m/s^2, 32 runs) with a bright binary pulsar
(final S/N 111) whose 3/2 harmonic reached S/N 26:

| Harvest setting | Harvests | Bright pulsar left (runs) | 3/2 left (runs) | Detections |
|---|---|---|---|---|
| none | 0 | 30 | 30 | 463 |
| floor 15, window sweep from the leaf's acceleration | 66 | 1 | 0 (harvested itself) | 307 |
| floor 15, window sweep from the window's largest acceleration | 63 | 0 | 0 (harvested itself) | 306 |
| as above, `n_harmonics = 4`, `fractional_harmonics` | 33 | 0 | 0 (masked) | 208 |

The pulsar was harvested at level 10, where its acceleration was not yet
resolved (a = 0 with a tile of 70 m/s^2), so a sweep from the leaf's own
acceleration left the window 6 grid cells wide. Masks are per chunk: the
pulsar's 3/4 harmonic (S/N 15) lay in another chunk and stayed.

#### On CUDA

The harvest on the bright-pulsar series above (2^24 samples, 60-130 Hz,
|a| <= 400 m/s^2, 16 runs per chunk, harvest floor 40):

| Backend | Overloads | Runs (of 16) keeping each injection | Harvests | Harvested sources | Search |
|---|---|---|---|---|---|
| CUDA, no harvest | 23 in 15 of 32 runs | 2 / 0 / 1 / 1 | 0 | - | 7.3 s |
| CUDA, harvest | 0 | 13 / 10 / 9 / 11 | 98 | 7 | 1.4 s |
| CPU, harvest | 0 | 14 / 11 / 12 / 12 | 98 | 7 | 26.4 s |

With the bright pulsar hard-zapped instead, CUDA keeps the injections in
10 / 10 / 9 / 11 runs. The CUDA and CPU sources agree in frequency, S/N,
level and runs. The CUDA
harvest keeps the fused direct write of the passing leaves: only a batch
whose highest score reaches the harvest threshold does harvest work.
Rejected: a post-score pass on every batch from the first harvest level
(the CPU's structure) disables the direct write and cost 10 % of a
full-band jerk search (10.9 to 12.0 s) with nothing to harvest.

The impulsive veto on CUDA reads the parents' scores in the tree and needs no
buffer. From its first level on, the folds of the survivors are recomputed, since
the direct write does not keep the parents. A jerk search of 4 chunks (2^24
samples, 60-240 Hz, |a| <= 200 m/s^2, `wtsp` 1.2, 128 segments, 16 runs, one CPU
core, RTX 6000 Ada, medians of 2) takes 1.73 instead of 1.56 s with the veto on,
1.58 instead of 1.41 s with `use_boxcar_kadane`, and as long as before with it
off. With the same thresholds, CPU and CUDA veto the same leaves at every level
and keep the same final leaves, S/N within 6e-6 (acceleration, 16 segments, a
burst in one of them; boxcars, Kadane and `boxcar_wlse_oup4`, with and without a
harvest and an ascend in mid-run).

#### A pulsar mask over a zapped line

On a survey segment (2^26 samples, circular-orbit search at eta 2,
10-500 Hz, CUDA, 8 chunks at a 20 GB limit) with a strong instrumental
line and its harmonics zapped as `birdies` (0.15 Hz wide), 9 detections
(S/N <= 7.5) remained 0.01-0.07 Hz below the line at |a| = 585-720 m/s^2:
the birdie notches the unaccelerated spectrum, not the line's Doppler-drifted
copies. A `pulsar_mask` window of 0.15 Hz over the line (harvest off)
removed all 9 (6181 leaves masked) at the same search time (270 s). On
the same plan with the window moved out of band (0 leaves masked), the
search gave exactly those 9 detections more and every other detection
with the same frequency and S/N: the mask removes the line and nothing
else.

The mask is in the CUDA plan's memory (the bitset and seed list, about
0.3 MB here), so it moves the chunk edges of a plan at its limit. Across
four layouts of this search (20 or 30 GB, with and without the mask), a binary
pulsar in an unmasked chunk scored 8.5, 12.6, 13.9 and 16.6: at eta 2 its
S/N depends on where the chunk edges put the grid. Compare a mask's
effect within the chunks it touches, not by sources elsewhere. A mask-only
configuration no longer counts the harvest staging, which only harvesting
allocates (memory model 14).

#### CUDA batch and branch_max

A CUDA chunk's world tree holds its forecast live leaves plus one branched
batch, `batch * branch_max` slots, each `nbins` wide. With a fixed batch of
2^16 and `branch_max` floored at 32, that headroom (2^21 slots) dominated the
low-frequency chunks of a full-band jerk search (2^26 samples, 10-720 Hz,
30 GB, one chunk per region): the 10-11 Hz chunk (nbins 1024) needed
18.1 GB for a forecast of 3206 live leaves and set the plan's 19.8 GB peak.

`branch_max` is now the chunk's worst leaf, with no floor: 15 at the top,
9 in most regions and 3 at nbins 1024 on that search. The plan peak fell to
5.6 GB (that chunk 3.1 GB) with the same detections and search time, and no
run on any test series branched past it.

The batch is the work of one kernel round trip. Search time per chunk of the
same search against the batch (s):

| batch \ nbins | 16 | 32 | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|---|---|
| 65536 | 1.76 | 0.95 | 0.52 | 0.40 | 0.36 | 0.43 | 1.16 |
| 16384 | 3.34 | 1.59 | 0.64 | 0.43 | 0.37 | 0.44 | 1.19 |
| 4096 | 9.04 | 3.74 | 1.18 | 0.57 | 0.43 | 0.48 | 1.14 |
| 1024 | 32.8 | 13.2 | 3.40 | 1.21 | 0.66 | 0.68 | 1.24 |
| 256 | 122 | 48.8 | 12.2 | 3.73 | 1.66 | 1.54 | 1.89 |

The cost follows `batch * nbins`: above about 2^22 a chunk runs at full
speed, below it the per-batch overhead dominates. A chunk is planned with
`2^22 / nbins` parents (at most 2^16): 4096 at nbins 1024, with no loss of
speed (1.12 s). The plan peak of the search above is 5.5 GB.

The headroom no longer absorbs a tree far above the noise forecast. On the
same search the 10-11 Hz chunk, which holds an instrumental line at about
ten times its forecast population, now trims (25 overloads, 101 of the
line's 2094 detections lost); every other chunk is unchanged. With the
harvest on, a series with a bright pulsar gave the same result as before
(0 overloads, the same injected pulsars recovered, a tree 2.8 times
smaller). Without it, bright sources overload more (a raw full-band jerk
search: 1332 to 1795 overloads). Bright sources and lines belong to the
preprocessing (zap, `birdies`), the pulsar mask and the harvest, not to
spare tree capacity.

Superseded: a batch from the forecast live tree (`bit_ceil(live)`, at
least 1024, with `branch_max` still 32) cut the same peak only to 11.7 GB:
the 11-22 Hz chunk's forecast (34130 leaves) kept it at 2^16.

Without the floor, the circular (crackle) forecast undercounted: it never
carried the crackle cell width past the first level, so it never counted the
crackle split that hole expansion applies. A circular search (2^26 samples,
eta 2, nbins 16, CUDA, batch 65536) of a 494.6-504 Hz slice planned
`branch_max` 9 and aborted at its first crackle split ("Branching a batch
needs 596502 leaves but the branch workspace holds 589824"). The forecast
now replays all five widths, as the kernels refine them (memory.md): the
slice plans `branch_max` 27 and 3.81 instead of 3.31 GB, and runs in 13.7 s.
In the kernels' replay of a test band (every frequency, every child in the
hole) the worst parent has exactly the forecast, 27 children against 9 for
the product without crackle, on the CPU and on CUDA. Full circular plans of
2^26 samples: 10-500 Hz at 30 GB (64 us samples) keeps its 13.9 GB peak (one
of six chunks 15 -> 27); the same search at 4 GB (81.92 us, the slice's
series) plans 42 chunks instead of 39; a 10-415 Hz search at eta 1 and 30 GB
(81.92 us) keeps its 29.5 GB peak (26 chunks instead of 27). The global batch ladder
went from 8 to 16 in both tight plans; the ladder is not monotone in the
chunk layout. The forecast carries the crackle width in its own loop, and
planning takes as long as before (the 4 GB plan: 202 against 198 s, run one
after the other). A first version replayed all five widths in a second pass:
it doubled the forecast and took 341 s. With `use_conservative_tile` the
forecast still runs twice, because the threshold pattern has always been
simulated without that tile and only the bound follows it.

#### Pruning floor around a bright source

A bright source keeps every trial near it above the threshold, and its leaves
overflow the tree. At the end of a level, leaves below 0.7 of the peak score
in the 3 x 3 cells of frequency and acceleration around them are dropped
(`lib/search/peak_floor.hpp`). A cell is half a turn wide over the time covered
so far. Only peaks of at least 10 and 1.5 times the threshold count. The same is
done within a level when a batch does not fit, before the tree is trimmed. The
floor has no setting. It applies to acceleration and jerk searches in the Taylor
basis, with every score mode, on the CPU and CUDA; circular searches and the
Chebyshev basis prune as before. In the `boxcar_wlse_*` modes it compares the
pruning scores. On CUDA it uses the buffers of the trim, so
it needs no memory.

Measured 2026-12-30 (RTX 6000 Ada, EPYC 9654, driver 550.54, CUDA 12.4; wtsp
1.2, 128 segments, 16 or 32 runs, medians of 1-2):

| Case | Score | Sweep, s | Overloads |
|---|---|---|---|
| Cluster A, accel 358-386 Hz, S/N 87 | Kadane | 9.70 to 1.91 | 21 to 0 |
| | boxcars | 16.16 to 3.15 | 22 to 0 |
| Cluster A, accel 179-184 Hz, S/N 179 | Kadane | 8.15 to 1.21 | 119 to 0 |
| Cluster A, jerk 361-414 Hz, S/N 47 | Kadane | 38.7 to 7.36 | 119 to 0 |
| Cluster A, jerk 742-1000 Hz, S/N 39 | Kadane | 58.8 to 25.7 | 113 to 10 |
| Cluster B, jerk, 2^24 samples, S/N 19 | Kadane | 8.11 to 2.06 | 49 to 0 |
| | boxcars | 19.4 to 4.66 | 45 to 0 |
| Cluster B, jerk, 2^25 samples, S/N 22 | Kadane | 12.6 to 3.05 | 60 to 0 |
| CPU, 8 threads, simulated accel, S/N 94 | Kadane | 8.06 to 1.59 | 139 to 0 |
| CPU, 8 threads, simulated jerk, S/N 27 | Kadane | 11.2 to 2.78 | 168 to 0 |
| CPU, 8 threads, simulated accel, S/N 30 | boxcars | 6.24 to 1.78 | 2 to 0 |
| CPU, 8 threads, 4 simulated jerk series that still overflow, S/N 30 and 100 | Kadane | 12.2 to 10.2 (mean; 1.04 to 1.7 times faster) | 212-282 to 15-120 |

The known pulsars kept their S/N, width, frequency and runs; the weakest of them
gained runs. With Kadane, 593 instead of 270 of 1420 simulated weak pulsars
(S/N 7.5-15) were found next to a bright one of S/N 30, 100 or 300; 10 were lost,
all within 50 turns of it. The bright one was found in every run it was found in
before. The boxcars found 176 instead of 56 of 440. With the same thresholds, CPU
and CUDA keep the same leaves to 2 per level, and their final S/N agree within
6e-7. Both fill the slots of the dropped leaves from the end of the region: on
the CPU, moving the whole region up instead made two of the four series that
still overflow 9 and 12 % slower than without a floor.

Searches without a bright source launch nothing. Acceleration searches of cluster B and
of another field take as long as before (12.9, 4.5, 8.5 and 28.3 s, all within
1 %). In a search of 0.37 s with a pulsar of S/N 12, the floor costs about 10 ms.
Overloaded chunks took 27-35 % of the sweep time on these cluster fields. Not
tested: the Chebyshev basis, and weak pulsars in circular searches.

In the `boxcar_wlse_*` modes (measured 2026-12-31 on the same machine; wtsp 1.2,
128 segments, 16 runs, 2^23 samples, 98-103 Hz, |a| <= 500 m/s^2, |jerk| <= 1 m/s^3,
one CPU core, medians of 3, `boxcar_wlse_oup4`), next to a simulated pulsar of S/N 100
an acceleration search takes 0.50 instead of 1.53 s and a jerk search 0.65 instead of
3.04 s. Searches of noise take as long as before. Of 20 weak pulsars (S/N 7.5-15) in
each of 10 series per case, `boxcar_wlse_oup4` finds:

| Bright pulsar | Search | Without | With the floor | Lost | Overloads |
|---|---|---|---|---|---|
| none | accel | 137 | 137 | 0 | 0 to 0 |
| | jerk | 114 | 120 | 1 | 129 to 0 |
| S/N 30 | accel | 88 | 97 | 1 | 0 to 0 |
| | jerk | 51 | 77 | 1 | 782 to 0 |
| S/N 100 | accel | 80 | 80 | 3 | 90 to 0 |
| | jerk | 0 | 70 | 0 | 1536 to 0 |

`boxcar_wlse_ush6` finds 585 instead of 478 of the same 1200. All lost pulsars lie within
50 turns of a brighter one. The bright pulsar keeps its S/N and its runs. On the CPU, six
such series next to S/N 100 give 45 instead of 1 of 120. With the same thresholds and tree
size, CPU and CUDA keep the same leaves to 4 per level and the same final leaves, S/N
within 6e-7. In three real searches of a cluster field (S/N 72, 178 and 19) the known pulsars
keep their S/N and runs in 0.80, 0.56 and 0.78 instead of 2.68, 3.29 and 1.46 s, and one more
is found next to the one of S/N 178.

| Variant | Result |
|---|---|
| Peak of 1.5 times the threshold alone | Fires on noise at early levels: 40 % fewer runs find a pulsar without a bright source |
| Floor at 0.85 of the peak | The bright pulsar loses runs (590 to 583) and up to 0.19 in S/N |
| Floor at 0.5 of the peak | Many overloads remain |
| Cells of 4 turns (accel, jerk) | Weak pulsars up to about 200 turns away are lost |
| Only when the tree is 25 % full | Slower, and finds fewer weak pulsars |
| Harvesting at its default floor instead | Finds 87 of 200 weak pulsars next to S/N 100 (21 without), but loses the bright one in 10 of 10 series; a real pulsar of S/N 87 came out at 14.5 |

#### Tilted thresholds (study, not built)

A slope over the stages, falling from the first to the last, is added to the
designed thresholds, and the stages are moved by one amount back to the designed
detection probability of a single run. A pulsar lost early in one run can be found
by another, but a late loss is a loss in every run. Two forms, both with a slope of
0.4 in S/N: the full one is 0.04 higher at the first stage, 0.16 lower in the middle
and 0.36 lower at the last. The mild one keeps the last threshold of the design.

Built into the planner for 16 or more runs, measured and taken out again
(2026-12-30), because:

- the slope is tuned by hand, on white noise with 128 segments and 16 runs. Other
  segment counts, red noise and circular searches were not tested;
- on real data it found no known pulsar that was missed before, and lost one of
  S/N 6.8 that a single run had found;
- the gain is small, and at S/N 8 or more it is gone from 512 bins on.

The mild form in simulated searches: pulsars found by any of 16 runs, with and
without the tilt, in the same series (RTX 6000 Ada, driver 550.54, CUDA 12.4; wtsp
1.2, 128 segments, S/N near the design, 24 pulsars per series, 2-3 designs, with the
pruning floor). The gain at equal leaves takes off what lower thresholds would find
with the same extra leaves:

| Bins | Series | Found without | Gain at equal leaves, points | The same, S/N >= 8 | Leaves |
|---|---|---|---|---|---|
| 16, boxcars | 24 | 52.8 % | +2.7 +- 0.8 | +0.7 +- 0.5 | -0.1 % |
| 32, boxcars | 24 | 72.5 % | +1.4 +- 0.6 | +1.2 +- 0.6 | -0.2 % |
| 64, boxcars | 40 | 58.6 % | +3.1 +- 0.4 | +2.6 +- 0.5 | 0.0 % |
| 64, Kadane | 40 | 58.7 % | +2.9 +- 0.4 | +2.8 +- 0.5 | 0.0 % |
| 128, boxcars | 24 | 64.1 % | +2.0 +- 0.5 | +1.6 +- 0.4 | +3.8 % |
| 256, boxcars | 40 | 76.0 % | +1.4 +- 0.3 | +0.5 +- 0.3 | +1.0 % |
| 256, Kadane | 40 | 76.7 % | +1.3 +- 0.3 | +0.4 +- 0.3 | +1.5 % |
| 512, boxcars | 24 | 76.7 % | +1.1 +- 0.6 | -0.2 +- 0.5 | +3.9 % |
| 1024, boxcars | 24 | 78.7 % | +0.6 +- 0.6 | -0.2 +- 0.5 | +3.8 % |

64 and 128 bins were jerk searches, the others acceleration. Pulsars 8 % stronger
at 256 bins (88 % found) gain nothing.

The mild form on real data, one design, medians of 2: acceleration searches of cluster
A next to a pulsar of S/N 87 and of two bands of another field take as long as before (-0.4 to
+1.0 %), a jerk search of cluster B with 32 runs 4.5 % (Kadane) and 6.9 % (boxcars)
longer. The final leaves rise by 12-61 % (276 to 389 on one of these bands). Known pulsars
above S/N 7 keep their S/N; one gains a run and one loses one.

| Variant | Result |
|---|---|
| Full form | +3.4 points instead of +2.6 at 64 bins on the same designs, but up to 5 times the final leaves (276 to 1412 on one of these bands), nearly all below S/N 7 |
| Slope of 0.6 or 0.8 in the full form | 0.7-1.2 points more than 0.4 in the threshold simulation, for 25 and 70 times the final leaves of the design instead of 10. Not tried in the mild form |
| Only the last threshold lowered | Gains nothing |
| All thresholds lowered | 1.2 points per 10 % more leaves at 64 bins |
| Fewer than 16 runs | The gain shrinks: +2.3 points at 64 bins with 8 of the runs, +1.1 with 4 and +0.4 with 1 |
| 2^16 signal trials in the design instead of 2^15 | +0.3 to 0.5 points at 64 and 256 bins in the threshold simulation, without a tilt or on top of it: too little to see in searches |
| Designing the thresholds for all runs together | 1.03-1.17 times fewer leaves for the same pulsars, for a new solver. The full tilt gives 1.08-1.14 in the threshold simulation |

#### Default harvest floor (`harvest_min_snr = 40`)

Harvesting is a failsafe that keeps a dominating source out of the tree,
not a detection step, so the floor must leave moderate sources alone. A
source of final S/N S has partial S/N of about S * sqrt(level / nsegments)
(measured: S/N 77 crossed a floor of 40 at levels 35-36 and a floor of 50
at 54-62, S/N 153 crossed 50 at 15-16, with 128 segments), so a source
whose final S/N is below the floor is never harvested. The pruning term
`threshold + harvest_offset` stays below 20, so the floor alone sets the
harvest threshold at every level.

Single injected pulsar on the zapped series above (16 runs per chunk):

| Floor | S/N 24 | S/N 39 | S/N 77 | S/N 153 (32 overloads without harvest) |
|---|---|---|---|---|
| 15 | removed | removed | removed | harvested early, 0 overloads |
| 30 | kept | cut to S/N 9 | harvested from level 20 | harvested from level 10, 0 overloads |
| 40 | kept | kept | harvested from level 35 | 0 overloads |
| 50 | kept | kept | harvested from level 54 | harvested from level 14, 0 overloads |
| 75 | kept | kept | kept | harvested from level 31, 0 overloads |

The raw series (bright pulsar, final S/N about 275) is harder: its
fractional harmonics (3/2 to 7/5, partial S/N 30-55) overload the tree
on their own.

| Floor | Overloads (runs) | With `n_harmonics = 5`, `fractional_harmonics` | Harvested sources | Search |
|---|---|---|---|---|
| none | 130 (32) | - | - | 44.8 s |
| 15 | 0 | 0 | 22 | 7.5 s |
| 30 | 0 | 0 | 11 | 15.3 s |
| 40 | 0 | 0 | 7 | 28.0 s |
| 45 | 9 (8) | 4 (3) | 6 | 31.5 s |
| 50 | 15 (13) | 5 (3) | 6 | 36.8 s |
| 75 | 73 (32) | 30 (16) | 4 | 47.9 s |

The weak injections kept 14 / 11 / 12 / 12 runs at every floor up to 50
(14 / 9 / 11 / 11 at 75). Every harvested source at floors 30-50 was the
bright pulsar or one of its harmonics. The overloads left at 45-50 with
fractional masking are in the other chunk (60-65 Hz), which holds the 3/4
and 5/7 harmonics but not the pulsar; per-chunk masks cannot reach it.
Floor 40 is the highest floor without overloads here and keeps a S/N-39
source whole, so it is the default; lower it only after measuring what a
lower floor removes. Each harvest shrinks the tree, so a higher floor costs
search time (28 s at 40 against 7.5 s at 15; 21 s at 40 with fractional
masking).

#### Seed slices of a run

A run can prune its seeds in K sequential frequency slices over the same
FFA output (`EPMultiPassEngine::set_seed_slices`): the tree then holds one
slice's subtrees at a time. This is not the rejected sub-octave splitting:
the chunk, its FFA output and its Doppler padding stay as they are, so no
frequency overlap is added. On the CPU the result is exact: on a real
2^26-sample circular Fourier series (4 runs, 128 levels, up to 4.0 M
survivors per level) K = 8 and K = 1 gave the same final leaves and level
stats bit for bit, in 27.7 s against 27.2 s.

One chunk of a circular Fourier search on CUDA (L40, 2^26 samples, nbins 16,
32 runs, 3062 frequency x 3 acceleration cells, 127 levels), K even slices:

| K | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 3062 |
|---|---|---|---|---|---|---|---|---|
| Sweep (s) | 13.68 | 13.80 | 14.12 | 14.69 | 16.11 | 19.26 | 26.77 | 583.9 |
| Peak live leaves, worst run | 5.45 M | 2.72 M | 1.47 M | 0.91 M | 0.62 M | 0.45 M | 0.33 M | 23 k |

- Each slice costs about 5.8 ms per run, nearly all of it one round of
  kernel launches and synchronisations per level, so the overhead grows as
  K times the level count. Use the fewest slices that fit.
- The tree shrinks about K-fold up to K = 8 (worst run 5.9-fold, median
  6.7-fold). Beyond that a few seeds grow most of the tree: at K = 64 the
  median run shrinks 36-fold, the worst only 16-fold.
- The final leaves were bit-identical for K = 1, 2 and 8. Intermediate
  level counts differed by single leaves at a threshold (one survivor in
  1.3 M), which then died: slicing changes how leaves share batches, and with
  it the rounding of Fourier scores near thresholds (see the numerics in
  docs/architecture.md).

The planner now chooses slices (docs/memory.md, "Seed slices"): a chunk that
does not fit takes the fewest slices that fit, before the width search
narrows it; on CUDA a smaller batch replaces slices only where the search-time
model says it is cheaper. On the same chunk (CUDA, limit set with
`--memory-gb`, search with `--no-candidates`, which then kept every leaf):

| Limit | Before: chunks, CUDA batch | After: chunks, slices, CUDA batch | Search after |
|---|---|---|---|
| 30 GB | 1, 65536 | 1, 1, 65536 | 14.7 s |
| 3 GB | 3, 32768 | 1, 3, 65536 | 14.7 s |
| 2 GB | 9, 64 | 1, 6, 32768 | 15.5 s |
| 1.5 GB | does not fit | 2, up to 13, 16384 | 32.2 s |

At 3 GB and 2 GB the 1263 final leaves of the 32 runs equal those of the
30 GB plan (no slices) exactly; no stage of any run overflowed its tree.
On the CPU (4 threads, 4 runs of the same chunk) the plan at 2.4 GB took 13
slices and at 2.2 GB 17; both gave the final leaves and every level count of
the 30 GB plan exactly, with no overflow, at a peak RSS of 1.83 and 1.62 GB
(12.15 GB with one slice).

The batch costs search time only once it is small. The same chunk with one
slice took 13.6, 13.3, 19.6 and 32.2 s at batches 65536, 32768, 16384 and
8192: about 75 us per batch iteration of one level once launches dominate,
on top of about 1.5 ns per leaf. A slice costs about 46 us per level per run
(its iterations are small). The planner's model (`kCudaIterationSeconds`,
`kCudaLeafSeconds` in ep_chunking.cpp) uses 50 us per iteration and 1 ns per
forecast leaf, as the forecasts run about 1.65 times the measured
populations. It only ranks plans: at 2 GB it chose 1 chunk with 6 slices at
batch 32768 over 2 chunks with up to 64 slices at 65536.

**Final leaves on disk (slice scratch).** A run pruned in seed slices kept
every finished slice's final leaves on the host until it wrote them. A bright
line that is not zapped fills each slice's tree, so the host memory grew with
the number of slices. Measured 2026-11-18, L40, a real 2^26-sample series
with a sinusoid at 420 Hz added (amplitude 0.02, 0.05 and 0.2 of the noise
RMS), circular Taylor search (crackle orbit, nbins 16, eta 1), 400-445 Hz,
one run, one chunk of 10 seed slices, CUDA, 30 GB; outputs on local disk:

| Series | Before: peak host RSS | After: peak host RSS | Final leaves | Scratch | Search after |
|---|---|---|---|---|---|
| noise | 0.77 GB | 0.77 GB | 6,425 | 0.8 MB | 33.6 s (33.8 before) |
| line, 0.02 | 12.1 GB (search 83.5 s) | 0.77 GB | 50-78 M | 5.8-9 GB | 81.9-93.1 s |
| line, 0.05 | killed above 14.4 GB | 0.77 GB | 110 M | 12.8 GB | 106 s |
| line, 0.2 | killed above 15.1 GB | 0.77 GB | 312 M | 36.0 GB | 235 s |

- The host memory no longer depends on the leaves; the disk takes them. Noise
  runs write almost nothing and run as before.
- The writes stall the pruning: the 36 GB took 70.9 s of the 235 s search
  (buffered writes at about 0.5 GB/s on that disk, against 2.3 GB/s with direct
  I/O), and reading them back for the per-run reduction made the
  postprocessing 64-83 s.
- Final-leaf counts of an overloaded CUDA run are not reproducible: two runs
  of the same 0.02 series gave 50.5 M and 78.0 M final leaves (23 overload
  trims each). The candidates above threshold matched (top S/N 82.63).
- A 0.02 run failed with a full disk quota when its scratch went to a home
  directory with a quota; the scratch was removed and the run stopped with an
  error. Put the output directory on a disk with room for such runs, or zap,
  mask or harvest the line.

**Final leaves in memory up to a cap.** The scratch above is a fail-safe:
real runs end with tens of final leaves (about 45,000 the most seen), and
writing them through a file only adds work. A sliced run now holds its final
leaves on the host up to 2^20 rows (`slice_spill_rows()`) and moves them to
the scratch only when a slice would pass that. The reader also reads the
series straight into its buffer and closes the file before the variance is
allocated. The same setup as above:

| Series | Peak host RSS | Scratch | Search | Postprocess |
|---|---|---|---|---|
| noise | 0.64 GB (0.77 before) | none | 33.5 s | 0.0 s |
| line, 0.02 | 0.64 GB | 8.8 GB, 76.5 M leaves, 15.9 s to write | 89.0 s | 5.4 s |

- The 0.77 GB peak was at the end of loading: the samples, the file pages the
  reader had mapped and the variance, 12 bytes per sample. The peak is now
  during preprocessing on the GPU: the samples and the variance (8 bytes per
  sample) and the CUDA context (about 0.12 GB). The search holds 0.15 GB.
- A run below the cap writes from memory, bit for bit as from the scratch.

Whole searches, plan only (2^26 samples, CUDA, 32 runs):

| Search | Before | After |
|---|---|---|
| circular, 10-720 Hz, 30 GB | does not fit (2 s) | 20 chunks, up to 32 slices, batch 32768; 179 s |
| circular, 10-415 Hz, 30 GB | 26 chunks, batch 16; 292 s | 9 chunks, up to 8 slices, batch 65536; 12 s |
| circular, 4 GB | 42 chunks, batch 16; 222 s | 24 chunks, up to 5 slices, batch 65536; 57 s |
| jerk, 10-720 Hz, 30 GB | 7 chunks | the same plan |

Chunk width against slices: capping the nominal chunk width (a probe build)
on the same 495 Hz search at 2 GB gave 1, 2, 4, 8 and 16 chunks with up to 6,
4, 3, 2 and 2 slices, searched in 14.5, 19.3, 28.5, 46.9 and 84.9 s. On a
700 Hz band (2 runs, 8 GB) 2 chunks of up to 48 slices took 75.6 s and 4 of
up to 41 slices 137.2 s: a narrow chunk still seeds its whole Doppler
padding, so it saves few slices and prunes the padding again. The widest
chunk that fits was the fastest in every case, and the planner's search-time
forecast ranked all seven plans in the measured order (the measured times are
1.7 to 1.9 times the forecast, the same factor for every plan of a search).

The CUDA batch costs more at high frequency: the 700 Hz plan above (2 chunks,
up to 48 slices) took 87.7 s at batch 32768 against 75.3 s at 65536, with the
same final leaves (65536 to 32768 cost nothing at 495 Hz).

Group `branch_max` replan (docs/memory.md, Width search): the 10-720 Hz
circular search at 30 GB planned 16 chunks at the full batch in 38 s, where
one minimum chunk had halved the batch of 14 of 20 chunks (179 s). The
10-500 Hz circular search at 4 GB went from 24 to 15 chunks (planning 57 s
to 13 s); the 32-run search took 310 s against 320 s. The same search on the
CPU now plans at 2.2 and 2.4 GB, where a minimum chunk failed by 0.01 GB.

Region leftovers: the 720 Hz search planned an 82.9 Hz chunk and a 1.44 Hz
sliver at the bottom of one region (nbins 16); split evenly they are two
42.2 Hz chunks (12 + 1 slices became 9 + 5), with the same peak. Searching
just those two chunks (2 runs) took 87.6 s as a chunk plus sliver and 88.7 s
split: the split removes a near-empty chunk, not search time.

Leftover split with a lower half that does not fit: the split placed the
upper half before fitting the lower one and then went on from the midpoint,
so a circular 10-500 Hz search on the CPU at 2.2 GB planned its last region
(nbins 512) as 6 chunks of halving width. Fitting the lower half before
placing either keeps the chunk the width search found: 3 chunks there, 51
instead of 54 in all, peak 1.35 against 1.34 GB. The other plans checked
(circular 10-720 Hz at 30 GB, 10-500 Hz at 4 and 30 GB on CUDA, jerk 10-720
Hz) did not change.

Seeding per run: each seed slice recomputed every seed of its chunk. Seeding
once per run gave the same final leaves in all 32 runs of the 495 Hz chunk
above (CUDA, 6 and 13 slices; only the leaf order within a run differs, as it
does between two runs of the same binary) and the same search time within
noise (32.4 and 32.5 s against 32.7 and 32.4 s at 13 slices): seeding is
negligible at a few slices and matters only near one slice per cell.

Plan cache load: loading a cached plan replayed every chunk's branching
forecast to recheck its `branch_max` (0.38 of 0.43 s per load on a 7-chunk
jerk plan; the CLI loads it twice per file). The cache key and memory model
version already cover every input of the forecast, so loading trusts the
cached value: 2 ms per load.

The 400-720 Hz part of that 720 Hz search (2^26 samples, 30 GB, CUDA) runs:
6 chunks at batch 65536 with 16 to 54 seed slices, planned in 11 s; 2 runs
searched in 994 s (about 8 minutes per run, so about 4.4 hours for 32 runs),
no overloads, device peak 29.9 GB (nvidia-smi, CUDA context included) and
1.1 GB of host memory.

Chunk bounds and a weak signal: on that 10-500 Hz search a weak real signal
at 280.14 Hz (score 8 or more in about a third of the 32 runs) was recovered
in 11 runs by the old 4 GB plan and in 5 by the new one. Searching single
chunks around it, without overloads: the old chunk's exact bounds gave 11,
the same chunk sliced or not gave identical final leaves, and the same chunk
with its bounds rounded by 4e-5 Hz gave 6. Other bounds gave 1, 5 and 11, and
the widest chunk of all (249-504 Hz, from a 30 GB plan) 19. A chunk's FFA
grid is laid out from its limits, so any change of the bounds moves every
grid point; a signal near the thresholds is caught or not by where the
points fall. Recovery has no trend with width or f_max, so the chunk width
is not a sensitivity lever. That search ran circular at eta 2, where the
loss is largest (next paragraph); at eta 1 the same signal is found in 31 of
32 runs.

Tolerance eta and a real signal (S/N about 20 when folded): on one chunk
around it, 32 runs, the runs scoring 8 or more and the median best score
were, for a jerk search, 29 / 18.2 at eta 1, 26 / 16.7 at 1.25, 22 / 14.6
at 1.5, 20 / 10.1 at 1.75 and 18 / 11.1 at 2; for a circular search 31 /
18.1, 31 / 18.0, 28 / 14.3, 20 / 10.5 and 2 / 0 (wall time of the whole
command, planning included: 127, 58, 39, 21 and 15 s). The jerk search
loses smoothly; the circular one keeps eta 1 sensitivity to 1.25 and loses
the signal at 2. Pick eta from such a curve, measured on the search's own
configuration.

Counting circular leaves by basis (`level_stats_circular`): on that chunk,
CUDA, 4 runs of 127 stages, a pass over each stage's survivors after the
stage cost 0.27 s of 15.4 s (1.8 %), whether it used Thrust counts or one
kernel with warp ballots: the cost is the extra strided read of every leaf.
Counting in the transform kernel, which already holds each leaf and its
class, costs nothing measurable (15.43 vs 15.46 s, three pairs, run-to-run
spread 0.1 s), and the per-level counts copy back once per prune instead of
syncing every stage. Writing the basis code into the leaf costs nothing
measurable either (0.3 %, inside the spread).

`ep.p_orb_max` (circular searches; docs/memory.md) kills a leaf only once its
cell, widened by `validation_significance` (5) widths, is wholly a slower
orbit, so it bites only when the snap is measured to a fraction of
`omega_min^2 |accel|`, that is for a limit close to the observation length.
Injections (2^24 samples, T = 1074 s, 100 Hz, S/N 25, circular orbits with
m_c = 0.3 at four orbital phases, `p_orb_min` = T, 8 runs, CUDA):

- limit 2000 s (1.9 T): leaves -0.6 to -4.6 % for orbits inside it and -0.2
  to -1.1 % for orbits of 3000 and 6000 s, which keep their best S/N;
- limit 1300 s (1.2 T): leaves -7 to -26 % inside it, -3 to -13 % for orbits
  of 2000 s, whose best S/N falls by 4.7-6.6 at three of four phases, and
  -2 to -4 % for orbits of 4000 s (snap never resolved), which keep theirs;
- orbits inside the limit (0.9 and 1.0 times it, 16 cases) keep their best
  S/N in every case. The best score of 7 of their 128 runs changed, and 3 of
  the 16 cases lost one run scoring 8 or more. In each changed run the leaf
  removed was a partial match scoring at most 11.4, 6.8-41 snap widths from
  the true orbit (`snap = -omega^2 accel`); in the 43 unchanged runs scoring
  15 or more the best leaf lies within 0.7 widths of it and passes the limit
  with a margin of at least 17 %, also at 1.0 times the limit.

A CPU search at the 1300 s limit behaves alike (leaves -13 %, best S/N kept,
one run fewer at 8 or more). On a real 280 Hz binary pulsar whose detections
all sit in the Taylor channel (snap unresolved; 5500 s observation, 32 runs,
272-318 Hz, eta 1), limits of 80000, 40000 and 20000 s left the recovery
unchanged (31 of 32 runs, median 18.06) and cut the leaves by 0.003, 0.15
and 2.0 % (wall time 128, 128, 126 s against 128 s). At such settings the
limit is nearly inert; restricting the children at branching with the same
margin would remove the same leaves earlier, so it would be as inert.

The validation's orbit checks prune hard but lose orbits at the period
limit. Injections (2^24 samples, T = 1074 s = `p_orb_min`, 100 Hz, S/N 25,
crackle order, m_c_max 5, eta 1, 16 runs, CUDA) at P_orb = 1.0, 1.1, 1.3
and 2.0 T, four orbital phases, with a light (0.3 M_sun) companion and with
m_c = m_c_max, m_p = m_p_min (the mass limit), were searched with the
`p_orb_min` and mass checks as they are (the point estimate
`omega^2 = -snap / accel`), with both widened by `validation_significance`
cell widths (kill only if `|snap| - k dsnap > omega_max^2 (|accel| +
k daccel)`, or if `|accel| - k daccel` exceeds the mass limit at the cell's
largest `omega^2`), and with both removed (a scratch build). Removing them
leaves 1.3-2.8 times as many leaves; widening them, 1.09-1.31 times. At
P_orb = `p_orb_min` the checks as they are lower the best score in 6 of the 8
cases (by 2.1-5.5) and lose runs scoring 8 or more in 5; widened, they recover
as much as removing them does (same best score in all 32 cases). From
1.1 `p_orb_min` the widening changes no best score. The widened checks are
the default since 2026-11-18. Rerun with the resolve fix below (runs scoring
8 or more, of 512): 350 as they were, 361 widened, 370 removed; at P_orb = T
the old checks lowered the best score in all 8 cases (by 0.7-4.4), the
widened ones in none. Each of the 9 runs the widened checks lose against
none had its best leaf off the orbit (a CPU trace of one: every leaf only
the unchecked search kept is 10 or more of 16 bins rms from the orbit and
implies a period of 0.76-0.89 T). On the real 280 Hz binary pulsar (one
chunk, 32 runs, eta 1) the widened checks keep the recovery (32 of 32,
median 18.06) with 6.6 % more leaves and 8.5 % more wall time (139 against
128 s, two pairs). Most of the loss of
compact orbits is elsewhere: without an orbit the same search finds the
signal in 14 of 16 runs (median best score 18.9); with the heavy companion
at P_orb = T, even without the checks, in 4-9 runs (median 0-8.5). Traces of
lost runs (CPU, no checks, every leaf of every stage against the true orbit,
frequency included) show two losses, the same with and without the checks:

- a run referenced at the series edge moves its reference epoch by a
  segment (4.2 s) every stage; while the snap cell is unsplit its leaves
  carry the box-centre snap, the transforms shift the jerk by the snap
  error each stage and the aggressive tile does not widen cells, so the
  orbit leaves its cells from about stage 15 and the run loses it by
  stage 41 (traced before the resolve fix below). Without the checks, runs
  referenced at segments 0-16 or 110-127 find this orbit in 5 of 24, the
  others in 25 of 40 (after the fix). Accepted as the cost of the
  aggressive tile: the remedies (mid-only references, holding the
  reference epoch, more snap cells, widening) cost run independence, a
  start-independent volume or more volume.
- a mid-series run (reference segment 42 of 128, after the resolve fix
  below) has no drift: a leaf whose phase matches the orbit to 0.2-0.9 of
  16 bins rms over the span survives to stage 33, but scores only 0.1-0.8
  above the thresholds (5.22 at stage 33 against 5.09) and falls below at
  stage 34, a stage without branching. The no-orbit control's leaf, matching
  to 0.3-0.5 bins, scores 9.0 there. Already at stages 2-5 the matched
  orbit leaf scores 4.0 falling to 2.6 against the control's 4.0-4.6 at the
  same match. Not explained yet: such losses come in contiguous blocks of
  reference segments that move with the orbital phase (all of 0-59 for one
  phase), like the known loss of runs referenced near the orbit's nodes.

Frequency of the moving-grid resolve (2026-11-18): on the moving grid a leaf
keeps its seed's f0 and carries its own frequency offset in its velocity,
but the pruning-stage resolves took the added segment's frequency from the
velocity change since t_init, dropping the leaf's offset there, so a fold
could use a neighbouring frequency cell; its phase was right. Resolving from
the leaf's absolute velocity at the added segment (every basis, CPU and
CUDA; the ascend resolves were right) changes no FFA output, and recovery
only within run-to-run jitter. On the 32 injections above, with the checks
as they are: runs scoring 8 or more 341 -> 350 of 512 (16 cases up, 9 down;
best score 10 up, 8 down), leaves +8 %. On the real 280 Hz signal at eta 1
(one chunk, 32 runs): jerk 29 of 32 before and after (median 18.21; 1 run
gained, 1 lost, 3 lower), circular 31 -> 32 (median 18.06), wall time 128 s
both. Results earlier in this file were measured before this fix, except the
mid-series trace and the edge counts above. Leaves on the real chunk:
unchanged (jerk +0.9 %, circular -0.02 %); on the injections they rise or
fall per case.

Reserve of a slice (docs/memory.md): on the 495 Hz chunk above, which holds a
bright pulsar, the busiest slice held 65-100 cells' worth of leaves beyond
its noise forecast at 32 and 64 slices (the room for one CUDA batch covered
it). At 700 Hz (2 runs, 30 slices) the busiest slice peaked at 13.2 M live
leaves against a noise forecast of 28.7 M, the mean slice at 9.6 M. A
reserve of 128 cells (23 M leaves there) turned a 0.5 Hz band at 8 GB into
537 minimum-width chunks of about 1500 slices; 32 cells plans it as 2 chunks
of up to 48 slices. A reserve of 1/16 of the whole chunk's forecast made every
slice of the 720 Hz search mostly reserve (64 slices at batch 32). Wide
sliced chunks without the FFA share cap pushed the shared FFA buffers to
about 23 GB and the 720 Hz search no longer fitted.

### Dynamic threshold scheme

The method is described in [dts.md](dts.md); this section holds its
measurements. The bank descent is the only method. "Production pattern" means
a 127-stage branching pattern of an EP plan. Schedules are always judged on
samples that chose nothing. Two things to know when comparing numbers:

- Costs C measured before 2026-12-15 use the old S/N unit (the L2 norm of the
  profile, not the boxcar S/N), so they are larger than today's for the same
  `snr_final`. Compare the ratios, not the values.
- `legacy`, `robust`, `improved` and `shared` are the grid searches the descent
  replaced ([dts.md](dts.md#history)). They appear only as a yardstick.

#### Cost of one design

Constructor and `solve()`, production pattern, S/N 10, `min_pd` 0.1, `pin`,
cold start (2026-12-25, L40, median of 16 seeds; one seed on the CPU):

| nbins | 16 | 32 | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|---|---|
| CUDA, 1 host thread (s) | 0.13 | 0.15 | 0.20 | 0.30 | 0.33 | 0.49 | 0.89 |
| CUDA, 4 host threads (s) | 0.15 | 0.16 | 0.20 | 0.30 | 0.32 | 0.49 | 0.89 |
| of which host moves (s) | 0.06 | 0.06 | 0.07 | 0.05 | 0.05 | 0.05 | 0.06 |
| of which noise genealogies (s) | 0.03 | 0.03 | 0.03 | 0.05 | 0.05 | 0.07 | 0.13 |
| CPU, 4 threads (s) | 2.6 | 3.0 | 6.4 | 11.4 | 14.6 | 24.6 | 44.8 |

The rest is the signal samples: 2^15 trials for the moves and 2 × 2^17 for the
pin and the report. More than one host thread does not help a CUDA design. A
CUDA design peaks at 0.45 / 0.52 / 0.69 GB of device memory at 64 / 256 / 1024
bins including the context, and a CPU design grows host memory by 41 / 115 /
437 MB (2026-11).

What keeps it fast:

- **Genealogy passes in tiles.** The forward pass (about 30 evaluations of 10^6
  entries per solve) and the block deltas copy the parents' bits of 256 slots
  into a buffer, so that the comparisons and sums over them vectorize; the
  forward pass also has an AVX-512 path. On 8192 trials × 127 stages one
  forward pass went from 1.85 to 0.46 ms (0.99 ms without AVX-512) and one set
  of block deltas from 1.8-2.5 to 0.4-0.5 ms. Host moves fell from 0.09-0.15
  to 0.05-0.07 s per solve and a CUDA solve by 4-35 %, with bit-identical
  schedules.
- **Vector normals on the CPU.** `NormalSampler::generate` steps 16 (AVX-512)
  or 8 (AVX2) words of the PCG32 stream at a time by jumping the generator
  ahead: 1.3-1.8 ns per draw instead of 4.2-4.5 ns (AVX-512), same bits. The
  signal samples are 1.7 (64 bins) to 1.9 times (256, 1024 bins) faster. A
  whole CPU design (one seed, 4 threads) went from 6.8 to 6.1 s at 64 bins and
  from 18.4 to 14.9 s at 256, and did not gain at 16 (2.5 and 2.6 s).
- **CPU trials in tiles.** Signal and noise trials are simulated and scored in
  tiles of 64 per thread, more below 256 bins (2^14 / nbins), so that setting up
  the scorer does not show. The signal trials need about 3 MB at 1024 bins
  instead of 3.2 GB of folds. The noise evaluation cannot tile across stages,
  because the resampling reads the whole previous stage: it runs one parallel
  region per stage, keeps the survivors as row numbers instead of copying their
  folds, and each thread touches first the pages it writes. At 8 threads
  `evaluate()` takes 0.131 s instead of 0.170 at 16 bins, 0.146 instead of 0.182
  at 64, 0.51 instead of 0.85 at 256 and 0.49 instead of 0.73 at 1024. A whole
  design takes 0.61 / 1.32 / 2.93 s instead of 0.83 / 1.64 / 3.52 at 16 / 64 /
  256 bins. On 1 thread `evaluate()` is unchanged within 3 %, and a design takes
  3.3 s instead of 4.0 at 16 bins and 9.2 instead of 9.8 at 64. Same bits for
  any thread count (EPYC 9654).
- **Register scorer.** At 32, 64 and 128 bins one thread scores a `boxcar_glrt`
  trial, fully unrolled, with the prefix sum in registers
  (`RegScorer<128, *>` at 128 bins).
- **Warp scorer.** Everything else above 64 bins (256 bins and more, and the
  WLSE and double-boxcar scores at 128) has a warp score one trial, with the
  prefix sum in shared memory instead of spilled thread-local memory. It gives
  the bits of the one-thread path, and both come from one source: merging the
  boxcar, WLSE and double-boxcar scorers of the two paths left `evaluate()`
  within 1 %, except WLSE at 32 and 64 bins (1-3 % slower).
- **Pruned signal samples.** Above 128 bins the pin and report banks drop dead
  trials (compaction every 8 stages) and need two fold buffers instead of the
  stage × trial score matrix.
- **Host bookkeeping.** A 64 × 32 cache-blocked transpose of the signal sample
  avoids set aliasing at 2^15 trials, `pin_shift` scans only the trials above
  the pass's reference, and OpenMP is used only for sets of several blocks.

#### Accuracy

The acceptance suite (`solve_suite.py`, 64 bins, 8 seeds, L40, 4 host threads,
2026-12-25):

| case | policy | Pd (min-max) | C (geomean) | cv of C | time |
|---|---|---|---|---|---|
| production, target 0.1 | `pin` | 0.101-0.104 | 7.98e3 | 0.024 | 0.18 s |
| | `free` | 0.101-0.104 | 8.01e3 | 0.024 | 0.26 s |
| production, target 0.05 | `pin` | 0.051-0.053 | 1.98e3 | 0.027 | 0.18 s |
| | `free` | 0.051-0.053 | 1.93e3 | 0.033 | 0.24 s |
| 32 segments, S/N 6.0, target 0.1 | `pin` | 0.099-0.102 | 3.15 | 0.004 | 0.05 s |
| | `free` | 0.169-0.196 | 5.05 | 0.042 | 0.10 s |
| 16 segments, S/N 8.1, target 0.1 | `pin` | 0.100-0.102 | 2.00 | 0.000 | 0.03 s |
| | `free` | 0.583-0.605 | 2.66 | 0.011 | 0.07 s |
| 8 segments, S/N 8.1, target 0.5 | `pin` | 0.502-0.504 | 2.01 | 0.000 | 0.02 s |
| | `free` | 0.820-0.863 | 2.20 | 0.014 | 0.04 s |
| 4 segments, S/N 10, target 0.9 | `pin` | 0.901-0.903 | 4.14 | 0.000 | 0.02 s |
| | `free` | 0.997-0.999 | 4.15 | 0.001 | 0.03 s |

On short trees `free` settles above the target because C / Pd is lower there.

- Pd jitter across targets, bins and patterns (`pd_policy = "pin"`, 21
  patterns: 2/3/5-parameter 127-stage at 16/64/128/512/1024 bins, 64-stage, and
  five 8-32 stage patterns × 8 seeds = 168 solves per target, judged on 2^17
  independent signal trials and 2 × 2^16 noise trials):

  | target | SE (2^17) | judged Pd range | Pd / target | (Pd - target) / SE | < target - 3 SE | `short` | C cv (med / max) |
  |---|---|---|---|---|---|---|---|
  | 0.01 | 0.00027 | 0.0094-0.0113 | 0.939-1.134 | -2.2 to +4.9 | 0 / 168 | 0 | 0.038 / 0.091 |
  | 0.02 | 0.00039 | 0.0193-0.0219 | 0.965-1.097 | -1.8 to +5.0 | 0 / 168 | 0 | 0.030 / 0.074 |
  | 0.05 | 0.00060 | 0.0490-0.0529 | 0.979-1.058 | -1.7 to +4.8 | 0 / 168 | 0 | 0.019 / 0.067 |
  | 0.10 | 0.00083 | 0.0976-0.1038 | 0.976-1.038 | -2.9 to +4.6 | 0 / 168 | 0 | 0.015 / 0.045 |
  | 0.20 | 0.00110 | 0.1980-0.2051 | 0.990-1.026 | -1.8 to +4.6 | 0 / 168 | 0 | 0.010 / 0.034 |
  | 0.50 | 0.00138 | 0.4966-0.5064 | 0.993-1.013 | -2.4 to +4.7 | 0 / 168 | 0 | 0.008 / 0.040 |
  | 0.90 | 0.00083 | 0.8983-0.9047 | 0.998-1.005 | -2.1 to +5.7 | 0 / 168 | 0 | 0.008 / 0.027 |
  | 0.99 | 0.00027 | 0.9900-0.9916 | 1.000-1.002 | -0.2 to +5.9 | 0 / 168 | 0 | 0.020 / 0.055 |

  Every one of the 1,344 solves lands inside `target + 2 SE ± 5 SE` with zero
  `short` deliveries. High-bin low-cost trees (2-parameter, 1024 bins, 16
  seeds at target 0.1) stay strictly unimodal at Pd 0.1006-0.1029 (sd 0.0006,
  C cv 0.026).
- Distance to repeated restarts (no global-minimum guarantee): restarting a
  cold `pin` solve four times from its own z-scores on fresh samples across 12
  patterns (16/64/128/512 bins × 2/3/5 parameters) gives best-of-4 / cold L =
  0.990 (geometric mean, 0.971 worst; single restarts scatter 0.971-1.074).
  A stronger reference finds more: the best judged C of three cold solves
  and six chained restarts with 2^17 signal trials, 2^15 noise trials per
  genealogy and finer steps (0.1 / 0.05 / 0.025 / 0.0125), every schedule
  re-pinned to Pd 0.1 + 2 SE and judged on fresh samples (14 patterns:
  127 stages at 16 / 64 / 256 / 1024 bins x 2 / 3 / 5 parameters, a 64- and
  a 32-stage truncation). Cold over best of nine: 1.071 geometric mean
  (1.036-1.127; 1.04-1.10 on 127 stages, 1.12-1.13 on the truncations); the
  first restart alone (no selection) is 1.016 of the best, so a cold `pin`
  solve costs about 1.05 of what one such restart reaches. This is an upper
  bound on the optimum, not a lower one; seed scatter of C is within
  0.95-1.05 (mostly +/-1.5 %).

#### Choices of the method

Unless a row says otherwise, C is relative to a six-pass solve from the flat
start (4096 trials at margin 0.4 and step 0.2 twice, then 8192 at 0.3/0.1 and
at 0.2/0.05 twice each), the plan of the first version. Times in this part are
from before the host speed-ups above; the ratios still hold.

**Start by measurement, levels that repeat (the default plan).** Because the
solutions share a shape, a fixed smooth z-profile (2.0 at the first stage, 0
after 4 % of the stages, -0.1 after 16 %, 1.7 at the last one) is a second
candidate start next to the flat one; both are pinned and evaluated on the same
4096 noise trials and the cheaper one is taken. On the 127-stage patterns the
shape costs 1.1-6.8 times less than the flat start and is chosen in 25 of 26
cases (targets of 0.05, 0.1 and 0.5; at a target of 0.9 the flat start is 1.4
times cheaper); on 4-32 segments the flat start is cheaper in 4 of 5 cases (the
shape, forced there with three passes, ends up to 49 % above, at 8 segments).
The plan is one pass per level (0.4/0.2 all blocks, 0.3/0.1 blocks up to 32,
0.2/0.05 blocks up to 8), a level running a second time when its first pass
lowered the genealogy's cost by more than a fraction r. C relative to the
six-pass plan, 12 cases (3 short, 9 of 127 stages) × 3 seeds, judged on
independent samples:

| plan | C / six-pass (geomean) | worst case | median time | passes on 127 stages |
|---|---|---|---|---|
| six passes, flat start | 1 | | 234 ms | 6 |
| measured start, r = 0.10 | 0.988 | 1.008 | 189 ms | 4-5.3 |
| measured start, r = 0.15 | 0.993 | 1.008 | 178 ms | 4-4.7 |
| measured start, r = 0.25 (default) | 0.996 | 1.022 | 156 ms | 3-4.3 |
| measured start, never repeat | 0.995 | 1.022 | 144 ms | 3 |
| flat start only, r = 0.15 | 1.010 | 1.043 | 178 ms | 4-5.3 |

What a pattern outside this family gets is the flat start with the same
levels. Forced on the 26 cases of 127 stages (one seed each): C 1.023 of the
six-pass plan (worst 1.16, a 5-parameter pattern at 32 bins; 4.3 passes on
average), against 0.995 (worst 1.05, the target of 0.9) for the default.
With r = 0.15 the flat start alone was 1.010 (worst 1.04) in the table
above: lower r if such patterns matter more than 20 ms. (The wider first level
and the analytical start below came later.)

**Wide first level from the flat start.** The wider first level of `"free"`
(4096 trials, margin 0.8, step 0.4, every block size) under `"pin"` too,
whenever the flat start is chosen. A pass moves a threshold by at most its
level's margin, and from the flat start the late thresholds have to fall further
than 0.4 (the margin wall). Measured 2026-12 on the CPU against main `33b9a345`,
12 seeds per case, 64 bins, target 0.1 unless given. Each schedule is judged at
equal Pd: a common shift to `min_pd` on 2^18 fresh signal trials, then C on 2^19
fresh noise trials. C with the level over C without (geometric mean):

| case | flat start | C new / old | seeds cheaper | passes old / new |
|---|---|---|---|---|
| production, first 16 stages | 12 / 12 | 0.999 | 11 / 12 | 3.0 / 4.0 |
| production, first 32 stages | 12 / 12 | 0.971 | 12 / 12 | 3.8 / 5.0 |
| production, first 36, 40, 44, 48, 52 stages | 12 / 12 each | 0.922-0.934 | 12 / 12 each | 3.8-4.0 / 5.0-5.3 |
| production, first 56 stages | 9 / 12 | 0.936 | 9 / 12 | 4.0 / 4.9 |
| production, first 60-112 stages, all 127 (targets 0.1, 0.05) | 0 / 12 each | 1 (bit-identical) | | unchanged |
| 4 segments, S/N 10, target 0.9 | 12 / 12 | 1.000 | 0 / 12 | 3.0 / 4.0 |
| 8 segments, S/N 8.1, target 0.5 | 12 / 12 | 0.999 | 12 / 12 | 3.0 / 4.0 |
| 16 segments, S/N 8.1 | 12 / 12 | 0.998 | 12 / 12 | 3.0 / 4.0 |
| 32 segments, S/N 6.0 | 12 / 12 | 0.949 | 12 / 12 | 3.0 / 4.3 |
| 32 segments, S/N 8.1 | 12 / 12 | 0.964 | 12 / 12 | 3.0 / 4.0 |

Over the 153 flat-start solves C is 0.957 of before (worst 1.001); the 99
smooth-start schedules, and `"free"`, are bit-identical. Where C falls by
3 % or more, the last quarter of the thresholds ends 0.47-0.84 S/N lower at
equal Pd. The extra pass adds at most 0.05 s to a solve (1-6 %, 4 CPU
threads). The level follows the start, not a length: with the scoring of
main `9b41b25c` the start switched at about 48 stages instead of about 56,
and the flat-start solves gained about as much (0.964, 121 solves). From
the smooth start the level does not pay: C 1.003 on 64 stages and 1.031 on
all 127 (a research copy of the descent, the `9b41b25c` scoring, 6 seeds).

**Analytical start and paired audit.** Branching-aware analytical start
(`analytical_start`, ~1-2 ms on host) plus a 2-bit union-reference paired audit
(`paired_union_audit`) with the multi-stage Lee–Whiteley distinct-ancestor
variance gate (`κ = 1.645`, `eff_roots >= 32`, `max_root_share <= 0.10`)
guarding a frozen 1-direction / analytical-rollback challenger (`t ∈ {0.25, 0.5,
1.0}`) on cold solves. Measured 2026-12 on the CPU (2 threads) against `a2c92d6`
across 22 cases (4-6 widely spaced seeds per case, 2 at 256 bins; judged on
fresh 2^17 H1 and 2^17 H0 trials, plus equal-Pd shifted C for `"pin"`):

| case | Ceq new / old (`pin`) or L new / old (`free`) | C new / old | passes old / new | audit accepts |
|---|---|---|---|---|
| production 127, S/N 10, `min_pd` 0.10 (`pin`) | 1.014 | 1.005 | 3.8 / 4.2 | 0 / 4 |
| production 127, S/N 10, `min_pd` 0.05 (`pin`) | 1.009 | 0.997 | 3.5 / 3.7 | 0 / 4 |
| production 127, S/N 7.5, `min_pd` 0.10 (`pin`) | 0.978 | 0.983 | 5.0 / 5.2 | 0 / 3 |
| production 127 reversed, S/N 10 (`pin`) | 0.992 | 0.998 | 4.0 / 3.0 | 2 / 2 |
| production 127, `final_threshold` 7.0 (`pin`) | 0.983 | 1.013 | 3.8 / 4.0 | 0 / 3 |
| production 127, 16 bins (`pin`) | 0.959 | 0.964 | 4.5 / 4.2 | 4 / 4 |
| production 127, 256 bins (`pin`) | 1.000 | 1.000 | 4.0 / 4.0 | 0 / 0 |
| production 64 (`pin` / `free`) | 0.985 / 0.995 | 1.000 / 0.994 | 4.0 / 4.2-4.7 | 0 / 1, 0 / 0 |
| production 48 (`pin`) | 0.996 | 0.997 | 5.2 / 3.8 | 0 / 1 |
| production 32 (`pin` / `free`) | 0.998 / 0.995 | 0.997 / 1.011 | 5.0 / 3.0, 6.2 / 5.7 | 3 / 6, 2 / 6 |
| 32 segments, S/N 8.1 (`pin` / `free`) | 0.987 / 0.998 | 0.987 / 0.999 | 4.0 / 3.0, 5.0 / 4.7 | 2 / 6, 0 / 5 |
| 32 segments, S/N 6.0 (`pin` / `free`) | 0.997 / 0.999 | 0.994 / 1.028 | 4.3 / 3.2, 5.3 / 4.8 | 0 / 3, 0 / 4 |
| 16 / 8 / 4 segments (`pin` and `free`) | 0.999-1.000 | 0.999-1.000 | 4.0-5.0 / 3.0-4.2 | 0 |

Analytical starts use a 10 % repeat threshold (instead of 25 %) because they
start closer to the optimum and otherwise stop at 3 passes prematurely on
mid-length patterns (`prod64_free` was 1.048× at 25 % vs 0.995× at 10 %).
Zero regressions across all 22 cases; `evaluate()` is untouched. Lee–Whiteley
variance estimates matched empirical variance over 16 seeds within 3-9 % in SE
at both S/N 10 and S/N 7.5 with zero negative estimates.

**Sample sizes and moves.**

- Multi-scale block moves. Single-stage moves stall 5-8 % above `robust` at
  `min_pd` 0.02: consecutive late stages score nearly the same fold and one
  threshold cannot move alone.
- 2^15 signal trials for the descent (2^14 costs 2-7 % of C); 4096-8192
  noise trials per genealogy with the block sizes limited in the late
  builds: 0.5 % above builds of 2^14-2^15 trials with every block size
  (geometric mean over 9 cases, within the seed scatter) at 270 ms instead
  of 720 ms.
- Restricting the backward subtree pass to the trials above their own
  threshold whose ancestry passes the lowest threshold a move can reach.
  Restricting it to the currently alive trials is wrong: a trial a downward
  move revives loses its subtree.
- The global-shift block of `"free"` was cut into two half-blocks on every
  second pass (the half-block offset of the other block sizes applied to it
  too). Kept as one block over every stage, measured against the half-block
  version on the same seeds: L(new) / L(old), paired by pattern, target and
  seed, is 1.0003 +/- 0.0006 (geometric mean over 132 cells of 33 patterns x
  targets 0.01 / 0.1 / 0.5 / 0.9, 6 seeds; cells 0.973-1.020, none worse
  beyond 3 SE and 1 %); 2-parameter 1024-bin pattern 1.004 (16 seeds); the
  14 unseen short patterns 0.9995; no solve judged below target - 3 SE. Neutral, and
  kept because it does what the code describes.

**The last threshold (issue #42).** At `min_pd` 0.1 the free last thresholds were
6.0-8.4 with the descent, below a candidate cut of 7 on 51 of 230
patterns (35 of the 170 up to 128 bins). On those 35, judged on
independent samples at equal Pd: raising the last threshold of the free
schedule to 7 and shifting the others costs 3.0 % of C (geometric mean,
-3 % to +14 %); a floor of 7 inside the descent 3.4 %, i.e. 1.004 of that
baseline (0.97-1.03), with the last threshold at 7.00-7.04 and Pd
0.099-0.105. Of the other 135 patterns 131 are bit-identical with and
without the floor; 4 whose free last threshold is within 0.1 of it differ
by -5 % to 0 % in C. Two earlier versions were worse: holding the last
threshold at the given value pulled it down when the free one was higher
(`fap` 0.01 is S/N 3.6-4.8), and not letting a block that holds the last
stage move down once the last threshold sat on the floor ended 1.1 %
above the baseline (29 of 35 patterns worse).
With the last threshold locked on an active floor and the earlier stages
shifted instead, C is 0.999 of that post-hoc baseline on the 170 patterns up to
128 bins (1.009 before), and bit-identical to the free solve whenever the floor
is inactive.

**Warm starts (`DescentOptions::start`).** The solutions of similar patterns are
close, so a solved schedule is a better start than the equal z-score one. C
relative to the full six-pass solve from the default start, judged on
independent samples:

| start | passes | C / full (geomean) | worst | time |
|---|---|---|---|---|
| default | 6 (full) | 1 | | 0.24 s |
| default | last 3 | 1.068 | 1.16 | 0.14 s |
| default | last 2 | 1.20 | 1.61 | 0.11 s |
| neighbouring pattern (43 pairs, same parameters and bins) | last 3 | 0.980 | 1.04 | 0.14 s |
| neighbouring pattern | last 2 | 0.986 | 1.02 | 0.11 s |
| one donor (3 parameters, 64 bins) for 21 patterns of 2-5 parameters, 16-128 bins, thresholds as they are | last 3 | 1.000 | 1.08 | |
| the same donor, thresholds | last 2 | 1.086 | 1.70 | |
| the same donor, as signal z-scores per stage | last 3 | 0.996 | 1.12 | |
| the same donor, as signal z-scores | last 2 | 1.024 | 1.22 | |

Free-Pd warm starts (`pd_policy = "free"`), measured 2026-11-26 (CUDA, the
six quick suite cases, seed 1, warm starts at the cold free optimum shifted
by 0, -0.3, -0.6 and +0.3 S/N, judged on fresh samples). Pinning the start
to `min_pd` first, as before, threw the optimum away: L = C / Pd 6.38
against 5.67 cold (seg16), 4.27 against 4.20 (seg4). Keeping a start above
`min_pd`: 5.66-5.67 and 4.196-4.197, the cold optimum, from every shift;
seg8 3.020 to 3.014; prod within its ±5 % scatter; seg32 0.6-2 % above the
pinned result (39.6-40.2 against 39.4; cold 39.9). Every schedule judged at
or above `min_pd`; `"pin"` schedules are bit-identical.

The warm solves below 1 show that the full solve is about 2 % from
converged. The converged
schedules share a shape in signal z-scores (mean minus threshold over the
standard deviation of the unpruned signal score) on the 127-stage patterns:
0.6-2.6 at the first stage, low a quarter of the way in (-0.3 to 0.8 at
stage 31), 0.4-1.4 half way and 1.3-1.8 at the last stage.

Chains, as a planner would run its regions in order (each pattern started
from the previous warm solution, two passes, C relative to that pattern's
full solve):

| chain | links | C / full (geomean) | first half | second half | worst |
|---|---|---|---|---|---|
| thresholds, one bin count and parameter count, 5 chains | 37 | 0.988 | 0.99-1.00 | 0.96-1.01 | 1.085 |
| z-scores through 16-32-64-128-64-32-16-32-64-128 bins, 2 parameters | 9 | 0.987 | 1.006 | 0.972 | 1.023 |
| the same, 3 parameters | 9 | 0.982 | 0.988 | 0.978 | 0.997 |
| the same, 5 parameters | 9 | 0.982 | 0.969 | 0.993 | 1.040 |

No drift: the chains stay below the full solves. Three passes instead of two
gave 0.975-0.99 on the z-score chains. `EPRegionPlanner` chains its regions this
way.

A shorter plan from the default start (the first two passes, then one each
at 0.3/0.1 and 0.2/0.05) costs 2.0 % more C (worst case 5.7 %) in 70 % of the
time; with hat moves it was 5.2 % more. It can be passed as
`DescentOptions::passes` where the time matters more.

The converged schedules are smooth in z-scores, with no structure following
the branching of single stages (9 patterns, each solved and then warm
started twice): a fall from 1.2-2.6 at the first stage to about 0 within 4-8
stages, a flat minimum of -0.5 to 0.2 up to stage 16-24 (the threshold sits
at the mean signal score there), then a near-linear rise to 1.6-1.8 at the
last stage.

#### In the EP planner

Measured 2026-11 to 2026-12, before the host speed-ups above, against the
previous planner (`shared`, with a re-fit above 128 bins).

The planner on the descent (three production configurations of 2, 3 and 5
parameters — acceleration, jerk and circular orbit — 127 stages, regions of 16
to 1024 bins, target 0.1; `EPRegionPlanner` uses `pd_policy = "pin"` and leaves
`final_threshold` unset so DTS chooses $\gamma_{M-1}$ freely by cost and
`RunLeafReducer::add` enforces `snr_min` strictly after `ascend`; every
region's thresholds judged on 2^17 fresh signal trials and 2 × 2^16 noise
trials at the true bin count):

| | previous design (`shared`, re-fit above 128 bins) | descent, chained (`pin`, warp + pruned H1, free $\gamma_{M-1}$) |
|---|---|---|
| Pd of a region | 0.0997-0.167 | 0.0991-0.1041 |
| C per plan (geometric mean over the regions) | 1 | 0.721 / 0.814 / 0.790 |
| C per region | 1 | 0.538-0.986 |
| Last threshold | 5.5-7.8 | 5.84-7.83 |
| Design, 16 / 32 / 64 / 128 bins (GPU) | 0.11-0.14 / 0.15-0.22 / 0.24-0.27 / 0.44-0.47 s | first region 0.14-0.16 s; chained 0.10-0.15 s |
| Design, 256 / 512 / 1024 bins (GPU) | 1.0 / 3.2 / 12.3 s | 0.18-0.19 / 0.27-0.29 / 0.47-0.54 s |
| Whole plan (GPU, `--plan-only`, warmed) | 30.6 / 18.1 / 29.0 s | 2.6 / 2.5 / 13.2 s |
| Whole plan, 2 parameters, CPU, 4 threads | 444 s | 99.4 s |

- Every region across all three plans is cheaper than the previous design
  (0.538-0.986), with judged Pd 0.0991-0.1041 up to 1024 bins (where the
  previous re-fit drifted to 0.11-0.17). An independent judge (own seeds,
  2^17 signal and 2 x 2^16 noise trials) gives Pd 0.0995-0.1048 and C
  0.721 / 0.810 / 0.790 per plan (per region 0.540-0.968). On the 5-parameter circular plan the
  7 designs of its 10 chunks take 1.4-1.8 s in total; the rest of
  `--plan-only` is seed-grid generation.
- Chained start (previous region's z-scores, two warm passes) against cold
  default solves of every region on the same three plans (16-1024 bins): L
  chain / cold geometric mean 0.969 / 1.002 / 1.001 (per-region 0.938-1.061),
  reducing total DTS time across regions by 17 % / 17 % / 24 % (2.53 -> 2.09 s,
  1.78 -> 1.49 s, 2.32 -> 1.76 s). An independent re-measurement (same seeds
  and samples, own judge) gives 0.968 / 0.993 / 1.015 (per region
  0.933-1.072).
- Other targets (2-parameter plan, every region judged): `min_pd` 0.02 /
  0.12 / 0.3 / 0.9 / 1.0 give Pd 0.0200-0.0219 / 0.1194-0.1244 /
  0.3007-0.3075 / 0.9001-0.9030 / 0.9990-0.9992 (`min_pd` 1 cannot be met and
  is designed at 0.999, with a warning; the peak chunk memory rises from 1.44
  to 21.3 GB).
- Small memory limits shrink the design samples as `sample_budget` sets them
  (2-parameter plan, GPU): at 4 GB, 2^15 signal trials at 1024 bins, Pd
  0.100-0.105, C 0.998 of the 30 GB plan; at 2 GB, 2^14, Pd 0.100-0.106, C
  1.008; at 1.6 GB (2^13 at 1024 bins, 2^14 at 512, 15 chunks), Pd 0.100-0.103
  up to 256 bins but 0.105-0.111 at 512-1024 bins: the pin aims 2 SE above
  `min_pd`, and the SE of 2^13 trials is 0.0033.
- The replan pass (5-parameter plan at a 20 GB limit: 12 chunks, replanned
  with fixed shared FFA buffers; at 12 GB, 16 chunks) reuses the same 7
  region designs, bit-identical to the 30 GB plan (judged Pd 0.0995-0.1030).
- Plan cache: a current cache is loaded without redesign; one of the previous
  version (1.22.0) is rejected with a request to re-plan, and a different
  `min_pd` does not match. `search ep --plan-only` always re-plans.
- Two plans of one configuration hold bit-identical thresholds.
- Peak chunk population (`max_sugg`) relative to the previous design: +4.4 %
  (2-parameter), +34.2 % (3-parameter) and +0.6 % (5-parameter; predicted live
  leaves +28.9 %, +32.2 % and -6.9 %), with the same chunk counts.
- Real-data end-to-end searches of survey observations (`2^26` samples,
  32 runs, L40 GPU, 4 CPU threads, like-for-like growth factors against the
  previous `shared` + refit planner):
  - 3-parameter jerk (`10-720 Hz`, `16-1024` bins, growth factor 2.0, two
    observations): plan `18.6-18.7 -> 2.3 s` (8×), search `8.9-9.2 -> 6.6-6.9 s`
    (-24 %), total `30-31 -> 11.5-11.9 s`, peak RSS `1.13 -> 0.64 GB`. On the
    first observation all 8 known pulsars (including one at 512 bins)
    match to 0.01 S/N; on the second, 6 of 7 match (one drops 0.06 S/N, and one
    marginal off-DM detection at S/N 7.05 is missed). Across 6 neighbouring
    DM/segment files with the same jerk configuration, total known
    pulsar-file detections are 40 (new) against 43 (old): all 40 consistent
    detections match across both planners, while 3 single-file marginal off-DM
    detections at S/N 7.01-7.66 (ranks 1584-2285) are recovered only by the old
    planner.
  - 3-parameter jerk at growth factor 1.5 (11 regions up to 923 bins,
    like-for-like baseline at growth factor 1.5): plan `26.1 -> 3.0 s` (8.7×),
    search `11.5 -> 11.0 s`, total `41.2 -> 17.4 s`. Seven known pulsars
    match closely; the new planner recovers 1 additional pulsar at 923 bins
    (S/N 8.78) that the old planner missed, while missing 2 marginal detections
    (S/N 7.21 and 8.34) that the old planner kept.
  - 5-parameter circular crackle (`10-500 Hz`, `16-512` bins, `eta` 2, growth
    factor 2.0): plan `5.8 -> 1.4 s` (4.1×), search `295.2 -> 181.7 s` (-38 %,
    saving 113 s), total `302.3 -> 185.8 s`; all 3 known pulsars recovered
    (strongest improves by +0.78 S/N, other two identical).
  - Planning only, on the CPU backend (2026-11-27, a cluster CPU node,
    `search ep --plan-only`, no plan cache): a 2-parameter acceleration
    search (`5-720 Hz`, `|a| <= 35`, `16-1024` bins, growth factor 2.0, 8
    chunks, 2^24 samples, 32 runs) plans in 100.6 s at 4 threads (448.9 s
    with the previous planner, 4.5x) and 65.3 s at 8 (307.0 s, 4.7x). A plan
    cache pays this once per configuration and observation length.
  - What the designs predict for the marginal losses: Pd per run of each
    plan's own thresholds on the search's signal model, region by region (the
    jerk plans of growth factor 2.0 and 1.5). At S/N 7.0 the previous design
    held 0.0128-0.0215 and the descent holds 0.0100-0.0171 (0.64-0.92 of the
    previous up to 615 bins, 1.14 at 923); at S/N 8.34, 0.052-0.072 against
    0.050-0.060; at S/N 10 the descent is higher up to 128 bins (0.155-0.166
    against 0.149-0.158). The 32 runs of a search are correlated, so per
    search an S/N-7 pulsar is kept roughly 20-30 % of the time and an
    S/N-8.3 one 60-80 %, under either design. The S/N 7.0-7.7 losses (16, 32
    and 128 bins) fit the 10-25 % lower per-run Pd at S/N 7 there; the 8.34
    loss sits in a 54-bin region where both designs hold the same Pd
    (0.056 / 0.053), so it and the new gain at 923 bins are chance outcomes
    of two different schedules. Matching the previous Pd at S/N 7 needs
    `min_pd` 0.12-0.15: at 0.15 the descent holds Pd(7) 0.018-0.028 at 1.2-1.9
    times the previous plan's C (1.5-1.9 up to 128 bins); 0.2 costs 1.8-3.2
    times.
- Searches of an injected pulse with each planner's own thresholds (the
  jerk search of `bench/scripts/ep/ep_production_cuda.py`: 2^25 samples, 64
  bins, 128 segments, 16 runs, `target_snr` 9.2, `snr_min` 5; the same 100
  noise seeds per S/N for both planners):

  | Injected S/N | Searches that recover it, previous / descent | Runs holding it, previous / descent | Final leaves, previous / descent | Mean sweep, previous / descent |
  |---|---|---|---|---|
  | 9.2 | 76 / 77 of 100 | 0.125 / 0.119 | 453 / 316 | 0.68 / 0.63 s |
  | 10 | 97 / 96 | 0.204 / 0.193 | 1011 / 751 | 0.70 / 0.64 s |
  | 11 | 100 / 100 | 0.344 / 0.326 | 2938 / 2441 | 0.87 / 0.77 s |

  The fraction of runs that keep the pulse at the design S/N is above
  `min_pd` = 0.1 with both, and 5 % lower with the descent (its design Pd
  is 0.099 against 0.101 here), with 17-30 % fewer final leaves and 7-11 %
  faster sweeps. This plan has one region of 64 bins.
- The same harness at 512 bins (20 Hz pulse, jerk search 19-21 Hz, 2^25
  samples, 16 runs, EP default candidate reduction, the same 50 noise seeds
  per S/N; plan Pd 0.1216 previous, 0.1005 descent):

  | Injected S/N | Searches that recover it, previous / descent | Runs holding it, previous / descent | Paired difference | Final leaves, previous / descent |
  |---|---|---|---|---|
  | 9.2 | 50 / 49 of 50 | 0.320 / 0.253 | -0.068 +/- 0.011 | 98 / 91 |
  | 10 | 50 / 50 | 0.481 / 0.406 | -0.075 +/- 0.011 | 101 / 94 |

  The fraction of runs that hold the pulse falls by 16-21 %, as the ratio of
  the design Pd predicts (0.1005 / 0.1216 = 0.83): above 128 bins the
  previous design delivered Pd well above `min_pd` by accident, and the
  descent removes that margin. The injected S/N of this simulator is not the
  design S/N at 512 bins, so compare the two planners only.
- Price of forcing a floor of 7 on the three production plans (cold floored
  against free, judged at equal Pd on the same regions): L 1.032 (1.002-1.091;
  free last thresholds 5.82-6.89), 1.016 (1.000-1.037; free 6.55-7.07) and
  1.002 (0.983-1.040; free 7.08-7.88, inactive on 8 of 10 regions).

#### Against the removed grid searches

Measured 2026-11 on an L40 with 4 host threads, on the acceptance suite and on
230 patterns of a production plan (2, 3 and 5 parameters, 16-1024 bins, mostly
127 stages, `min_pd` 0.1).

- On the long patterns L = C / Pd rises steeply with Pd, so `min_pd` binds
  and any Pd above it is paid for. `shared` delivered Pd 0.102-0.114 for a
  target of 0.1 (its repair only lowers thresholds); the planner's refit
  above 128 bins (a 0.1 S/N upward shift grid ranked by L) delivered
  0.11-0.17. Shifting those schedules to the target saves 6-41 % of C.
- A common shift of either sign to `min_pd` + 2 standard errors on a fresh
  bank (a two-sided pin) brings `shared` to Pd 0.099-0.104. It does not
  remove the cost scatter between seeds (cv 0.10-0.13).
- `improved`: the in-run Pd is 4-19 % optimistic on every pattern, and the
  cost at equal Pd is up to 2× that of `shared`; it is 3-4× faster
  (24 / 67 / 142 ms at 16 / 64 / 128 bins against 109 / 234 / 434 ms for
  `shared` and 281 / 573 / 1021 ms for `robust`).

Suite, 64 bins, 8 seeds (six-pass descent):

| case | mode | Pd (min-max) | C (geomean) | cv of C | time |
|---|---|---|---|---|---|
| production, 0.1 | `shared` | 0.102-0.114 | 5.75e4 | 0.099 | 0.23 s |
| | `robust` | 0.102-0.108 | 5.26e4 | 0.024 | 0.56 s |
| | `descent` | 0.101-0.103 | 4.69e4 | 0.018 | 0.25 s |
| production, 0.05 | `shared` | 0.051-0.056 | 1.29e4 | 0.129 | 0.23 s |
| | `robust` | 0.052-0.052 | 1.14e4 | 0.029 | 0.54 s |
| | `descent` | 0.051-0.053 | 1.09e4 | 0.036 | 0.26 s |

On the plan's patterns the descent's cost was 0.78-1.01 of `robust` pinned
to the same Pd (research prototype, 13 patterns). The library on all
230 patterns, one seed each: every solve `met` (215) or `within_tolerance`
(15), Pd on 2^16 independent trials 0.0985-0.106 for the target 0.1, free
last thresholds 6.0-8.4.

Seed scatter, 22 patterns (2-5 parameters, 16-128 bins) × 8 seeds, each
schedule judged on the same independent samples: Pd 0.0991-0.1044 over the
176 solves (median 0.1014; standard deviation per pattern 0.0005-0.0012,
which is the binomial error of the 2^17-trial pin); cv of C 0.018 (median)
and 0.045 (worst pattern, 5 parameters); the reported Pd within 2.8 % of the
judged one.

- Against the grid modes at equal Pd (same re-pinning and judge; descent 4
  seeds, `shared` / `robust` 2): on costly patterns the descent is cheaper
  (`shared` 1.14-1.35 and `robust` 1.11-1.16 of its C on 5 parameters,
  `shared` 1.01-1.07 on most 3-parameter ones); on cheap and mid-length ones
  the grid modes win by 2-8.5 % (`robust` 0.939 on a 2-parameter 64-bin
  pattern and 0.976 on a 3-parameter 256-bin one, `shared` 0.915 / 0.938 on
  the 64- and 32-stage truncations).

On short patterns (64 bins, target 0.1, 8 seeds; `shared` and `robust` with
`ntrials` 1024, `nprobs` 40 and the `window` guess; judged on 2^17 signal and 3
× 2^16 noise trials), `"free"` uses a bracketing + bisection start search over
Pd (exiting on the first upward probe when L rises on deep trees), a wider
coarse level (margin 0.8, step 0.4) for flat/interior starts, a global-shift
block (one block over every stage, at every pass), and scaled one-sided repair
(`search_pd > target + max(0.15 min(target, 1 - target), 6 SE)`):

| Pattern | `descent` (`free`) L (Pd) | `shared` L | `descent / shared` | `descent / robust` | time |
|---|---|---|---|---|---|
| 4 segments, S/N 10 | 4.20 (0.992-0.994) | 4.21 | 0.998 | 0.998 | 0.027 s |
| 8 segments, S/N 8.1 | 3.01 (0.760-0.780) | 3.02 | 0.996 | 0.998 | 0.037 s |
| 16 segments, S/N 8.1 | 5.71 (0.490-0.523) | 5.75 | 0.994 | 0.996 | 0.055 s |
| 32 segments, S/N 8.1 | 14.05 (0.277-0.324) | 14.28 | 0.984 | 0.995 | 0.084 s |
| 32 segments, S/N 6.0 | 39.63 (0.119-0.177) | 40.93 | 0.968 | 0.984 | 0.077 s |
| production, first 16 stages | 15.13 (0.432-0.459) | 15.45 | 0.980 | 0.996 | 0.054 s |
| production, first 32 stages | 65.80 (0.142-0.152) | 68.13 | 0.966 | 0.987 | 0.078 s |
| production, first 64 stages | 1656 (0.099-0.103) | 1832 | 0.904 | 0.911 | 0.100 s |

On 14 short patterns it was not tuned on (real patterns cut to 6-48 stages
at 16-1024 bins, synthetic ones at other S/N, bin counts and targets
0.02-0.3; 4 seeds) `"free"` is 0.954-1.000 of `shared`'s L and
0.980-1.002 of `robust`'s. Its design time at 1024 bins is 0.59-0.89 s on
127 stages and 0.09-0.39 s on 7-64 stages (`"pin"`: 0.55-0.64 s and
0.05-0.36 s).

#### Do not retry: threshold scheme

| Idea | Why not |
|---|---|
| Hat-shaped block moves (the step largest at the middle of a block, falling to its edges) because the solutions are smooth | In place of the flat moves for blocks of 4 stages or more: C 1.011 of the flat moves' (9 cases × 3 seeds, 1.09 at a target of 0.02). In addition to them: 0.997 for 30 % more time. |
| More fine passes from the default start (four passes at margin 0.2, step 0.05 instead of two) | C 1.003 at 290 ms instead of 230 ms. What the warm chains gain (2-4 %) is not reached by repeating the fine passes on one start. |
| Importance-sampled noise bank (a mixture of boxcar-template tilts, weights instead of resampling) | Agrees with the resampling simulation within 1 % on C, but the effective sample size is about 10^-3 of the trials and falls as nbins^-1.5; a tilt along the pulse profile was worse (10^-4, biased late populations). The genealogy gives the same reuse of one noise sample without weights. |
| `improved` as the initialiser of the descent | Saves about two genealogy builds (6-22 ms) and costs a search of 24-142 ms. The start a fixed number of signal standard deviations below the mean signal score needs no search. |
| Sorting the genealogy by parent, or a branch-free scatter, for the backward pass | The scatter-add costs about 4 ns per element either way. |
| A candidate list for the backward pass when the reference is far below the schedule | With the reference a full margin below, nearly every trial is listed; no gain. |
| Less memory traffic in the genealogy passes: 16-bit parents and survivor lists, no separate "alive before the stage" buffer (14 MB to 9 MB per forward pass) | Bit-identical schedules, `solve()` 124 ms against 125 ms at 16 bins, 145 against 149 at 64, 215 against 227 at 128: the passes are not bound by memory. |
| More host threads for the descent | Only the block deltas run in parallel; the forward and backward passes are sequential over stages, and idle threads spinning between the parallel loops slow them. |
| Smooth-min differentiable genealogy (log-sum-exp survival margin on the noise genealogy and signal sample, optimised with L-BFGS-B and augmented Lagrangian) | C 1.108 of the block coordinate descent on the 127-stage production pattern (6.8 s on CPU against 0.08 s for the host moves): per-element exp/log evaluations and flat gradients on sparse late-stage survivor trees lose both time and cost to exact finite-step block counts. |
| Strided outer-trial OpenMP transpose and OpenMP `pin_shift` / `prepare_pass` with early break in `SignalSample` | Reading `stage_major[s * n + t]` with `n = 2^15` (128 KB stride) caused L1/TLB set-aliasing (+35-45 ms), the inner `if (m <= -1.0F) break` prevented AVX vectorisation, and short OpenMP regions slowed 16-64 bin solves by 40-50 % (0.21-0.27 s against 0.13-0.17 s with a 64 × 32 cache-blocked serial transpose and vectorised active-trial `pin_shift`). |
| Unguarded non-local two-group exchange on a wide `margin = 0.8` 8192-trial `NoiseBank` (`exch2`) | Depleted noise paths overfit badly out-of-sample (1.587× cost at `min_pd = 0.05` on 127 stages, CV 0.306). Guarded paired auditing on an independent 2-bit union reference eliminates the overfitting. |
| Jump-ahead normals in plain C++ loops (16 or 32 lanes) instead of intrinsics | Compilers do not vectorize the 64-bit generator and the table lookups together: 5.0-6.6 ns per draw against 4.2-4.5 ns for the scalar loop. |
| `__launch_bounds__(256, 1)` on the one-thread scorers | The compiler then doubles their registers (96 to 226 at 64 bins): the timings on an L40 were mixed, and the doubled register use makes the speed depend on the GPU generation. |
| Passing the noise into the function that loads the fold | The noise is then generated before the loads, whose latency it no longer hides: about 30 % slower on resampled rows. The difference does not show when every trial survives. |
| A faster prefix sum in the warp scorer | Unrolling it by 8 (kept) gives 6 % at 128 bins, 3 % at 256 and nothing above. Leaving the sum out altogether, which gives wrong scores, saves only 10-20 %. |
| Keeping the CUDA simulation buffers and their stream for a whole design, with one signal bank for the pin and its challenger at 128 bins and below | A design takes 0.112 / 0.137 / 0.233 / 0.225 / 0.617 s instead of 0.120 / 0.149 / 0.245 / 0.243 / 0.637 at 16 / 64 / 128 / 256 / 1024 bins (3-8 %), bit-identical, with 24-27 allocations instead of 108-115. Not taken: 8-20 ms per design for about 200 more lines and up to 9 MB more peak memory. |
| Tiles of 64 trials at every bin count in the CPU noise evaluation | Setting up the scorer costs about 1.3 us per tile: `evaluate()` on 1 thread was 22 % slower at 16 bins and 5 % at 64. |
| Software prefetch of the scattered survivor rows in the CPU noise evaluation | No gain within the scatter on 1 thread (16, 64 and 256 bins). |
| A 2^19 pin bank (2026-12-30, wtsp 1.2, 128 segments, 48 seeds, as the next three rows) | Leaves at equal Pd -0.1 ± 0.2 % (64 bins) and 0.0 ± 0.3 % (256) at `min_pd` 0.1. The scatter of Pd halves (0.0009 to 0.0004); design time +30-65 %. |
| 2^16 signal trials instead of 2^15 | 1.0-1.5 % fewer leaves at equal Pd at `min_pd` 0.1 and about 4 % at 0.02, for 0.03-0.06 s per GPU design. Too little to move every threshold; take it if the thresholds change for another reason. A pilot of 2^13 helps only at `min_pd` of 0.02 and below. |
| Best of 8 or 16 designs by simulated detections in any of 16 runs | 0.6 / 0.7 points more pulsars at 64 bins and 0.8 / 1.0 at 256 at equal leaves, for 8-16 designs and a pulsar simulator. |
| Mean of 8 designs | 2.4-3.1 % fewer leaves at equal Pd in simulation, but on 960 injected pulsars -0.8 ± 0.6 points at 64 bins and -0.4 ± 0.5 at 256. |

### Circular crackle–jerk validation and greedy late archive

In `circ_taylor_validate_batch` (CPU and CUDA), validating the `(crackle, jerk)`
pair in the crackle hole (sign, `p_orb_min`, `p_orb_max`, and companion mass
`|jerk| <= x_mass * (omega^2)^(7/6)`) mirrors the `(snap, accel)` checks and
removes unphysical high-omega crackle leaves before they propagate into later
levels. The check is gated on `is_in_hole(..., propagator_significance)` so
outside the hole, where `crackle` is unbranched until `transform()`, stale
crackle values never kill physical snap/accel leaves.

The insulated greedy top-K late archive (`late_archive_top_k`, default `64`,
`0` disables with zero allocations) records the top-K surviving leaves per level
from `M/2` onwards, merges exact global top-K across seed slices, and greedily
extends archived leaves once at the end of each run.

Measured 2026-12-07 on an RTX 6000 Ada (sm_89, driver 550.54, CUDA
12.4, Release build) against `0ace43c` on 2^26-sample circular crackle searches
(`nbins = 16`, `eta = 1.5`, `P_orb >= 1 T_obs`, `m_c <= 10`):

| Workload | `0ace43c` | Crackle–jerk validation (`k = 0`) | With late archive (`k = 64`) |
|---|---|---|---|
| 773–783 Hz, 4 runs, 1 slice (`S/N = 32` circular `P_orb = 9000 s`) | 39.34 s (9564 GFLOPs) | 37.21 s (8979 GFLOPs, -5.4 %) | 37.36 s (+0.15 s, +0.4 %) |
| 685–810 Hz, 2 runs, 6 slices | 77.98 s (21822 GFLOPs, 4 trims) | 74.32 s (20538 GFLOPs, -4.7 %, 3 trims) | 74.58 s (+0.26 s, +0.35 %) |

### Circular branching forecast and tree capacity

The circular branching forecast (`simulate_branching_cells()` in
`lib/core/branching.cpp`) previously multiplied `n_branches[i]` by `0.5` on each
frequency's first `snap` split (`L = 11–12`), assuming
`circ_taylor_validate_batch` immediately rejects half the leaves. Because
validation only kills unphysical `snap` once `|snap| > k * dsnap` (`k = 5`,
roughly 9–10 levels later), the forecast underestimated the live tree by `~2x`
across the tree's peak (`L = 11–20`), causing pure-noise trims in circular
searches. Removing the premature `0.5x` makes the forecast conservative through
the peak and absorbs the early crackle-hole bump as well.

Measured 2026-12-08 on an RTX 6000 Ada (sm_89, driver 550.54, CUDA
12.4, Release build) on `2^26`-sample white noise (`eta = 1.5`, 44 GB limit,
`P_orb >= 1 T_obs`, `m_c <= 10`):

| Band | Before (`defa072` / `5216ccf`) | After |
|---|---|---|
| 685–1000 Hz (`nbins = 16`, 2 runs) | 2 chunks (13 + 5 slices), peak 97.7 % / 124.5 % of `max_sugg`, 231.0 s | 2 chunks (34 + 9 slices), 0 overloads, peak 38.9 % / 51.3 %, 232.7 s (+0.7 %) |
| 515–685 Hz (`nbins = 24`, per run) | 2 chunks (35 + 26 slices), 4–6 overloads/run at L11 (147/32 runs), 325.8 s/run | 3 chunks (64 + 58 + 21 slices), 0 overloads, peak 38.5–42.2 %, 326.7 s/run (+0.3 %) |

### EP FFA tolerance ladder (`[search] eta_ladder`, `EPSearchConfig::with_ffa_eta_schedule`)

Fourier EP searches fold 128 base segments with an internal FFA before pruning.
By default (`[search] eta_ladder = true`), the EP FFA top level and the pruning
tree keep nominal `eta` (leaving seed counts, branching patterns, and DTS
thresholds unchanged), while the FFA levels below the EP top step by `2^(-1/2)`
down to a floor of `0.5` (`{2^(-1/2), 0.5}`). Time-domain EP keeps a uniform
`eta`.

Because low-frequency and moderate-acceleration EP chunks have `n_accel_top = 1`
(frequency-only FFA trees), dropping the floor to `0.25`
(`{2^(-1/2), 0.5, 2^(-3/2), 0.25}`) inflates `max_ffa_buf` by 2.8–3.8x on those
chunks (splitting a 16 GB `2^25` acceleration plan from 4 to 7 chunks, peak
5.79 → 15.05 GB; growing `jerk_10_720_2p26` peak 5.78 → 10.81 GB). Capping the
floor at `0.5` avoids chunk splits (`acc_2p25`: 4 chunks, 9.92 GB;
`jerk_10_720_2p26`: 11 chunks, 6.56 GB; a circular-orbit `2^26` plan: +0.00 GB)
while keeping 85–95 % of the S/N gain and beating both uniform and the `0.25`
floor on cost per detection `L_run = sweep_time / Pd_run`.

Measured 2026-12-11 on an RTX 6000 Ada (sm_89, driver 550.54, CUDA
12.4.131, GCC 12.4, Release build, 16 runs per injection, `min_pd = 0.1`):

| Workload | Uniform (`Pd_run`, sweep, `L_run`, VRAM) | Default `{2^-0.5, 0.5}` (`Pd_run`, sweep, `L_run`, VRAM) | Floor `0.25` (`Pd_run`, sweep, `L_run`, VRAM) |
|---|---|---|---|
| Accel `2^25`, 64 bins, `eta=1`, `ducy=0.10`, S/N 11 (192 runs) | 0.375, 0.643 s, 1.72 s, 1.06 GB | 0.396, 0.658 s, 1.66 s (-3.5 %), 1.49 GB | 0.406, 0.683 s, 1.68 s (-2.3 %), 2.52 GB |
| Accel `2^25`, 64 bins, `eta=1`, `ducy=2/64`, S/N 12 (192 runs) | 0.193, 0.625 s, 3.24 s, 1.06 GB | 0.260, 0.642 s, 2.47 s (-23.8 %), 1.49 GB | 0.255, 0.667 s, 2.61 s (-19.4 %), 2.52 GB |
| Jerk `2^25`, 64 bins, `eta=1`, `ducy=0.10`, S/N 13.5 (192 runs) | 0.641, 0.850 s, 1.33 s, 1.17 GB | 0.708, 0.873 s, 1.23 s (-7.5 %), 1.53 GB | 0.698, 0.898 s, 1.29 s (-3.0 %), 2.56 GB |
| Jerk `2^25`, 64 bins, `eta=1`, `ducy=2/64`, S/N 14.5 (192 runs) | 0.333, 0.805 s, 2.42 s, 1.17 GB | 0.380, 0.824 s, 2.17 s (-10.3 %), 1.53 GB | 0.380, 0.848 s, 2.23 s (-7.9 %), 2.56 GB |
| Circular `2^26`, 16 bins, `eta=1.5`, `ducy=0.10`, S/N 32 (160 runs) | 0.094 (4/10 src), 33.27 s, 354.9 s, 14.89 GB | 0.181 (8/10 src), 33.91 s, 187.1 s (-47.3 %), 14.89 GB | 0.194 (7/10 src), 33.90 s, 175.0 s (-50.7 %), 14.89 GB |

Across `2^24` sweeps (`nbins = 16, 64, 128`, `eta = 1.0–1.5`, narrow `2/nbins`
pulses, 320 run trials/point, CUDA FFA share 5–10 %), the `{2^-0.5, 0.5}`
ladder cuts `L_run` by 7–41 % in acceleration and 12–40 % in jerk; at equal
`Pd_run`, `{2^-0.5, 0.5}` at `eta = 1.25` matches `uniform` at `eta = 1.0`
faster (0.671 vs 0.729 s at 64 bins, accel). On CPU (`2^22`, 16 runs, 4
threads, `eta = 1.0`), it cuts `L_run` by 5.3 % (`o3_n64`) and 11.5 %
(`o3_n128`). Plan caches validate the `"ffa_eta_schedule"` attribute; `m_bseg_ffa_lock`
had 0 failures across 9 production plans (power-of-two and non-power-of-two
lengths).

Residual retention and grid-free DTS `P_d` (issue #39; DTS stays grid-free,
measured with `{2^-0.5, 0.5}` active, `2^23`, 16 runs, `min_pd = 0.10`,
`ref_ducy = 0.10`, default `target_snr = 8.5` accel / `9.2` jerk, 384 runs/pt):

- Canonical `ducy = 0.10` at `nbins = 64, 128` (`>= 6.4` bins wide): residual
  `rho_fin = 0.80–0.98`, and grid-free DTS delivers `Pd_run = 0.13–0.21`
  (`>= min_pd = 0.10`) at `target_snr`.
- Narrow-in-bins regimes (`nbins = 16` even at `ducy = 0.10` = `1.6` bins, or
  `ducy = 2/nbins` at any `nbins`): `rho_seed = 0.80–0.90`,
  `rho_fin = 0.52–0.75` (`eta = 1.0`) and `0.42–0.64` (`eta = 1.5`). At
  default `target_snr`, `Pd_run` drops to `0.018–0.044` (accel, `eta = 1.0`),
  `0.005–0.034` (jerk, `eta = 1.0`), and `0.000–0.008` (`eta = 1.5`).
  `Pd_run = 0.10` is reached near `1.25–1.35 * target_snr` (governed by
  early-level retention rather than `rho_fin`; scaling by `1 / rho_fin`
  overshoots to `Pd_run = 0.28–0.51`).

Do not retry:

| Idea | Why not |
|---|---|
| Uncapped `{2^-0.5, 0.5, 2^-1.5, 0.25}` as universal EP FFA default | Inflates `max_ffa_buf` 2.8–3.8x on `n_accel_top = 1` chunks, splitting 16 GB acceleration plans (`4 -> 7` chunks) and adding ~1 GB VRAM at `2^25` with worse `L_run` than the `0.5` floor. |
| Snap-compensated lookups in EP Taylor jerk resolve (`poly_taylor_resolve_jerk_batch`) | Confirmed `c_jerk = 4/21` in multi-level FFA jerk (`+6.3 sigma` / `+4.3 %` S/N at 3 jerk levels when absorbing `(dt^2/10) * dj` into `v_new` and `(dt^2/6) * da` into `d_new`, not kept because FFA never runs jerk searches). In EP pruning, base segments are `128x` shorter than `T_obs`, so `j * (T_seg/2)^3 / 6` is `O(10^-3)` bins and `da` offsets average out across 128 segments: across `n_accel_init = 1, 2, 13, 19`, `dR` is within `+/-0.002` (`|z| < 0.85`), noisy `Pd_run` is unchanged, and pruning wall time is 1.5–15 % slower. |

### Zero-centred symmetric grids and uniform EP branching

- **Odd counts on symmetric zero-centred ranges (`range_param_count` / `range_param`):**
  When a derivative range is symmetric around zero (`vmin < 0 < vmax`, `|vmin + vmax| <= 1e-12 * (vmax - vmin)`) and `ceil((vmax - vmin) / dv)` is even, the count is incremented by 1 so `0.0` always lands on an exact cell centre rather than a cell boundary. For example, on a `2^26`-sample (`60.235 us`), `16`-bin, `eta = 1.0`, `128`-segment search over `804–1013 Hz` with `|a| <= 1835 m/s^2`, `n_accel_init` moves from even `12` (`a = 0` off by `+/-153 m/s^2`) to odd `13` (`min |a_center| = 0.0`). Frequency ranges (`vmin > 0`) and asymmetric boxes are unchanged.
- **Uniform EP branching across chunk widths (`kBranchShiftRelTol = 5e-2`, `kEPMemoryModelVersion` 20 → 21):**
  Initial FFA frequency grids tile each chunk span via `N_f = ceil(span / d_init)`, making the actual seed width `d_act = span / N_f` slightly narrower than `d_init` by a remainder that depends on arbitrary chunk bounds. With the previous `shift >= eta - 1e-6` trigger, frequency splitting bifurcated between `2^7 = 128` (when `d_act / d_init >= 1 - 1e-6`) and `3^4 = 81` (`1.58x` coarser) on adjacent chunks. Switching all CPU/CUDA EP branching kernels and `generate_bp_*` / DTS forecast simulators to a one-sided signed shift `(d_cur - d_new)` (preventing spurious triggers when `d_cur << d_new`) with threshold `eta * (1 - 5e-2)` (`ratio >= 1.95`) produces a consistent dyadic `2^7 = 128` frequency split product across all tested chunk widths (`676–818`, `804–1013`, `804–1013.123`, and `895.3–905.3 Hz`, `circ_prod` `1.037e15` identical across `804–1013` and `804–1013.123 Hz`, measured 2026-12-12 on an RTX 6000 Ada, CUDA 12.4.131, GCC 12.4).

### Unified GLRT scoring, mirrored widths, DTS calibration, and opt-in double-boxcar

Measured on an NVIDIA RTX 6000 Ada (48 GB, `sm_89`, driver `550.54.14`,
CUDA `12.4.131`, GCC `12.2.0`, Release build, `nthreads = 1` on CUDA and `8` on
CPU) against `main` (`9b41b25`):

- **Single-pulse heteroscedastic GLRT (`score_mode = "boxcar_glrt"`, default):**
  Centered-E + centered-V GLRT with relative exposure floor `eta_floor = 0.1`
  replaces legacy per-bin-normalized `alpha` across all 3D `(E, V)` scorers
  (FFA, EP, `refold`, `inject`, `simulate`).
  - Heavy CUDA EP sweeps (`nbins = 16, 64, 1024`): `1.107–1.118x` sweep time
    (`1.057–1.091x` wall), CPU 8-thread E2E `1.066–1.207x`, peak VRAM
    `0.999–1.001x` (`+0.0–0.1 %`), identical `nbins = 1024` planner chunk counts
    (`12 / 5 / 2` at `4 / 12 / 30 GB`), and `0 B` local/stack spills on all
    fused warp kernels (`nbins = 1024` direct kernel identical at `136` regs,
    `0 B` stack, `64 B` smem).
  - Numerical parity vs FP64: ordinary (`N = 20,480`) max `|CPU - FP64| = 9.56e-6`,
    `|GPU - FP64| = 4.96e-6`, `|CPU - GPU| = 1.17e-5`; adversarial
    (`N = 40,960`, `10:190` skew, `mu0 = 5`, all-zero `V`) `2.76e-4` CPU /
    `2.33e-4` GPU / `8.39e-5` CPU–GPU; `100.00 %` non-tie argmax match, `0`
    NaN/Inf.
  - Null calibration (`N_H0 = 10^6`, `nbins = 64`): `std_w4 = 0.9987–1.0010`,
    `10:190` skew `Delta p99 = -0.011` (legacy `alpha` inflates `+3.25`).
  - Real-survey validation (14 survey observations including RFI and red-noise
    series): `0` known-pulsar S/N losses `> 2 %` (worst `-0.21 %`; gains
    `+1.02 %` to `+3.05 %`), RFI candidate counts flat or lower, and `0.0000 %`
    negative folded `V` bins across `> 10^6` profiles (`min(V)/mean >= 0.063` in
    EP, `>= 0.22` in FFA).
- **Relative exposure floor (`eta_floor = 0.1`) on linear Fourier `V`:**
  On synthetic sharp-gap Fourier ringing (`13`-bin gap, half-bin shift; 4-segment
  random phase), linear `V` with `eta_floor = 0` spikes to `p99 = 5.53`,
  `p99.9 = 7.10`; `eta_floor = 0.1` eliminates all spikes (`p99 = 3.88–3.97`,
  `p99.9 = 4.45–4.52`) at zero extra FFT cost.
- **Mirrored log-odds `floor` widths (`ducy_max` in `(0, 1]`):**
  Global worst nearest-template correlation across `nbins = 16..1024`,
  `ducy_max = 0.2..0.99` (`wtsp = 1.5`) is `0.9042` (`floor`), versus `0.3970`
  for legacy geometric stepping. E2E `ducy_max = 0.2` overhead vs `main` is
  `+1.0 %` (`nbins = 64`) and `+4.5 %` (`nbins = 1024`); dual-extrema at
  `nbins = 1024, ducy_max = 0.8` scans `23` widths in `20` canonical passes
  (`+4.2 %` vs `ducy_max = 0.2`).
- **DTS boxcar `s0` normalization and bin-integrated `erf` profile:**
  `T_new = s0 * T_old` is bit-exact (`0.00e+00`) on CPU and CUDA across
  `descent`, `shared`, and `improved`; noise-free `|score - T| <= 1.91e-6`
  (`nbins <= 256`) and `4.77e-6` (`nbins = 1024`). Replacing point-sampled
  Gaussian H1 profiles with bin-integrated `erf` profiles removes the
  `nbins = 32` `s0` aliasing dip (`0.964 -> 0.861 -> 0.894`, spread `9.34 %`,
  which caused `-3.6` to `-12.1 pp` `Pd` loss) and restores monotonic `s0`
  (`0.934 -> 0.934 -> 0.908`, spread `6.42 %`). Across `2,352` paired GPU EP
  runs per arm (`nbins = 64, ducy_max = 0.8, s0 = 0.8936`), keeping default
  `target_snr` at `{8.5, 9.2, 9.8, 10.0}` in boxcar S/N units raises the
  effective threshold by ~12 % (`-6.46 pp` overall `Pd`, `+30–46 %` `L_run`,
  fewer RFI candidates), while scaling to `s0 * T` (~`{7.6, 8.2, 8.8, 9.0}`)
  matches `main`'s sensitivity frontier (`+0.60 pp` overall, `+1.27 pp` near
  threshold, matched/better `L_run`).
- **Opt-in double-boxcar GLRT (`score_mode = "double_boxcar_glrt"`):**
  Anchored same-width partner scan (`anc_sw`, decimated stride at
  `nbins >= 256`) with static GPU-calibrated `c2(nbins)` (`N_H0 = 10^6`,
  `FAP = 1e-4` for single-stage FFA/refold, `FAP = 1e-1` for multi-stage EP/DTS):
  - CUDA kernel cost `1.19–2.08x` single boxcar (`1.19x` at `nbins = 64`,
    `2.00x` at `128`, `2.08x` at `1024`), `+0 B` extra shared memory, identical
    `nbins = 1024` max batch (`4096`) and peak VRAM (`1306 MB`). CPU/CUDA parity
    across `10,000` profiles: `max |diff| = 2.86e-6`. On 8-thread CPU, routing
    standalone `snr_boxcar_3d_max` through AVX2 `BoxcarScorer3D::score_max`
    brings it to `1.00x` of the fused scorer (`1.28 ms` at `nbins = 64`,
    `10.10 ms` at `1024`), and AVX2-vectorizing Pass 2 reduces CPU double-mode
    kernel cost from `13–23x` to `4.09–5.67x` single boxcar (`nbins = 64..1024`).
  - Single-profile `Pd` (`FAP = 1e-4, nbins = 64, MF_SNR = 6.5`):
    PSR J0737-3039A-like `+12.60 pp`, symmetric interpulse `+28.38 pp`, close
    double `+22.34 pp`, 3-peak `+30.78 pp`, asymmetric-width `+8.86 pp`,
    single-peak loss `-0.44` to `-0.56 pp`.
  - 2,400 paired 128-stage GPU EP jerk sweeps (`nbins = 128, MF_SNR = 11.5`):
    PSR J0737-3039A-like `Pd_run` rises `12.5 % -> 20.8 %` (`+67 %` rel,
    `L_run = 0.78x`), symmetric interpulse `4.2 % -> 14.2 %` (`3.40x`,
    `L_run = 0.44x`), asymmetric `10.8 % -> 16.7 %` (`+54 %`, `L_run = 0.79x`),
    single-peak `L_run = 1.01x`, with `0` overloads across all 2,400 synthetic
    and 12 real-survey sweeps (`1.04–1.21x` wall) and DTS `Pd` calibration error
    `+0.11–0.44 pp`.

- **Double-boxcar `c2` table calibration** (`bench/scripts/score/calibrate_double_c2.py`,
  CUDA, `N_H0 = 10^6` per `nbins`, `ducy_max = 0.2`, `wtsp = 1.5`, seed
  `20261215`, after the decimated partner scan was made to include the last
  partner start): `c2(1e-1)` = `3.44, 4.56, 5.66, 6.80, 7.92, 9.14, 10.42` at
  `nbins = 16..1024` (within `0.02` of the earlier table, seed-to-seed
  standard deviation `0.003–0.005`); `c2(1e-4)` = `5.11, 6.31, 7.28, 8.41, 9.23,
  11.04, 12.17`, against the earlier `5.26, 6.10, 7.60, 8.60, 9.52, 10.79,
  12.37` (deltas `-0.15, +0.21, -0.32, -0.19, -0.29, +0.25, -0.20`; seed-to-seed
  standard deviation over 5 seeds `0.29, 0.14, 0.21, 0.18, 0.27, 0.10, 0.21`).
  Each earlier value lies within `1.2` standard deviations of the 5-seed mean
  except at `nbins = 512` (`2.4`; `10.79` is below the 5-seed range
  `10.93–11.19`). The
  earlier table used a different generator and seed, so the effect of the
  terminal partner offset alone is not isolated.
  Width-grid dependence (same seed; `c2(1e-4)` / `c2(1e-1)`): `ducy_max = 0.05`
  moves `c2(1e-4)` by `+0.22, -0.02, +0.05, +0.56, +0.62, +0.21, 0.00` and
  `c2(1e-1)` by `-0.10, -0.19, +0.02, +0.13, +0.15, +0.11, +0.07`
  (`nbins = 16..1024`); `0.5` lowers it by up to `-1.22` / `-0.57`
  (`nbins = 16`) and `0.8` by up to `-1.90` / `-0.97` (`nbins = 16`; `-0.20` /
  `-0.09` at `nbins = 1024`). The table, calibrated at `0.2`, is conservative
  for wider grids; for `ducy_max = 0.05` the FFA column is up to `0.62` too low
  (more double-branch false alarms) and the EP column moves both ways.

Do not retry:

| Idea | Why not |
|---|---|
| `centred_alpha` (`(E_b - mu_hat V_b) / sqrt(V_b)` into homoscedastic boxcar) as default single-pulse scorer | Saves only `4–9 %` CUDA wall time vs full GLRT while breaking variance calibration on gapped/skewed `V` (`std = 0.715` on gap edges). |
| Even-$N$ `K^2` Fourier multiplier on `V` to suppress Gibbs ringing | Unnecessary: real survey data (`> 10^6` profiles across 14 observations with up to 39 % gapped tails) had `0.0000 %` negative `V`, and `eta_floor = 0.1` eliminates 100 % of synthetic sharp-gap spikes at zero FFT cost. |
| `round` stepping in mirrored log-odds width generator | Fails the `rho >= 0.90` nearest-template correlation gate (`0.8819` at `nbins = 16, 32`); `floor` stepping holds `0.9042`. |
| The earlier Kadane scorer (three fixed biases, no width limit, one variance per profile) in calibrated searches | Inflates `H0` `p99` by `+0.438` (`4.30x` FAP at `nbins = 32, ducy_max = 0.05`) and `+0.210` (`2.18x` at `nbins = 64`), and collapses wide-pulse `Pd` at `D = 0.8` from `90.6 %` to `3.0 %` (`nbins = 256`). The present `use_boxcar_kadane` has none of the three faults ("Kadane as the EP pruning score"). |
| Asymmetric-width `anc_free` partner scan in `double_boxcar_glrt` | Costs `1.94–3.38x` on CUDA (vs `1.19–2.08x` for `anc_sw`) and loses to `anc_sw` on E2E 128-stage EP `L_run` across every tested morphology. |
| Unpenalized `c2 = 0` in multi-stage EP `double_boxcar_glrt` | Inflates DTS complexity by `+53 %` and real-survey final leaves by `+21–65 %` (vs `+11 %` for the `FAP = 1e-1` EP `c2` table). |

- **Opt-in width-marginalised log-sum-exp EP pruning (`boxcar_wlse_oup4`, `boxcar_wlse_ush6`, pluggable `wlse_tau_scale` + `wlse_priors`; `boxcar_glrt` remains default):**
  Measured 2026-12-20 on an RTX 6000 Ada node (CUDA 12.4, GCC 12.4, `Release` preset) comparing `boxcar_glrt`, `oup4` and `ush6` (`wlse_tau_scale = 1`), `oup4-0.78` (`oup4` with `wlse_tau_scale = 0.78`) and `tuned-0.78` (custom `wlse_priors`, also at 0.78):
  - **`tuned-0.78` weight vectors (`ducy_max = 0.3, wtsp = 1.5`, passed via `wlse_priors` with `wlse_tau_scale = 0.78`; not a built-in `ScoreMode`):**
    - `N = 64, SNR = 10.0` (`K = 10`, widths `[1,2,3,4,5,7,9,12,16,19]`): `[0.20722397, 0.16279410, 0.05134252, 0.11784199, 0.07282970, 0.03912630, 0.06293716, 0.09859448, 0.06023920, 0.12707058]` (`SNR = 7.5`: `[0.19693291, 0.16263248, 0.05125625, 0.11764396, 0.07270732, 0.03906055, 0.06490825, 0.10168229, 0.06212579, 0.13105021]`).
    - `N = 256, SNR = 10.0` (`K = 14`, widths `[1,2,3,4,5,7,10,14,20,28,39,54,73,76]`): `[0.16834986, 0.09122813, 0.08733074, 0.08789008, 0.03606770, 0.02335560, 0.05246634, 0.09598389, 0.08179692, 0.02178684, 0.06979469, 0.07137387, 0.03292960, 0.07964574]` (`SNR = 7.5`: `[0.16503392, 0.08917669, 0.08536694, 0.08591371, 0.03525665, 0.02406708, 0.05406462, 0.09890784, 0.08428869, 0.02245053, 0.07027039, 0.07186033, 0.03315404, 0.08018858]`).
  - **PTXAS & correctness:** `0 B` local/stack spills on all CUDA Fourier (`64..1024`), Time, and warp DTS WLSE kernels (`boxcar_glrt` register counts unchanged); `749/749` `ctest` pass; `compute-sanitizer` `memcheck`/`synccheck`/`racecheck` clean; pruning score (`S_wlse`) is strictly separated from reported `M_max` S/N, `harvest_min_snr`, `winning_widths`, and `impulsive_veto`.
  - **Threshold designs, 8 seeds, seven pulse shapes (CUDA):** the 127-stage
    production pattern, `min_pd = 0.10`, `ref_ducy = 0.10`, `ducy_max = 0.3`,
    `wtsp = 1.5`. Every rule's schedule is designed by `solve()` for the same
    problem and seeds, then judged on trials that chose nothing (2^19 noise,
    2^18 signal). `C/C0` is the cost relative to `boxcar_glrt`, both at
    Pd = `min_pd` on the reference pulse only. `Call7` is the cost relative to
    `boxcar_glrt` after the schedule is lowered (by one common offset in units
    of the signal score's standard deviation) until it detects each of the
    seven shapes at least as often as `boxcar_glrt` does; the worst shape sets
    it. It is not a mean over shapes, and the shapes are not held at `min_pd`.

    | bins, S/N | `oup4` `C/C0` / `Call7` | `oup4-0.78` | `tuned-0.78` | `ush6` |
    |---|---|---|---|---|
    | 64, 10 | 0.887 / 0.992 | 0.863 / 1.055 | 0.805 / 0.843 | 0.798 / 1.119 |
    | 64, 7.5 | 0.864 / 0.980 | 0.820 / 1.030 | 0.767 / 0.808 | 0.769 / 1.018 |
    | 256, 10 | 0.762 / 0.939 | 0.700 / 0.991 | 0.726 / 0.835 | 0.713 / 1.145 |
    | 256, 7.5 | 0.745 / 0.942 | 0.682 / 0.955 | 0.692 / 0.803 | 0.699 / 1.123 |

    The tuned rule costs least once every shape is protected; `oup4-0.78` at
    64 bins and `ush6` give up narrow and impulse-like pulses. Short trees
    (8, 16 and 32 segments) are neutral (0.995-1.000).
  - **The seven shapes**, each scaled to the same noise-free boxcar S/N:
    `ref10`, `nar02`, `wid28`, `wid45` (single Gaussians of FWTM 0.10, 0.02,
    0.28, 0.45), `del1` (one bin), `dblS` (two equal peaks of FWTM 0.08 half a
    turn apart) and `dblA` (FWTM 0.06 and 0.10, a quarter turn apart, amplitude
    ratio 0.7).
  - **Pd per shape** (2026-12, CPU backend, S/N 10, one design seed, no common
    offset applied, 2^16 signal trials: binomial error at most 0.0017; the
    8-seed audit above did not record these). Equal boxcar S/N does not mean
    equal Pd: under `boxcar_glrt` itself it runs from 0.023 to 0.237.

    | bins | rule | `ref10` | `nar02` | `del1` | `wid28` | `wid45` | `dblS` | `dblA` |
    |---|---|---|---|---|---|---|---|---|
    | 64 | `boxcar_glrt` | 0.1028 | 0.0491 | 0.0435 | 0.1493 | 0.1548 | 0.2373 | 0.1339 |
    | 64 | `oup4` | 0.1022 | 0.0457 | 0.0435 | 0.1578 | 0.1658 | 0.2440 | 0.1425 |
    | 64 | `oup4-0.78` | 0.1029 | 0.0448 | 0.0427 | 0.1611 | 0.1672 | 0.2428 | 0.1433 |
    | 64 | `tuned-0.78` | 0.1026 | 0.0488 | 0.0433 | 0.1480 | 0.1526 | 0.2479 | 0.1463 |
    | 64 | `ush6` | 0.1032 | 0.0431 | 0.0379 | 0.1540 | 0.1558 | 0.2406 | 0.1362 |
    | 256 | `boxcar_glrt` | 0.1016 | 0.0552 | 0.0225 | 0.1266 | 0.1195 | 0.2084 | 0.1274 |
    | 256 | `oup4` | 0.1013 | 0.0493 | 0.0208 | 0.1329 | 0.1254 | 0.2120 | 0.1300 |
    | 256 | `oup4-0.78` | 0.1018 | 0.0473 | 0.0187 | 0.1356 | 0.1276 | 0.2100 | 0.1312 |
    | 256 | `tuned-0.78` | 0.1007 | 0.0521 | 0.0205 | 0.1256 | 0.1160 | 0.2118 | 0.1273 |
    | 256 | `ush6` | 0.1012 | 0.0493 | 0.0169 | 0.1297 | 0.1193 | 0.2118 | 0.1318 |

    At 256 bins every WLSE rule loses some narrow and impulse detections
    before the offset: `tuned-0.78` 6 and 9 %, `ush6` 11 and 25 % of
    `boxcar_glrt`'s Pd on `nar02` and `del1`. On the wide shapes `oup4` gains
    5-7 % at both bin counts and `tuned-0.78` loses 1-3 %; the double shapes
    gain up to 9 % or stay level.
  - **Narrow reference pulse:** designed for `ref_ducy = 0.02` instead of 0.10
    (every rule redesigned for it, the tuned weights unchanged), `C/C0` at 64 /
    256 bins is 0.993 / 0.931 (`oup4`), 1.055 / 0.927 (`oup4-0.78`), 0.859 /
    0.787 (`tuned-0.78`) and 1.019 / 0.854 (`ush6`).
  - **How the tuned weights were found:** on the same seven shapes, bin counts,
    S/N and `wtsp = 1.5` bank as the table above, separately for each bin count
    and S/N. The widths form four groups (lower edges 1, 2, 3, 8 bins at 64 and
    1, 2, 6, 29 at 256); three multiplicative updates of the group weights, on
    8,192 new signal trials per shape each, move weight to the group whose
    shapes need the largest offset. The audit used independent trials but not
    independent shapes or settings: only other width banks, reference widths
    and tree lengths are out of sample. For the other banks the weights are
    interpolated in log-odds duty cycle (`C/C0` at 64 / 256 bins: `ducy_max`
    0.2, 0.844 / 0.744; `ducy_max` 0.8, 0.793 / 0.716).
  - **Live GPU EP sweeps (synthetic `2^25`, `wtsp = 1.2`, `n_runs = 16`, uncontended):**
    - `N = 64` (`140–145 Hz`): leaves `−12.2 %` (`oup4`) to `−16.8 %` (`tuned-0.78`), `sweep_s` `−2.7 %` to `−4.3 %` (`0.879 -> 0.841–0.855 s`; `39.9 %` GPU busy, `score_ns/leaf` `8.61 -> 9.89–10.28 ns`).
    - `N = 256` (`35–38 Hz`): leaves `−14.2 %` (`oup4`) to `−21.2 %` (`ush6`), `sweep_s` `−10.8 %` (`oup4`), `−12.4 %` (`tuned-0.78`), `−12.9 %` (`oup4-0.78`), `−15.1 %` (`ush6`) (`2.259 -> 1.918–2.014 s`; `score_ns/leaf` `18.81 -> 19.59–19.73 ns`, `+4.2–4.9 %`).
    - Injected-pulse recovery (`n_runs = 8`): 14 cases, FWTM 0.02, 0.10 and 0.28 and the double pulse `dblS`, each at 64 and 256 bins and S/N 10 and 12, without FWTM 0.10 at S/N 12 (the sweep above): identical `M_max` on all single-peak pulses; `tuned-0.78` recovered `10/14` injected cases vs `9/14` (`boxcar_glrt`, `oup4`) and `8/14` (`oup4-0.78`, `ush6`). Specifically, `oup4` (as well as `oup4-0.78` and `ush6`) missed an `N = 256` double-pulse case (`dblS`, S/N 10) that `boxcar_glrt` (`7.85`) and `tuned-0.78` (`7.62`) recovered, while `oup4` and `tuned-0.78` recovered an `N = 64` double-pulse case (`dblS`, S/N 12, `8.07`) that `boxcar_glrt` missed.
  - **Real survey EP sweeps (`wtsp = 1.5`, `n_runs = 16`, robust preprocessing, `zap_periodic = false`):**
    - **Survey sweep 1 (`35–42 Hz`, `N = 256`, clean, `0` overloads, `488M` leaves):** empirical leaf reduction matches DTS forecast (`−23.6 %` `oup4`, `−23.7 %` `tuned-0.78`, `−26.1 %` `ush6`, `−27.5 %` `oup4-0.78`), `nsys score_kernel_s` drops **`−21.0 %`** (`tuned-0.78`: `6.374 -> 5.034 s`, `13.05 -> 13.51 ns/leaf`, `+3.5 %`), and `sweep_s` drops **`−9.6 %` (`oup4`), `−11.6 %` (`tuned-0.78`), `−12.9 %` (`ush6`), `−17.5 %` (`oup4-0.78`)** (`10.99 -> 9.07–9.94 s`). Top blind candidate S/N drops slightly from `9.90` (`boxcar_glrt`) to `9.79` under all WLSE rules.
    - **Survey sweep 2 (`218–232 Hz`, `N = 64`, clean, `0` overloads, `1.67B` leaves):** the known pulsar stays rank 1 at identical `M_max = 9.72` across all 5 rules (`52 -> 25` clusters for `oup4`/`tuned-0.78`); leaves drop `−7.7 %` (`oup4`), `−10.4 %` (`tuned-0.78`), `−15.2 %` (`ush6`), but exact `expf()` adds `+0.434 ns/leaf` (`3.877 -> 4.311 ns/leaf`, **`+11.2 %`** at `85.4 %` GPU busy), cancelling the `N = 64` leaf cut (`sweep_s` `9.04 -> 9.14 s` `oup4`, `8.89 s` `tuned-0.78` `−1.6 %`, `8.49 s` `ush6` `−6.1 %`).
    - **Overloaded bright-source / unzapped-birdie bands (survey sweep 3, `N = 32`, with a 71–89σ birdie, `222–285` overloads; survey sweep 4, `N = 64`, with a 21.7σ pulsar, `61–81` overloads):** early-stage noise leaves drop `20–30 %`, but once bright-source sidelobes hit the world-tree cap (`rate = 1.0` at late stages), total leaves are cap-dominated (`tuned-0.78`: `+1.4 %` on sweep 4, `+12.6 %` on raw sweep 3; on cleaned sweep 3, `oup4-0.78` increases leaves `+10.5 %` / sweep `+11.8 %` and `ush6` `+13.7 %` / `+16.8 %`, while `tuned-0.78` is `−0.2 %` / `+3.1 %`).
  - **Verdict:** Keep **opt-in only** (not default); beneficial on clean/whitened `nbins >= 256` searches (`−12–18 %` GPU `sweep_s`), neutral at `nbins <= 64`, where the log-sum-exp costs `~0.44 ns/leaf`. Release builds already use the hardware `__expf` (`-use_fast_math`), so a faster exponential is not available there.

### Scoring with fewer evaluations

Measured 2026-12-29 on an EPYC 9654 (CPU rows; AVX-512, 8 threads unless
stated) and an RTX 6000 Ada (CUDA rows; CUDA 12.4), GCC 12, `Release`,
simulated series, `ducy_max = 0.3`, threshold 7. "Before" is the release
without any of the steps of this section. Production searches use
`wtsp = 1.2`, so it comes first; the default is 1.5.

#### Fewer boxcar windows on the CPU

`ScreenedBank` (`lib/cpu/screened_bank.hpp`) takes, for each width, only the
largest window sum over all start bins, and evaluates the S/N only for windows
that can still win (EP) or reach the threshold (FFA). The scores are those of
`BoxcarScorer3D` bit for bit; the FFA rows of 160 configurations and 24 EP
result files were identical. Builds without AVX2 and FMA keep the plain
scorer.

Change of the sweep time against before:

| search | `wtsp = 1.2` | `wtsp = 1.5` |
|---|---|---|
| FFA, frequency only, Fourier, 64 bins | -20.5 % | -11.7 % |
| FFA, frequency only, Fourier, 256 bins | -24.9 % | -14.7 % |
| FFA, frequency only, time domain, 64 bins | -26.3 % | -13.5 % |
| FFA, acceleration, Fourier, 256 bins | -37.6 % | -27.4 % |
| EP, 128 segments, 64 bins (1 thread / 8 threads) | -14.1 / -12.7 % | -8.8 / -8.1 % |
| EP, 128 segments, 128 bins | -28.0 / -22.5 % | -12.8 / -14.5 % |
| EP, 128 segments, 256 bins | -41.1 / -37.3 % | -30.6 / -25.4 % |

- At `wtsp = 1.0` the frequency-only FFA sweeps gain 49 % (64 bins) and 61 %
  (256 bins). Acceleration searches with up to 64 bins or in the time domain
  spend little time on scoring and gain 0-4 % at `wtsp = 1.5` (1 thread);
  frequency-only ones gain 9 % at 16 and 13 % at 32 bins.
- Time per profile for the best score, one core, `wtsp = 1.5`, noise that is
  new in every group: 169 -> 128 ns at 64 bins, 889 -> 433 at 256, 4217 ->
  1749 at 1024.
- EP takes the plain scorer below 64 bins, where nearly every width has a
  window that can still win. A width that keeps more than an eighth of its
  start bins is evaluated at all of them, so that many bright profiles do not
  cost more than with the plain scorer. The sweep times above were measured
  before these two rules.
- Both scorers keep parts of the S/N formula behind a compiler barrier
  (`fixed()`): under `-ffast-math` GCC may otherwise group the same product
  differently in the two, and the last bit differs.

#### A lossless first pass before the last FFA level is scored

Every profile of the last FFA level first gets a value-only Kadane scan for
two ranges of the window exposure (`lib/cpu/score_gate.hpp`,
`lib/cuda/kadane_gate_device.cuh`). A window at the threshold bounds the
largest biased sum from below, so a profile under that bound, less a proven
rounding margin, holds none and is dropped; the boxcars score the others. The
output does not change by a bit, which is why there is no switch: the pass
runs in every FFA search but those with a threshold below 1 or with the double
boxcar. On CUDA it also needs the fused kernels (at most 64 widths and 1024
bins).

CUDA, seconds of the sweep (medians of 6 interleaved rounds, 2^24 samples,
acceleration, rows identical):

| search | `wtsp = 1.2` | `wtsp = 1.5` |
|---|---|---|
| Fourier, 32 bins | 2.064 -> 1.048 | 1.736 -> 1.027 |
| Fourier, 64 bins | 4.210 -> 0.956 | 2.697 -> 0.963 |
| Fourier, 256 bins | 12.85 -> 4.614 | 7.377 -> 3.753 |
| time domain, 64 bins | 3.099 -> 0.504 | 2.046 -> 0.494 |

- At `wtsp = 1.5` also: 16 bins 0.764 -> 0.627 s, 128 bins 4.344 -> 2.388 s,
  time domain at 256 bins 5.635 -> 2.059 s, jerk 1.006 -> 0.352 s, frequency
  only 5.060 -> 4.167 s.
- Up to 64 bins the sweep takes the same time at every `wtsp`. At 256 bins it
  does not (+23 % at 1.2 against 1.5); the reason was not looked for.
- Worst case, every profile passes: 0.91-1.01 of the speed before. Real
  inputs stay far from it: of about 6e8 profiles 269 pass in noise at 64 bins,
  5.8e5 with a pulse of S/N 200, 1.6e6 with strong RFI; at 256 bins 5.9e7 (9 %)
  in red noise, where the kernel is still 2.1 times faster.
- No loss in 27 cells of 7.2e5 to 4.8e7 profiles (16-1024 bins), each with the
  threshold equal to the profile's own score, half of them with baselines up
  to 1e4 sigma. The margin assumes FP64 totals in the boxcar scorer: do not
  replace them by plain FP32 sums.

CPU, change of the sweep time against before, fewer windows alone / with the
first pass:

| search | `wtsp = 1.2` | `wtsp = 1.5` |
|---|---|---|
| frequency only, Fourier, 64 bins | -20.5 / -25.1 % | -11.7 / -14.6 % |
| frequency only, Fourier, 256 bins | -24.9 / -30.1 % | -14.7 / -17.9 % |
| frequency only, time domain, 64 bins | -26.3 / -32.1 % | -13.5 / -17.6 % |
| acceleration, Fourier, 256 bins | -37.6 / -45.2 % | -27.4 / -32.9 % |

#### A bound from the two parents before the last merge (CUDA)

A final profile is the sum of two profiles of the level below, and in
acceleration and jerk searches 4 to 21 final profiles share a parent.
`FFAParentBound` (`lib/cuda/ffa_parent_bound_cuda.cuh`) gives each parent one
float for each of three width ranges; a final profile whose two floats cannot
reach the threshold is never merged. The others are listed and go through the
first pass and the boxcars. The output is unchanged except for scores at the
threshold itself (a real series at 5.5: 7 of 55,449 detections differ, all
within 1.2e-4 of it). It needs no memory of
its own (it uses the free fold buffer) and samples 4096 profiles of every
chunk to choose its grid, or to leave the bound out where it does not pay. It
does not run for frequency-only searches (one final profile per parent),
two-level plans, chunks under 65,536 final profiles, thresholds below 4 or
Fourier folds under 16 bins. Since 2026-12-31 it also runs for bin counts that
are not a power of two, at first with Bluestein's algorithm (now with the FFT of
the next section): 2^25 samples, acceleration, bins from 64 up to 1024 at
growth factor 1.5, `wtsp` 1.2, 23.5 -> 13.3 s, rows identical; worst case 2.5 %
slower (144 bins, threshold 5).

Seconds of the sweep, medians of 6 interleaved rounds, rows identical:

| search | before | first pass | with the bound |
|---|---|---|---|
| Fourier, 64 bins, `wtsp = 1.2` | 4.216 | 0.919 | 0.495 |
| Fourier, 256 bins, `wtsp = 1.2` | 13.451 | 4.803 | 2.165 |
| time domain, 64 bins, `wtsp = 1.2` | 3.143 | 0.506 | 0.246 |
| Fourier, 16 bins, `wtsp = 1.5` | 0.752 | 0.609 | 0.257 |
| Fourier, 32 bins, `wtsp = 1.5` | 1.784 | 1.002 | 0.516 |
| Fourier, 64 bins, `wtsp = 1.5` | 2.726 | 0.940 | 0.501 |
| Fourier, 256 bins, `wtsp = 1.5` | 7.662 | 3.794 | 2.126 |
| time domain, 64 bins, `wtsp = 1.5` | 2.018 | 0.491 | 0.241 |
| time domain, 256 bins, `wtsp = 1.5` | 5.633 | 2.042 | 0.755 |
| Fourier jerk, 64 bins, `wtsp = 1.5` | 1.988 | 0.653 | 0.231 |

- It gains less at low thresholds: at 256 Fourier bins 2.72 s at 6 and 4.00 s
  at 5 (first pass alone 3.81 and 3.91 s). That last case, 2.2 % slower than
  the first pass alone, is the worst seen.
- With a bright pulse, gaps, RFI, red noise or few turns per segment it is 1.07
  to 2.1 times faster than the first pass alone.
- No loss in 4.8e8 scores of 24 cases, each against a threshold at most 0.02
  below the score.
- The CPU has had its own, simpler bound for longer.

#### Only the band of a chunk, a sharper bound, one FFT for every bin count

The Fourier acceleration search on CUDA, 2027-01-01. The planner widens every
chunk by the largest Doppler drift on both sides, so neighbours overlap; on real
searches the grid covers the band three times.

- **Band.** Only final profiles with a frequency in the chunk's own band are
  scored (`final_columns`, both backends, the same hits). Every level
  also computes only the columns these profiles need (`plan_level_windows`, both
  backends), and CUDA stores only those.
- **Bound.** The mean of the series is taken off E, the rounding margin is split
  by its sources, each parent is bounded from 2 or 4 profiles further down, and
  the cost of a choice is counted in operations. The level below the final one
  is merged on chip and not stored.
- **FFT.** The fused scorer and the bound use one inverse FFT with a run-time
  length (radix 2 to 16, up to three passes in place). Bluestein's algorithm
  remains for lengths with other factors. Per profile 1.5-8 times faster in the
  scorer. The means of E and V stay out of the transform.
- **Cell cap.** `max_per_cell` is applied during the sweep, on both backends,
  before detections are written.
- **Four segments at once.** Below the two scored levels every other level has
  no grid (`sweep_merges_four`, both backends). Trials are rounded less often,
  and less is stored. A thread walks up to 16 neighbouring frequencies, turns
  its phasors on by a constant step and keeps a parent that the next frequency
  shares; without that the merges gained nothing. Injections at 2^25 samples, |a| <= 20 m/s^2, threshold 7: 608 of
  768 weak pulsars found instead of 582, 376 of 384 at S/N 16 instead of 371;
  S/N 2-4 % higher at a duty cycle of 0.01, equal at 0.1.
- **Time domain.** The same merges and columns (`ffa_merge`, `ffa_merge_cuda`):
  each of the four segments is shifted by whole bins, so it is rounded once
  where two merges rounded twice. Injections at 2^24 samples, |a| <= 20 m/s^2,
  threshold 7: 188 of 384 weak pulsars found instead of 157 (13 lost, 44
  gained), 171 of 192 at S/N 16 instead of 157, and there S/N 3-5 % higher in
  the median. Sweep times fall by 10-20 % on CUDA (shared GPU) and 7-10 % on the
  CPU (8 threads, 2^23 samples: 3.9 -> 3.5 s at 64 bins, 12.5 -> 11.6 s at 256).
  Search D in the time domain: 83-90 -> 59 s (shared GPU).
- **Bounds from the level below the parents** (2027-01-01). CUDA also takes the
  four source profiles in the time domain where a sample says so: 2.2 -> 1.8 s of
  GPU time in search C with time-domain folds, 15 % at 64 bins, +2 % at worst
  (256 bins, tiny chunks). The CPU sums the windows of each source profile once,
  in the fold buffer that is free by then, and adds two such sums for a parent: a
  tile that they rule out is not merged at all, others lose their outer
  columns. A sample of tiles decides per chunk. 8 threads, identical output:

  | CPU search | before | after |
  |---|---|---|
  | C, time domain | 110 s | 48 s |
  | C, Fourier | 181 s | 144 s |
  | simulated, 2^23 samples, 64 bins, time / Fourier | 4.0 / 7.0 s | 2.0 / 5.5 s |
  | simulated, 2^23 samples, 256 bins, time / Fourier | 12.3 / 37.5 s | 6.2 / 37.5 s |
- **Memory and chunks** (2027-01-01). Both backends store only the columns of a
  level that the band needs, and the planner counts that. The CPU also resolves
  the coordinates of the last two levels batch by batch and stores no others.
  The cost model got weights from today's kernels (its run time was 20-40 times
  too long on CUDA, so fixed costs hardly counted) and counts the columns too.
  Search D, planned memory and sweep time on a shared GPU:

  | limit | CUDA before | CUDA after | CPU before | CPU after |
  |---|---|---|---|---|
  | 40 GB | 39.5 GB, 118 s | 38.8 GB, 105 s | 38.1 GB | 26.7 GB |
  | 15 GB | | | refused | 13.5 GB |
  | 10 GB | refused | 9.1 GB, 118 s | | |

  Search C at 12 GB: 66 chunks instead of 87, same time (4.2 s). The CPU gains
  5-10 % on simulated searches: fewer coordinates are resolved. Planning D takes
  1.9 instead of 0.9 s.
- **More than 1024 bins** (2027-01-01). The Fourier domain merges four segments
  at once there too, which changes the trials on both backends. Injections at
  1536 and 2048 bins, 2^22 samples of 128 us (537 s), |a| <= 20 m/s^2,
  threshold 7: 257 of 288 weak pulsars found before and after (2 lost, 2
  gained), 144 of 144 at S/N 16, with the mean S/N equal within 0.1 %. A sweep
  on a shared GPU takes 21 -> 6 s at 1536 bins and 23 -> 8 s at 2048, in 21 and
  19 chunks instead of 123 and 179.
- **Uploads.** The tables of a chunk go through pinned memory also where they
  exceed the first 64 KiB. In B that leaves 23 uploads from pageable memory
  instead of 510, but the 510 took 2.6 ms in all: no gain in time.
- **Folds.** The sums of a bin stay in registers (time domain), and each
  harmonic of a pair has a thread (Fourier). Same bits.

Sweep seconds on real observations, acceleration, Fourier, one RTX 6000 Ada,
single runs (repeats within 1-3 s; the third column is the last prototype
before the merges of four segments). About 80 s of the 240.5 s of A were the
writing of detections that the cell cap now drops:

| search | `174ee61`, `wtsp` 1.2 | without merges of four segments | with them | the same, `wtsp` 1.5 |
|---|---|---|---|---|
| A: 8.7e7 detections | 240.5 | 24.9 | 22.7 | 22.0 |
| B | 224.0 | 29.2 | 27.2 | 27.3 |
| C: 2^25 samples of D | 18.4 | 4.7 | 3.9 | 3.9 |
| D | 675.2 | 105.1 | 85.7 | 83.3 |

On the CPU (EPYC 9654, 8 threads) a simulated search of 2^23 samples takes 32.6
instead of 37.7 s at 256 bins and 6.9 instead of 7.2 s at 64 bins.

**Low levels on the CPU.** They have many segments but few blocks of
frequencies, and only blocks were shared among the threads. Where there are
fewer than four blocks per thread, each thread now takes a share of the
segments: 7.5 -> 6.6 s at 64 bins, no change at 256 bins (36.5 s; same machine,
8 threads, other cores than above), bit-identical. The sum of the last harmonic
depends on how the compiler orders it under fast-math, which any change of the
merge loop can move by one rounding: the shares call the same function.

- **Results.** A line can lose the luckier of two grid positions, because no
  trial is scored twice. Best S/N per line: 0.1-0.2 % lower on average, at worst
  13.27 -> 12.14 (12.20 with four segments at once). Lines lost: 2 in A (S/N up
  to 9.11), 26 in D (up to 7.45 at a threshold of 7). All known pulsars are
  kept. Merging four segments at once then moves single lines by several per
  cent either way. Of 118 lines in A, 10 are lost (S/N up to 10.74) and 20 are
  new (up to 14.75); one of 8.04 is lost in B and one of 7.06 in C. Paired
  injections: of 768 weak pulsars 9 are lost and 35 gained, of 384 at S/N 16
  none and 5, with no duty cycle or acceleration at which more are lost.
- **S/N** moves by up to 7.8e-5 (relative) at bin counts that are not a power of
  two: Bluestein's algorithm leaked rounding of V into E. Against the CPU, one
  chunk agrees within 1e-6 up to 256 bins and 5e-6 at 1024.
- **Bin cap.** `nbins_max` at four times `nbins_min / eta` makes these searches
  another 18-26 % faster, but narrow lines move by -37 to +40 %. Not a
  default.

#### Kadane as the EP pruning score (`use_boxcar_kadane`)

An option of EP, off by default. The pruning levels take the best of four
Kadane scans per leaf (`lib/detection/kadane_score.hpp`) instead of the boxcar
bank; the biases follow from the threshold of the level, so that a leaf with a
window slightly above the threshold passes at any width up to `ducy_max`. The
thresholds, and with them the plan and the plan cache, are those of the
configured boxcars. Seeds, the final ascend, the reported S/N and the widths
stay with the boxcars as well; the late archive replays each level with the
scans of that level and compares the last pruning score with the last
threshold.

Sweep time and pruned leaves against the boxcars of the same `wtsp`, CUDA, 128
segments, 16 runs, medians of 8 interleaved rounds:

| search | sweep time | leaves |
|---|---|---|
| 64 bins, `wtsp = 1.2`, wide band | -27.1 % | +0.8 % |
| 256 bins, `wtsp = 1.2`, wide band | -25.6 % | +8.4 % |
| 64 bins, `wtsp = 1.2`, production band | -19.7 % | +0.1 % |
| 256 bins, `wtsp = 1.2`, production band | -22.7 % | +8.9 % |
| 16 / 32 bins, `wtsp = 1.5` | -4.7 / -6.8 % | -1.7 / +3.0 % |
| 64 bins, `wtsp = 1.5` | -15.8 % | +17.2 % |
| 128 bins, `wtsp = 1.5` | -17.3 % | +24.5 % |
| 256 bins, `wtsp = 1.5` | -11.6 % | +29.0 % |

- CPU, against the boxcars with fewer windows, 1 thread: -6.8 % (64 bins) and
  -13.1 % (256 bins) at `wtsp = 1.2`; -0.4 and +4.2 % at 1.5, where the time
  goes into the extra leaves.
- Detections at `wtsp = 1.5`, 960 injected pulsars per bin count, pulses of 1
  bin to 0.456 turns (FWTM), found by any of 16 runs: +3.0 points (95 %
  interval 1.6 to 4.5) at 64 bins, +4.9 (3.5 to 6.2) at 128, +2.3 (1.2 to 3.4)
  at 256; 104 pulsars found by Kadane only, 6 by the boxcars only. The gain is
  smaller at `wtsp = 1.2`, where the bank is denser: see the real data below.
- The planner sizes the tree for the leaves of the boxcars. The largest ratio
  of live leaves to its forecast was 1.03 at `wtsp = 1.2` and 1.23 at 1.5 (256
  bins), with no overload; 512 and 1024 bins were not measured at 1.5 and may
  need more. If a search reports overloads, `tree_capacity_factor = 1.25`
  covers the worst case seen.
- A profile may fail at any S/N if a weak bump comes some bins before the pulse
  and the sum stays positive in between: the window grows past the widest
  boxcar and hides the pulse. It takes a gap in the data between the two or a
  widest boxcar of a few bins. In constructed profiles a 50 sigma pulse behind
  a gap of 35 % and a 100 sigma pulse at `ducy_max = 0.05` were lost. The
  injections below, some of them into gapped data, count such losses. A scan
  that drops the oldest bins instead has to keep a sliding minimum: not tried.
- At a threshold of 0 or below the biases vanish, so the boxcars score that
  level. None of 107,000 levels of real searches had one (lowest: 0.86).
- The scans are made for the threshold of the level, so a source far above it
  gets a window that is too wide. Kadane score over boxcar score of the same
  profiles (median / 5 % quantile of 4000, `wtsp = 1.2`, level 64 of 128,
  Gaussian pulses of the given FWTM):

  | bins, FWTM | 1.5 times the threshold | 2 | 4 | 10 |
  |---|---|---|---|---|
  | 64, 0.05 | 1.000 / 0.986 | 1.000 / 0.943 | 0.891 / 0.839 | 0.848 / 0.827 |
  | 64, 0.2 | 1.000 / 1.000 | 1.000 / 1.000 | 0.998 / 0.981 | 0.967 / 0.942 |
  | 256, 0.05 | 1.000 / 0.993 | 1.000 / 0.994 | 0.984 / 0.955 | 0.933 / 0.900 |
  | 256, 0.2 | 1.007 / 1.000 | 1.005 / 0.998 | 1.002 / 0.997 | 0.989 / 0.975 |

  Levels 10 and 120 agree within 0.03. The threshold is not at risk, but the
  harvest and the impulsive veto see this score: a simulated pulsar of S/N 80
  was harvested 2 to 7 of 128 levels later than with the boxcars, in all 8
  runs.
- Kernel cost per leaf at 200k leaves, boxcars at `wtsp = 1.2` / 1.5 / Kadane:
  5.89 / 3.96 / 0.72 ns at 64 bins, 14.7 / 10.3 / 4.3 ns at 256.
- CPU and CUDA agree in final leaves, widths and parameters, and in S/N to
  5e-6. The leaves differ in 2e-7 to 3e-6, by rounding at the thresholds.
- Not measured: injected pulsars at 512 and 1024 bins or with circular orbits,
  and the harvest and the CPU on real data.

Real data, `wtsp = 1.2`, 128 segments, `ducy_max = 0.5`, CUDA, Fourier folds,
both scorers on one plan. Pulsars injected into real noise, found by either
scorer alone:

| bins | injected | boxcars only | Kadane only | net, points |
|---|---|---|---|---|
| 16, acceleration | 936 | 4 | 0 | -0.4 |
| 16, jerk | 936 | 8 | 0 | -0.9 |
| 32, acceleration | 936 | 4 | 0 | -0.4 |
| 64 | 6000 | 16 | 35 | +0.3 |
| 128 | 504 | 1 | 19 | +3.6 |
| 256 | 1488 | 5 | 44 | +2.6 |

- Use it from 64 bins. At 16 and 32 bins the bank at `wtsp = 1.2` already
  holds every width, so Kadane has nothing to add; at 32 bins it can still be
  worth the time it saves, at 16 bins stay with the boxcars.
- Sweep time against the boxcars, wide-band searches: acceleration 0.55 (64
  bins), 0.56 (32) and 0.79 (16); jerk 0.33 (64, narrow bands only), 0.58 and
  0.81; circular orbits 0.41-0.51 (64) and 0.65-0.68 (32); slow pulsars at 512
  and 1024 bins 0.73 and 0.60.
- Known pulsars: none above S/N 10 was missed in all runs. In one set both
  scorers found the pulsar in 274 pairs of searches, the boxcars alone in two
  more (S/N 7.4 and 9.0) and Kadane alone in one.
- Quiet jerk and circular searches report up to about 50 % more noise peaks,
  nearly all below S/N 8. In a jerk search at 16 bins they came from the late
  archive, which keeps leaves on their pruning score.
- Overloads are about as frequent, slightly more so at 1024 bins (100 against
  89). Peak memory is the same.

Do not retry (scoring):

| Idea | Why not |
|---|---|
| Parent bound of the last FFA level on the CPU with a term per width, or per range of harmonics | Scores 2.49 M instead of 6.82 M profiles at 256 bins and takes 18 % off that sweep, but costs 5.5 % at 64 and 6.4 % at 16 bins. One term below 128 bins still costs 1.6-2.0 %. With quarter-bin shifts: slower than without. Open for a form that is free at few bins. |
| Faster arc sums in the CPU's time-domain parent bound | -1.5 % (256 bins) and -15.5 % (64) in lane form; -6.0 % to +5.6 % in row form. Memory bound. |
| The windows-that-can-win boxcar of the CPU in the fused CUDA FFA kernels | 1.39 times faster at 64 bins, 0.98-1.02 at 32, 128 and 256, 0.87 at 16, and not bit-identical. The first pass is faster in every case. |
| One exposure range instead of two in the first pass from 64 bins | 1.2e4 to 1.1e7 profiles pass instead of about 2e2 to 1.3e3, at about the same time. |
| Compiling the time-domain CUDA kernels with and without the first pass | Cures +2.4 % at 64 bins with the pass off, which no search uses, for twice the kernels and device code. |
| Boxcar form of the CUDA parent bound | Slower than the Kadane form in every case but one tie (256 Fourier bins: 3.62 against 2.09 s). |
| Two slopes instead of three in that bound | 2.64 against 2.40 s at threshold 7, 3.94 against 2.90 at 6 (256 Fourier bins). |
| Storing the parents instead of merging them twice | 2.2-5.3 GB per chunk against buffers of 0.2-1.7 GB, for the second merge of a few per cent of the profiles. |
| Every thread scores boxcars in large CUDA EP batches | Bit-identical, 7 and 11 % faster on a wide 64-bin search at `wtsp` 1.5 and 1.2, 0-2.5 % elsewhere, for 95 more lines. Declined. |
| Half-size boxcar sums in the CUDA EP kernel | 5-20 times less accurate with uneven variance and a baseline (2.9e-3 against 3.1e-4 in S/N at 64 bins). |
| A first pass before the EP scorer | 68-84 % of the leaves pass a pruning threshold. A free, perfect pass would save 1.7-7.5 % of a CUDA sweep; on the CPU at most 8.5 %. |
| Thresholds designed for the Kadane score, or for a boxcar of every width | The detections depend on the draw of the design (-4.4 to +0.4 points at 64 bins) and 1-bin pulses pay for it (-8.3 points in one design). |
| Three Kadane scans instead of four | Loses 11 and 17 of 960 pulsars to a boxcar of every width at 64 and 256 bins, against 2 and 4 with four; the CUDA kernels lay out four either way. |
