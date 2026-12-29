# Dynamic threshold scheme

`loki::detection::DynamicThresholdScheme` (Python
`libloki.thresholds.DynamicThresholdScheme`) designs the pruning thresholds of
the hierarchical (EP) search: one threshold per stage. This page describes the
problem, the method (a constrained descent of one schedule on fixed samples),
its interface and its measured behaviour. Code comments only describe the
implementation.

## Problem

The search splits the data into M + 1 segments and runs M stages. Stage s
branches every surviving node by B_s, scores each child (the maximum boxcar
S/N of its fold) and keeps the children above the threshold γ_s. A schedule
γ_0 .. γ_{M-1} fixes

- the cost, every scored node plus `w_terminal` times the survivors of the
  last stage (they go on to the next processing step):

  ```text
  C = 1 + Σ_s n_{s-1} B_s + w n_{M-1},   n_s = n_{s-1} B_s α_s(γ),   n_{-1} = 1
  ```

  with α_s the conditional survival of noise at stage s;
- the detection probability Pd: the probability that a signal of the design
  S/N (`snr_final`) survives every stage.

The design minimises C at Pd = `min_pd` (`pd_policy = "pin"`, the default), or
the cost per detection L = C / Pd at Pd ≥ `min_pd` (`"free"`; short patterns
often have their optimum above `min_pd`).

Neither C nor Pd has a closed form (correlated, maximum-over-templates random
walks over up to ~130 stages), so both are Monte Carlo estimates, and an
exhaustive search over the schedules is intractable. The scheme improves one
whole schedule on fixed samples, then measures it on fresh ones.

### Why not a dynamic programme

Optimal boundaries of group-sequential tests with futility stopping are found
by backward induction (Eales & Jennison 1992; Jennison & Turnbull 2000) because
there the running statistic is a sufficient state. Here a grid search over
cells (stage, threshold, Pd bin) that keeps one path per cell is not such a
recursion: two paths into the same cell leave different score densities
(a_s^0, a_s^1) of the surviving noise and signal, the later stages depend on
those densities, and the cell does not record them. More trials reduce the
noise of each cell's estimate but do not restore the omitted state, so they
cannot make that search exact. Loki used such searches before the descent (see
[History](#history)).

### Measuring what was chosen

Picking the best of many noisy candidates also picks the one whose estimate
came out luckiest (the optimiser's or winner's curse), so no estimate that was
used to choose a schedule is unbiased for it. The scheme therefore compares
schedules on common random numbers, and pins and reports the chosen schedule on
samples that took no part in choosing it (sample splitting).

## Interface

```cpp
using namespace loki::detection;
const ThresholdProblem problem{.branching_pattern = branching,
                               .ref_ducy          = 0.1F,
                               .nbins             = 64,
                               .snr_final         = 10.0F,
                               .min_pd            = 0.1F};
DynamicThresholdScheme scheme(problem, DescentOptions{}, /*seed=*/42,
                              {.backend = Backend::kCPU, .nthreads = 4});
const SchemeSolution sol = scheme.solve();   // sol.thresholds, sol.pd, sol.c
```

```python
from loki.libloki import thresholds

scheme = thresholds.DynamicThresholdScheme(
    branching, ref_ducy=0.1, nbins=64, snr_final=10.0, min_pd=0.1,
    options=thresholds.DescentOptions(pd_policy="pin"),
    seed=42, backend="cpu", nthreads=4)
sol = scheme.solve()          # dict: "thresholds", "pd", "c", "delivery", ...
states = scheme.evaluate(sol["thresholds"], 65536)
```

`ThresholdProblem` says what is designed; in Python its fields are keyword
arguments of the constructor.

| field | default | meaning |
|---|---|---|
| `branching_pattern` | required | branches per leaf, one finite positive value per stage |
| `ref_ducy` | required | the reference pulse's full width at a tenth of maximum (FWTM), in turns, in (0, 1) |
| `nbins` | 64 | profile bins, 4 to 1024 |
| `snr_final` | 8 | signal S/N after the last stage, above 0.1 |
| `ducy_max`, `wtsp` | 0.3, 1 | the boxcar bank: widest duty cycle, in (0, 1], and width spacing, ≥ 1 |
| `min_pd` | 0.1 | target Pd, in (0, 1) |
| `w_terminal` | 1 | cost weight of the last stage's survivors, ≥ 0 |
| `score_mode` | `boxcar_glrt` | the score that is simulated |
| `double_profile` | none | a double-peaked signal instead of the pulse of `ref_ducy` |
| `wlse_tau_scale`, `wlse_priors` | 1, analytic | temperature scale and width weights of the WLSE scores, all positive |

`DescentOptions` says how.

| field | default | meaning |
|---|---|---|
| `pd_policy` | `pin` | `pin`: least C at Pd = `min_pd`; `free`: least C / Pd at Pd ≥ `min_pd` |
| `fap`, `final_threshold` | 0, 0 | floor of the last threshold, as a per-fold false-alarm probability or an S/N; `fap` needs `boxcar_glrt` |
| `passes` | the default plan | `(ntrials, margin, step, max_block, min_block)` per pass, each run once |
| `nsignal` | 2^15 | signal trials the moves count Pd on (2^14 costs 2-7 % in C) |
| `start`, `start_zscores` | none, false | the schedule to start from, in S/N or in signal z-scores |

The constructor throws `std::invalid_argument` (`ValueError` in Python) for
settings that describe no design: values outside the ranges above; `fap`
outside [0, 1) or with another score than `boxcar_glrt`; a negative or
non-finite `final_threshold`; `nsignal` outside [1, 2^20]; a pass whose
`ntrials` is outside [1, 2^20], whose margin or step is not finite and
positive, whose step is not below its margin or leaves no more than 0.02
between them (a down move would have no room) or whose block sizes are not
1 <= smallest <= largest; a `start` without exactly one finite value per stage.
A one-stage pattern is accepted.

A given start must be a plausible schedule: one far below the noise sits on a
plateau where no block move changes the cost (measured: a start at z-score +50,
i.e. 50 standard deviations below the mean signal score, made no move and cost
32 times the default solve, reported `met`).

`ref_ducy` describes a bin-integrated wrapped Gaussian of rms width
σ = `ref_ducy` / (2 sqrt(2 ln 10)). For a pulse of measured FWHM duty d, set
`ref_ducy` = sqrt(ln 10 / ln 2) d ≈ 1.82 d.

`solve()` returns a `SchemeSolution`: the thresholds, their Pd (a direct count
with its binomial error and trial count), C and L = C / Pd on a fresh noise
sample, that evaluation per stage, the schedule in signal z-scores, the
schedule before the final pin with its in-sample (optimistic) Pd and C, named
diagnostics, and a delivery status:

- `met`: Pd ≥ `min_pd`;
- `within_tolerance`: 0.9 `min_pd` ≤ Pd < `min_pd`. The pin aims 2 standard
  errors above `min_pd` on one bank and the report counts on another, so about
  10 % of solves report this (169 of 1,584 measured, all with an independently
  judged Pd in the normal range): it is sampling error, not a failure;
- `short`: Pd < 0.9 `min_pd`, or the floor of the last threshold allows no
  schedule at `min_pd` (then without thresholds).

`backend` ("cpu" or "cuda") selects the hardware and, for "cuda", `device` the
GPU (its CUDA ordinal, default 0; an ordinal that does not exist raises an
error). In C++ both are part of `Exec`, e.g. `Exec::cuda(1)`. `nthreads` is the
number of host threads.

`evaluate(thresholds, ntrials, seed)` measures any schedule on the scheme's
backend. The free function `evaluate_scheme(...)` is the same evaluation on the
CPU. For both, an unset `seed` draws a random one.
`simulate_h1_scores(ntrials, seed)` returns the unpruned signal scores; its
seed is required.

The EP planner solves with `pd_policy = "pin"` on both backends, once per
region at the region's true `nbins`, with each region started from the previous
one's z-scores; every chunk of the region runs that schedule. It does not
evaluate the chunk patterns separately: a chunk's Pd is its region design's
report (the branching changes neither Pd nor the pass rates), and the chunk is
sized from that design's noise evaluation. `snr_min` is applied to the
reintegrated post-`ascend` scores when writing candidates rather than flooring
the pruning schedule (see [memory.md](memory.md#planning)).

## Signal model and scores

The scheme simulates the configured scoring statistic (`ScoreMode`:
`boxcar_glrt` by default, or opt-in `double_boxcar_glrt`, `boxcar_wlse_oup4`,
`boxcar_wlse_ush6`) over the mirrored log-odds boxcar widths (`ducy_max` in
`(0, 1]`, `wtsp`). `use_boxcar_kadane` is rejected by `FFASearchConfig` and
`EPSearchConfig` because Kadane scoring does not match the calibrated GLRT
null distribution or wide-pulse coverage.

- **Boxcar S/N normalization (`snr_final` / `target_snr`):** `snr_final` is
  expressed in calibrated boxcar S/N units rather than raw L2 profile norm. At
  construction, DTS computes the deterministic noise-free peak boxcar S/N `s0`
  of the zero-mean reference profile over the search width set and scales the
  per-segment injection amplitude by `1 / s0`
  (`bias_snr = snr_final / (s0 * sqrt(nstages + 1))`), so a noise-free
  injection at `snr_final = T` scores `T` across all `nbins = 16..1024`.
- **Bin-integrated `erf` reference profile:** Internally, DTS builds its
  single-Gaussian H1 reference profile by integrating the continuous wrapped
  Gaussian over each phase bin `[i / nbins, (i + 1) / nbins]` via `erf` and
  L2-normalizing it. This preserves pulse flux for narrow sub-bin pulses and
  eliminates the `nbins = 32` point-sampling `s0` aliasing dip (`simulation::generate_folded_profile`
  remains unchanged).
- **Opt-in `double_boxcar_glrt` mode:** Setting
  `ThresholdProblem::score_mode = ScoreMode::kDoubleBoxcarGlrt` scores both H0 and
  H1 profiles with the anchored same-width double-boxcar GLRT using the
  multi-stage EP penalty `c2(nbins)` (`FAP = 1e-1`, decimated partner stride at
  `nbins >= 256`; table calibrated at `ducy_max = 0.2`, `wtsp = 1.5` and used
  unchanged at other width grids). A reference profile with no positive
  single or double score (a constant profile) is rejected. An optional
  `ThresholdProblem::double_profile` (`DoubleProfileSpec`: `sep`, `amp_ratio`, `ducy1`, `ducy2`) supplies a
  double-Gaussian H1 reference profile and solves the exact penalized amplitude
  inversion `a = min(T / Z1, sqrt((T^2 + c2) / S2))` so the noise-free combined
  score equals `snr_final`.
- **Opt-in `boxcar_wlse_oup4` / `boxcar_wlse_ush6` modes (EP only):** Setting
  `ThresholdProblem::score_mode` to `ScoreMode::kBoxcarWlseOup4` or
  `ScoreMode::kBoxcarWlseUsh6` keeps the inner `(phase, width)` boxcar GLRT
  scan unchanged and replaces only the final reduction across the `K` trial
  widths with a stage-tempered log-sum-exp:
  `S_s = M_max + log(sum_w pi_w exp(tau_s * (M_w - M_max))) / tau_s`, where
  `tau_s = max(0.5, wlse_tau_scale * snr_final * sqrt((s + 2) / (M + 1)))`
  from the nominal stage index `s` (`0..M-1`), `wlse_tau_scale` defaults to
  `1.0`, and `pi_w` is computed in `double` from the deduplicated width bank
  (`oup4`: tridiagonal `(R^4)^-1 1`; `ush6`: `(sum_j rho^6)^-1`; `K = 1` gives
  `pi_0 = 1.0`), or supplied via `ThresholdProblem::wlse_priors`. Both DTS and
  live CPU/CUDA EP use exact `std::exp`/`expf` and keep `S_s` strictly for
  stage pruning while reporting raw `M_max` for final candidate S/N,
  `harvest_min_snr`, winning widths, and `impulsive_veto`. Standalone FFA
  rejects WLSE modes. `boxcar_wlse_ush6`, and `boxcar_wlse_oup4` with
  `wlse_tau_scale = 0.78` at `nbins = 64`, regress on narrow/impulse pulses;
  GPU wall-clock gains are small at `nbins <= 64`, and overloaded
  bright-source bands can evaluate more leaves (see
  [performance.md](performance.md)). Manual `DynamicThresholdScheme` ->
  `EPMultiPass` runs must pass identical `target_snr`, `wlse_tau_scale`, and
  `wlse_priors` to both the scheme and `PulsarSearchConfig`; `wlse_tau_scale`
  and `wlse_priors` are C++/Python API options and cannot be set in TOML.
- **Plan cache:** `EPRegionPlanner` writes `ep_plan_cache_version`, the loki
  release and a revision (`"0.1.0-r1"`), and accepts only its own. It records
  and validates `score_mode` on cache load, and stores `profile_boxcar_s0` on
  each chunk group. For WLSE modes, the cache also records and validates
  `wlse_tau_scale`, `nsegments`, `has_custom_wlse_priors`, and per-chunk
  `wlse_widths` / `wlse_priors` datasets.

## The bank descent

The descent works directly in continuous threshold space, at the search's own
`nbins` up to 1024. Its `pd_policy` selects the objective:

- **`pd_policy = "pin"` (default, used by `EPRegionPlanner`):** minimises C
  subject to Pd = `min_pd`, always pinning two-sided to the target on a fresh
  bank. On long production patterns L = C / Pd rises steeply with Pd, so
  pinning keeps delivered Pd unimodal and tightly centred on the target across
  seeds (a schedule delivered at Pd 0.11-0.17 for a target of 0.1 costs 6-41 %
  more than the same schedule shifted to 0.1).
- **`pd_policy = "free"`:** minimises L = C / Pd subject to Pd ≥ `min_pd` via
  Dinkelbach fractional programming. On short or low-cost trees where fixed
  early-stage work dominates, L falls with Pd and the descent settles at an
  interior Pd > `min_pd`.

Two samples make both quantities exact functions of the schedule:

- **Signal bank.** The unpruned scores of `nsignal` (2^15) signal
  trials at every stage. Pd(γ) is the fraction of trials above every
  threshold, for any γ.
- **Noise genealogy.** One noise simulation pruned at a reference schedule
  γ - margin that keeps, per stage, every trial's score and the slot of the
  trial it was resampled from. A noise node of the search tree survives a
  schedule γ' ≥ reference when its whole ancestry is above γ', so C(γ') is a
  count along the ancestry, on the same noise for every γ'. One backward pass
  gives every trial the cost of the subtree below it.

From these the change of C and of Pd for moving one threshold, or one block of
consecutive thresholds, by ±step is counted exactly (no derivative, no
noise between the candidates; per pass only signal trials above the reference
schedule need to be scanned). A multiplier λ, the cost paid per unit of Pd,
selects the moves: raise a block where the cost it saves exceeds λ times the Pd
it loses, lower it where λ times the Pd gained exceeds the cost added. Under
`"pin"`, λ ≥ 0 is bisected to hold Pd at the target and a common shift pins Pd
on the signal bank; under `"free"`, a Dinkelbach lower bound λ ≥ C / Pd lets
moves that lower C / Pd while keeping Pd ≥ target apply directly (including a
full-schedule shift block to adjust Pd globally: one block over every stage on
every sweep, whatever a pass's block sizes), bisecting above C / Pd only
when the constraint binds. Blocks matter: consecutive late stages score nearly
the same fold, so one threshold alone cannot move there (single-stage moves
stall 5-8 % above the block version at a low target). A sweep goes through
disjoint blocks of 2^k, ..., 2, 1 stages, with the block boundaries offset by
half a block on alternate sweeps (except the `"free"` full-schedule block).

A genealogy is valid only above its reference, so the descent rebuilds it a
few times around the current schedule with a shrinking margin and step. The
default plan has three levels: 4096 trials at margin 0.4 and step 0.2 with
every block size, 8192 trials at 0.3/0.1 with blocks of at most 32 stages,
and 8192 trials at 0.2/0.05 with blocks of at most 8. When the flat start is
chosen (in `"free"` mode also an interior one), one wider coarse level at
0.8/0.4 is prepended: a pass moves a threshold by at most its level's margin,
and from such a start some thresholds have to fall further than 0.4 (the
margin wall). A level runs a second time, on a new genealogy, when its first
pass lowered the objective by more than 25 % (10 % when the analytical start
was chosen, 5 % for flat/interior starts in `"free"`). A pass is one sweep
over its block sizes, and nothing runs until convergence: the descent ends
when the plan does. `DescentOptions::passes` replaces the plan by a list of
passes that each run once.

**The start.** The descent compares three starting schedules on one noise sample
(4096 trials, the same for all) and starts from the cheapest one:

1. a flat-z candidate at the target;
2. a fixed smooth z-profile capturing the shape of long branching patterns
   (loose at the very first stages, z about 2; at the mean signal score within
   the first few percent of the stages, z about 0; then rising steadily to z
   about 1.7 at the end);
3. a branching-aware analytical candidate (~1-2 ms on the host) that solves the
   1D scalar-projection backward recursion for the pattern's branching factors
   and cumulative signal drifts, transfers to boxcar-max scores via an inferred
   effective template count K, calibrates on a small pilot of the signal bank
   and pins in signal z-score units.

In `"free"` mode it also tests one upward step above the target; if L drops
there, a bracketing and bisection search over Pd up to 0.995 locates a lower-L
starting Pd (deep high-cost trees reject the first upward probe immediately),
then checks both the smooth and analytical profiles at that Pd. The start is
only an initial point: the moves are free, and a start that is far off makes the
levels repeat.

After the descent the schedule is measured on samples that took no part in
it: under `"pin"`, a common shift of either sign pins Pd to
`min_pd` + 2 binomial standard errors on a fresh bank of 2^17 signal trials;
under `"free"`, if the search Pd exceeds the target by more than
`max(0.15 * min(target, 1 - target), 6 * SE_search)`, a one-sided repair shifts
down only if Pd fell below the target (otherwise two-sided pinning applies).
On cold solves with at least two stages, a frozen 1-direction challenger along
`d = γ_analytical - γ_descent` (`t ∈ {0.25, 0.5, 1.0}`, where `t = 1.0` guards
against descent degrading the analytical start) is proposed on the descent
signal bank and a 4096-trial common-random-numbers noise sample; if it beats the
descent schedule there, both schedules are pinned on the pin bank and compared
on an independent 2-bit union-reference noise audit (`paired_union_audit`,
2^15 trials) with a multi-stage Lee–Whiteley distinct-ancestor variance
estimator under keep-one + refill-i.i.d. resampling. The challenger replaces the
descent schedule only when `Δ̂ + 1.645 SE < 0` with at least 32 effective
contributing roots and maximum single-root share ≤ 0.10. A second fresh signal
bank reports Pd, and an independent fresh noise evaluation reports C.

**The last threshold.** `final_threshold` is an optional floor on γ_{M-1};
`fap` derives one as the S/N whose one-sided normal tail is `fap` / (nbins ×
number of boxcar widths), the false-alarm probability of one fold with the
trials of its templates (`fap` 0: no floor; when both are set the higher one
holds). This is a per-fold probability: for a false-alarm budget of the whole
search, divide it by the number of folds that reach the last stage (`fap` 0.01
is only S/N 3.6-4.8 at 16-1024 bins, and a floor of 7 needs about 10^-9). The
descent is free above the floor. A block that holds the last stage moves down
with the last threshold stopping at the floor, and while γ_{M-1} rests on the
active floor (or a downward pin would take it below), γ_{M-1} stays locked on
the floor and the earlier stages [0, M-1) shift to keep Pd (KKT complementary
slackness); a floor below the free solution changes nothing. If the signal
cannot reach the target through the floor alone, the status is `short` and
`pd_ceiling` in the diagnostics is the Pd the floor allows.

**A given start.** `start` replaces the three candidates, e.g. by the
schedule solved for a neighbouring pattern. Measured with fixed passes on 43
pairs of neighbouring patterns (same parameter count and bin count),
relative to a six-pass solve from the flat start: C 0.980 with one pass per
level, 0.986 with the last two levels only (in half the time). With
`pd_policy = "pin"` the start is first shifted to Pd = `min_pd`. With
`"free"` a start whose Pd is above `min_pd` is kept as it is (its last
threshold raised to the floor, if any): it is a feasible interior point,
often the previous optimum, and pinning it would discard that.

The solution also reports the schedule as `zscores`, (mean - threshold) /
standard deviation of the unpruned signal score per stage, and
`start_zscores` reads the start in that form. Schedules carry over
to other bin counts, S/N and pulse widths in z-scores: a chain of ten
patterns through 16, 32, 64 and 128 bins, each started from the previous
warm solution with two passes, stays at 0.95-1.04 of six-pass solves from
the flat start (mean 0.98), and chains of thresholds at one bin count do not
drift either (0.988 over 37 links, worst link 1.085).

**What it guarantees.** Every accepted move lowers the objective on that pass's
samples. The descent stops because its pass plan is finished, not because no
move is left: neither a local nor a global minimum is certified. The condition
it moves towards is first order (Kuhn-Tucker like): the cost saved per unit of
Pd lost is the same for every block. Empirically,
restarting from a solve's own z-scores four times on fresh samples across 12
patterns (16-512 bins, 2-5 parameters) reaches a best L 0.990 of the cold solve
(geometric mean; 0.971 worst, single restarts 0.971-1.074), and C scatters by
1.5 % median (4.5 % worst) across seeds at `min_pd` 0.1. A stronger reference
(2^17 signal and 2^15 noise trials, finer steps, nine solves, best judged C)
puts a cold `pin` solve at about 1.05 of one such restart and 1.07 of the best
of nine (1.04-1.13 over 14 patterns), and at equal Pd the removed
grid searches are 2-8.5 % cheaper on cheap and mid-length patterns and
11-35 % costlier on costly ones (see [performance.md](performance.md)). The descent's
C is near the lowest found, not the lowest.

## Measured behaviour

Production pattern (127 stages), 64 bins, S/N 10, on an L40 with 4 host threads
(2026-12-25, 8 seeds; Pd is the lowest and highest seed, C the geometric mean):

| case | policy | Pd | C | cv of C | time |
|---|---|---|---|---|---|
| `min_pd` 0.1 | `pin` | 0.101-0.104 | 7.98e3 | 0.024 | 0.18 s |
| | `free` | 0.101-0.104 | 8.01e3 | 0.024 | 0.26 s |
| `min_pd` 0.05 | `pin` | 0.051-0.053 | 1.98e3 | 0.027 | 0.18 s |
| | `free` | 0.051-0.053 | 1.93e3 | 0.033 | 0.24 s |

On short patterns `free` delivers an interior Pd > `min_pd` where L = C / Pd is
lower: with 16 segments at S/N 8.1 and `min_pd` 0.1, Pd 0.60 and L 4.5 against
0.10 and 19.8 for `pin`.

One cold `pin` solve of the production pattern, with the constructor:

| nbins | 16 | 32 | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|---|---|
| CUDA, 1 host thread (s) | 0.13 | 0.15 | 0.20 | 0.30 | 0.33 | 0.49 | 0.89 |
| CPU, 4 threads (s) | 2.6 | 3.0 | 6.4 | 11.4 | 14.6 | 24.6 | 44.8 |

A CUDA design does not need more than one host thread. Where the time goes, and
the choices behind it, are in
[performance.md](performance.md#dynamic-threshold-scheme).

Across 1,344 `pin` solves spanning `min_pd` from 0.01 to 0.99 (21 patterns from
8 to 127 stages and 16 to 1024 bins × 8 seeds, judged on 2^17 fresh signal
trials), zero solves fell more than 3 binomial standard errors below `min_pd`
and zero delivered `short`; every judged Pd stayed inside `target + 2 SE ± 5 SE`
(for `min_pd = 0.1`, 0.0976-0.1038 across all 168 solves).

## Reproducibility

Results depend on the seed, the sample sizes and the backend (CPU and CUDA
agree statistically). They do not depend on the thread count, because every
simulated trial draws from its own stream. The CPU noise has the same bits with
AVX-512, AVX2 or no vector instructions. Each sample of a solve draws from its
own seed, `splitmix64(splitmix64(seed) ^ salt)`, with a fixed salt per role
(signal sample, pin bank, report bank, noise genealogies, report noise). The
seed is hashed before the salt goes in, so nearby seeds do not share samples
across roles, and consecutive seeds give independent replications.
`bench/scripts/schemes/golden_solve.py record|check` keeps a bit-exact CUDA
regression golden of `solve()` (valid for one toolchain); `golden_evaluate.py`
does the same for `evaluate()`.

## History

The scheme started as a grid search over (stage, threshold, Pd bin) cells. All
its variants are removed; `performance.md` keeps their measurements.

- **`legacy`** (removed 2026-11) was the published algorithm transcribed
  literally: one Monte Carlo simulation per transition and an analytic beam
  around the lower of the expected signal S/N and the trials-aware S/N.
- **`improved`** (removed 2026-12) was the same search with one simulation per
  parent cell. Each cell kept the candidate whose Pd estimate was high by
  chance: on the 127-stage production pattern its in-run Pd was 10-25 %
  optimistic, and the delivered Pd scattered by about 7 % between seeds.
- **`shared`** (removed 2026-12) counted every path's Pd on the same signal
  trials, searched a beam guided by a pilot simulation, then lowered and
  tightened the chosen path on fresh samples.
- **`robust`** (removed 2026-11) was `shared` with a second search pass, a
  shortlist of four paths compared on fresh noise and block moves of ±2 grid
  steps, at about 2.5 times its run time.

The descent replaced them because it is cheaper on long patterns, holds Pd at
the target and needs no search states, grids or beam settings.

## Limitations

- No optimality guarantee: the constants above are heuristics, and the descent
  ends with its pass plan (one sweep per pass, one conditional repeat per
  level), not at a certified minimum.
- `fap` and `final_threshold` are available from `DynamicThresholdScheme`'s API
  (`DescentOptions`); the EP planner leaves the last pruning threshold free and
  applies `snr_min` strictly to the post-`ascend` candidate scores.
- The Pd guarantee is statistical (target `min_pd` + 2 standard errors of a
  2^17-trial count) and holds for the simulated signal model: a pulse of the
  reference shape at the design S/N, folded without loss. Mismatch loss of the
  EP search and multi-leaf detection are outside it.
- `min_pd` is delivered, with no hidden margin. Earlier designs delivered
  Pd 0.11-0.17 for a target of 0.1 above 128 bins by accident, so they kept
  pulses below the design S/N more often: at S/N 7 the descent's per-run Pd
  is 10-25 % lower than theirs. Matching them needs `min_pd` 0.12-0.15, at
  1.2-1.9 times the cost (see [performance.md](performance.md)). The runs of
  a search are correlated, so Pd per search is well below
  1 - (1 - Pd)^nruns.
- The descent minimises the total work C, not the peak population of a
  chunk: on one production plan `max_sugg` rose by 34 % while C fell (see
  [memory.md](memory.md#planning)).
- Pd is survival to the final candidate list, not completeness at a
  false-alarm rate. By default the last threshold is chosen by cost alone
  (`w_terminal` weighs the final survivors); `fap` or `final_threshold` puts a
  floor under it (issue #42). At low S/N a high Pd can need a final list that
  keeps about 10^-5 of the noise, so the next processing step must be cheap
  enough for it.
- The reported C is an independent but noisy Monte Carlo estimate; on very
  large irregular trees it can be off by a large factor.

## References

- Eales, J. D. & Jennison, C. (1992), "An improved method for deriving optimal
  one-sided group sequential tests", Biometrika 79, 13-24.
- Jennison, C. & Turnbull, B. W. (2000), "Group Sequential Methods with
  Applications to Clinical Trials", Chapman & Hall/CRC.
