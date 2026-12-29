# Candidate products

FFA and candidate-enabled Taylor EP sweeps write versioned common candidate
files, `<prefix>_ffa_results.h5` and `<prefix>_ep_results.h5`. Searches operate
on **one already dedispersed DM trial**. Loki does not perform a DM search or
distill candidates across DMs.

## Switching candidate processing off

Candidate processing is on by default. Turn it off to get the output of
earlier versions:

- TOML: `[candidates] enabled = false`;
- CLI: `loki search ffa --no-candidates` or `loki search ep --no-candidates`;
- Python/C++: `CandidateOptions.enabled = False` (`enabled = false`).

With processing off, nothing is grouped, selected or sorted. FFA reserves
no host memory for it: the whole `max_process_memory_gb` goes to the
search. FFA writes the flat detection file `<prefix>_ffa_results.h5` of
earlier versions, one root row per passing trial with the search attributes
at the root. It also carries two additive items, `detection_id` and
`/regions`. This flat file is also the spool candidate processing starts
from, so `loki publish` (or `FFAFreqSweep.publish_candidates`) can
publish it later. EP writes
its run groups; Taylor runs still save their winning `width`. A Taylor EP
search reduces each run as it writes it, as with processing on (below), and
reserves `memory_gb` for that on the CPU: `loki publish` of the result then
gives the product the search with candidates would have written. Add
`max_per_cell = 0` (`--max-per-cell 0`) to keep every final leaf, as earlier
versions did. `publish_candidates` refuses options with processing off.

## EP candidates

Taylor EP sweeps can publish the same common candidate tables after every
independent run has finished and the run files have been merged. CPU runs
remain independent and may execute concurrently. Postprocessing reads their
final leaves across all runs/chunks, applies `snr_min`, reduces each run's
leaves (by default; see [Keeping the strongest trials per frequency
cell](#keeping-the-strongest-trials-per-frequency-cell)), then uses the same
phase-track grouping and selection as FFA. Every retained leaf contributes
one winning boxcar width. There is no expansion into multiple width trials.
The reduction works within each run, so it never suppresses a weaker run's
leaves in favour of a stronger run's.

The result remains `<prefix>_ep_results.h5`. Existing `/chunks/.../runs/...`
diagnostics and search attributes are preserved alongside `/observation`,
`/processing`, `/search`, `/detections`, `/clusters` and `/candidates`.
`retain_detections = false` removes the common raw table; the run
diagnostics remain available.

With the reduction on, a run group keeps only its retained leaves: its
`param_sets`, `scores`, `scores_ep` and `width` hold one row per retained leaf,
in spool order, and `leaf_index` gives each row's row in the search spool,
which is the `source_index` of its detection. Its other datasets
(`level_stats`, `snail_scheme`) and attributes are copied whole, and it gains
the attributes

| Attribute | Meaning |
| --- | --- |
| `n_final_leaves` | Leaves of the run in the spool |
| `n_leaves_above_snr_min` | Of those, leaves at or above `snr_min` |
| `n_cell_dropped` | Dropped by the cell cap |
| `n_dominated` | Absorbed by a stronger leaf of the run |
| `n_leaves_retained` | Retained: the run's rows, and its detections |
| `max_cell_dropped_snr` | Highest S/N the cell cap dropped (0 when none) |
| `max_per_cell_used` | Leaves each cell kept: `max_per_cell`, or less when `memory_gb` forced it lower |

so `n_leaves_above_snr_min = n_cell_dropped + n_dominated +
n_leaves_retained`.

A candidate search applies the reduction while it writes each run, so its
spool already holds only the retained leaves: a search whose 32 runs ended
with 83 million final leaves wrote a spool of about 1.5 MB instead of 10 GB,
and its postprocessing took a fraction of a second. The run groups of such a
spool carry `leaf_index`, the counts above and the options they were reduced
with (`reduced_max_per_cell`, `reduced_cell_bins`, `reduced_cell_log_width`,
`reduced_dominance_kappa`, `reduced_radius`, `reduced_phase_radius`,
`reduced_snr_min`), and `reduced_at = "search"`; a run reduced at
publication records the same, with `reduced_at = "publication"`. Leaves
below `snr_min` are not kept. Publishing such a
spool again (`publish_candidates`, for example after an interrupted
postprocessing), or republishing a reduced product, requires the same
options and `snr_min`, and gives the same product; other options raise an
error, since the dropped leaves are gone. To
keep every final leaf, search with `max_per_cell = 0`, with or without
candidates. A search without candidates (`--no-candidates`) reduces its runs
too, unless `max_per_cell = 0`. Publishing a full spool, such as one written
with `--no-candidates --max-per-cell 0`, reduces it then: a 10 GB spool of
83 million leaves gave a 1.5 MB result. With `max_per_cell = 0` the run groups
are copied whole, as before.

EP limits on acceleration, jerk and higher derivatives (from `[search]` or
`[search.orbit]`) apply at the epoch of each run's reference segment, while
leaves are reported at the observation midpoint. A leaf's reported
parameters can therefore lie outside the box: for a jerk search,
`|a| <= a_max + j_max * T / 2` (tested in
`tests/cpp/api/ep_outside_prior_t.cpp`), and correspondingly for higher
orders. Such leaves are kept, not vetoed, since a real system near the edge
of the prior lands there, and every table row carries `outside_prior` (1 when
a non-frequency parameter lies outside its chunk's limits, recorded in the
chunk's `param_limits`, `(nparams, 2)` as `[min, max]` in `param_names`
order). It is 0 for FFA rows and for spools written before `param_limits`.

The candidate score is the existing run `scores` value: maximum boxcar S/N of
the final reintegrated fold under the configured `score_mode` (raw `M_max`
single-boxcar GLRT for both `boxcar_glrt` and the EP-only `boxcar_wlse_*`
modes). `scores_ep` remains the pruning-score diagnostic. Candidate options
and S/N selection do not change pruning thresholds, survivor decisions or RNG
streams. Width identity is recovered from the final folds using the same
backend scorer; the first configured width wins an exact tie. In
`score_mode = "double_boxcar_glrt"`, `final_widths` / `width` records
`w1 + w2` (the combined width of the winning pair) whenever the double-boxcar
branch wins. Each run now saves this identity in `width`; a chunk saves
`scoring_widths`.

### Unified GLRT scoring and `score_mode`

FFA, EP, `refold`, `inject`, and `simulate` all score `(E, V)` folded profiles
with the centered-E + centered-V heteroscedastic GLRT:

```text
Z_W = (E_w - (V_w / V_tot) * E_tot) / sqrt(V_w * (V_tot - V_w) / V_tot)
```

with a relative exposure floor `eta_floor = 0.1` (`V_w > max(fl_base, 0.1 * (w / nbins) * V_tot)`
and `V_off > max(fl_base, 0.1 * ((nbins - w) / nbins) * V_tot)`) that suppresses
low-exposure edge spikes without extra FFT cost. Boxcar trial widths are
generated over `ducy_max` in `(0, 1]` via mirrored log-odds `floor` stepping up
to `min(floor(ducy_max * nbins), nbins - 1)` (`wtsp >= 1`) and evaluated
through complement dual-extrema (`w <-> nbins - w`). A width with no window
passing both floors scores 0. The search scorers work in FP32 and form
`V_w * V_off`, so a fold's `V_tot` must stay below about `10^19` (the folded
variance of a normalised series is many orders of magnitude smaller).

Setting `[search] score_mode = "double_boxcar_glrt"` (default `"boxcar_glrt"`)
enables opt-in double-peak scoring: an anchored same-width disjoint-partner
2-window ANOVA GLRT evaluated alongside single-boxcar GLRT via
`T = sqrt(max(0, Z_1+^2, S_2 - c_2))`, using decimated partner strides at
`nbins >= 256` (always including the last partner start) and static
offline-calibrated `c_2(nbins)` penalties (`FAP = 1e-4` for single-stage
FFA/refold, `FAP = 1e-1` for multi-stage EP/DTS). The `c_2` table is calibrated
at `ducy_max = 0.2`, `wtsp = 1.5` and applied unchanged at other width grids.
When the double branch wins, EP `final_widths` and `width` record `w1 + w2`;
FFA `width` records the narrowest configured trial width `>= w1 + w2`, or the
widest trial width when `w1 + w2` exceeds it (FFA scores are stored per
configured width).

Setting `score_mode = "boxcar_wlse_oup4"` or `"boxcar_wlse_ush6"` (EP only;
rejected by FFA) enables opt-in width-marginalised log-sum-exp pruning
(`docs/dts.md`) with optional `wlse_tau_scale` (default `1.0`) and
`wlse_priors` overrides. Only the stage pruning decision uses `S_wlse`; final
reintegrated candidate scores, `winning_widths`, `harvest_min_snr`, and
`impulsive_veto` always use raw single-boxcar `M_max`. Note that
`boxcar_wlse_ush6` (and `boxcar_wlse_oup4` at `wlse_tau_scale = 0.78`,
`nbins = 64`) regresses on narrow/impulse pulses; GPU wall-clock gains are
small at `nbins <= 64` and overloaded bright-source bands can evaluate more
leaves (see [performance.md](performance.md)).

This increment supports full-observation Taylor searches (acceleration, jerk,
snap, and the five-parameter circular-orbit search through crackle), with or
without `[ep.rfi]`. Common-product construction rejects Chebyshev requests, and
CUDA EP rejects `impulsive_veto`. The existing diagnostic constructor remains
available for other supported searches.

A circular search reports each leaf's derivatives at the observation midpoint
under the leaf's own model (an orbit, or a polynomial where its terms are not
significant), so the common tables hold them as for a Taylor search.
Clustering compares candidates by the Taylor track through crackle; over an
observation that is a small fraction of the orbit, the next term is small,
and it largely cancels between two candidates on the same orbit.

In Python, pass `candidates=CandidateOptions.ep_defaults()` to opt in with
the EP defaults (a plain `CandidateOptions()` keeps every leaf);
`candidates=None` retains the existing diagnostic-only API. In C++, use the overload whose
second argument is `CandidateOptions`. The CLI enables candidate processing
for supported Taylor searches using the existing `[candidates]` table and
the same flags as FFA, including `--no-cluster`. Other CLI models retain
diagnostic output and report that common candidates are unsupported.

For a Taylor search configured in `ep.toml`, with output directory `results`
and prefix `search`, the CLI search and conversion are:

```bash
loki search ep -c ep.toml
loki-candidates results/search_ep_results.h5 results/search.cands
```

Clustering is enabled by default. The converter exports `/candidates`, the
selected representatives, unless a different table is requested. See
[PulsarX conversion](#pulsarx-conversion) for metadata and folding-epoch
requirements.

```python
options = libloki.configs.CandidateOptions()
options.memory_gb = 0.25
sweep = libloki.prune.EPFreqSweep(
    cfg, ref_segs=[2, 4], show_progress=False,
    candidates=options, backend="cuda",
)
sweep.execute(ts_e, ts_v, "results", "search", observation=observation)
```

Completed Taylor runs already report their kinematic parameters at the full
observation midpoint, independent of the starting reference segment. The
adapter normalizes these reported terms to frequency derivatives without
applying a second epoch shift. Native value/scale pairs are retained in the
run diagnostics. Each EP detection carries its leaf's scales as
`param_errors`, with `has_parameter_errors` set: the width of the leaf's
cell in each parameter (its grid step), a grid resolution and not a
statistical uncertainty. `|value| / error` says how many cells from zero a parameter is,
which is how the search itself decides when a derivative is resolved.

The second value of a leaf's last row (`param_sets[..., -1, 1]` in a run
group) is its basis code (`loki::search::LeafBasis`), copied to the
`leaf_basis` column:

| Code | Basis |
| --- | --- |
| 0 | polynomial: every polynomial search, and the Taylor channel of a circular-orbit search |
| 1 | circular orbit resolved by snap and acceleration, omega^2 = -snap / acceleration |
| 2 | circular orbit resolved by crackle and jerk (the crackle hole), omega^2 = -crackle / jerk |

A circular-orbit search records the code at every stage, when it moves the
leaf to the next reference time, so it names the basis of the leaf's last
propagation. Once a leaf is propagated as an orbit, its snap and crackle are
computed from omega (snap = -omega^2 acceleration, crackle = -omega^2 jerk),
so `-snap / acceleration` equals `-crackle / jerk` for codes 1 and 2 by
construction and is no evidence of a resolved orbit; the code is. `p_orb`
(seconds) is 2 pi / omega for codes 1 and 2 from the pair that resolved the
orbit, and 0 otherwise. Codes are never renumbered; 3 and above are reserved
for future bases, and loki rejects a code it does not know.

Each run group of a circular-orbit search also holds `level_stats_circular`,
one row per pruning stage: `level`, `n_leaves_snap` and `n_leaves_crackle`,
the leaves the stage propagated (those that passed its threshold) as code 1
and code 2; the rest went through the Taylor channel. Unless the stage
overloaded and trimmed its tree, these are its survivors
(`level_stats.n_leaves_surv`), and the last row matches the codes of the
run's final leaves before the per-run reduction (a reduced run group keeps
only its retained leaves). Seed slices add up by level. Other searches do not write
the table.

`/search/sources/run_path` and `chunk_id` map each `source_region` to its
original run. `source_index` is the original final-leaf row, and the uint64
identity is `(source_region << 32) | source_index`. Source ordinals follow
sorted run paths, independent of writer completion order. Both indices have
explicit overflow checks. Every common row retains its original score,
width, bin count and native parameters.

Publication is atomic. The completed search is `<prefix>_ep_spool.h5`, with
its configuration, before postprocessing starts, and is removed only once the
result is in place. If postprocessing fails or the process is killed there
(out of memory, SIGKILL), the previous product is preserved and the spool
stays; the next search with the same prefix replaces it. Retry without searching again with
`loki publish results/search_ep_spool.h5` (see
[Publishing a kept spool](#publishing-a-kept-spool)), or in Python:

```python
libloki.prune.EPFreqSweep.publish_candidates(
    "results/search_ep_spool.h5", "results/search_ep_results.h5",
    candidates=options, observation=observation,
)
```

The default retry threshold comes from the spool's saved `snr_min`; an explicit
override affects postprocessing only. Supply the original observation metadata
again, as with FFA retry publication. Incomplete spools are rejected. The
common Python reader and PulsarX converter accept supported EP products with
the same DM/frame/epoch requirements; nonzero derivatives above jerk are
still rejected by PulsarX export.

### RFI control of the pruning (`[ep.rfi]`)

The EP pruning can mask frequency windows, harvest leaves far above the
pruning threshold (a bright source or an RFI line) and veto leaves whose last
segment adds an implausible share of their S/N. The mask and the harvest run
on both backends; the veto runs on the CPU only (with `backend = "cuda"`,
`impulsive_veto = true` fails before any data is read). On both CPU and CUDA a
harvested leaf and newly masked leaves in its batch are dropped immediately at
the level where the source is harvested, including at the final pruning level. A
CUDA plan counts the device memory of the mask (and, when
harvesting, of the harvest staging), and its plan cache records whether the
table is active and the harvest settings: turning either on or off needs a
new plan, whose chunk edges can differ, and so can the search grid of
chunks the mask never touches. The table is optional; without it the
search and its output are unchanged.

A line zapped as a `birdie` is notched at its unaccelerated frequency
only; its Doppler-drifted copies at large |a| can still give detections. A
`pulsar_mask` window over the line removes them at every acceleration.

```toml
[ep.rfi]
pulsar_mask = [[49.9, 50.1]]   # Hz, every acceleration; f*k and f/k too
n_harmonics = 0                #   for k in [2, n_harmonics]; harvest windows too
fractional_harmonics = false   # every reduced p/q != 1, p, q <= n_harmonics
harvest = true
harvest_min_level = 10         # first pruning level that may harvest
harvest_offset = 10.0          # above the level's pruning threshold
harvest_min_snr = 40.0         # lowest harvest threshold
harvest_mask_ntiles = 4.0
max_harvests = 4096            # records per run; masking continues beyond
harvest_store_folds = true
impulsive_veto = false
impulsive_kappa = 6.0
impulsive_min_level = 6
impulsive_min_snr = 8.0
```

With `fractional_harmonics`, every window is also masked at each reduced
ratio `p/q != 1` with `p, q <= n_harmonics` (`n_harmonics` at most 32): a
bright harvested source's 3/2 and 3/4 then stay out of the tree as well as
its integer harmonics.

A level's harvest threshold is `max(harvest_min_snr, threshold + harvest_offset)`
from `harvest_min_level` on, built for each chunk from that chunk's own
pruning threshold scheme. Any source whose partial S/N crosses it is removed,
a real pulsar as well as RFI, so set `harvest_min_snr` above the S/N of the
weakest source you want to keep as a candidate. A source's partial S/N grows
about as the square root of the fraction of the data seen, so with the default
floor of 40 a source of final S/N below 40 is never harvested and a source of
S/N 80 is harvested about a quarter of the way through the levels
([performance](performance.md)). The chunk records the threshold scheme in
`/chunks/<chunk>/rfi_config/harvest_scheme`, with the other settings as
attributes and the mask as `pulsar_mask` (`f_lo, f_hi, a_lo, a_hi` rows). A
harvested leaf is removed from the tree and its neighbourhood (the leaf's tile
times `harvest_mask_ntiles`, plus its Doppler sweep over the observation) is
masked for the rest of the run. Each run's harvests are in
`/chunks/<chunk>/runs/<run>/harvest`: `param_sets` (as the final leaves, but
referenced at `t_ref`, the reference time of the level that harvested them),
`scores` (the partial S/N at that level), `levels`, `seg_idx`, `t_ref`, and
`folds` when `harvest_store_folds` is on; `n_harvested_total` counts harvests
beyond `max_harvests` too. The command line sets `--pulsar-mask F_LO:F_HI`
(repeatable), `--harvest/--no-harvest`, `--harvest-min-snr`, `--harvest-offset` and
`--impulsive-veto/--no-impulsive-veto`.

Common candidates work with an active `[ep.rfi]`. The final leaves are
published as usual: a masked, vetoed or harvested source no longer reaches
them. Harvested leaves are not detections. They are referenced at the
harvesting level's `t_ref`, not at the midpoint, their score is a partial
S/N, and they have no winning width, so they stay out of `/detections`,
`/clusters` and `/candidates` and remain in each run's `harvest` group of the
result (copied whole, also when the run's final leaves are reduced). A
strong source is usually harvested once per run and chunk.

So that a harvested source is not missed, the result also has a
`/harvested` table, with or without common candidates: one row per source,
merging the records whose harvest windows overlap in frequency, strongest
first. Each row holds the strongest record's `param_sets` and
`param_errors` (at its `t_ref`), `snr` (its partial S/N, not comparable
with detection S/N), `level`, `seg_idx`, `t_ref`, the merged window
`f_lo`/`f_hi`, `n_records` and `n_runs` (how many records and runs saw the
source) and `run` (where the strongest record is). Harmonics of a source are
separate rows. The search summary and `loki inspect` list these sources,
and `/run_stats` counts them (`n_harvested_sources`).

### Folding a leaf with loki's own model

`libloki.psr_utils.leaf_phase` gives the pulse phase, in cycles, of an EP leaf
at any times, with the model the search propagated that leaf with.
`libloki.fold.fold_phase` folds a weighted series at those phases, binning
each sample as the brute fold does. A fold made this way cannot drift from
the search when the search's model changes.

```python
import h5py
import numpy as np

# ts: the searched series (libloki.io.TimeSeries), tsamp its sample time
with h5py.File("results/search_ep_results.h5") as f:
    run = f["chunks/chunk_0000/runs/004_00"]
    leaf = run["param_sets"][0]  # (n_params + 2, 2): values and errors
    tobs = f.attrs["tobs"]
times = np.arange(ts.ts_e.size) * tsamp
phase, model = libloki.psr_utils.leaf_phase(leaf, times, tobs / 2)
fold = libloki.fold.fold_phase(ts.ts_e, ts.ts_v, phase, nbins=64)  # (2, 64)
```

A reported leaf refers to the middle of the searched span, so `t_ref` is
`tobs / 2` on the clock of `times`. The phase is
`f * ((t - t_ref) - D(t - t_ref) / c)`. For a Taylor leaf, D is the
polynomial of its derivatives. In a five-parameter (circular) search, D is a
circular orbit when snap and accel (else crackle and jerk) are significant at
`propagator_significance` and imply a real angular frequency; `model` names
the choice (`"taylor"`, `"circular_snap"` or `"circular_crackle"`). The gauge
step that reports a leaf adds a term of order dv/c to its errors, so a leaf
within about that of a significance threshold may be classed differently from
the search's last level.

## Search configuration

```toml
[input]
timeseries = "trial.tim"
# Optional overrides when input metadata is missing or incorrect:
# dm = 42.5
# start_mjd = 60000.0
# barycentric = false

[search]
snr_min = 7.0

[candidates]
cluster = true
grouping = "transitive" # alternative: "anchored"
radius = 1.0
phase_radius = 0.05
retain_detections = true
flag_harmonics = false
remove_harmonics = false
# Harmonic ratios p/q with p, q <= harmonic_denominator_max (1:1 included)
harmonic_denominator_max = 16
harmonic_phase_distance = 1.0
harmonic_snr_distance = 3.0
# Parents of at least this S/N also take children within this fractional
# frequency of p/q times their own, with no track test (bright binaries, e.g.
# 3e-4); 0 disables. Each such parent covers ~2% of the frequencies.
harmonic_doppler_tolerance = 0.0
harmonic_doppler_min_snr = 20.0
max_per_cell = 0 # EP: 32
# cell_bins or cell_log_width: exactly one is required with max_per_cell
# cell_bins = 64.0 # EP default
dominance_kappa = 0.0 # EP: 1.5
max_candidates = 0
memory_gb = 1.0
# temporary_directory = "/scratch/loki"
```

CLI equivalents include `--no-cluster`, `--cluster-grouping transitive|anchored`, `--cluster-radius`, `--cluster-phase-radius`,
`--no-retain-detections`, `--flag-harmonics` / `--no-flag-harmonics`,
`--remove-harmonics` / `--no-remove-harmonics`, `--max-per-cell`, `--cell-bins`, `--cell-log-width`, `--dominance-kappa`,
`--max-candidates`, `--candidate-memory-gb`, `--candidate-tempdir`,
`--dm`, `--start-mjd` and `--barycentric true|false`.
Harmonic removal requires harmonic flagging. Zero maximum candidates means
unlimited. Clustering is enabled by default; raw retention is enabled by default.

Python uses `libloki.configs.CandidateOptions` and
`libloki.io.ObservationMetadata`:

```python
from loki import libloki

options = libloki.configs.CandidateOptions()
options.grouping = "transitive"
options.radius = 1.0
options.phase_radius = 0.05
options.retain_detections = False
sweep = libloki.ffa.FFAFreqSweep(cfg, candidates=options)
sweep.execute(ts.ts_e, ts.ts_v, "results", "trial", observation=ts.observation)
```

Array-based callers provide observation metadata explicitly; omitted DM, start
MJD and timing frame remain unknown. Values from `.tim` and `.dat`/`.inf`
headers are available through `TimeSeries.observation`. A known DM of zero is
distinct from an unknown DM. CLI overrides take precedence over header values.

## Clustering and harmonic selection

The production minimum S/N is 7, configurable through `search.snr_min` or
`--snr-min`. This threshold reduces noise triggers; it does not deduplicate
responses to a real source.

Every FFA score passing `search.snr_min` remains a detection, including separate
boxcar-width trials. Candidate processing changes neither scores nor the search
grid. Detections are ordered by decreasing S/N; ties use ascending frequency
derivative vectors, narrower duty cycle, higher bin count, then detection ID.
The default `grouping = "transitive"` computes connected components of the
pairwise phase-track graph (friends of friends). Any detection can connect two
components, including a weak detection that would not be a representative.
Each final component is represented by its strongest original trial, with the
same deterministic tie breakers. Final cluster IDs are assigned in decreasing
representative S/N order after all bridges are resolved.

Two detections have an edge when the span (maximum minus minimum) of their
unwrapped phase residual is at most
`max(phase_radius, radius * min(width_a/nbins_a, width_b/nbins_b))` cycles.
`radius` defaults to 1 pulse width; `phase_radius` defaults to 0.05 cycles.
Constant phase offsets cancel. All polynomial extrema, including interior
stationary points, are evaluated, so acceleration and higher derivatives
participate in the comparison. For constant acceleration and midpoint time t,
`delta_phase(t) = delta_f*t + delta_fdot*t*t/2`, where `fdot = -f*accel/c`.
Equal frequencies with incompatible acceleration tracks do not get a direct
edge. Mixed offsets use the full phase polynomial, not separately normalized
frequency and acceleration cuts. Edges cross chunk/band boundaries and bin counts.

A transitive link limit is not a component-diameter bound. Chains can join
nearby independent pulsars; a component describes a connected response family,
not a guarantee of one source. `clusters/phase_extent` records the maximum
phase span from the representative to any member, in cycles, making long
chains visible. A later profile/secondary-peak verification step can distinguish
blended signals. Larger radii can increase bridging. No phase-only rule can
separate identical derivative tracks differing only in pulse phase.

Exact derivative-track duplicates are compressed in the neighbor index, while
all their raw detections and membership counts are preserved. The strongest
trial supplies the representative; the widest recorded duty cycle supplies
the union of that track's possible neighbor edges. A later weaker, wider trial
therefore triggers another neighbor query. This compression exactly preserves
the full per-width graph; it does not discard weaker widths before clustering.
EP inputs that already retain only the winning width use the same interface.

Set `grouping = "anchored"` to restore strongest-representative suppression:
each trial can join only an existing representative, so weak trials cannot
bridge components. This rule can leave several representatives on one response.
Both modes use the same edge predicate. `phase_radius = 0` disables the minimum
phase-cycle floor; `cluster = false` disables grouping entirely and keeps each
detection as its own representative.

Representative parameters and scores are never averaged or added. The default
uses riptide-style transitive grouping with full Taylor phase tracks rather
than frequency alone. Harmonic relationships are handled separately.

Harmonic processing is a separate opt-in pass over representatives, in
decreasing S/N. A representative is a harmonic of a stronger one that is not
itself a harmonic (its parent) when their frequencies are in a ratio `p/q`
with `p, q <= harmonic_denominator_max` (1:1 included, for responses the
grouping kept apart) and either

- their full phase tracks, the parent's scaled by `p/q`, stay within
  `harmonic_phase_distance` pulse widths of the faster one, which compares
  every searched derivative (a harmonic shares its parent's acceleration and
  jerk); or
- the parent's S/N is at least `harmonic_doppler_min_snr` and the frequency is
  within `harmonic_doppler_tolerance` (a fraction) of `p/q` times the
  parent's. This is for a binary whose orbit curves its track beyond the
  search's order, so its family spreads over the orbital Doppler range
  instead of following one track; 3e-4 covers 90 km/s. It is off by default
  (`harmonic_doppler_tolerance = 0`). Enable it only when few parents reach
  `harmonic_doppler_min_snr`: with orders up to 16 and 3e-4 each such parent
  covers about 2% of the frequencies of a 5-720 Hz search, so with many
  bright parents almost everything becomes a harmonic (97% of 10^4 unrelated
  synthetic candidates of S/N 10-40). It applies only when `p/q` is the one
  ratio of the allowed orders within the tolerance: with large
  `harmonic_denominator_max` some ratio is within it of almost any
  frequency.

A harmonic's S/N may exceed its parent's by at most `harmonic_snr_distance`;
there is no lower bound, since a subharmonic's S/N depends on the pulse width
and the boxcar. Of all parents, the simplest ratio (smallest `p*q`) wins, ties
to the stronger parent. `parent_cluster_id` is always a root, so a family is a
root and the representatives that name it. The stored parent is the stronger
representative; it is not a claim about which observed peak is the physical
fundamental.

On a 2^26-sample frequency-only search with two bright pulsars (an isolated
one and a binary; 413 representatives) and the Doppler test at 3e-4, every
representative labelled as a harmonic of either joined its family, and the
weaker known pulsars stayed roots except one at exactly three times the
isolated pulsar's frequency, flagged as its harmonic, which no single file
can rule out. Without the Doppler test the binary's family stays apart:
its track is curved beyond the search's order. Among unrelated candidates
the track test relates some by chance, more as candidates crowd: 5% of 10^4
and 26% of 10^5 synthetic ones spread over 5-720 Hz. All candidates in a
file have the same DM, so no DM-distance rejection is applied; inspect
harmonic associations before choosing to remove them. Flagging takes 0.2 s
for 10^4 representatives and 4 s for 10^5.

Removal affects the folding list, while `/clusters` retains flagged rows.
The optional count limit is applied last, in decreasing S/N order. Neither
mechanism alters `/detections`.

### Rows in zapped windows (`in_zap_window`)

Every table row carries `in_zap_window`: 1 when its `f0` times a ratio `p/q`,
with `p` and `q` from 1 to 4 (1/4, 1/3, 1/2, 2/3, 3/4, 1, 4/3, 3/2, 2, 3, 4),
lies inside a frequency window the preprocessing zapped. A search fills the
windows from the `[preprocessing]` birdies (`freq -+ width / 2`) when it runs
the robust preprocessing; the data-driven periodic zap is not included. The
flag removes nothing: noise in and near a zapped window can still fold to a
near-threshold peak, and sifting can down-weight such rows. The windows are
`/processing/zap_windows` (`(n, 2)`, Hz) with `zap_window_ratio_max`.
Library callers set `CandidateOptions::zap_windows` themselves
(`FFATomlConfig::candidate_options()` derives them from a configuration); a
`loki publish` of a kept spool derives them from the stored configuration.

### Keeping the strongest trials per frequency cell

A search can leave millions of trials above `snr_min`, most of them responses
to the same few sources or to interference. Grouping holds every distinct
track in its index, so such a search exhausts `memory_gb` long before
`max_candidates` applies. `max_per_cell` bounds the input instead: only the
`max_per_cell` strongest trials of each frequency cell of each source, by the
detection order above, are sorted, grouped and written. Zero `max_per_cell`
keeps every trial; with more than 100,000 detections it logs a warning.
On the command line `--max-per-cell 32` is enough: without a configured cell
width it uses the EP default, `cell_bins = 64`.

**EP searches reduce their final leaves by default**: `search ep` and
`EPFreqSweep.publish_candidates` start from
`CandidateOptions::ep_defaults()` (`libloki.configs.CandidateOptions.ep_defaults()`
in Python), which keeps 32 leaves per cell of 64 Fourier bins (`max_per_cell
= 32`, `cell_bins = 64`) and absorbs dominated leaves (`dominance_kappa =
1.5`, below). `max_per_cell = 0` in `[candidates]` (or `--max-per-cell 0`)
keeps every leaf and gives the full, unreduced product. A Taylor search
without candidates (`--no-candidates`) reduces its runs with the same
options. FFA searches and a default-constructed `CandidateOptions` keep
every trial.

On searches with known pulsars and injections, these defaults kept every
source's best S/N and every run that detected it, while publishing 2
percent of the leaves above `snr_min` or fewer; a search of 734,590 leaves
that took more than 30 minutes to postprocess unreduced published in about
a second.

A cell is a frequency interval of one source: one EP run, or one FFA search
region (`source_region`). Cells of different runs never compete, so a bright
source that fills a cell in its strongest runs does not displace its weaker
detections in the other runs, and the number of runs that detect a source is
kept. Set exactly one cell width with `max_per_cell` (EP sets `cell_bins`):

- `cell_bins`: a trial at frequency f is in cell `floor(f * tobs / cell_bins)`,
  a width of `cell_bins` Fourier bins;
- `cell_log_width`: a trial is in cell `floor(ln(f) / cell_log_width)`, a
  constant fractional width.

The cap is applied as the spool is read, before the external sort, so the
sort and the grouping see at most `max_per_cell` trials per cell. EP runs are
capped one at a time, so the cap holds the kept trials of a single run. Dropped
trials are not detections of the product: they are not in `/detections`, and
the root attribute `n_cell_dropped` counts them (`n_detections` counts the
kept ones). The kept trials are charged against `memory_gb` like the
grouping index. When the kept trials of a run (of the whole search, for
FFA) would exceed it, every cell keeps half as many, as often as needed, and the log warns; the kept set
is still independent of the order the trials arrive in, and the same as a
smaller `max_per_cell` from the start. Only when one trial per cell does not
fit does the cap fail. The cap applies to EP and FFA alike, and to
`publish_candidates`. An EP search that reduces its runs as it writes them
reduces one run at a time, whatever the number of CPU workers, so one
`memory_gb` covers them all; publication also sets aside its source index
from `memory_gb`, so when the budget binds it can keep fewer leaves per cell
than the search did, never more.

### Absorbing trials a stronger trial explains

Most trials a cell keeps are still responses to the same pulse: the same
track at a slightly different acceleration or frequency, or a track that
crosses the pulse for part of the observation. With `dominance_kappa`
positive, each run's cell-capped trials are visited in
detection order, and a trial is absorbed by a stronger kept trial of the same
run that explains it:

- their phase tracks stay within the suppression radius of each other,
  `max(phase_radius, radius * w)` cycles, w the narrower duty cycle; or
- its S/N is at most `dominance_kappa` times what the stronger trial's pulse
  gives along its track. That fraction is estimated with a boxcar model: the
  phase difference of the two tracks is sampled at 129 times over the
  observation, and a boxcar of width W (from w to a duty cycle of 0.3, in
  steps of 1.5) that holds a fraction q of the samples recovers
  `q * sqrt(w / W)` of the stronger S/N.

Both tests use w, the narrower of the two duty cycles, not the stronger
trial's own. With the stronger trial's duty cycle the model absorbs more of
a run's weaker responses to the same source: measured on three searches with
known pulsars and injections (2026-11), 1 to 38 percent fewer candidates,
every source still published at its best S/N, but fewer of the runs that
detected it.

Only kept trials within two cell widths in frequency are compared. Absorbed
trials are not detections of the product; the root attribute `n_dominated`
counts them. A second source on a nearby track is kept whenever its S/N is
more than `dominance_kappa` times what the stronger pulse explains. Zero
disables the stage (the default outside EP), and it runs only within the cell
cap: with `max_per_cell = 0` it has no effect.

## Common HDF5 schema 1.0

Root attributes include `schema_version`, `producer`, `algorithm`, `complete`,
`param_names`, `backend` (`cpu` or `cuda`, when the search recorded it),
parameter-model/order/units descriptions, and counts
`n_detections`, `n_cell_dropped`, `n_dominated`, `n_clusters`, `n_candidates`. The initial algorithm is `ffa` and
the model is `kinematic_taylor`.

| Group | Meaning |
| --- | --- |
| `/observation` | Observational attributes; missing optional attributes mean unknown |
| `/processing` | Resolved candidate options |
| `/search` | Original search configuration/attributes, region grids and timer statistics |
| `/detections` | All passing trials, S/N sorted; omitted when raw retention is disabled |
| `/clusters` | All representatives, member counts, relationships and selection decisions |
| `/candidates` | Selected representatives ready for downstream folding |

Candidate tables are columnar. `id` is the representative/detection ID;
`cluster_id` is a zero-based row index into `/clusters`. Cluster IDs are not
renumbered after filtering. IDs/counts use uint64; `parent_cluster_id` uses
int64 with -1 meaning no parent. `source_region` and `source_index` identify an
FFA chunk and its flattened score coordinate. FFA detection IDs encode
`(source_region << 32) | source_index`, independent of buffer flush timing.
`/search/regions/region_NNNN` records each region's parameter limits, grid
counts, scoring widths and fold-bin count. Identity is tied to a particular search plan, not guaranteed across different
grids or chunk plans.

`param_sets` is `(N, len(param_names))` in native Loki parameter order
`[..., jerk, accel, freq]`. Higher derivatives remain in this array.
`param_errors` has the same shape, with validity indicated by
`has_parameter_errors`. FFA supplies none; EP gives each parameter's cell
width (a grid resolution, not a statistical uncertainty).
`f0`, `f1`, `f2` are frequency, frequency derivative and second frequency
derivative in Hz, Hz/s and Hz/s². Other columns include `snr`, `width`, `nbins`,
`duty_cycle`, `member_count`, `phase_extent`, `parent_cluster_id`, `harmonic_numerator`,
`harmonic_denominator`, `selected`, `outside_prior`, `leaf_basis` and `p_orb` (both
0 outside circular-orbit searches) and `in_zap_window`. Nonapplicable relationship fields are
zero/-1. `phase_extent`, `member_count`, `parent_cluster_id`,
`harmonic_numerator`, `harmonic_denominator` and `selected` describe a cluster:
`/clusters` and `/candidates` have them, `/detections` does not. A detection's
`cluster_id` is its row in `/clusters`.

`/observation` records `searched_nsamps`, `original_nsamps`, `tsamp`, `tobs`,
`reference_time_seconds`, source/input identity, and optionally `dm`,
`start_mjd`, `reference_mjd`, `barycentric`, `ra`, `dec`, `telescope`. Unknown
original sample count is zero. The reference is the midpoint of the **searched** interval, including
when the CLI truncates the original series to a power of two. Frequency-only
trials have no evolving derivatives, so the midpoint convention is equivalent
to their original frequency reference.

`/search` records `n_trials`, the nominal number of trials of the search,
also per region (FFA, `regions/region_*/n_trials`: the product of the
parameter grid counts, times nbins, times the number of boxcar widths) or
per chunk (EP, `chunks/chunk_*/n_trials`: the final-level coordinates times
the branching factors, times nbins, times the widths). The trials are
correlated, so it overcounts the independent ones. Files written before it
existed have none.

For kinematic acceleration and jerk, the conversion is:

```text
F0 = frequency
F1 = -acceleration * F0 / 299792458
F2 = -jerk * F0 / 299792458
reference_mjd = start_mjd + tobs / (2 * 86400)
```

The final file is atomically renamed into place only after search, clustering,
selection and serialization succeed. `complete=1` is set explicitly before
publication. An abandoned raw writer does not finalize in its destructor.

If the search finishes but postprocessing fails (the candidate memory budget,
a full scratch disk, an HDF5 error, a killed process), the search's detections
are kept as `<prefix>_ffa_spool.h5` beside the intended output and the error is
rethrown. Publish them without searching again with
`loki publish out/run_ffa_spool.h5 --memory-gb 8` (see
[Publishing a kept spool](#publishing-a-kept-spool)), or in Python, with
larger budgets if needed, passing the same observation metadata as the
search:

```python
options = libloki.configs.CandidateOptions()
options.memory_gb = 8.0
libloki.ffa.FFAFreqSweep.publish_candidates(
    "out/run_ffa_spool.h5", "out/run_ffa_results.h5",
    candidates=options, observation=observation,
)
```

(C++: `pipelines::FFAFreqSweep::publish_candidates`.) A search that fails
part-way leaves nothing behind.

External S/N sorting uses bounded batches and two-way merging, including when
raw retention is disabled. Each sorted record is a full 184-byte `Candidate`,
and the two-way merge rewrites every record about log2(N / 65536) times for N
detections. Plan the scratch disk (`temporary_directory`, by default beside
the output) for a peak of roughly the raw spool + 2 x 184 B x N + the final
file: about 37 GB for 10^8 detections, with several hundred GB written over
the run. The graph index (or representative index in anchored mode) has an explicit
memory limit;
exhaustion fails without dropping detections or replacing an existing final
result. The candidate host budget is reserved within the CPU search cap, so it
must be smaller than `max_process_memory_gb`. CUDA planning still treats the
search cap as device memory; candidate processing uses a separate host budget.
With both clustering and harmonic flagging disabled, singleton results stream
directly without allocating a representative index.
Runtime/allocator/HDF5 overhead is additional to the accounted buffers.

## Run statistics

The CLI adds a `/run_stats` group to every search results file after the run
(`loki::search::write_run_stats`). Its attributes are measurements for batch
scheduling, not search results, and change from run to run:

| Attribute | Meaning |
| --- | --- |
| `timing_<stage>_s` | Wall time of `load`, `preprocess`, `plan`, `search`, `postprocess` and `total` (FFA: `search_and_postprocess`); `publish` in a product of `loki publish` |
| `peak_rss_gb` | Peak resident set size of the process, GB of 2^30 bytes (`getrusage` `ru_maxrss`) |
| `n_runs`, `n_runs_overloaded`, `n_overloads` | EP: runs, runs with at least one world-tree overload, and overloads summed over `level_stats` |
| `n_harvested`, `n_harvests_recorded`, `max_harvested_per_run` | EP with `[ep.rfi]` harvesting only: harvests over all runs (including those beyond `max_harvests`), the records kept, and the most harvests of one run |
| `n_harvested_sources` | EP results with a `/harvested` table: its rows (sources removed by early harvest) |
| `n_leaves_masked`, `n_leaves_vetoed` | EP with an active `[ep.rfi]` only: leaves rejected by the pulsar mask (and harvest masks) and by the impulsive veto, over all levels and runs; zero means the mechanism never triggered |
| `plan_peak_memory_gb` | EP: the largest chunk `chunk_memory_gb` of the plan (device memory on CUDA) |
| `leaves_dropped` | Trials the candidate reduction dropped: root `n_cell_dropped` plus `n_dominated` |
| `max_cell_dropped_snr` | EP: the highest S/N the cell cap dropped in any run (runs' `max_cell_dropped_snr`) |
| `loki_version`, `loki_commit` | The build that wrote the statistics: release and `git describe --always --dirty` at build time (`unknown` outside a git checkout) |
| `config_hash` | `fnv1a64:` and the 64-bit FNV-1a hash, in hex, of the root `config_effective` text; equal hashes mean the same effective configuration |
| `input_path` | The input time series (`/observation@input_path`) |

The reduction has no S/N floor (it keeps the strongest leaves of every
frequency cell, whatever their S/N), so there is no `snr_floor_used`;
`max_cell_dropped_snr` says how strong the strongest dropped leaf was. Per-run
overload counts stay in each run's `level_stats` (`n_overloads`). When any run
overloaded, writing `/run_stats` also logs one warning that lists the
overloaded chunks (nominal band, nbins, overloads and runs), worst first, with
the usual remedies: birdies, an `[ep.rfi]` pulsar mask, or `--harvest`.

`loki publish` writes `/run_stats` into the product it publishes: the
`timing_<stage>_s` the source recorded (a `--no-candidates` result has them,
a spool kept after a failed postprocessing has none), `timing_publish_s`,
and the counts from the copied runs, with the same overload warning. It
writes no `peak_rss_gb`: the publishing process did not search. A search
whose postprocessing fails writes no `/run_stats`; publishing its spool does.

With a `/detections` table, `detections_per_nbins/nbins` and `count` give
the detections per profile bin count, which is one row per search region.
EP `postprocess` is the time after the sweep's own `total_runtime`: writer
drain, spool reading, sorting, clustering and writing the product.

During postprocessing the log reports progress every 30 s (phase, records
done, records merged by the sort, elapsed time). SIGINT and SIGTERM stop it
at the next record or batch. A run stopped after its search finished keeps
`<prefix>_ep_spool.h5` for `loki publish`.

## Inspecting a result file

`loki inspect` summarises a result file without Python: the run metadata
(input, nsamps, tsamp, tobs, searched ranges, version, the command line
and the effective configuration, or the raw `config_toml` when a file
predates provenance) and the top candidates by S/N, then the sources removed
by early harvest when the file has a `/harvested` table (their partial S/N,
harvest level and run count; `harvested` in `--json`). It reads the common
schema, flat FFA files (`--no-candidates`) and raw EP runs.

```bash
loki inspect trial_ffa_results.h5            # top 10 candidates
loki inspect trial_ep_results.h5 -n 25       # top 25
loki inspect trial_ffa_results.h5 --json     # the same summary, for pipelines
loki inspect trial_ffa_results.h5 --profile  # also the top candidate's profile
```

`--profile` draws the folded profile only when the file stores one (a
`folds` dataset of shape `[rows, 2, nbins]` in the table); the search
products above do not, so it says so. The search writes no backend
attribute, so the backend shows as "not recorded". C++ tools get the same
summary from `loki::io::read_candidate_file_summary`
(`loki/io/candidate_file.hpp`).

## Refolding a candidate

`loki refold` folds the searched series again at a candidate's parameters
and scans a small grid around them. It is a **rejection test**: a candidate
whose refold falls far below its search S/N was scored on a favourable
path through the noise. It never confirms one: a pure-noise candidate also
refolds near its search S/N, so a refold that agrees says nothing about
whether it is a pulsar.

```bash
# Candidates of a search: by id, or the strongest N
loki refold series.dat --result run_ep_results.h5 --id 12
loki refold series.dat --result run_ep_results.h5 --top 5 --split 4
# Parameters at the series midpoint (accel/jerk/snap/crackle, or fd/fdd)
loki refold series.dat --f 141.0 --acc 5.0 --jerk -0.001 -c search.toml
loki refold series.dat --f 141.0 --acc 30 --jerk 0.2 --snap -1e-4 --crackle 1e-6 --circular
```

With `--result`, the series is preprocessed as the search did (the file's
`config_effective`, or `-c`), cut to the searched samples, and folded at
the file's reference time. Without either, it is preprocessed with the
defaults, and the baseline window is raised to 10 periods of the lowest
`--f`, as a search raises it for `f_min`. An EP candidate is folded with the phase model
the search propagated its leaf with (`psr_utils::leaf_phase`, from the
leaf and its errors that the run keeps): in a five-parameter search, a
circular orbit where its terms are significant. An FFA candidate, and a
`--f` target, is folded with the Taylor polynomial of its derivatives;
`--circular` folds a `--f` target as a five-parameter search would. A
candidate's id is the `id` column of the candidate table (`loki inspect
--json` lists it); in a raw EP file
(`--no-candidates`) it is `run << 32 | leaf`, with the runs numbered by
chunk and run name, the same numbers the candidate products use.

The fold follows the reference implementation of the analysis pipeline:
the series is split into `--nsub` (128) subintegrations, each folded
exactly at the target phase (sample i at time i * tsamp, its start, as the
search's brute fold), and frequency offsets (`--df-span-t`, +-3 / T, in
steps of `--df-step-bins` / (nbins T), 0.25) and optionally fdot offsets
(`--fd-steps`, `--fd-span`) shift the subintegrations before they are
summed. S/N is the best boxcar over the mirrored log-odds widths from
`(ducy_max, wtsp)` (default `0.5, 1.0`, giving `1..nbins/2`) of the
heteroscedastic GLRT `(E_w - (V_w / V_tot) E_tot) / sqrt(V_w (V_tot - V_w) /
V_tot)` with relative exposure floor `eta_floor = 0.1`, which subtracts the
off-pulse baseline, with `nbins = min(64, max(8, samples per period))` unless
`--nbins` is given. `--profile` prints the baseline-subtracted profile,
`(E_b - (E_tot / V_tot) V_b) / sqrt(V_b)` per bin. Optional diagnostics
evaluated on the best fold (never replacing the primary S/N) are
`--all-widths-diag` (exhaustive `1..nbins - 1` GLRT: `snr_all_widths`,
`width_all_widths`), `--z2m-diag` (Fourier `Z^2_m` harmonic test: `z2m_stat`,
`z2m_harmonics`), and `--double-diag` (the search's anchored same-width
double-boxcar GLRT with the single-stage `c_2(nbins)`: `snr_double`,
`double_w1`, `double_w2`). Because refold defaults can differ
from the search's widths and `nbins`, the output shows the search S/N, width
and `nbins` next to the refold. `--split N` also scores the best point in N
contiguous parts of the observation (a pulsar is present in each; a short burst
is not). `--json` writes the results for pipelines.

The refold runs on the CPU. A search on a GPU preprocesses on the device,
so a refold of its data can differ from the search's input at float level.
In Python, `libloki.fold.refold(ts_e, ts_v, tsamp, t_ref, leaf, ...)` runs
the same fold on a preprocessed series; C++ tools use `loki::search::refold`
(`loki/search/refold.hpp`) and `loki::io::read_candidate_by_id`.

## Publishing a kept spool

`loki publish FILE` groups and publishes the candidates of a search
without searching again. `FILE` is a `<prefix>_ffa_spool.h5` or
`<prefix>_ep_spool.h5` that a search kept when its postprocessing failed or
was interrupted, or the result file of a `--no-candidates` search:

```bash
loki publish out/run_ep_spool.h5                    # writes out/run_ep_results.h5
loki publish out/run_ffa_spool.h5 --memory-gb 8     # a larger candidate budget
loki publish out/raw_ffa_results.h5 -o out/run.h5   # a --no-candidates result
```

- **Output.** A spool publishes beside itself as `<prefix>_ffa_results.h5`
  or `<prefix>_ep_results.h5`; any other file needs `-o`. The product is
  written as `<output>.publishing` next to the output, gets its provenance
  and `/run_stats`, is read back, and only then renamed to the output, so a
  failed or interrupted publish leaves no output (and keeps the spool). An
  existing file is replaced only with `--force`, and a published result file
  is refused.
- **Candidate options.** From `-c`, else the configuration the file stores
  (`loki search` records its effective configuration and command line in the
  spool before it publishes), else the defaults, with a warning. `--memory-gb`,
  `--candidate-tempdir`, `--cluster`/`--no-cluster`, `--max-candidates`,
  `--max-per-cell`, `--retain-detections`/`--no-retain-detections` and
  (EP) `--snr-min` override them. The stored configuration includes the
  options the search failed with, so pass the one that failed (a larger
  `--memory-gb`, a writable `--candidate-tempdir`). An EP spool whose runs
  the search reduced publishes with the options it was reduced with (its
  runs' `reduced_*` attributes); other options are refused, since the
  dropped leaves are gone.
- **Observation metadata.** From the header of the searched series (`-i`,
  else the configuration's `[input] timeseries`), which must match the
  file's sample interval and count; then the configuration's `[input]`
  overrides, then `--dm`, `--start-mjd` and `--barycentric`. Without the
  series the result lacks the source, DM and start MJD, with a warning.
- **Provenance.** The product keeps the search's `command_line` and its
  `config_effective` (with the options this publish used), and adds the
  publishing command as `publish_command_line`.
- **Cleanup.** Once the product reads back complete, a spool is removed
  (`--keep-spool` keeps it), unless it was published without the search's
  configuration or series: then it is kept, with a warning, so it can be
  published again with `-c` or `-i` and `--force`. A `--no-candidates` result is never
  removed.

## Sifting many result files

`loki sift` groups the candidates of many published result files, such as
the DM trials and time segments of one source, by frequency, and describes
each group:

```bash
loki sift 'results/*_ep_results.h5'                 # quoted: loki expands it
loki sift 'day*/dm_*/*_ep_results.h5'               # every path component
loki sift 'results/*.h5' --min-segs 2 --csv groups.csv
loki sift 'results/*.h5' --json --members > groups.json
```

- **Grouping.** Candidates at or above `--snr-min` (7) are sorted by
  frequency and joined while consecutive frequencies differ by at most
  `--tol` (2e-4, a fraction: the Earth's and a modest orbital Doppler shift
  between segments). Groups seen in fewer than `--min-segs` segments are
  dropped.
- **DM and segment** come from each file's `/observation`, never from its
  name: `dm`, and the segment from `start_mjd` (files with the same first
  sample share one; without it, the same input series).
- **Per group:** the best member (S/N, frequency, fdot, its file, DM and
  candidate id), the best S/N per DM trial, the segments, and two
  discriminators. `edge` is the best S/N at the lowest and highest DM of all
  files over the group's best: a pulsar peaks inside the trials (small),
  interference is flat in DM or strongest at the lowest trial (near 1).
  `extrap` is how far, in frequency bins of the later segment, each
  segment's best member is from the previous segment's Taylor extrapolation
  (`f + fdot dt`): about 1 for an isolated pulsar, large for a binary or for
  interference. `fap` is the Gaussian false-alarm probability of the best
  S/N s over all the files' trials, 1 - exp(-N Q(s)), with N the sum of
  their `n_trials` and Q the one-sided normal tail. It is conservative (the
  trials are correlated) and empty when any file has no `n_trials`.
- **Harmonics.** A group is a harmonic `p/q` of a stronger group (`p, q <=
  --harmonic-order`, 16) when its best frequency is within the tolerance of
  `p/q` times the stronger group's best, `p/q` is the only such ratio, its
  best DM is inside the stronger group's DM range, and in a file with
  members of both their strongest members agree with `p/q` to within
  `--harmonic-bins` (2) bins of 1/T: within one file a harmonic shares its
  parent's Doppler shift. The tolerance alone cannot tell, since at 2e-4 the
  ratios cover about 1% of all frequencies: on the day above it related 155
  of 467 groups, against 23 with the file check, which kept every
  catalogue-labelled harmonic (offsets at most 0.17 bins).
- **Output.** A table of the strongest `-n` (50) groups; `--csv` writes every
  group, `--json` writes every group to stdout (with `total_trials`, the sum
  N above), and `--members` adds each
  group's members (file index and candidate id) for
  `loki refold --result FILE --id ID`. Result files are only read; raw and
  spool files are refused (publish them first).

On a full day of 110 files (22 DM trials x 5 segments, 13.1 million
candidates at S/N 7, 4.4 GB on a network filesystem) it took 43 s.

Matching groups to known pulsars needs the Earth's Doppler shift, so it is
in Python: `loki-sift-match` (module `loki.sift`) runs the same grouping and
matches each group's best frequency, divided by `1 + doppler`, with ratios
`p/q` up to `--nmax` / `--mmax` (with `--csv` export) of a catalogue's
frequencies. The default is `16`/`16` (159 distinct ratios) for the command
and for `match_groups()`; it was `8`/`4` (22). The higher orders catch the
high harmonics of bright known pulsars, but give about 7 times more chance
matches at the default `--match-tol`, and a chance match labels a new
source as known: restrict the catalogue to the field, or skip entries more
than `--dm-tol` from the file's DM.

```bash
loki-sift-match 'results/*.h5' --catalog known.csv
# Override the pointing when the result files lack /observation metadata,
# and give the site for tolerances below about 2e-6:
loki-sift-match 'results/*.h5' --catalog known.csv \
    --ra 05:34:31.9 --dec=+22:00:52 --site 50.525,6.884,319
```

The catalogue is a CSV with `name`, `f0` (Hz) or `p0_ms`, and optionally
`dm` and `doppler` (a binary's largest fractional orbital Doppler shift,
added to `--match-tol`). The Doppler correction uses astropy, an optional
dependency. It reads `ra` and `dec` from each file's `/observation`
attributes (`--ra` and `--dec` override them) and is computed at the
geocentre, which leaves out the Earth's rotation, at most 1.6e-6 (`--site
lat,lon,height`, in degrees and metres, gives the exact site; the
`telescope` attribute is not used). A file without RA and Dec is matched
without the shift, and one warning counts such files; pass `--no-doppler`
to match observed frequencies. A file whose `/observation` records
barycentric sample times is never shifted: its frequencies are barycentric
already. In Python: `libloki.io.sift(files, options)`,
`loki.sift.match_groups(result, catalog, doppler=...)` and
`loki.sift.astropy_doppler(ra, dec[, lat, lon, height])`.

## PulsarX conversion

```bash
loki-candidates trial_ffa_results.h5 trial.cands
# The same converter accepts a common Taylor EP product:
loki-candidates trial_ep_results.h5 trial_ep.cands
# Also available without relying on the installed entry point:
python -m loki.candidates trial_ffa_results.h5 trial.cands
```

Output has exactly seven fields per data line:

```text
#id DM accel F0 F1 F2 S/N
```

Rows are S/N sorted, and IDs remain traceable to the HDF5 product. Conversion
uses a disk-backed SQLite sort with a bounded page cache. Optional switches are
`--table candidates|clusters|detections`, `--snr-min`, `--max-candidates`, `--dm`,
`--pepoch`, and `--timing-frame topocentric|barycentric`. A requested detections
table must have been retained. Output replacement is atomic.

The converter prints the `--pepoch` value to pass to either folding tool:

```bash
psrfold_fil2 --candfile trial.cands --pepoch <reported-reference-MJD> \
    --template <fold-template> -f observation.fil -o folded
```

PulsarX ignores comment headers when reading candidates: `#Pepoch` is
informational and does not set the folding epoch. Pass `--pepoch` explicitly,
especially for truncated searches or folding a longer original observation.
`--pepoch` overrides the supplied native reference MJD; it does not propagate
parameters to another epoch.

The folding frame is the one the file records; barycentric candidates need a
downstream workflow that folds barycentric data. Loki does not convert timing
frames: a `--timing-frame` other than the recorded one is an error, and a file
without a recorded frame requires the option.
Unknown DM requires `--dm`. Unknown epoch requires `--pepoch` when derivatives
are nonzero. Nonzero terms above jerk cannot be represented by this format and
are rejected rather than silently truncated.

## Migration and shared candidate contract

### Behaviour changes for existing FFA users

- **Default `snr_min` is 7, was 6** (C++ `FFASearchConfig`, Python, both TOML
  templates). It is the FFA detection threshold, so a search relying on the
  default writes fewer detections. Keep the old behaviour with
  `[search] snr_min = 6.0`. Candidate-enabled Taylor EP applies `snr_min`
  to final reintegrated scores after all runs finish. Its pruning uses the
  independent `target_snr`, which is unchanged. Diagnostic-only EP output
  (the constructor without candidate options, or `max_per_cell = 0`)
  retains all final leaves without this candidate filter.
- **The root holds no datasets.** Read `snr`, `param_sets`, `width` and
  `nbins` from `/candidates`: one row per selected representative, sorted by
  S/N. Every passing trial is in `/detections` (when `retain_detections`).
- **Types and names.** `width` and `nbins` are `uint32` (were `uint16`). Root
  `detection_id` is gone: use `/detections/id` and `/candidates/id`. The search
  attributes (`ffa_version`, `config_toml`, `tsamp`, `nsamps`, `tobs`, `f_min`,
  `f_max`, `snr_min`, `ducy_max`, `wtsp`, `eta`, `region_growth_factor`,
  `phase_tolerance`, `bseg_*`, ...) moved to the
  `/search` group; the root keeps `param_names`, `complete` and the schema
  attributes.
- **CPU memory.** The candidate budget `candidates.memory_gb` (default 1 GB) is
  reserved inside `max_process_memory_gb`. A CPU search with
  `max_process_memory_gb <= memory_gb` now fails at construction; lower
  `[candidates] memory_gb` or raise the search cap. Taylor EP uses the same
  reservation, also without candidates unless `max_per_cell = 0` (it reduces
  its runs as it writes them). CUDA keeps its device search cap and a
  separate host candidate budget.

### Reading old files

Result files and spools are written in the HDF5 1.10 file format, and each
EP run's `level_stats` and `snail_scheme` are deflate-compressed (with byte
shuffle). Any reader built on HDF5 1.10 or newer with zlib (h5py, HighFive,
the HDF5 tools) reads them transparently; paths, types and values are
unchanged. HDF5 1.8 tools cannot open them. Files written before this change
remain readable.

Existing flat FFA files remain readable through `loki.candidates.CandidateFile`;
missing observational metadata can be supplied during export. Readers must
check `schema_version` and `complete`: only a file without `schema_version`
has the root datasets, with one row per passing trial. Its `width` and `nbins`
are `uint16` in files written before they became `uint32`.

EP products written before `leaf_basis` and `p_orb` existed lack those
columns and have all-zero `param_errors` with `has_parameter_errors` 0;
loki reads them as polynomial leaves without errors. Publishing such a spool
again fills both from its final leaves (their basis slot is 0 there).

Legacy EP files without saved winning widths are not accepted as common
candidate products. Width identity is required for duty-aware grouping and
cannot be inferred from a maximum-over-width score alone. Completed current
Taylor spools can be published using `EPFreqSweep.publish_candidates`.

### Shared candidate contract

The shared C++ API is in `loki/search/candidates.hpp`. It accepts normalized
Taylor trials and provides `cluster_candidates` and `phase_track_distance`.
It runs on host memory without an `Exec` parameter. Both adapters provide
midpoint-referenced frequency derivatives, original scores and native
parameters, boxcar width/bin count, and stable source identity. FFA supplies
every passing width trial; Taylor EP supplies one winning-width trial per
final leaf across completed runs. Taylor EP recovers that width from final
folds without overwriting reported scores or changing pruning decisions.

Common EP candidates currently require Taylor models through crackle (the
circular-orbit search included); Chebyshev normalization is outside this
path. With RFI control of the pruning, harvested leaves stay in the run
diagnostics (see [RFI control of the pruning](#rfi-control-of-the-pruning-eprfi)). PulsarX export supports
terms through jerk and rejects nonzero higher derivatives.
