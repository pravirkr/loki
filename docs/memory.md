# Memory planning

`FFAFreqSweep` and `EPFreqSweep` split the frequency band so that the process
stays under `PulsarSearchConfig::max_process_memory_gb`. Both planners count the
large buffers of the sweep exactly, from the same sizes the engines allocate,
and compare them with an effective limit:

```text
effective limit = max_process_memory_gb - kUnmodelledReserveGB   (0.5 GB)
```

`kUnmodelledReserveGB` lives in `lib/algorithms/planner_memory.hpp` and is shared
by both planners. Candidate-enabled CPU sweeps first reserve
`candidates.memory_gb` from the configured process cap, then apply this planner
limit to the remaining search budget. CUDA uses a separate host candidate
budget. See [Candidate postprocessing](#candidate-postprocessing).

**Units.** Every memory limit, getter and log in Loki counts a GB as 2^30
bytes (`utils::kBytesPerGB`, `lib/detail/utils.hpp`), the convention of
Slurm's `--mem`, `top` and `htop`, and labels it "GB". `max_process_memory_gb
= 16` (`--memory-gb 16`) is the same amount as a Slurm allocation of
`--mem=16G`. That allocation must also hold what the reserve covers, so ask
Slurm for at least `--memory-gb`; the plan never exceeds `--memory-gb` minus
the reserve.

This page describes the EP model (`lib/algorithms/ep_memory.hpp`)
and how `EPRegionPlanner` uses it. The model has two policies, for the CPU and
the CUDA sweep (see [CUDA backend](#cuda-backend)); everything below is the CPU
policy unless it says otherwise.

`snr_min` is the minimum candidate S/N for the common HDF5 output of
FFA and candidate-enabled Taylor EP searches, default 7.0. It is defined in
`FFASearchConfig` and inherited by `EPSearchConfig` (TOML
`[search].snr_min`, CLI `--snr-min`, Python `snr_min`). FFA applies it to
candidate extraction. Taylor EP applies it to the final reintegrated scores
after independent runs finish;
diagnostic-only EP output (the constructor without candidate options, or
`max_per_cell = 0`) retains all final leaves.

`EPSearchConfig::target_snr` is an entropic information limit used only for EP
multipass and pipeline threshold design, independent of `snr_min` (TOML
`[ep].target_snr`, CLI `--target-snr`, Python `target_snr`). An explicit positive finite number overrides the default.

EP rejects frequency-only searches (use FFA) and `nbins_max > 1024` at
every entry point (`EPRegionPlanner`, `EPMultiPass`, `EPFreqSweep`, the EP
TOML), before any storage is allocated. `PulsarSearchConfig` itself accepts
both, because it also configures FFA searches.

Chunking is automatic. The sweep first forms regions for the required bin
counts (never merged), then subdivides each region in frequency until every
chunk and its shared workspace group fit the effective memory budget. Each
region's thresholds are designed once, over its whole band, by
`DynamicThresholdScheme` on the plan's backend, at the region's true `nbins`:
the cost (leaves evaluated, the survivors of the last stage weighted in) is
minimised at Pd = `min_pd`, and the schedule is pinned and reported on fresh
samples (see [dts.md](dts.md)). Every chunk of the region runs that schedule.
The chunk's `pd` and `pd_se` are the design's measurement: the branching only
multiplies the leaves of each stage (`State::gen_next`), so neither a
schedule's Pd nor its pass rates depend on it. A design below 0.9 `min_pd` is
kept with a warning. Chunks below the top of a region run a schedule designed
for the region's larger branching, which is valid (same Pd) but not the
cheapest for them.

The regions are designed upfront in strict region order, and every design after
the first starts from the previous region's schedule, expressed in signal
z-scores (the form in which a schedule carries over to another branching
pattern and bin count), and runs two descent passes from there. The seeds and
order are fixed, so two plans of one configuration hold bit-identical
thresholds. The last pruning threshold is chosen freely by cost (`w_terminal =
1`, weighing the leaves that go on to `ascend`): `snr_min` is applied strictly
to the reintegrated post-`ascend` scores when writing candidates, so marginal
leaves whose reintegrated score clears `snr_min` are not lost before `ascend`,
`--no-candidates --max-per-cell 0` results keep all surviving leaves, and changing
`snr_min` (`loki publish` or re-running) reuses the cached plan without
invalidation.

Memory and runtime of a design are bounded. It allocates no search pools,
only samples, and their sizes follow `max_process_memory_gb` less the reserve (a
quarter of it, at most 4 GB: 24 B per trial and bin for a signal sample, 16 B for
a noise evaluation; at most 2^17 signal and 2^15 noise trials, at least 2^13 and
2^11). The designs run once per plan and are kept in the plan cache (see
[performance.md](performance.md) for measured design timings and leaf counts).

A chunk is sized from its own design's final noise evaluation: see [Planning](#planning). A
chunk that does not fit first prunes its seeds in slices, then narrows. The
planner lowers the parent batch when the minimum chunk cannot fit at all and,
on CUDA, where that forecasts a faster search (see
[Seed slices](#seed-slices)). If even that cannot fit, planning fails with a
required-memory diagnostic.

## What the model counts

The sweep processes chunks in order. Contiguous chunks with the same `nbins`
form a group, and each group allocates its per-worker buffers once, sized from
the group's maxima, and frees them before the next group. The peak of the sweep
is the worst group:

```text
peak = n_workers * thread_bytes(group) - shared_trees + shared_bytes + input_bytes
```

| Term | Contents | Lifetime |
| --- | --- | --- |
| `thread_bytes` | `ep_workspace_bytes` (world tree, prune and branch scratch, FFA seeds) + `ep_harvest_bytes` + `ep_late_archive_bytes`, on the CPU the final leaves a run holds between its seed slices (see Seed slices), and with a `boxcar_wlse_*` score mode and active RFI control the raw `M_max` of one branched batch (`batch_size * branch_max` floats). The pruning functors score in tiles of 16 leaves and hold no batch-sized scoring scratch | one group |
| `shared_bytes` | FFA workspace fold buffer and coordinates + output fold buffer, sized from the global maxima of `buffer_size` and `coord_size` | whole sweep |
| `input_bytes` | `ts_e` and `ts_v`, `2 * nsamps * sizeof(float)` | whole sweep |

The internal FFA buffer is idle while a chunk is pruned, so a sweep keeps the
tree folds of its first workers in it, as many whole trees as fit
(`ep_n_shared_trees`). `shared_trees` are the bytes this saves: 7-30 % of the
peak of plans with 4 to 16 workers.

The formulas are in `ep_memory.hpp`; every term mirrors an allocation, and the
tests in `tests/cpp/internal/ep_memory_t.cpp` compare them with the real
`EPWorkspaceCPU`, FFA buffers and `HarvestBuffer` byte for byte.

- **Workers.** `n_workers = min(nthreads, number of runs)`, where the runs are
  `n_runs` or `ref_segs.size()`. Fewer runs than threads need fewer workspaces,
  so the plan gets wider chunks. Pass the same value to `EPRegionPlanner`
  (`n_workers`) when planning outside the sweep.
- **Inputs.** The inputs are counted whoever owns them (a numpy array, a
  `TimeSeries`), because the process holds them for the whole sweep. From
  Python, float64 arrays are converted to a float32 copy; the original array is
  the caller's.
- **Harvest.** With harvesting enabled (`PruneRFIConfig::has_harvest()`), each
  run reserves `max_harvests` records on its first harvest, so its store has a
  fixed size: `max_harvests * (leaf + [fold] + score + level + seg_idx + t_ref)`.
  The term is zero when harvesting is off, so default plans do not change.
- **FFA engine.** On the CPU each chunk's FFA engine (plan, brute-fold tables)
  is freed before pruning starts; it is small and not modelled. On CUDA the
  brute-fold tables are live while the group workspace is allocated, so they
  are modelled (see below).

## CUDA backend

`EPFreqSweep` with `Exec::cuda(device)` prunes the runs of a chunk one after
another on one stream, so the model has one worker whatever `nthreads` is
(`EPMemoryContext::kind == EPMemoryKind::kCuda`, `n_workers == 1`).

**Which memory.** On CUDA, `max_process_memory_gb` means device memory only.
Result snapshots are bounded to one active write and one waiting payload, in
addition to the producer snapshot and inputs.

**Host memory.** The CLI forecasts the host memory of a CUDA search, logs
it and prints it with the plan (`Host memory:`), and stops before it reads
the samples when the forecast is above `performance.max_host_memory_gb`
(`--max-host-memory-gb`; unset, nothing is checked). The forecast is the
larger of two phases, each with the process and its CUDA context (0.15 GB,
measured):

- loading and preprocessing: the series and its variance, 8 bytes a sample
  (16 with the z-score preprocessing, which runs on the host);
- searching: the final leaves of three runs (the one the engine fills, the
  one the writer writes and one waiting), at most `slice_spill_rows()` each,
  doubled for the growth of the vectors that collect them
  (`EPCudaHostMemory`, `ep_cuda_host_memory`), plus the candidate budget
  `candidates.memory_gb`: the writer reduces each run within it during the
  sweep. An FFA search holds one chunk's output and the candidate buffer
  (`ffa_cuda_host_bytes`), plus the budget where it publishes candidates.

A 2^26-sample circular search forecasts 0.65 GB loading (0.64 GB measured)
and 0.88 GB searching without candidates (0.15 GB measured on noise). The
forecast does not bound a run of one seed slice: it holds all of its tree's
final leaves, up to the chunk's `max_sugg`, while it is written. Noise runs
end with tens of them; a source that is not zapped, masked or harvested can
fill the tree, and the plan prints how much host memory that would take. On
the CPU the key is ignored with a warning: `max_process_memory_gb` already
caps the host memory there.
The model fits execution buffers. The threshold designs run before the sweep
allocates, and their samples are sized from the limit on their own (see
above); tail buffers and temporary peaks are covered by the fixed reserve. As for
`FFAFreqSweep`, the plan is fitted to `max_process_memory_gb` less the reserve
(0.5 GB) and never looks at the free device memory: a configuration has one
plan, however busy the GPU is. Both sweeps compare the plan with the free memory
before they allocate, and stop with an error if it does not fit.
`EPRegionStats::get_memory_limit_gb()` (`memory_limit_gb` in Python) is the
limit the plan was fitted to.

| Term | Contents | Lifetime |
| --- | --- | --- |
| group workspace | `ep_cuda_ep_workspace_bytes` (`WorldTreeCUDA`, `PruneWorkspaceCUDA`, `BranchingWorkspaceCUDA`, `CUBScratchArena`, seeds, segment coordinates, and with a `boxcar_wlse_*` score mode and harvesting the raw `M_max` of one branched batch) + `ep_cuda_scorer_scratch_bytes` (the fused pruning kernel's statistics and tile states, one 8-byte word per branched leaf at most; no IRFFT fold scratch) | one group |
| shared | `ep_cuda_shared_bytes`: logical FFA internal fold size, coordinates, and seed-output fold buffer; internal/tree overlap is subtracted once from the group total | coordinates/output: whole sweep; shared fold arena: one group |
| inputs | the device copy of `ts_e` and `ts_v`, `2 * nsamps * sizeof(float)` | whole sweep |
| RFI control | with an active `[ep.rfi]`, `ep_cuda_rfi_bytes`: the device mask bitset and seed index list (one cell per FFA coordinate) and, with harvesting enabled, the staging of one batch's harvest candidates (reported leaves and scores, at most `batch_size * branch_max`) and of the recorded folds. Zero without RFI control, so default plans do not change. The run's harvest store is host memory and not counted | one group |
| late archive | with `late_archive_top_k > 0`, `ep_cuda_late_archive_bytes`: the selection of a level's top leaves (about `8 * max(8 k, 8192)` bytes), their gather (`k` rows) and the two replay buffers of up to 4096 rows. 5 MB at 64 bins and 17 MB at 256 with the default `k = 64` | one chunk |
| FFA brute-fold tables | the level-0 frequencies and the first sample of every phase bin of the brute fold, `ep_ffa_transient_bytes` (CUDA; sizes from `ep_cuda_brute_table_sizes`). The engine sizes them once in its constructor, at the largest chunk, so no chunk grows them mid-sweep. The maxima of the two tables may come from different chunks; the excess is the frequency table, 8 bytes per frequency, inside the unmodelled reserve | whole sweep |

The CUB temporary storage is not a formula: `ep_cuda_cub_scratch_bytes`
(`lib/cuda/ep_memory_cuda.cu`) asks CUB for the size, so the model follows the
library version. `lib/algorithms` stays free of CUDA by taking it as a function
pointer in `EPMemoryContext`. `tests/cpp/internal/ep_memory_cuda_t.cpp` builds
the real `EPWorkspaceCUDA` and `FFAWorkspaceCUDA` (time and Fourier folds) and
compares their byte counts with the model exactly, and the device free-memory
delta within allocator granularity.

Differences from the CPU policy:

- The world tree needs a capacity above `batch_size * branch_max`, so a CUDA
  chunk's `max_sugg` is raised to `ep_cuda_effective_max_sugg` (the planner and
  the engine both apply it).
- A workspace group is allocated once and its shape must equal every chunk's
  (`validate` uses `check_equal`), so the engine builds the workspace from the
  group maxima and checks each chunk fits within it.
- The CPU and CUDA threshold designs agree statistically, not bit for bit
  ([dts.md](dts.md#reproducibility)). A plan cache can be reused on the other
  backend, like FFT wisdom: its batch is adapted and its capacity and peak are
  rechecked under that run's own memory limit, worker count and threads (which
  are part of the key only for a plan from the same backend). Plan once on the
  GPU, then run on the CPU with the same cache.
- The FFT tables of the kernels (under 64 KiB per size), CUB temporaries and the few
  small FFA arrays (counts, offsets, limits) are not in the exact model.
  The unmodelled reserve (0.5 GB) covers the CUDA context, kernel images and
  those arrays.
- The CPU batch is 1024 parents (`kEPBatchSize`), fewer where a chunk would not
  fit. A GPU batch is one kernel
  round trip and one world-tree synchronisation, so it must carry enough work:
  a CUDA chunk is planned with `kEPCudaBatchWork / nbins` parents
  (`ep_cuda_batch_for_nbins`: 2^22 parent-bins, 2^16 parents at nbins 64 and
  4096 at nbins 1024), at most 2^16 (`kEPBatchSizeCuda`). Below that work a
  batch's fixed overhead dominates (at 1024 parents, one run of
  2^25 samples took about 63 s, at 2^16 about 15 s). The batch is part of the
  memory model (the world tree and the prune scratch scale with
  `batch * branch_max`). `branch_max` is the chunk's worst leaf
  (`BranchingForecast::max_children`: the most children any parent of its
  grid can have), with no floor; a parameter that branched past it is
  rejected. Every child gets its parent's refined cell widths, whatever its
  values, so a leaf's widths depend only on its frequency and the level, and
  the forecast replays them exactly. In the circular (crackle) model a
  parent has its snap..velocity product of children, and hole expansion can
  copy each of them once per crackle cell; a parent whose children all lie
  in the hole is a valid tree state, so the bound is that product times the
  crackle split, and it is reached
  (`tests/cpp/internal/circ_branch_bound_t.cpp` drives the kernels against
  it). With `use_conservative_tile` the widths are replayed with that tile.
  Only this bound follows the tile: the mean branching, which sets the
  thresholds, and the per-cell forecast of the seed slices are simulated
  with the normal tile, so a conservative-tile search runs at the thresholds
  of a normal one. Simulating them with the tile too would change those
  thresholds. The tile's wider uncertainties pass more leaves at those
  thresholds, so its noise population can exceed the forecast that sizes
  `max_sugg` and the seed slices: a conservative-tile search can overload
  where the normal one does not.
  A cached `branch_max` is trusted on load: every input of the forecast is
  part of the cache key, and a forecast change bumps the cache
  version (replaying the forecast on every load cost ~0.4 s). If a
  minimum-width chunk cannot fit (after the group
  `branch_max` replan in [Width search](#width-search)), planning retries with
  successively halved batches, down to one parent. It never reduces forecast capacity
  to force a fit. The plan cache records the chosen batch of each chunk. On the GPU, a run that overflows the
  world tree trims at batch boundaries, so results can depend on the batch.
- Neither backend keeps FFT plans or scratch for pruning: CUDA inverts on
  chip, the CPU with the lane FFT inside its scoring tiles. The FFA stage's
  GPU transforms keep only the small Bluestein tables; the host FFT tables
  are small, immutable and shared by all threads.
- `PruneRFIConfig` pulsar masking and early harvest on CUDA are budgeted by
  `ep_cuda_rfi_bytes`; the impulsive veto needs no buffer of its own.

The FFA internal fold and EP tree folds use the same allocation in a sweep:
the arena is `max(FFA internal bytes, tree fold bytes)`, rather than their sum.
The FFA output folds remain separate throughout pruning. Allocation checks
count the views logically; the sweep peak subtracts the shared overlap once.
Standalone workspaces continue to own their buffers.

At the start of `execute`, before the group workspace is allocated, the engine
checks that the device still has room for that workspace (the shared buffers and
the brute-fold tables are already allocated).

### FFA frequency sweep on CUDA

`FFAFreqSweep` on CUDA never stores the final fold. The last two levels
(one when the plan has only two) are merged on chip and scored in the same
kernel (`lib/cuda/ffa_score_cuda.cu`; Fourier folds add an on-chip inverse
FFT, `ffa_score_fourier_impl.cuh` and
`ffa_mixed_fft.cuh`; see `docs/fft.md`). Accel searches also resolve the
final level's coordinates on the fly instead of storing them. The plan is
fitted to `max_process_memory_gb` less the reserve
(`FFARegionPlanner(cfg, Exec)`, which `loki search ffa --dry-run` also uses),
and the planner models what the fused path allocates (`planner_memory.hpp`):

| Term | Contents |
| --- | --- |
| fold buffers | two ping-pong buffers of the largest level the sweep stores, i.e. every level but the last `gpu_fused_score_depth` ones (`gpu_sweep_buffer_size(plan)`). Accel searches store of a level only the columns that the final profiles of the chunk's own band need (`plan_level_windows`, `sweep_buffer_size`) |
| coordinates | `gpu_sweep_coord_size(plan)`: every level's resolved coordinates, minus the final level for accel searches. Those merge four segments at once (`sweep_merges_four`) and hold the coordinates of one merge at a time |
| score scratch | two slots (the GPU fills one while the host copies the other) of `min(ncoords * n_widths, kGpuScoreScratchCap)` scores and indices; `kGpuScoreScratchCap = 2^24` |
| brute fold | the first sample of every phase bin, `nfreqs * gpu_brute_row_len` `uint32_t` |
| inputs | `ts_e`, `ts_v` |

A chunk the fused path cannot take (a single level, or the double boxcar with
more than `kGpuFusedMaxWidths = 64` widths) is planned and run unfused,
with full buffers and an uncapped scratch. Profiles of more bins than fit in
shared memory are merged and scored through the free fold buffer instead;
outside the fused path their prefix sums go through a buffer of 32 MiB, covered
by the reserve. The
FFT tables (one per `nbins`, at most about 10000 complex values each) are
uploaded once per sweep and covered by the reserve, like the buffer and work
area of cuFFT for profiles of more than 4096 bins (odd: 2048). A fused chunk whose passing (profile, width) pairs exceed the scratch
slot drops the excess, counts it, and is scored again after the sweep in
profile ranges that fit. The signed fold-stride index limit no longer applies
to fused chunks (the final fold is never indexed). The brute-fold tables are
allocated before the sweep, at the size of its largest chunk. The small tables
of an accel chunk (resolve tables, level windows, merge rows) and the pinned
staging grow on demand and are covered by the reserves.

The chunks run as a two-slot pipeline: chunk i's kernels are queued while the
host copies chunk i - 1's candidates and appends them to the result file. Every
per-chunk upload goes through the pinned staging of its slot. What still waits
for the GPU while a chunk is queued: a frequency-only chunk reads back which merge
levels fuse, and an accel or jerk chunk with 65,536 final profiles or more reads
a sample of its parent bound. Two cases are rare: a slot too small for its chunk copies the rest from
pageable memory and has grown when it is used again, and a small table that
grows is an allocation.

### FFA frequency sweep on the CPU

The CPU `FFAFreqSweep` stores neither the final level nor, for accel (jerk)
searches, the level before it: `FFA::execute_scored` merges both tile by tile
in per-thread scratch and scores them there (`cpu_scored_fused_levels`,
`planner_memory.hpp`). Frequency-only searches run cone bands (temporal
tiling, time and Fourier folds) and score the top band in cache, but keep the
full buffer for the bands below.

The rule is that every allocation whose size grows with the problem (samples,
trials, bins, coordinates, widths, threads) is either part of a workspace the
planner sizes or bounded by a term the planner adds; the reserve covers only
size-independent objects. The planner counts, per chunk, and sizes the sweep
by the maximum of each term over the chunks:

| Term | Contents |
| --- | --- |
| fold buffers | two ping-pong buffers of the largest stored level: for accel searches every level but the last two, only the columns needed (`sweep_buffer_size`, as on the GPU); the full buffer for frequency-only searches (`cpu_scored_buffer_size(plan)`). The sweep allocates both once (`FFAWorkspaceCPU::fold_internal` and the sweep's second buffer, passed as `scratch`); pages a chunk never uses are never touched |
| coordinates | `cpu_sweep_coord_size(plan)`: frequency-only searches keep every level's resolved coordinates. Accel searches merge four segments at once, which find their parents on the fly, and resolve the last two levels batch by batch (`run_final_scored`): one batch of final rows (`kCpuFinalCoordBatchBytes`, 32 MiB) and the rows of the level before that it reads |
| brute fold | phase-run table (time domain, and Fourier plans above `nbins_min_lossy_bf`, which fold in time and transform), three times the runs while it is built; or phasor table (Fourier), see `estimate_brutefold_table_bytes` |
| scratch | `nthreads * cpu_ffa_thread_scratch_bytes(plan)` + `cpu_hit_buffer_bytes(plan)` + the phase-step table (`cpu_phase_step_table_bytes`, the largest chunk's) |
| extra | write staging and the `max_passing_candidates` accumulator (12 B per candidate) |
| inputs | `ts_e`, `ts_v`: counted here, once, and not taken off the limit |

`FFARegionStats::get_scratch_memory_usage()` (`scratch_memory_usage` in
Python) is the scratch term; the sweep logs it on its "peak memory" line.

- **Phase steps.** A complex (Fourier) merge rotates a profile by
  `exp(-2 pi i shift / nbins)`. The steps depend only on the coordinate, so
  they are computed once per coordinate (vectorised, in blocks of 32) and
  reused by every segment and tile. The kernels compute them for one batch of
  coordinates at a time into one table, `FFAWorkspaceCPU::phase_steps`, at
  most `kPhaseStepTableBytes` (32 MiB, about 170 k steps), or less when the
  plan needs less. Cone bands run their top coordinates in batches of whole
  tiles whose steps fit the table; segment-major merges run batches of whole
  step blocks. The step blocks are those of a single pass, so the results are
  bit-identical. Before this table the steps of every level of a band were
  held at once, which exceeded the plan by up to 7.8 GB.
- **Per-thread scratch.** `cpu_ffa_thread_scratch_bytes` is an explicit upper
  bound on what one thread allocates: the largest of the cone bands (the cone
  budget, `kCpuConeScratchBytes` = 2 MiB or `LOKI_CONE_SCRATCH_KB`; two
  budgets for bands that start from the time series, whose segment prefix sums
  may be shared), the fused or plain brute fold (prefix sums of `bseg_brute`
  samples, at most four segments, five in the plain fold), and the
  fused final level (tile and parent rows), plus the boxcar scorer and the
  lane FFT. Its terms mirror the allocations in `kernels_cpu.cpp`,
  `ffa_cpu.cpp`, `boxcar_kernels.hpp` and `lane_fft_cpu.cpp`; change them
  together.
- **Hits.** Hits are data dependent: one per passing (profile, width). The
  engine hands them to the sweep (`detail::HitSink`) after every batch of
  final-level coordinates, and the sweep pushes them straight into the
  candidate buffer, which is flushed to disk when full. A batch is
  `kCpuHitBatchCoords` (2^16) coordinates of whole tiles, or, for accel
  searches, whole row groups (rows that share parent rows,
  `cpu_final_row_group_rows`) up to that size. The per-thread hit vectors are
  freed after each batch, so `cpu_hit_buffer_bytes` = 2 x batch x widths x
  8 B bounds them even if every profile passes. The hits keep their
  score-index order.

The CPU sweep path allocates nothing else that grows with the problem. The
audit of everything reachable from `FFAFreqSweep::execute`:

| Allocation | Where | Class |
| --- | --- | --- |
| `fold_internal`, coordinates, `phase_steps` | `FFAWorkspaceCPU` | workspace |
| second ping-pong buffer (`m_fold_time`) | sweep | workspace |
| candidate accumulator, write staging | sweep | workspace ("extra") |
| phase-run / phasor tables, run lists while built | `BruteFold`, `brute_fold_ts_complex` | brute-fold term |
| cone tiles, prefix sums (per thread or shared) | `ffa_cone_band_freq`, `ffa_complex_cone_band_freq` | per-thread bound |
| brute-fold prefix sums and rows | `brute_fold_ts`, `brute_fold_ffa_fused_freq`, `brute_fold_ts_complex` | per-thread bound |
| final tiles and parent rows | `ffa_final_scored`, `ffa_final2_scored`, `complex_final_tiles`, `ffa_complex_final2_tiles` | per-thread bound |
| `BoxcarScorer3D`, `EVTransform` (scoring, forward / inverse batches) | `ConeScoreCtx`, `FourierScoreCtx`, `lane_fft_cpu.cpp` | per-thread bound |
| hits | `ConeScoreCtx` per-thread vectors | hit term |
| tile lists, batch lists, per-chunk plan and decode tables | kernels, `FFAPlan`, `RegionDecode` | small: at most one entry per tile of a batch, or per level |
| FFT plans and Bluestein tables (one per `nbins`) | `EVTransform::get_plan` | size-independent (reserve) |

Standalone `FFA::execute_scored` (public API) collects every hit in the
caller's vector and allocates its own second fold buffer; it is not part of a
memory plan. The benchmark hook `LOKI_FUSE_LEVELS=0` stores the final level
and allocates an unplanned buffer (it logs a warning).

The workspace is allocated once, sized by the maximum of each term over all
chunks. Chunks are chosen by cost, with the memory limit as a hard cap
(`regions.cpp`, `planner_cost.hpp`):

- **Cost.** A chunk's modelled run time sums, over its own plan's levels,
  `nsegments * ncoords * 2 * nbins` times a per-stage weight (brute fold,
  stored merges, the fused level L-1, the fused final level), plus a fixed
  cost per chunk. The weights come from one-core level timing
  (`LOKI_FFA_LEVEL_TIMING`). An accel grid is designed at its chunk's highest
  frequency, so a wide chunk pays for trials its low end does not need.
- **Partition.** Each region is split on a geometric frequency grid (64 steps,
  refined when the limit admits no chunk one step wide) by dynamic
  programming: the cheapest set of chunks that each fit the limit. A
  frequency-only search minimises the chunk count instead: its grid does not
  depend on the width, and splitting would only move the grid origin.
- **Cap.** If the workspace (the per-term maxima, possibly set by different
  chunks) exceeds the limit, the per-chunk limit is lowered by the excess and
  the regions are partitioned again. The plan does not depend on the order in
  which chunks are accepted, more memory never costs more, and once memory
  stops binding the plan no longer depends on the limit.

The GPU planner works the same way, with weights and a fixed cost per chunk of
its own.

Test hooks shrink the batches to exercise their edges (`ffa_memory_t.cpp`):
`LOKI_PHASE_TABLE_KB`, `LOKI_HIT_BATCH_COORDS`, `LOKI_FINAL_COORD_BATCH_KB`.
`tests/cpp/internal/ffa_memory_t.cpp` also checks that the planner's terms
cover the real workspace and the per-thread bounds of every chunk.

### Preprocessing on CUDA

A CUDA search preprocesses on its device and hands the result to the sweep
as an `io::SearchSeries`, so the folding inputs (`ts_e`, `ts_v`: 8 bytes per
sample) stay on the device through the sweep instead of being copied back
and uploaded again. The EP sweep counts uploaded inputs in its
device-memory check; resident ones are already out of the free memory it
reads.
Everything else preprocessing allocates is freed before the sweep is
planned, so it is not part of the plan. The robust passes hold the series
three times (`x`, `z` as floats and a byte mask: 9 bytes per sample) plus
block arrays. The spectral zap adds, per Fourier bin (`n / 2 + 1`), the
spectrum (8 bytes), the power and the local mean (4 + 4) and four flag bytes,
plus the cuFFT work area (`LongRealFFT::workspace_bytes`, one spectrum: 0.54
GB at 2^27), the block arrays of the local mean power (10 bytes per block of
`zap_whiten_bins / 16` bins) and the 0.5 MB noise table. Measured on an L40
(2026-11-18): at 2^27 samples the preprocessing peak was 3.17 GB, 1.21 GB for
the series and 1.96 GB for the zap; at 2^26 with `zap_whiten_bins = 8`
(one-bin blocks) 1.94 GB. The counted bytes fall about 50 MB short of the
measured peak (cuFFT's plan tables, temporaries, allocation granularity), so
the check adds 256 MB. The zap checks free device memory before it allocates
and fails with an error naming both numbers.

## Reserve

The reserve covers what cannot be counted deterministically: heap
fragmentation and allocator arenas, thread stacks, small per-task objects (FFA
plans, FFT tables, logging), and the interpreter or application around the
library. It is a fixed amount rather than a fraction of the limit, so large
limits stay usable and small limits stay feasible.

`bench/scripts/ep/measure_ep_peak_rss.py` runs sweeps in fresh subprocesses and
compares the peak RSS with the model. `ru_maxrss` is bytes on macOS and KiB
on Linux; the script converts both. On macOS (Apple silicon), for 1 to 8
threads, 32 bins, time and Fourier folds and `nsamps` from 2^16 to 2^18, the
residual (`peak RSS - RSS after import - model`) was a flat 0.145-0.153 GB,
growing by under 1 MB per thread. The model explains the rest, so the reserve
stays a fixed 0.5 GB with no per-thread term. On Linux, one thread,
32 bins, time-domain folds and `nsamps` of 2^16 (140-142 Hz) left a residual
of 0.129 GB, inside the same reserve. Re-run the script when the allocations
change, and before relying on very large thread counts.
With `--backend cuda` the script also samples device memory
(`cudaMemGetInfo`) for the whole sweep and reports that high-water mark
against the model. On CUDA the host residual is not the quantity the limit
checks: `max_process_memory_gb` means device memory, and host memory has its
own forecast (CUDA backend, Host memory).

The late archive of EP pruning (`late_archive_top_k`, 64 by default) is
bounded by its configuration, not by the tree. Each run keeps on the host the
top `k` leaves of each level from `nsegments / 2` on: about
`k * nsegments / 2` leaves of `(nparams + 2) * 16` bytes plus one fold
(`2 * nbins` floats in the time domain, `2 * (nbins / 2 + 1)` complex values in
the Fourier domain) and the score. The greedy extension at the end of the run
holds as much for each of two levels. The CPU policy counts both per worker
(`ep_late_archive_bytes`): 4.4 MB with `k = 64`, 64 segments and 128 Fourier
bins, about 540 MB with 1024 segments and 1024 bins, so lower
`late_archive_top_k` (0 turns the archive off) for such searches on a tight
limit. On CUDA the extension runs in two device buffers that take turns, kept
from run to run, which the model counts (CUDA backend, late archive); the
archive itself is host memory. On CUDA the archive finds
each level's top `k` from a histogram of the scores; when more than `max(8 k,
8192)` leaves tie near the top, it copies all the level's scores to the host
instead (4 bytes per leaf of the tree).

## Planning

### Parameter limits

The world tree grows with the parameter box, so the box should hold only
physical orbits. The branching of a stage is a phase drift in bins, so the
tree depends on `f * nbins` and on the derivative limits; the jerk limit
dominates over a long observation. Measured at `T_obs` = 2147 s and nbins 512
(25-29 Hz): a box of accel +/- 1000 and jerk +/- 4 needs 132 GB for a 0.01 Hz
chunk, while the circular-orbit limits of a coherent jerk search (P_orb >= 5
`T_obs`, m_c <= 10, m_p >= 1.2: accel +/- 499, jerk +/- 0.29) need 2.4 GB, and
the whole 4 Hz band plans into 15 GB.

Each chunk's FFA band is also padded by how far a frequency set at the centre
of the data can wander by its edges, `t = T_obs / 2` away
(`calculate_max_drift`): `f (1 +/- max_drift)`. Up to four parameters the
search model is a Taylor polynomial, so the bound is the Taylor series of the
velocity change, `(|a| t + |j| t^2 / 2 + |s| t^3 / 6) / c`, with the box
limits. Five parameters are a circular search: the box only spans the grid,
and the orbit limits bound the signal. With `v(t) = v_amp sin(omega t + phi)`,
`v_amp <= x_mass_const omega^(1/3)` (the mass limit the pruning validates
against) and `omega <= omega_max = 2 pi / p_orb_min`,
`max_drift = 2 x_mass_const omega_max^(1/3) sin(min(omega_max t / 2, pi / 2)) / c`.
The plan cache records `p_orb_min`, `m_c_max` and `m_p_min` and checks them for
five parameters.

Give either explicit limits (`search.acc_*`, `search.jerk_*`) or a
`[search.orbit]` table, whose limits follow from `search::circular_param_limits`
(pyloki's `from_circular`; `libloki.configs.circular_param_limits` in Python):

```toml
[search.orbit]
order = "jerk"          # "accel" | "jerk" | "snap" | "crackle"
p_orb_min_tobs = 5.0    # or p_orb_min in seconds
m_c_max = 10.0
m_p_min = 1.4
```

`f_min` and `f_max` are then intrinsic spin frequencies, widened by `v/c`.
Explicit limits with a jerk are reported as the fastest circular orbit they
reach (`search::implied_circular_orbit`), with a warning when it is shorter
than the observation. `order = "crackle"` gives the five parameters of a
circular EP search. `[ep]` `p_orb_min`, `m_c_max` and `m_p_min` are the orbit
the circular pruning validates its leaves against, and the five-parameter
drift above; a `[search.orbit]` table sets them from its own orbit, and setting
them in `[ep]` as well is an error.
Once a leaf's snap and acceleration are both significant
(`validation_significance` k), the validation kills it only when its whole
cell, widened by k widths, is faster than `p_orb_min` (`|snap| - k dsnap >
omega_max^2 (|accel| + k daccel)`) or beyond the mass limit (`|accel| -
k daccel > x_mass ((|snap| + k dsnap) / (|accel| - k daccel))^(2/3)`). It
only removes leaves, and the noise forecasts do not model it, so they stay
upper bounds.

`[ep]` `p_orb_max` (seconds, off by default; circular searches only) targets
the search at compact orbits. For a circular orbit `snap = -omega^2 accel` at
every epoch, so once a leaf's acceleration is significant, the validation
kills it when even its cell's largest `|snap|` and smallest `|accel|` (each
widened by `validation_significance` cell widths) give an orbit slower than
`omega_min = 2 pi / p_orb_max`: `|snap| + k dsnap < omega_min^2 (|accel| -
k daccel)`. A snap still consistent with zero at a significant acceleration
is such an orbit. Leaves near the orbit's nodes (acceleration not
significant) are always kept, so the hand-off to the crackle basis is
unchanged. The limit only removes leaves, so the plan's forecasts stay upper
bounds: the plan cache does not record it, and a cached plan serves any
`p_orb_max`. Leave headroom (e.g. 1.2-1.5 times the longest target period)
for mildly eccentric orbits, whose local `-snap / accel` varies along the
orbit. The margin makes the limit bite only when the snap is well measured,
in practice for a limit within a few observation lengths (docs/performance.md),
and a detection's reported `p_orb` (the cell centre) can exceed the limit.

### Ring capacity

The population of a run is forecast from its region's design: `L_0 = n_seeds`
(the FFA coordinates, exact) and, after stage `s`,
`L_s = ceil(n_seeds * c_s * m_s)`, where `c_s` is the noise survivors per seed
(`State::complexity`) and `m_s` a margin for the Monte Carlo error of the
forecast (issue #15, section 7). `c_s` is a product of measured pass rates
`s_j`, each with binomial relative error `sqrt((1 - s_j) / (N s_j))` on `N`
noise trials per stage, so

```text
eps_s = sqrt(sum_{j <= s} (1 - s_j) / (N s_j)),    m_s = 1 + z eps_s,    z = 2.33
```

and a ring sized with it falls short of the true mean about 1 % of the time
(`ep_ring_margin`, `kEPRingMarginZ`). With `N = 2^15` and production schedules
`m_s` is about 1.1 to 1.2. A stage whose evaluation prunes every noise trial
is counted at the floor `s_j = 1 / N` (one trial kept): it adds about 1 to
`eps_s^2`, so `m_s >= 1 + z` from that stage on. That over-allocates, on the
safe side, and only where the forecast population is already tiny. During
stage `s` the ring holds the unconsumed
parents and the survivors written so far, so it is sized from the largest
adjacent sum, plus one branched batch, rounded up to a multiple of 1024
leaves (`kEPRingGranularity`; neither ring needs a power of two):

```text
live     = max_s (L_{s-1} + L_s)
max_sugg = round_up(ceil(f * live) + batch_size * branch_max + 1, 1024)
```

where `f` is `tree_capacity_factor` (below), 1 by default.

The margin covers simulation error only. Data that departs from the noise
model (RFI, a bright source) can exceed it; the world tree then trims
survivors at batch boundaries (a warning, and a loss of sensitivity). It
never allocates more: memory stays within the plan. Each overflowing batch
raises the stage's threshold so that at most `overflow_keep_fraction` of the
pool (the stage's survivors so far and the batch) stays, and never more than
fits; the raised threshold holds for the rest of the stage. The default, 0.5,
keeps the upper half of the pool. A larger fraction keeps more of the best
survivors but leaves less room, so the next overflow comes sooner: a trim
costs one pass over the tree, and the trim work per surviving leaf grows like
1 / (1 - fraction). At 1 the tree stays full after a trim and nearly every
later batch trims it again. In acceleration and jerk searches a bright
source rarely gets that far: leaves below 0.7 of the peak score around it are
dropped first ("Pruning floor around a bright source" in
`docs/performance.md`). `level_stats.n_overloads` counts the overflowing
batches of each stage. Logs and the CLI print
`max_sugg` and the forecast populations as powers of two (`2^21.3`); the
cache and the Python stats keep the exact counts.
`max_passing_candidates` is an FFA output-buffer setting and does not control
EP.

`tree_capacity_factor` (`ep.tree_capacity_factor`, `--tree-capacity-factor`,
at least 1) sizes the tree for `f` times the forecast. The forecasts
(`predicted_live`, `predicted_peak`) are unchanged; the capacity grows, and
with it each chunk's memory, so the width search narrows the chunks (or slices
their seeds) to keep the limit. This is how to give a search more room per
coordinate, for example to rerun one whose trees overflowed. Raising
`max_process_memory_gb` does not do it: the limit does not enter the capacity,
so a larger limit widens the chunks and leaves the room per coordinate about
where it was. A search with `use_boxcar_kadane` uses the same forecast and
keeps more leaves (0-9 % at `wtsp = 1.2`, up to 30 % at 1.5): set the factor to
1.25 if its trees overflow. The plan cache records the factor, and a cache written before the
setting existed counts as 1.

### Width search

The minimum nominal frequency chunk width is currently 0.01 Hz (or the
remaining band if smaller), plus drift padding. A minimum-chunk failure refers
to this permitted width; it does not establish that every finer grid-aligned
chunk would be infeasible.

`EPRegionPlanner` designs each FFA region once over its whole band, then
splits the region into chunks from its top frequency down, growing each chunk
until the sweep would exceed the effective limit with it (bisection on the
width, with probes beyond the bracket since branching changes discretely with
the band). When the chunk just found leaves a remainder of the region below a
quarter of its own width (`kRebalanceFraction`), the chunk and the remainder
share the band evenly instead, if both halves fit: a sliver chunk would repeat
a whole FFA and its Doppler padding for a small part of the band. A probe
simulates nothing. Its population is the region design's
on the probe's own branching pattern `bp'`:

```text
c'_s = c_s * prod_{j <= s} bp'_j / bp_j
```

This is exact, not an approximation. A schedule's pass rates `s_j` are
survivor fractions of the simulated trials, which never see the branching, so
the region design's evaluation is also the chunk's. The ring margin carries
over with them. The design is memoised by branching pattern, across replans
and batch retries.
Because the shared FFA buffers are sized from the global maxima, a chunk placed
late can enlarge them after earlier groups were already fitted:

1. **First pass.** Plan every region with the shared size growing as chunks are
   placed. If the final peak fits, this is the plan.
2. **Replan.** Otherwise, plan again with the shared size fixed at the first
   pass's maximum, so every group is fitted next to the final shared buffers.
3. **Cap search.** If a minimum-width chunk does not fit next to that size,
   bisect a scale `s` in (0, 1) on the fixed shared size (8 passes) and keep the
   largest `s` whose pass succeeds. A smaller size leaves earlier groups more
   room and makes the chunks that set the size narrower. If no scale works,
   the planner throws the original "Cannot fit minimum viable chunk" error.

A group's workers are sized for its largest `branch_max` (the world tree and
the branching scratch scale with it). A minimum-width chunk can fail only
because it would raise that `branch_max` for the chunks already in its group:
it fits alone, and it fits in the group at the group's `branch_max`. The
planner then plans the pass again with every group of that nbins starting at
the larger `branch_max` (kept for the later passes), so the earlier chunks are
fitted next to it and come out narrower. Without this, the CUDA batch retry
below halved the batch of every chunk for one minimum chunk: on one 720 Hz
circular search, 20 chunks with 14 at half the batch became 16 chunks at the
full batch, and on one 500 Hz CPU search at 2.2 and 2.4 GB the plan that
failed now fits.

After a replan the planner checks that the final peak is within the limit.
`ChunkPlan::replanned` and `shared_cap_scale` record which path ran. Chunk
evaluations (each builds an `FFAPlan`) are memoised across passes.

### Seed slices

A chunk whose tree does not fit with every seed at once is pruned in seed
slices before the width search narrows it. On CUDA the planner then halves
the batch while the plan uses slices and a forecast of the search time
(batch iterations per level, slices times levels, and leaves) drops: a
smaller batch is cheap until launches dominate, while every slice repeats all
levels. The batch ladder still runs when no chunk fits at all. Each run then prunes its seeds in
K sequential slices of frequency cells (every acceleration) over the same FFA
output, and writes one merged result. Each subtree descends from one seed and
every lookup goes to the whole FFA output, so the slices' final leaves are
those of one prune, unless the tree overflows, an early harvest widens the
mask (a harvest can then record another leaf of the same source), or a slice
ends next to a bright source: its floor stops at the edge. The slices
run in frequency order, so a harvest masks its cells only in the slices after
it: the earlier slices have already run, where one prune of all seeds masks
them at every later level.

The planner forecasts a slice from its cells. The branching simulation gives
each frequency cell's leaves per seed after stage `s`, `w_s[i]`, whose sums
over the grid give the branching pattern. With the region's pass rates
`q_s = c_s m_s / prod_{j <= s} bp_j`, cell `i` holds
`n_accel * w_s[i] * q_s` leaves after stage `s`; the cells sum to the chunk's
`L_s`. A cell's live is the largest adjacent sum, and a slice's live is at
most the sum of its cells':

```text
live_slice = max over slices (sum of cell lives) + reserve
reserve    = min(32 * largest cell live, live / 16)
```

The reserve is room for data that departs from the noise model: a pulsar or
RFI puts its subtrees into a few cells, so one slice can hold far more than
its share (one slice keeps the whole forecast as that headroom).
`max_sugg` is sized from `live_slice` as above, and `EPChunkConfig`'s
`max_sugg`, `predicted_peak` and `predicted_live` are the largest slice's.
The planner takes the fewest slices that fit, at most 64 while it widens a
chunk and up to one per frequency cell at the minimum width, with edges that
make the slices' forecasts as equal as possible (`seed_slice_edges`, stored in
the plan cache). A chunk that needs slices may widen only while its own FFA
buffers take at most a quarter of the limit: those buffers are shared by the
whole sweep, and wider sliced chunks would hand them the room the slices
free. A run's finished slices' final leaves stay on the host up to
`slice_spill_rows()` rows (2^20, about 0.1 GB for a circular search). On the
CPU the workers share that cap, each holding up to `slice_spill_rows() /
n_workers` rows: a bright line fills every concurrent run at once. Real
searches end far below that: runs of a few tens of final leaves are typical
and about 45,000 the most seen. A run whose slices would go past
the cap moves all its rows to a scratch on disk beside the run's result file
(`lib/search/slice_scratch.hpp`: one raw file per column, in the sweep's
temporary directory, removed on every exit) and appends every later slice
there. It is then written from the scratch in batches of 2^16 rows, with the
same datasets, bit for bit, as from memory. The per-run reduction streams
over the scratch twice: once into the cell cap, once to gather the rows it
keeps. Past the cap the host holds no slice: the CPU writes a slice straight
from the tree, and the CUDA engine copies it to the scratch in pieces of one
batch. The scratch is a fail-safe, not a working mode: only a bright source
or RFI that is not zapped, masked or harvested fills every slice's tree, up
to K times `max_sugg` final leaves per run. That costs disk instead of host
memory, and a run that writes more than 1 GB of scratch says so; zap, mask or
harvest the source, or search it at a higher threshold. Where a tree overflowed, the overload summary at the end of a
search names the chunk. The planner still counts `L_final` final leaves per
worker (`held_final_leaves`, the noise forecast) on the CPU: a conservative
term now, kept so that plans do not change. A run of one slice holds its
tree's final leaves on the host while it is written, as before. On CUDA
a sliced run also keeps a device list of its slice's seed indices (4 bytes per
FFA coordinate), which the model counts only with RFI control
(`ep_cuda_rfi_bytes`). Every slice repeats all
pruning levels, so slices cost search time (docs/performance.md, "Seed slices
of a run"); the planner warns once when it uses them.

`EPChunkConfig::chunk_memory_gb` and `EPChunkStats::memory_gb` are the memory of
one chunk run alone. `EPRegionStats::get_max_memory_gb()` is the sweep peak
above, the value compared with the limit.

The CUDA sweep writes owned host snapshots directly into the final HDF5
chunk/run layout using one writer thread. Successful completion waits for all
writes and propagates errors; interrupted files are not resumable. The CLI
caches plans in `<outdir>/<prefix>_ep_plan.h5` by default. Set
`output.use_plan_cache = false` to disable automatic caching, or pass
`--no-plan-cache` to plan without any cache, `output.plan_cache` included. A
cache that no longer matches the search, or that another loki version wrote, is
replanned and replaced. The exception is a cache you name (`--plan-cache` or
`output.plan_cache`) that holds a plan for other resources: another backend,
another `max_process_memory_gb` (on the CPU, less the candidate budget) or, on
the CPU, another `nthreads`. It may serve other runs, so the search stops, names
both sets and keeps the file; choose another `--plan-cache`, pass
`--no-plan-cache`, or delete it. A CPU search can still use a CUDA plan that
fits its memory, and the reverse. A cache that does not record these values is
replaced; a named file that is not HDF5 never is. The file is written under a temporary name and renamed, so an
interrupted run never leaves a partial cache.

## Choosing the limit and the search

These are recommendations: the search is the configuration's, and the planner
fits it into the limit as efficiently as it can. It never trades sensitivity
for memory on its own.

**Memory limit.** Give EP searches at least 10 GB (`max_process_memory_gb`,
`--memory-gb`; device memory on CUDA). Any limit the fixed buffers fit in is
honoured, or planning fails with the memory it needs, but a small limit costs
search time: chunks prune their seeds in more slices, sweep FFA buffers are
smaller, and on CUDA the batch shrinks. The planner warns once per plan when
it uses slices or a smaller batch, with how many chunks it affects. Loki is
not tuned for limits below about 4 GB. Measured cases are in
docs/performance.md ("Seed slices of a run").

**What sets the cost.** The tree of a chunk is about its seeds times the
forecast leaves per seed, and the leaves per seed grow with frequency (more
branching per level), with a finer grid (smaller `eta`) and with thresholds
that keep more noise (smaller `target_snr`):

- `eta` is the grid step in bins: the phase tolerance is `eta / nbins` turns.
  A smaller `eta` keeps narrower pulses but branches more at every level.
- `target_snr` is the S/N of the signal the threshold design keeps with
  probability `min_pd` (by default 8.5 to 10.0 with the parameter count). A
  lower target keeps weaker pulsars and more noise leaves; a higher one
  prunes harder.

**Fast pulsars in a separate search.** The highest frequencies dominate a
circular or jerk search's memory and time. Searching them with their own
configuration (for example 10-415 Hz at `eta = 1` and 415-720 Hz at
`eta = 2`) keeps the fine grid below 415 Hz and uses a cheaper one where the
branching is largest. A circular search of 2^26
samples at 30 GB on CUDA planned 415-720 Hz as 6 chunks of up to 53 seed
slices at `eta = 1`, and as 2 chunks of up to 8 slices at `eta = 2` (phase
tolerance 0.0625 against 0.125 turns). Whether that tolerance is acceptable
is a science choice: it loses pulses narrower than the grid.

## Candidate postprocessing

EP candidate publication also reserves `candidates.memory_gb` before CPU
planning when the candidate-enabled sweep overload is used, and so does a
Taylor search without candidates that reduces its runs (`max_per_cell` not
0, as by default). CLI dry runs,
plan-only runs, cache preparation and execution use this same reservation.
The diagnostic-only API does not reserve a candidate index. Its CPU memory
model includes one uint32 winning width per final leaf, up to `4 * max_sugg`
bytes per worker.

CUDA recovers final widths in batches using existing device index/score
scratch, so it requires no additional problem-sized device allocation. The
owned host result snapshot has one additional uint32 per leaf. At most three
snapshots can coexist (the current producer, a pending payload and the active
write), bounding this addition by `3 * 4 * capacity` bytes per seed slice of
the chunk (a run of K slices merges up to K trees' final leaves). CUDA's
search cap bounds device memory, and native host snapshots are outside it.
The candidate graph has its separate host budget and starts after the writer
has drained. EP source/provenance indexing is charged against that budget;
candidate records are read from each merged run in bounded batches.

FFA sweeps reserve `candidates.memory_gb` for host-side candidate processing
before fitting CPU chunks; set it below `max_process_memory_gb`. CUDA's search
cap remains a device limit, and this candidate budget applies separately to
host memory. The raw writer also stages uint64 detection identities (8 bytes
per write-batch row), included in the host sweep memory estimate.

Postprocessing sorts candidates in memory within a quarter of `memory_gb`, and
beyond that in files of that size, merged up to 64 at a time. Transitive
grouping keeps one node for each distinct full Taylor track, including
nonrepresentatives that may bridge components, and, once all are known, its
phases at six times and an ordered index of cells. Exact-track width duplicates
share a node; its widest recorded duty cycle preserves all possible graph edges.
Nodes, the index trees and representative vectors have a conservative memory
charge including allocation growth. No dense pairwise matrix is built.
Anchored mode charges its representative vector and its index instead.
The raw membership column is remapped in bounded batches after transitive
components are complete, so later bridges cannot leave stale cluster IDs. Exhaustion is an
explicit error, never a silent candidate cap. HDF5/runtime/allocator overhead
is additional to accounted buffers. Temporary disk use can exceed the final
HDF5 size even when raw retention is disabled: a sort that does not fit in
memory writes 184 bytes per detection, up to twice that at its peak, about 18
to 37 GB for 10^8 detections (see [Candidate products](candidates.md) for the
estimate).
