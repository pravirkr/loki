# Benchmark and validation scripts

Python tools for timing loki and checking that a change keeps the science.
They write under `$LOKI_BENCH_WORK` (default: the current directory), never
next to the scripts. Run them with plain `python` and, for a package copy,
`PYTHONPATH`: `python -I` ignores `PYTHONPATH` and silently imports an
installed loki instead.

## Numerics contract

A change that is meant to keep the arithmetic (layout, fusion, host work)
must be bit-exact. A change that moves floats (phases, FFTs, summation
order) is acceptable when the top-N candidates are identical, the Jaccard
overlap at the production threshold is at least 99.9%, matched scores agree
within 1e-5 relative (or within the CPU-GPU spread for Fourier folds), and
injected S/N moves by under 0.1%. A change that moves chunk widths or accel
trials needs an injection study at 2^25 samples. A CUDA
circular-orbit search whose tree overflows varies from run to run
(`docs/architecture.md`), so compare a change there against the old-vs-old
jitter, not against zero.

## FFA (`ffa/`)

| Script | Purpose |
|---|---|
| `workloads.py` | The W1-W4 workloads (freq-only / accel, time / Fourier, 2^23 / 2^25, nbins 64.. or 50..): `data` simulates the inputs, `config` writes one TOML per workload from `loki search ffa -g` (`--backend`, `--memgb`, `--nthreads`), `run` times a binary on a list of workloads. |
| `compare_ffa.py` | Two FFA result files under the contract: Jaccard, matched dS/N, top-N, best candidate. |
| `injection_study.py` | Random accelerated pulsars searched by two builds; recovered S/N per case and the mean difference. |
| `bseg_brute_sweep.py`, `fit_cost_model.py` | Brute-fold, table and merge time per chunk for several `performance.bseg_brute` values, and the cost-model constants fitted to its JSON. |
| `bseg_brute_sensitivity.py` | Recovered S/N against time over `bseg_brute`, on injected pulsars. |
| `sim_ffa.py` | Module with `TestFFASensitivity`: the significance an FFA keeps over duty cycle, `eta` and profile oversampling, on simulated pulses (needs pyloki). |

```bash
export LOKI_BENCH_WORK=/scratch/loki-bench
python bench/scripts/ffa/workloads.py data   build/applications/loki
python bench/scripts/ffa/workloads.py config build/applications/loki --backend cuda
python bench/scripts/ffa/workloads.py run    base/loki base W3 W4
python bench/scripts/ffa/workloads.py run    build/applications/loki new W3 W4
python bench/scripts/ffa/compare_ffa.py $LOKI_BENCH_WORK/runs/{base,new}_W4/W4_ffa_results.h5
```

## EP (`ep/`)

| Script | Purpose |
|---|---|
| `jerk_test.py` | `simulate` the 2^25-sample jerk pulsar (needs pyloki); `run` a fixed-threshold `EPMultiPass` (3 runs, 140-145 Hz) on a backend, domain and nbins, and print the execute time. |
| `compare_multipass.py` | Two `EPMultiPass` results run by run: bit-exactness, level counts, Jaccard, matched dS/N, top-10. |
| `compare_sweep.py` | Two `EPFreqSweep` results: candidate sets and level statistics within a tolerance. |
| `ep_production_cuda.py`, `measure_ep_peak_rss.py` | Planned EP sweeps and the memory model against peak RSS / device memory (see each file's docstring). |

## Golden runs (`golden_runs/`)

| Script | Purpose |
|---|---|
| `run_golden.sh` | Seeded `loki simulate`, then small FFA and EP searches per backend (default `cpu cuda`) with one `loki` binary on one thread, about 30 s in all: frequency, accelerated and time-domain FFA, spectral zap, red-noise whitening, `double_boxcar_glrt`, multi-run, jerk, circular and `boxcar_wlse_oup4` EP, `publish`, `refold`, a circular search that overflows the world tree, and a Taylor search whose leaves tie exactly at the trimming cutoff. Time-domain EP runs on the CPU only by default. `GOLDEN_CASES` picks cases; `GOLDEN_INPUTS` reuses the series of an earlier tree. |
| `golden_helpers.py` | Called by `run_golden.sh`: the red-noise series, the exact-tie search (through the Python module of the same build) and `environment_key.json`. |
| `compare_h5.py` | Two `run_golden.sh` output trees object by object, bit-exact (or `--rtol`). Everything is compared except a fixed list of version, commit, command-line and timing names. Missing or extra objects, dtype and shape changes, an empty tree and a different environment key fail. `--expected-delta` takes a manifest of intended differences; `--self-test` checks that each kind of mutation is caught. |

```bash
bench/scripts/golden_runs/run_golden.sh base/loki $LOKI_BENCH_WORK/golden/base
bench/scripts/golden_runs/run_golden.sh build/applications/loki $LOKI_BENCH_WORK/golden/new
python bench/scripts/golden_runs/compare_h5.py $LOKI_BENCH_WORK/golden/{base,new}
```

The cpu and the cuda outputs are each expected bit-identical between builds
that keep the arithmetic, on the same CPU and GPU model and toolchain. Two
CUDA cases need care: the flat table of an FFA search without candidates is
sorted before the comparison (its row order depends on scheduling), and the
overflowing circular search is compared by invariants only (top S/N, numbers
of overloads and detections), because the leaves it trims depend on
scheduling.

## Threshold schemes (`schemes/`)

| Script | Purpose |
|---|---|
| `golden_evaluate.py` | Bit-exact CUDA golden of `evaluate()` (normal, H0-floor and H1-extinction schedules, several nbins and trial counts): `make`, `check`. Goldens live in the ignored `bench/scripts/golden/`. |
| `golden_solve.py` | Bit-exact CUDA regression golden of `solve()` on the `solve_suite.py` cases: `record`, `check`. Writes `golden/solve_golden.json` (ignored); valid for the recording toolchain only. |
| `solve_suite.py` | Reduced version of the workspace suite: `solve()` on the production and four short patterns, judged by a direct count of fresh signal trials and an independent noise evaluation (gates: delivered Pd, reported against judged Pd). Any backend; `--pd-policy pin|free` (default `pin`, as in the planner). |
| `nbins_proxy_study.py` | What a design at a small nbins costs: rescores proxy and native schedules at the true nbins (Pd, cost per detection). The planner designs at the true nbins. |

## Scoring (`score/`)

| Script | Purpose |
|---|---|
| `calibrate_double_c2.py` | Regenerates `kDoubleC2Table` (`lib/detection/double_boxcar.hpp`), the `double_boxcar_glrt` penalty `c2(nbins)` at `FAP = 1e-4` and `1e-1`, from `N_H0` seeded noise profiles scored on a backend (default CUDA). `--seed` repeats measure the sampling scatter, `--ducy-max` the drift at other width grids. |

```bash
PYTHONPATH=src python bench/scripts/score/calibrate_double_c2.py
```

## Profiling (`common/`)

`analyze_nsys.py REPORT.sqlite [--cpu]`: GPU busy fraction over the EP prune
window from an nsys export, and with `--cpu` the hottest host symbols.
Build with `-DLOKI_ENABLE_NVTX=ON` for named ranges. For kernel timing with
ncu, use `--cache-control none --clock-control none`.
