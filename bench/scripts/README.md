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
trials needs an injection study at 2^25 samples. Time-domain GPU outputs
jitter run to run (float atomics in the brute fold), so compare a change
against the old-vs-old jitter, not against zero.

## FFA (`ffa/`)

| Script | Purpose |
|---|---|
| `workloads.py` | The W1-W4 workloads (freq-only / accel, time / Fourier, 2^23 / 2^25, nbins 64.. or 50..): `data` simulates the inputs, `config` writes one TOML per workload from `loki search ffa -g` (`--backend`, `--memgb`, `--nthreads`), `run` times a binary on a list of workloads. |
| `compare_ffa.py` | Two FFA result files under the contract: Jaccard, matched dS/N, top-N, best candidate. |
| `injection_study.py` | Random accelerated pulsars searched by two builds; recovered S/N per case and the mean difference. |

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
| `run_golden.sh` | Seeded `loki simulate`, then a small FFA search and an accelerated EP search (with candidates) per backend (default `cpu cuda`) with one `loki` binary. Runs in well under a minute. The EP case does not overflow the world tree, so the trimming path is not covered. |
| `compare_h5.py` | Two `run_golden.sh` output trees file by file: every dataset and attribute bit-exact (or `--rtol`), ignoring attributes that record time, host, version, paths or run provenance (`backend`, `config_toml`, `config_effective`). Exit 0 when all match. Against a build before `ab3637c`, CPU EP files still differ in the planner's `chunk_memory_gb` attribute (memory-model change). |

```bash
bench/scripts/golden_runs/run_golden.sh base/loki $LOKI_BENCH_WORK/golden/base
bench/scripts/golden_runs/run_golden.sh build/applications/loki $LOKI_BENCH_WORK/golden/new
python bench/scripts/golden_runs/compare_h5.py $LOKI_BENCH_WORK/golden/{base,new}
```

Time-domain CUDA folds jitter run to run; the harness searches in the
Fourier domain, so the datasets of the cpu and of the cuda outputs are each
expected bit-identical between builds that keep the arithmetic.

## Threshold schemes (`schemes/`)

| Script | Purpose |
|---|---|
| `thresholds_check_cuda.py` | One CUDA `DynamicThresholdScheme` run per mode at production size (`--mode improved,shared`): in-run, solved and re-scored path; `--save` writes the states for plotting. |
| `golden_schemes.py` | Bit-exact CUDA golden harness (`make`, `check`, `repro`). |
| `golden_evaluate.py` | Bit-exact CUDA golden of `evaluate()` (normal, H0-floor and H1-extinction schedules, several nbins and trial counts): `make`, `check`. Goldens live in the ignored `bench/scripts/schemes/golden/`. |
| `golden_solve.py` | Bit-exact CUDA regression golden of `solve()` in mode `shared` on the `solve_suite.py` cases: `record`, `check`. Writes `golden/solve_golden.json` (ignored); valid for the recording toolchain only. |
| `solve_suite.py` | Reduced version of the workspace suite: `solve()` on the production and issue #15 patterns, judged by a direct count of fresh signal trials and an independent noise evaluation (gates: delivered Pd, reported against judged Pd). Any backend; `--mode shared|descent` (default `descent`, with `--pd-policy pin|free`, default `pin` as in the planner). |
| `nbins_proxy_study.py` | The planner searches thresholds at a small simulation nbins: rescores proxy and native schedules at the true nbins (Pd, cost per detection). |
| `bias_study.py` | In-run against re-scored cost and Pd of the selected path, over seeds and search trial counts. |
| `pd_calibration_study.py` | Why the selected path delivers less than `min_pd` (`cells`, `ntrials`, `modes`) and what `calibrate()` delivers (`calib`, with `--guess analytic|pilot`). Results go to `bench/scripts/results/pd_calibration/`. |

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
