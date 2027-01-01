# Loki architecture

This page records the frozen layout of the library and the rules that keep it
that way. New algorithms, helpers and backends are added by following the
recipes at the end; they should not need a new directory or a new pattern.

## One library, one module, backend chosen at run time

- `loki::loki` is a single library. A CPU-only build compiles `lib/**/*.cpp`.
  A GPU build adds `lib/cuda/*.cu` to the same target.
- Python gets a single extension, `libloki`. Every class or function that can
  run on more than one backend takes `backend="cpu" | "cuda"` and `device=`,
  both keyword-only.
- C++ callers pass a `loki::Exec` (`Exec::cpu()`, `Exec::cuda(device)`).
  `loki::available_backends()` reports what this build contains. Asking for a
  backend the build lacks throws `std::invalid_argument`.

```text
public class (include/loki/<domain>/x.hpp)          one type per concept, pIMPL
  └─ facade (lib/<domain>/x.cpp)                    make_x_engine(): the only #ifdef
       ├─ engine interface (lib/<domain>/x_engine.hpp)   abstract class + factories
       ├─ CPU engine  (lib/cpu/x_cpu.cpp)           make_x_cpu()
       └─ GPU engine  (lib/cuda/x_cuda.cu)          make_x_gpu()   (GPU builds only)
```

The backend is chosen once, at construction. Each `execute` costs one virtual
call, which is nanoseconds against kernels that run for milliseconds or
longer. Inner loops never cross the facade. Internal pipelines such as
`FFAFreqSweep` and `EPFreqSweep` build the concrete engines directly with
`make_*_cpu` / `make_*_gpu` and share buffers between them, so device data
stays on the device.

## Layout

```text
include/loki/<domain>/*.hpp   public API: pure C++20, identical in every build
lib/
  <domain>/*.cpp              facades and backend-neutral code, mirroring include/loki/<domain>/
  <domain>/*_engine.hpp       engine interface + make_*_cpu / make_*_gpu declarations
  <domain>/*.hpp              other private headers of that domain
  common/                     backend.cpp, dispatch.hpp (dispatch helpers), plans.cpp,
                              progress.cpp (process-wide progress mode),
                              interrupt.cpp (Ctrl-C: InterruptGuard, checkpoints)
                              terminal.cpp (palette, TTY and NO_COLOR checks)
  core/                       kinematics and kernel interfaces shared by CPU and GPU code
  detail/                     internal utilities: errors, math, timing, progress, psr_utils,
                              toml_utils and toml_schema (the config
                              schema, reader and writer)
  cpu/*_cpu.cpp               CPU engines and kernels (OpenMP, SIMD); CPU-only headers
  cuda/*_cuda.cu, *.cuh       GPU engines, kernels, device types and helpers
src/
  loki_python.cpp             PYBIND11_MODULE: calls one bind_<submodule>() per submodule
  bindings/bind_<sub>.cpp     one file per Python submodule
tests/
  cpp/api/*_t.cpp             black-box Catch2 tests: public headers only (loki_api_tests)
  cpp/internal/*_t.cpp        white-box Catch2 tests of private code (loki_internal_tests)
  consumer/                   find_package(loki) project built against an install (CI)
  python/                     pytest suite for libloki
scripts/check_architecture.sh the mechanical checks for these rules (pre-commit and CI)
```

Domains are `algorithms`, `common`, `detection`, `io`, `pipelines`, `search`,
`simulation`, `utils`, plus the private-only `core` and `detail`.

## Rules

### 1. Public API (`include/loki/`)

- Standard C++20 only. No CUDA, Thrust, CCCL or backend macro, and no
  `#ifdef` that changes declarations between builds.
- One type per concept. Never add a `FooCUDA` / `FooCPU` public type; add a
  backend to `Foo` instead.
- Host memory is passed as `std::span`. Device memory is passed through a
  separate overload that takes `DeviceSpan<T>` and an optional `Stream`. Host
  and device memory are never told apart by inspecting a pointer.
- Public headers include only `loki/...` public headers and the standard
  library.
- Shared resources are opaque handles built with an `Exec`:
  `memory::FFAWorkspace<T>`, `memory::EPWorkspace<T>`, `math::FFTManager`
  and `io::SearchSeries` (the folding inputs of a search, host or device
  memory). An algorithm that receives one checks that it was built for the
  same backend and device.
- A handle's storage is private: `class Impl; Impl& impl();` sit under
  `private:`, with `friend struct loki::detail::HandleAccess;`. Library code
  reaches the concrete buffers only through the accessors built on
  `HandleAccess` (`memory::detail::cpu_workspace`, `cuda_workspace`,
  `math::detail::cpu_fft`, `cuda_fft`, `io::detail::host_series`,
  `device_series`). The forward declaration of `HandleAccess` is
  `loki/utils/handle_access.hpp`. A new handle follows the same pattern.

### 2. Signatures

- `Exec exec = {}` is the last parameter of every constructor and free
  function that dispatches. A convenience overload `(required..., Exec)` that
  drops the tuning knobs is allowed.
- No `int nthreads` overloads. Callers write `Exec::cpu(n)`.
- Classes built from a search config (`FFA`, `EPMultiPass`, `FFAFreqSweep`,
  `EPFreqSweep`) take the CPU thread count from the config. For them `Exec`
  selects only the backend and device, and a non-default `Exec.nthreads` logs
  a warning that it is ignored.

### 3. Dispatch

- Each facade `.cpp` has a `make_<algo>_engine(...)` in an anonymous
  namespace. It is the only place in that file that tests `LOKI_ENABLE_GPU`:

  ```cpp
  if (exec.backend == Backend::kCPU) {
      return detail::make_foo_cpu(...);
  }
  #ifdef LOKI_ENABLE_GPU
  if (exec.backend == loki::detail::kGPUBackend) {
      return detail::make_foo_gpu(..., exec.device);
  }
  #endif
  loki::detail::throw_unavailable("Foo", exec.backend);
  ```

- Engines are named `<Algo>CpuEngine` / `<Algo>CudaEngine`. Factories are
  named `make_<algo>_cpu` / `make_<algo>_gpu`, in `loki::<domain>::detail`.
  They are declared unconditionally in `lib/<domain>/<algo>_engine.hpp`. The
  `_gpu` names leave room for a HIP build of the same sources.
- A backend that is compiled in but has no engine for an algorithm throws
  `throw_unimplemented`. A backend that is not compiled in throws
  `throw_unavailable`. Both are `[[noreturn]]` and live in
  `lib/common/dispatch.hpp`.
- Every `DeviceSpan` overload of a facade calls `check_device` on its views.
- Free functions that dispatch (e.g. `snr_boxcar_*` in
  `lib/detection/score.cpp`, `compute_ffa_scores`) have no engine object.
  Each one follows the same three branches inline: CPU, then the GPU branch
  under `#ifdef LOKI_ENABLE_GPU`, then `throw_unavailable`. Their `DeviceSpan`
  overloads first call `common_device(...)` so that all views agree on one
  device, and run on that device. In a build without a GPU backend they throw
  `throw_unavailable(..., kCUDA)`.
- A public free function that is CPU-only by design (no `Exec`, e.g.
  `MatchedFilter`, `snr_boxcar_1d`) may be defined in its facade
  `.cpp`. Kernels it shares with a CPU engine go in a `lib/cpu/` header (e.g.
  `cpu/boxcar_kernels.hpp`).
- Name GPU-only checks after `kGPUBackend` or the caller's `exec.backend`,
  never a hard-coded `Backend::kCUDA`, so a HIP build reuses them.
- A CPU engine whose `execute(DeviceSpan...)` cannot work throws
  `throw_no_device_memory`.

### 4. Backend macros

- `LOKI_ENABLE_GPU` (any GPU backend) and `LOKI_ENABLE_CUDA` (which backend)
  are PRIVATE compile definitions of `loki`. They never reach consumers.
- `LOKI_ENABLE_GPU` appears only in the dispatch code of facade `.cpp` files
  in `lib/<domain>/` (`make_*_engine` functions and dispatching free
  functions), in the handle constructors in `lib/utils/`, in
  `lib/common/backend.cpp` and `lib/common/dispatch.hpp`, and in
  `tests/cpp/internal/`. Never in a header, in `lib/cpu/`, in `include/`, or
  in API tests.
- Code in `lib/cuda/` is compiled only for GPU builds and needs no guard.
- `LOKI_HD` in `types.hpp` is keyed on `__CUDACC__`, not on the backend, so
  the public header is still identical in every build.

### 5. Private headers

- Every repository header is included by its path from the repository root,
  in one of exactly two forms:
  - public: `#include "loki/algorithms/ffa.hpp"` (resolved in `include/`);
  - private: `#include "lib/detail/math.hpp"`, `"lib/cuda/cuda_utils.cuh"`,
    `"lib/algorithms/ffa_engine.hpp"`.

  The prefix alone tells a reader whether a header is part of the installed
  API. The `lib/` prefix cannot collide with public headers or with system
  directories such as CUDA's `cuda/`. Private headers stay next to the `.cpp`
  that implements them. A bare `"file.hpp"` is allowed only for a header in
  the same directory (e.g. a test helper).
- Include order is enforced by `.clang-format` (`IncludeBlocks: Regroup`).
  Each group is its own block, separated by a blank line and sorted
  alphabetically:
  1. the file's own header: `foo.hpp` for `foo.cpp`, `foo_cpu.cpp`,
     `foo_cuda.cu` or `foo_t.cpp`;
  2. the C++ standard library (`<vector>`, `<cstdint>`);
  3. system and third-party headers (`<omp.h>`, `<fmt/format.h>`,
     `<cuda_runtime.h>`, `<catch2/...>`);
  4. public Loki headers (`"loki/..."`);
  5. private Loki headers (`"lib/..."`);
  6. other same-directory headers.

  "Own header" means the header that declares what the file defines. An
  engine file (`lib/cpu/ffa_cpu.cpp`, `lib/cuda/ffa_cuda.cu`) implements
  `make_*_cpu` / `make_*_gpu` from `lib/<area>/<algo>_engine.hpp`, not the
  public facade, so it has no own header in group 1. It includes the facade
  header only if it uses a facade type (as `thresholds_cuda.cu` uses
  `State`). Public headers are already compiled standalone by
  `check_architecture.sh`, so nothing is lost.

  Because each group is a separate block, clang-tidy's
  `llvm-include-order` (which sorts within a block) agrees with
  clang-format. Do not reorder includes by hand; run clang-format.
- `.hpp` files are host C++. Device declarations, Thrust containers and CUDA
  types go in `lib/cuda/*.cuh`. For example `core/taylor.hpp` declares the
  host functions, and `cuda/taylor_cuda.cuh` declares the device ones.
- Device-only fold types live in `cuda/types_cuda.cuh` (`ComplexTypeCUDA`,
  `CudaFoldType<T>`).

### 6. Consumers inside the repository

- `applications/` and `src/` (Python) use public headers only.
- C++ tests come in two executables, and the build enforces the boundary:
  - `tests/cpp/api/` (`loki_api_tests`) links only `loki::loki`, exactly like
    a downstream project. A `"lib/..."` include there fails to compile.
    Prefer an API test: it exercises behaviour through the public API and
    survives internal refactors.
  - `tests/cpp/internal/` (`loki_internal_tests`) and `bench/` link
    `loki::internal`, an in-tree INTERFACE target that is never installed.
    It adds the repository root (for `"lib/..."`), the backend macros and
    the CUDA headers. Use it only for private code the public API cannot
    reach or cannot test precisely: math helpers, HDF5 writers, FFT plan
    caches, masks, kernels.
  - Do not add `lib/` or the repository root to an include path by hand.
- `tests/consumer/` is a separate CMake project that builds against an
  installed Loki with `find_package(loki)`. CI runs it, so the installed
  package keeps working for downstream users.
- GPU tests are gated at run time, so a CPU-only build reports them as
  skipped instead of compiling them away:
  `if (!loki::is_available(Backend::kCUDA)) { SKIP("..."); }`. Use
  `#ifdef LOKI_ENABLE_CUDA` only when a test needs internal CUDA types
  (the `*_cuda_t.cpp` files, which nvcc compiles).
- GPU results are compared to an owning instance bit for bit where the
  kernel is deterministic, and to the CPU within floating-point accumulation
  tolerance. The GPU time-domain brute fold adds each frequency's samples in
  a fixed order and is bit-reproducible run to run (the CPU folds phase runs
  via `double` prefix sums, and the standalone GPU engine folds long segments
  in ordered parts).

### 7. Namespaces

The namespace follows the directory. Public headers:

| Directory | Namespace |
| ----------- | ----------- |
| `include/loki/algorithms/` | `loki::algorithms` |
| `include/loki/pipelines/` | `loki::pipelines` |
| `include/loki/detection/`, `io/`, `search/`, `simulation/` | `loki::<directory>` |
| `include/loki/common/` | `loki`, except `plans.hpp` (`loki::plans`) and `coord.hpp` (`loki::coord`) |
| `include/loki/utils/` | one namespace per header: `fft.hpp` uses `loki::math`, `workspace.hpp` uses `loki::memory`, `psr_utils.hpp` uses `loki::psr_utils`, `handle_access.hpp` (one forward declaration) uses `loki::detail` |

The `common/` and `utils/` exceptions are part of the frozen API. Do not add
more: a new public header takes the namespace of its directory.

Private code:

- `lib/<domain>/` uses the public namespace of that domain. So does the
  `lib/cpu/` and `lib/cuda/` code that implements it. For example,
  `lib/cuda/prune_cuda.cu` is `loki::algorithms`, and
  `lib/cpu/ffa_freq_sweep_cpu.cpp` is `loki::pipelines`. Code in
  `lib/utils/` uses the namespace of the handle it backs (`loki::math` or
  `loki::memory`).
- Engine interfaces and the `make_*_cpu` / `make_*_gpu` factories live in
  `loki::<domain>::detail`. `loki::detail` holds only the cross-domain
  helpers in `lib/common/dispatch.hpp` (`throw_unavailable`,
  `HandleAccess`, `DeviceStorage`, ...).
- `lib/core/` (kinematics, kernel entry points, transforms) and its device
  halves in `lib/cuda/*_cuda.cuh` use `loki::core`.
- Low-level helper headers use a namespace named after the header:
  `detail/utils.hpp` uses `loki::utils`, `detail/error_check.hpp` uses
  `loki::error_check`, `detail/timing.hpp` uses `loki::timing`,
  `cuda/cuda_utils.cuh` uses `loki::cuda_utils`, `cuda/cub_helpers.cuh` uses
  `loki::cub_helpers`, `cuda/device_rng.cuh` uses `loki::device_rng`,
  `cpu/simd_utils.hpp` uses `loki::simd_utils`,
  `cpu/lane_fft.hpp` uses `loki::lane_fft`,
  `detail/progress.hpp` uses `loki::progress`. The
  device companion of a host header uses the host header's namespace:
  `cuda/kernel_utils.cuh` uses `loki::utils`, `cuda/types_cuda.cuh` uses
  `loki`, `cuda/coord_cuda.cuh` uses `loki::coord`.
- Code private to one translation unit goes in an anonymous namespace.
  Implementation helpers shared inside a namespace `N` go in `N::detail`.
  Never use `details`, and never put a name in the global namespace.

## Recipes

### Adding an algorithm `Foo`

1. `include/loki/<domain>/foo.hpp`: the class (pIMPL) or free function, with
   `Exec exec = {}` last, and `DeviceSpan` overloads if it accepts device
   data.
2. `lib/<domain>/foo_engine.hpp`: `class FooEngine` with pure virtual host
   entry points, device entry points whose default throws, and the
   declarations of `make_foo_cpu` / `make_foo_gpu`.
3. `lib/<domain>/foo.cpp`: `make_foo_engine` (rule 3) and the forwarding
   methods.
4. `lib/cpu/foo_cpu.cpp`: `FooCpuEngine` and `make_foo_cpu`, with explicit
   instantiations for templated engines.
5. Optional: `lib/cuda/foo_cuda.cu` (plus `foo_cuda.cuh` if other `.cu` files
   need it), with `FooCudaEngine` and `make_foo_gpu`. Until it exists, the
   facade calls `throw_unimplemented` for the GPU backend.
6. `src/bindings/bind_<domain>.cpp`: the binding. Use `py::kw_only()` before
   `backend` / `device`, and build the `Exec` with `make_exec(backend, device)`.
7. `tests/cpp/api/foo_t.cpp`: a CPU test through the public API. Gate CUDA
   checks with `loki::is_available(Backend::kCUDA)` and `SKIP`. Add a
   `tests/cpp/internal/` test only for private helpers the API cannot reach.

No CMake edit is needed: the globs pick up the new files.

### Adding a GPU backend (e.g. AMD / HIP)

1. Add `Backend::kHIP` and `Exec::hip(device)` to `common/backend.hpp`, and
   their names to `to_string` / `parse_backend`.
2. In CMake, add a `LOKI_GPU=CUDA|HIP` choice. Compile `lib/cuda/*.cu` with
   `LANGUAGE HIP` and define `LOKI_ENABLE_HIP` and `LOKI_ENABLE_GPU`.
3. Point `kGPUBackend` in `lib/common/dispatch.hpp` at `Backend::kHIP` under
   `LOKI_ENABLE_HIP`.
4. Add `lib/cuda/gpu_compat.cuh`, which maps the CUDA, Thrust and CUB
   names onto their HIP equivalents.

The facades do not change: they already dispatch on `kGPUBackend` through
`make_*_gpu`. One GPU backend is compiled per build.

## Numerics

- Release builds compile with `-ffast-math` (see `loki_compile_options` in
  `CMakeLists.txt`). Library and test code must not rely on IEEE
  infinities, NaN propagation or `std::isfinite`:
  - use `utils::is_finite` / `utils::is_nan` (`lib/detail/utils.hpp`), which
    inspect the bits;
  - use sentinels such as `std::numeric_limits<T>::max()` / `lowest()` for
    open bounds (as `ParamWindow` does), never `infinity()`.
- Because of `-ffast-math`, OpenMP reductions and vectorisation, results may
  differ in the last bits between compilers, thread counts and CPUs. The
  thread count is part of the reproducibility key.
- Random draws never depend on threads or on scheduling. Give every
  independent work item its own stream keyed on (seed, purpose, item), e.g.
  `math::make_keyed_pcg32` in `thresholds_cpu.cpp` with `math::NormalSampler`, and never
  keep generator state in `thread_local` or in per-thread slots. A fixed seed
  then gives the same result for any thread count and any run order
  (`DynamicThresholdScheme::solve` and `evaluate` on the CPU are bit-identical
  across thread counts, and `NormalSampler::generate` draws the same normals
  with and without its vector code). On the GPU, `device_rng.cuh` provides
  stateless, counter-based Philox streams keyed on the seed and the work-item index:
  cuRANDDx on `sm_70`+, stock cuRAND Philox below that or with
  `LOKI_FORCE_CURAND_RNG`. The CUDA `DynamicThresholdScheme` keys every trial
  on its stage, branch and trial index, so its results are reproducible per
  seed.
- The CUDA EP search in the Fourier domain repeats bit for bit on the same
  GPU, toolchain, build and configuration, also when its tree overflows. No
  step may depend on the order in which threads run: new leaves take their
  slots from a prefix sum, and leaves that tie at a cutoff are all dropped or
  chosen by index. A tree that overflows is trimmed batch by batch, so its
  result still depends on the batch size. Nothing is bit-identical by
  contract between two GPU models, or between the CPU and a GPU. Production
  needs statistical, not bit, reproducibility: the same detections, with S/N
  within 1e-4 relative. Every other path is deterministic for a fixed seed.
- Preprocessing on the GPU is bit-identical to the CPU without a spectral
  zap. With one, the whole-series transforms run on cuFFT, so the output
  agrees with the CPU's at float level only (`docs/preprocessing.md`); the
  noise fill draws the host's numbers (`lib/detail/keyed_rng.hpp`).
- Candidate postprocessing (sorting, the per-run reduction, grouping and
  selection) is deterministic: given the same final leaves it gives the same
  product, bit for bit, in any thread count. Ties are broken by S/N, then the
  frequency derivatives (lower first, frequency first), then the narrower
  duty cycle, then the larger `nbins`, then the identity `(run << 32) | leaf`
  (`candidate_brighter`).
- An acceleration `FFAFreqSweep` in the Fourier domain merges four segments at
  once below the two levels it scores, and scores only the profiles in a
  chunk's own band (`sweep_levels`, `final_columns`; both backends walk the
  same tree and return the same hits for the same chunk). `FFA::execute`, `compute_ffa*`, the FFA
  stage of EP and every other search merge level by level, so an acceleration
  sweep and `compute_ffa*` round the parameters of a trial differently.
- The CUDA `FFAFreqSweep` merges the last FFA level(s) on chip with the
  boxcar scorer. In the time domain this is bit-identical to storing the
  levels and calling `score_and_filter_cuda_d`
  (`tests/cpp/internal/ffa_final_score_cuda_t.cpp`). In the Fourier domain the
  sweep forms phase rotations in FP32 (`fourier_phasor`: an exact `fmaf` split
  of k * shift, reduced by an exact multiple of nbins, then `sincospif`;
  within 3.3e-7 for any `nbins`, `fourier_phasor_cuda_t.cpp`) and inverts
  on chip (Bluestein's algorithm for a `nbins` with a large prime factor;
  `docs/fft.md`).
  `FFA::execute`, `compute_ffa*`, the FFA stage of EP and the EP Fourier
  shift-adds (`ep_phasor`) use the same phasor, so on the GPU every Fourier
  rotation is FP32 with no `__sincosf`. The CPU computes its phase steps in
  double and rounds them once (`fill_merge_phase_steps`, `ep_phase_steps`). The Fourier brute fold seeds its phasors from the
  double phase reduced to a cycle, re-seeded every 64 samples. The GPU FFTs
  of the search are portable block transforms; cuFFT runs only the
  whole-series preprocessing transforms (`lib/cuda/fft_long_cuda.cu`). Fourier results are at float
  level relative to the CPU reference.
- Scoring contract (`detection::ScoreMode`): `kBoxcarGlrt` (default) and
  `kDoubleBoxcarGlrt` (opt-in) define the single scoring statistic shared across
  FFA, EP, DTS, `refold`, `inject`, and `simulate` (the WLSE modes,
  `boxcar_wlse_*`, are for EP only: `docs/dts.md`). All 3D `(E, V)` scorers
  evaluate the centered-E + centered-V heteroscedastic GLRT with relative
  exposure floor `eta_floor = 0.1` over mirrored log-odds `floor`-stepped widths
  (`ducy_max` in `(0, 1]`) via canonical dual-extrema scans (`k <= nbins / 2`,
  complement `w <-> nbins - w`). Both CPU and CUDA backends implement the same
  anchored same-width double-boxcar pass with decimated partner stride at
  `nbins >= 256` and static `c2(nbins)` lookup tables
  (`lib/detection/double_boxcar.hpp`). `use_boxcar_kadane` (opt-in, only with
  `kBoxcarGlrt`) changes the score of the EP pruning levels, which the early
  harvest, the impulsive veto and the late archive read as well: both backends
  take the score defined in `lib/detection/kadane_score.hpp` on the thresholds
  of the boxcars. Seeds, final S/N and widths stay those of the boxcars, and
  FFA searches ignore it.
- Thread counts. The caller's `nthreads` is never capped from above:
  library code clamps only from below, `nthreads = std::max(nthreads, 1)`,
  before using it in `num_threads(...)`. `omp_get_max_threads()` would let
  `OMP_NUM_THREADS` or an enclosing region override an explicit request,
  and the thread count is part of the reproducibility key. Only the
  configuration and CLI entry points (`configs.cpp` FFA sweep setup,
  `applications/loki.cpp`) use `omp_get_max_threads()`, to resolve
  `nthreads <= 0` to "all threads".

## Configuration files

Configuration files are TOML, read with toml++ (header-only, fetched by CPM
in `cmake/LokiDependencies.cmake`). This is a settled choice; do not add a
second format. TOML has one specification, so the C++ reader and Python's
standard `tomllib` read a file the same way, it keeps comments, and it has
none of YAML's implicit typing (`no`, `1e3`, `1:30`). The configs are flat
(at most `[search.orbit]` deep), which is what TOML is good at.

- Every config type is a plain `*TomlConfig` struct with `load`,
  `from_string`, `write_default` and `default_toml_string`:
  `search::FFATomlConfig`, `search::EPTomlConfig` and
  `simulation::SimulateTomlConfig`. The CLI's `-g` writes the documented
  default, and a test loads it back.
- Each config type has one schema (`lib/detail/toml_schema.hpp`): a row per
  key naming its table and the member it fills, e.g.
  `field<Cfg>("search", "f_min", [](auto& c) -> auto& { return c.f_min; })`.
  The allowed keys, the reader and `to_toml_string()` all come from it, so a
  new key is one row plus its line in the documented template; a test fails
  when the template and the schema disagree. The member's type sets the TOML
  type: a real (a whole number reads as one), a non-negative integer in the
  member's range, a boolean, a string, an array; `choice` maps strings to an
  enum, `sub_table` reads `[search.orbit]`, `custom` covers the rest
  (`birdies`, the `dt` alias). Checks that span several keys stay with the
  config type. The schema readers:
  - reject an unknown table or key, naming its path, with "did you mean"
    for a near miss and a hint for a removed key, and a table written as a
    value;
  - reject a value of the wrong type instead of keeping the default. Do not
    read with toml++'s `value_or`, or skip a key when `value<T>()` comes back
    empty: toml++ converts (`1` to `true`) or drops a mismatched value
    without a word;
  - reject `nan` and `inf` by their source text (`reject_nonfinite_floats`),
    because under `-ffast-math` no check on the parsed value can catch them;
  - name the file in every error of `load()`.
- Readers check keys and types. Value ranges that a command-line flag can
  override are checked after the overrides are applied.
- Every config type has `to_toml_string()`, the inverse of `from_string`
  (unset optional settings are left out). A test round-trips every field.
- Results files record how they were produced, as root attributes written by
  `search::write_run_provenance` after the run: `config_effective` (the
  config after defaults and command-line overrides), `command_line` and
  `loki_version`. The CLI writes them for FFA and EP searches, and both
  also keep the raw config file text in `config_toml`. A spool kept by a
  failed postprocessing gets them too, and `loki publish` carries them into
  the product it writes, adding `publish_command_line`.

## Memory planning

The FFA and EP sweeps plan their chunks against `max_process_memory_gb` with
exact memory models and one shared reserve; see [memory.md](memory.md). Every
memory size in Loki is in GB of 2^30 bytes (`utils::kBytesPerGB`, as Slurm's
`--mem`). An
allocation that grows with the problem must be in a planned workspace or
bounded by a term the planner adds; kernels do not allocate tables sized by
the plan.
Both sweeps have a CPU engine and a CUDA engine. On CUDA,
`max_process_memory_gb` is a device-memory limit: the plan follows it alone, and
a sweep whose plan does not fit in the free device memory throws
(`FFARegionPlanner(cfg, Exec)` and `EPRegionPlanner` with a GPU `Exec`; the
CLI's `--dry-run` plans the same way). `EPFreqSweep` on CUDA prunes the runs
of a chunk one at a time and supports `rfi_config` (pulsar mask, early
harvest and impulsive veto).

## Checks

All rule checks are scripted:

```bash
scripts/check_architecture.sh             # CXX=<compiler> to choose the compiler
SKIP_COMPILE=1 scripts/check_architecture.sh   # skip the header compile
```

The script checks that:

- public headers carry no GPU code and no backend macro;
- repository includes are `"loki/..."` or `"lib/..."` (or same-directory);
- `"lib/..."` never appears in `include/`, `src/`, `applications/` or
  `tests/cpp/api/`;
- `LOKI_ENABLE_*` appears only where rule 4 allows it, and a file in
  `lib/<domain>/` tests `LOKI_ENABLE_GPU` only, with `dispatch.hpp` included;
- files in `lib/<domain>/` include no `lib/cpu/` or `lib/cuda/` header (but
  `boxcar_kernels.hpp` in `score.cpp`, for the CPU-only free functions);
- public headers open only the namespaces rule 7 allows, and no inline,
  nested or anonymous one;
- `lib/`, `src/` and `include/` gain no use of `isfinite`, `isnan`, `isinf`,
  `infinity()` or `std::bit_cast` beyond the reviewed ones in
  `scripts/fast_math_allowlist.txt` ("Numerics"; `FAST_MATH_REPORT=1` prints
  the current uses);
- every public header compiles on its own.

A new rule should come with a new check in the script.

## Portability

The toolchain floor is C++20 with GCC 11, Clang 17 and CUDA 12.2
(`CMakeLists.txt` rejects anything older). It lets loki build with the
system compiler of Debian 12, Ubuntu 22.04 and RHEL 9. CI builds with the
oldest host compilers `CMakeLists.txt` accepts (GCC 11, Clang 17). CUDA 12.2
builds are checked on the cluster machines. Code that newer compilers accept
can still fail there:

- Format with `fmt::format` (and `<fmt/format.h>`), never `std::format`:
  libstdc++ < 13 has no `<format>`. `check_architecture.sh` rejects
  `std::format` and `#include <format>`. A plain `{}` floating-point field
  follows fmt's notation (`0.0001`, not `1e-04`).
- Thrust and CUB in CUDA < 12.6 do not take `cuda::std::span` iterators. Pass
  `span.data()` and `span.data() + n`.
- In a file nvcc compiles, range-for over a braced list
  (`for (auto [a, b] : {std::pair{...}, ...})`) fails in nvcc < 12.6. Name
  the list (a `constexpr std::array`).
- In a template that nvcc compiles, name the type of a designated initializer
  passed to a function (`v.push_back(Ref{.score = s})`). nvcc 12.2 drops the
  member names of `v.push_back({.score = s})`.
- Keep host-only template code (pocketfft, large `std::` algorithms on
  `double`) out of the files nvcc compiles. nvcc 12.2 hits an internal
  compiler error on some of it; a CPU test goes in its own `*_t.cpp`, not in
  the `*_cuda_t.cpp` file.

- Never call `error_check::*` (or anything else with a `std::source_location`
  default argument) directly inside an OpenMP region. GCC < 14 then asks for
  hidden `source_location` statics in the data clauses, and an exception
  cannot leave a region anyway. Validate before the region, or design the
  loop so the invariant holds by construction. A check inside a called
  function is fine.
- OpenMP regions in free functions use `default(none)` and list what they
  use: `firstprivate` for read-only scalars, pointers and spans, `shared` for
  containers and objects; `constexpr` constants need no listing
  (clang-tidy `openmp-use-default-none`).
- Regions in member functions omit the `default` clause. Data-sharing
  clauses cannot name class members, so `default(none)` would force a local
  copy of every member. They carry
  `// NOLINTNEXTLINE(openmp-use-default-none): clauses cannot name members`.
  Keep such regions small; work that needs many members belongs in a member
  helper called from the loop.
- A lambda must not capture a structured binding (Clang 18 with OpenMP
  rejects it). Bind a named variable first.
- Vector code lives in `lib/cpu/`. The two exceptions run on the host for both
  backends: the normal draws (`detail/math.cpp`) and the genealogy passes of
  the threshold descent (`detection/descent_samples.cpp`).
- Code under `#if defined(__AVX2__)` / `__AVX512F__` is not compiled on
  arm64. Do not add `const` to a variable that such a branch writes, and do
  not trust a local arm64 build for those branches.
- Include xsimd only through `lib/cpu/xsimd.hpp`; `check_architecture.sh`
  rejects `#include <xsimd/`. Under `-ffast-math`, xsimd opens a
  `#pragma GCC push_options` region that GCC 16 never closes, and GCC then
  stops inlining across the include. The wrapper closes the region.

## Static analysis

`.clang-tidy` (root) and `tests/.clang-tidy` (inherits it, relaxes a few
test-only checks) define the checks; each file lists why a check is off.

```bash
run-clang-tidy -p build-ci-tidy "$PWD/(lib|src|tests|applications)/"
```

- A suppression names its check and gives a reason, on its own line:
  `// NOLINTNEXTLINE(<check>): <reason>`. `.clang-format` never reflows
  NOLINT comments (`CommentPragmas`).
