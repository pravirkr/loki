# FFTs in loki

This page covers where loki transforms profiles between the time and Fourier
domains, which code does each transform, and how the fused inverse FFTs of the
FFA sweeps work. Read it before changing `lib/cpu/fft_cpu.cpp`,
`lib/cpu/lane_fft*`, `lib/cuda/fft_cuda.cu`, `lib/cuda/fft_long_cuda.cu`,
`lib/cuda/ffa_mixed_fft.cuh`, `lib/cuda/ffa_portable_fft.cuh` or
`lib/cuda/ffa_score_fourier_*`.

## Conventions

- A Fourier fold stores `nbins_f = nbins / 2 + 1` harmonics per profile for
  each of `e` (signal) and `v` (variance). A profile's row is `2 * nbins_f`
  complex values: `e` first, then `v`.
- On the GPU, inverse transforms are unnormalized C2R and the `1 / nbins` is
  applied later: the scorers take it as `fold_scale`. The host C2R
  (`CpuFFT::irfft_batch`, the lane FFT) is normalised.
- C2R treats the input as Hermitian, so the imaginary parts of the DC
  harmonic and (for even `nbins`) the Nyquist harmonic are ignored. The GPU
  transforms zero those parts explicitly; the host ones read only the real
  parts.
- `nbins` is any integer `>= 2`. Nothing in loki requires a power of two. The
  FFT code must keep it that way.
- Fourier shifts rotate harmonic `k` by `exp(-2 pi i k shift / nbins)`. The
  CPU computes the per-coordinate (per-leaf) step in double and rounds it
  once (`fill_merge_phase_steps`, `ep_phase_steps`); the GPU uses
  `fourier_phasor` (`ffa_score_device.cuh`): an exact `fmaf` split of
  `k * shift`, an exact reduction modulo `nbins`, then `sincospif`, within
  3.3e-7 for any `nbins` (`tests/cpp/internal/fourier_phasor_cuda_t.cpp`).
  Every GPU Fourier merge and EP shift-add uses it.

## Who does which transform

| Where | Library | Notes |
| --- | --- | --- |
| CPU, batched rows up to 1024 points | lane FFT (`lib/cpu/lane_fft.hpp`) | FFA lossy brute fold (R2C), `FFA::execute` and the fused final level (C2R), EP pruning (C2R, fused with the scorer), `CpuFFT` for these lengths. |
| CPU, longer rows (`lib/cpu/fft_cpu.cpp`) | pocketfft | Preprocessing's whole-series transforms; `CpuFFT` for lengths above 1024. |
| GPU, batched (`lib/cuda/fft_cuda.cu`) | `PortableFFT` (`GpuFFTManager`), cuFFT for long rows | Lossy brute fold (R2C), `FFA::execute` and final levels too long for shared memory (C2R). |
| GPU, fused FFA Fourier scorer and parent bound, fused EP step | `mixed_inverse` (`ffa_mixed_fft.cuh`) | On chip, inside the kernels. |
| GPU, whole series (`lib/cuda/fft_long_cuda.cu`) | cuFFT (`LongRealFFT`) | Preprocessing's whole-series transforms on a CUDA `Exec`. |

The search kernels use no vendor FFT library: their transforms are short and
fuse into device code. cuFFT is used for whole-series transforms and for
profiles of more bins than a block holds; see below.
pocketfft (C++ branch, header-only, BSD-3-Clause) is pinned in
`cmake/LokiDependencies.cmake` and included by `lib/cpu/fft_cpu.cpp` only;
the C++ tests also use it as their reference.

### Whole-series transforms (cuFFT)

Preprocessing transforms the whole series (up to 2^27 samples and more) a
few times per run, called from the host. That is cuFFT's use case, and
nothing there needs to fuse into a kernel. `math::LongRealFFT`
(`lib/cuda/fft_long_cuda.cuh`) plans one R2C and one C2R of length `n` (any
`n >= 2`, 64-bit sizes) on one device and stream:

- Both plans share one work area that the object allocates, so the caller
  can count it (`LongRealFFT::workspace_bytes(n)` gives it without planning).
- C2R is scaled by `1 / n` afterwards, matching the host convention.
- Out-of-place R2C leaves its input unchanged; C2R overwrites its input.
- Results are deterministic on one GPU and toolkit, but differ from
  pocketfft at float level.

`lib/cuda/fft_long_cuda.cu` is the only file that includes `<cufft.h>`
(`scripts/check_architecture.sh` enforces it). loki links the shared
`libcufft`, so a CUDA build needs it at run time besides the driver's
`libcuda` (the CUDA runtime itself is linked statically). A HIP build would
use hipFFT in that one file.

### Host transforms

`math::CpuFFT` (`lib/utils/fft_impl.hpp`) is the host FFT behind
`math::FFTManager` on a CPU `Exec`. Its transforms never modify their input,
and its tables are immutable and cached per length for the process, so one
manager can serve several threads. `prepare_plans` builds the tables ahead of
use; `prepare_exact_plans` only registers the lengths.

The **lane FFT** (`lane_fft::EVTransform`) transforms 16 profiles at a time,
one per SIMD lane: the data are laid out `[point][16]`, so every butterfly is
a vertical SIMD operation with no shuffles.

- A profile's `e` and `v` rows ride in one complex transform, `z = e + iv`.
  The inverse packs the two half spectra into the full Hermitian spectrum of
  `z`, scaled by `1 / n`; the result holds `e` in its real part and `v` in its
  imaginary part. The forward transform unpacks
  `E = (Z[k] + conj Z[n-k]) / 2`, `V = (Z[k] - conj Z[n-k]) / 2i`. For a
  generic batch, rows pair up as `(2p, 2p + 1)` and an odd last row is paired
  with zeros, so a row's rounding depends on its partner row (float level).
- Any `n >= 2`: a mixed-radix Stockham FFT, and Bluestein's algorithm for
  lengths with a prime factor above 13, on a convolution of the smallest
  `2^a 3^b 5^c >= 2n - 1` points. The power-of-two part of the length takes
  the fewest stages of radix at most 8 (radix-8 and radix-4 butterflies are
  radix-2 splits down to the radix-4 kernel; radix 16 spills registers),
  then the odd radices 3, 5, 7, 11 and 13 (one generic kernel that pairs
  `x[j]` with `x[R - j]`). Twiddles, chirps and the Bluestein kernel are
  computed in double.
  Of an inverse, harmonic 0 (the means) stays out of Bluestein's algorithm and
  is added at the end: `v` is mostly mean, and its rounding moved S/N by up to
  5e-5 (relative) at 23 bins and 2e-5 at 365, against 2e-6 and below now.
- Every point is one 64-byte line per buffer, so a sub-transform of the
  first stage (every radix-th line) is closed under the later stages: for
  power-of-two lengths 256 to 1024 they run sub-transform by sub-transform,
  in L1 (`depth_first`). Same arithmetic as stage by stage.
- Rows are moved into the lane layout with 16 x 16 AVX-512 transposes (8 x 8
  AVX2 ones for the rest and elsewhere; xsimd off x86).
- **Fused with the scorer.** In the CPU FFA's fused Fourier final level
  (`run_final_scored`, `lib/cpu/ffa_cpu.cpp`), each tile of 16 final profiles
  is inverted and scored straight from the lane layout
  (`BoxcarScorer3D::score_lanes`): no transposes back, no stored fold. The
  stored path (`FFA::execute`) uses the same transform, so the fused scores
  equal a scan of the stored fold bit for bit
  (`tests/cpp/api/ffa_fused_t.cpp`).
- **Fused EP pruning step (CPU).** The CPU prune functors
  (`PruneDPFuncts::shift_add_score`, `lib/cpu/dynamic_cpu.cpp`) work in
  tiles of 16 leaves: shift-add into an L1 tile, `EVTransform::inverse`, the
  maximum over widths straight from the lane layout
  (`BoxcarScorer3D::score_lanes_max`), and only passing folds are copied out,
  into the free world-tree slots when the whole batch fits. Seeds and ascend
  score the same way, so EP keeps no batch-sized real-fold scratch and needs
  no `CpuFFT`. Every profile is transformed and scored in its own lane, so
  the fused step equals the unfused chain (`shift_add`, then
  `score_and_filter`) bit for bit for any cut into tiles
  (`tests/cpp/internal/ep_score_cpu_t.cpp`).
- **Accuracy:** within `2e-7` (relative to the row's largest value) of a
  double DFT for every `n` from 2 to 256, both directions
  (`tests/cpp/internal/lane_fft_t.cpp`).
- **Speed** (Xeon Gold 6348H, one thread): inverse incl. transposes, ns per
  profile at n = 64 / 128 / 256 / 512 / 1024: 33 / 95 / 237 / 512 / 1257.
  Fused with scoring it was 1.7-3.8x faster than the FFTW C2R plus row scorer
  it replaced (2.5-13x for Bluestein lengths).

pocketfft does the long transforms, as fast as FFTW's estimate-mode plan
plus execution or faster (2^25 samples: 1.2 s against 1.7 s).

### Batched GPU transforms

`GpuFFTManager` transforms each row with one block-level `PortableFFT`, so
a row's output does not depend on the batch size or on the other rows, and
inputs are left unchanged. There are no plans. The only state is a
Bluestein table per length that needs one, built by `prepare_plans` (the
sweeps call it for their chunk sizes) or on first use. `math::FFTManager`
on a GPU `Exec` wraps one.

- **Even lengths** (`n >= 4`) use real packing: the row is the complex
  sequence `z[m] = x[2m] + i x[2m+1]` of length `h = n / 2`, transformed at
  length `h`, with a twiddle pass `X[k] = E[k] + w^k O[k]` (R2C) or its
  inverse before the transform (C2R). Odd lengths are transformed as complex
  rows of length `n`.
- The complex length is transformed directly when it is a power of two
  `>= 32`, and with Bluestein's algorithm otherwise (the table of
  `ffa_fourier_bluestein_table`).
- **Lengths:** any. Complex lengths up to `kGpuFFTMaxChipN = 2048` (even rows
  up to 4096, odd ones up to 2048) run on chip: Bluestein then needs
  `M <= 4096` points, 32 KiB of shared memory per block, which every supported
  architecture has. Longer rows go through cuFFT in batches of a fixed size
  (`RowsRealFFT`, `lib/cuda/fft_long_cuda.cuh`: a buffer of 8 MiB and the
  plans' work area), with the same conventions.
- **Speed:** memory-bound, on par with cuFFT (L40S, W2L sweep R2C: 52.4
  against 52.8 ms).
- **Accuracy:** float level against the host FFT for every length tested,
  2 to 5000 (`tests/cpp/internal/fft_cuda_t.cpp`).

## Fused Fourier final level (CUDA FFA sweep)

`FFAFreqSweep` on CUDA never stores the final fold (see `docs/memory.md`).
The kernel `kernel_final_score_c2c` (`ffa_score_fourier_impl.cuh`) does four
steps:

1. merges the last one or two complex FFA levels from their parents in global
   memory;
2. inverts each final profile on chip;
3. writes the real `e` and `v` rows to shared memory;
4. scores them with the same boxcar scorers as the time-domain path
   (`ffa_score_device.cuh`), after a lossless first pass that drops the
   profiles without a window at the threshold (`kadane_gate_device.cuh`).

In acceleration and jerk searches a final profile whose two parents rule out a
window at the threshold is not even merged: `FFAParentBound`
(`ffa_parent_bound_cuda.cuh`) lists the others for the kernel. The output is
the same bit for bit (`docs/performance.md`, "Scoring with fewer
evaluations").

The host entry points are in `ffa_score_fourier_{,computed_,freq_}cuda.cu`:
one translation unit per coordinate source, so the template instantiations
compile in parallel.

### One complex transform for e and v

`e` and `v` are real, so their spectra are Hermitian. The kernel extends both
half spectra to all `N` harmonics, dropping the imaginary parts of DC and
Nyquist. It then forms `X_e + i X_v` and runs one complex inverse DFT. The
result is `z = e + i v`, so a single transform yields both rows. The inverse
uses the forward FFT: `IDFT(x) = conj(FFT(conj(x)))`.

### The transform (`ffa_mixed_fft.cuh`)

One kernel takes every length: `make_mixed_fft(nbins)` gives the plan on the
host, `ffa_fourier_fft_table(nbins)` its table, and both are run-time arguments.
The parent bound (`ffa_parent_bound_cuda.cu`) uses the same plan and table.

- A length `m = r0 r1 r2` with radices from 2 to 16 is transformed directly,
  in one to three passes. That covers the powers of two and most lengths
  without a prime factor above 13 (`nbins <= 16`: one pass; 48, 72, 81, 108,
  121, 128, 256: two; 162, 243, 512, 1000, 1024: three).
- Other lengths (365, 410, 547, 820) use Bluestein's algorithm. Since
  `k n = (k^2 + n^2 - (n - k)^2) / 2`:

  ```python

  x[n] = c[n] * sum_k (X[k] c[k]) conj(c[n - k]),   c[j] = exp(i pi j^2 / N)
  ```

  This is a circular convolution, exact when its length `m >= 2N - 1`. `m` is
  a length with a direct transform, not a power of two (735 for 365 bins). The
  chirp phase comes from `j^2 mod 2N` in integers.
- The data are the array `[r0][r1][r2]` in shared memory, with odd pitches: an
  even one would send the lanes of a warp to the same banks. A pass runs DFTs
  along one axis, in place, and multiplies by twiddles from the table (exact
  roots, each rounded once). The last pass gives natural order.
- Bluestein's algorithm never reorders its data: the kernel's transform is
  stored in the order of the passes, the last pass down, the product and the
  first pass up are one pass, and the way up runs the passes backwards.
- The plan takes the fewest passes, then the fewest points per transform that a
  block finishes at once.
- **Table:** `m` roots; for Bluestein also the chirp and the transform of its
  kernel (at most about 10000 complex values). The workspace
  (`FFAWorkspaceCUDA::fft_table`) keeps one per `nbins`, uploaded before the
  pipeline starts. The kernels read it through the L1 cache.
- **Many bins:** blocks have 128 threads, or 256 where the last pass has more
  butterflies than that. This covers every `nbins` up to 2048 and, without
  Bluestein's algorithm, some up to 4096 (4096 itself). For other lengths
  batches of final profiles are merged into the free fold buffer, transformed
  by `GpuFFTManager` and scored there (`ffa_score_through_rows`), like
  time-domain profiles whose rows exceed 48 KiB.

**Accuracy.** Relative to a DFT in double, the L2 error of `e` is about 1e-7
for a direct transform and 2e-7 with Bluestein. In a search `v` is far above `e`
(per bin, 1e6 times its variance), and rounding of `v` reaches `e` in their
common transform. A direct transform keeps a constant `v` out exactly.
Bluestein's algorithm would leak about 1e-7 of it, 1e-5 to 2e-5 in S/N, so the
means of `e` and `v` stay out of the transform and are added at the end.

**The margin of the parent bound** is `16 u` per radix-2 step, relative to the L2
norm (`u = 2^-24`), with `log2(m)` steps, or `2 log2(m) + 7` for Bluestein's
algorithm. It covers the first-order worst case of every length. The
roundings that each input meets, weighted with the coefficients, give the norm
of the error of a DFT of prime length: 1, 6.7, 11.4, 15.8, 25.2 and `30.1 u` for
2, 3, 5, 7, 11 and 13. Each prime factor adds a rotation (`4 u`), and
Bluestein's kernel amplifies the error of the first transform by at most 2.2.
The largest sum is 58 % of the margin for a direct transform and stays below it
for Bluestein's algorithm. The largest measured error over all lengths is `0.53 u`
per step.

### Kernel shape and occupancy

- A block has `T` = 128 threads (256 for lengths that do not fit 128) and takes
  `fit` profiles: as many as their last passes have butterflies for its threads,
  `T r / m` for a last radix `r`. Then every
  thread holds its butterfly in registers and the rows replace the transforms
  in place, so a block needs one buffer of about `8 nbins` bytes per profile.
- Steps: load the coordinates, merge the harmonics straight into the transforms
  (each profile has `T / fit` lanes), transform, first pass over all
  profiles, then the boxcars for the profiles that are left, a warp each. A
  block without any returns before that.
- The butterflies of all transforms of a block are numbered through, so the
  threads are shared evenly for any length.
- These kernels are latency bound: the number of blocks on a device decides,
  and registers limit it as much as shared memory. A value that only one side of
  a branch defines stays live from the start of the kernel (255 registers
  instead of 96, three times slower), so idle threads repeat a butterfly
  instead of skipping it. The boxcars take four widths at a time for the same
  reason.
- Every kernel has a configuration within the 48 KiB per-block limit of
  pre-Volta GPUs. Above 1024 bins the finer grid of the parent bound needs more
  and is left out where the device does not allow it.
  `cuda_utils::set_kernel_dynamic_smem` fails with a clear message if a
  future configuration does not fit the device.

## Fused pruning step (CUDA EP)

The EP prunes in batches of branched leaves. One kernel per batch does the
shift-add, (for Fourier folds) the inverse FFT, and the scoring:
`kernel_ep_shift_add_score_c2c` (`ep_score_fourier_cuda.cu`) for complex
folds, `kernel_ep_shift_add_score_time` (`ep_score_time_cuda.cu`) for
time-domain folds. Their block bookkeeping is shared
(`ep_score_device.cuh`). Per leaf they:

1. add the parent fold (world tree) and the FFA segment fold shifted by the
   leaf's phase. Fourier folds are rotated harmonic by harmonic with
   `fourier_phasor` (`ep_shift_add_harmonic`, `ep_fourier_device.cuh`, which
   `kernel_shift_add_linear_complex` and the ascend kernel also use). Time-domain folds use the
   whole-bin shift of `kernel_shift_add_linear`. Either way the merged
   folds are bit-identical to the unfused path;
2. (Fourier) invert `X_e + i X_v` on chip with the transform of the FFA
   kernels (see [The transform](#the-transform-ffa_mixed_fftcuh)); the plan
   and the table are run-time arguments, one kernel takes every length. The
   means of `e` and `v` stay out of the transform and are added to the rows:
   the mean of `v` is some 1e6 times the profile of `e`, and its rounding
   would end up in `e`;
3. score the profile with the same scorers and the same regime rule as
   `snr_boxcar_3d_max_cuda_d` (the maximum over the widths), and
   compare it with the threshold. Any number of widths is supported: the
   width constants live in dynamic shared memory, and after one prefix sum
   the widths are scored in register groups of `kEPWidthGroup` = 8 in the
   time domain and 4 in the Fourier kernel, where fewer registers let more
   blocks run at once (the maximum is order-free).
   With `use_boxcar_kadane` the Kadane scorer (`kadane_glrt_device.cuh`)
   replaces the boxcar: see below;
4. count the passing leaves and the min/max score of the valid ones
   (block atomics; the min/max use an order-preserving key, so they are
   exact).

The Fourier kernel has blocks of 128 threads and takes as many leaves per
block as transforms fit its shared memory, at most 32. A small batch is spread
over more blocks with fewer leaves, from the number of blocks the device says
it can hold. The time-domain kernel has 128 threads; it
forms the e and v rows of 32 leaves (thread scorer) or of up to 16 leaves
in 12 KiB (warp scorer) in shared memory.

**Kadane scorer.** With `use_boxcar_kadane` the pruning levels take the score
of `lib/detection/kadane_score.hpp` (`ep_score_kadane_rows`,
`ep_score_device.cuh`): the best window of four scans per leaf, eight when
`ducy_max` is above one half. The host makes the scans for the threshold of
each level (`make_kadane_plan`, passed by value in `EPScoreArgs::kadane`).

- A block keeps the e rows of its leaves, then their v rows, unnormalized. It
  holds 32 leaves up to 64 bins and a power of two that fits the row budget
  above.
- All threads scan: one lane per scan and leaf up to 64 bins
  (`kadane_scan`), 2 to 32 lanes per scan above (`kadane_scan_runs`), which
  find the same window.
- The scans use the variance of every bin, the width limit and the exposure
  floors of the boxcars, and give no winning widths. Seeds and ascend always
  use the boxcars.

**Direct writes.** When even an all-passing batch fits the tree's free
slots (`add_batch_scattered`'s fast path), the kernel also writes the
survivors into the tree. Every valid leaf is resolved and transformed
first (one kernel), and the survivors are ranked in leaf order (a decoupled
look-back over ticketed tiles), the order of the `DeviceSelect::Flagged`
compaction it replaces. Each survivor's leaf, merged fold (merged again
from the L2-resident rows) and score go to slot `write_head + rank`. Other
batches use the staged path (the folds in `branched_folds_d`, then
`add_batch_scattered`, which may raise the threshold and trim the tree).

**Pipelining.** A direct-mode batch only enqueues work. Its count and min/max
are collected after the next batch's branch is enqueued, so the stream sync
the branch needs for its count also covers the fused kernel.

**Seeds and ascend (Fourier).** The seed scores and the ascend scores (the
final S/N in the result file) come from the same kernel in rows mode
(`ep_score_rows_fourier_cuda`): each row is inverted and scored as it is,
with no FFA term, mask or statistics.

**When it applies.** Always: the CUDA EP search scores every batch, the seeds
and the ascend with these kernels, for time and Fourier folds up to 1024 bins
(`kEPCudaFusedMaxNbins{Time,Fourier}` in `ep_memory.hpp`), the largest bin
count EP accepts. The CUDA pruning therefore has no irfft scratch.

**Numerics.** The fused and unfused paths merge identical folds, so the tree
contents and survivor order do not depend on which one ran. Time-domain
boxcar scores are bit-identical between them. Fourier scores agree to
about 1e-6 in S/N. A fractional shift makes the Nyquist harmonic's imaginary
part nonzero; the on-chip C2R always drops it, as `numpy.fft.irfft` does, so
the result does not depend on the batch size. Against the CPU, matched EP
Fourier scores agree within about 1e-5 (2^25 jerk benchmark). FFA scores drift
further apart with very many bins: by up to 2.3e-5 at 8192.

## PortableFFT

`PortableFFT<M, E, F>` is a forward, natural-order, power-of-two complex FFT
for one block. Its interface follows the cuFFTDx block-FFT model:

- It runs `F` transforms per block. Transform `threadIdx.y` uses `stride =
  M / E` threads, and thread `threadIdx.x` holds elements `threadIdx.x + i *
  stride` (`i < E`) on input and output.
- `execute(v, smem)` transforms the thread's `E` values in place. It uses
  `shared_memory_size` bytes of `smem`.
- Every thread of the block must call `execute`, even threads whose
  transform is inactive.

The algorithm is a Stockham FFT with register radix-E passes.

- The input layout is exactly the read pattern of a first radix-E pass. That
  pass needs no twiddles, so it runs in registers, followed by one write to
  shared memory.
- Each later pass reads `R` elements, synchronizes, applies twiddles, runs a
  radix-R DFT in registers and writes back in place. `R = E`, except the last
  pass may be shorter when `M` is not a power of `E`. `M = 2048` with
  `E = 16` takes passes 16, 16 and 8, with three exchanges through shared
  memory.
- The register DFTs (`pfft_dft<R>`, R up to 16) are unrolled radix-2
  butterflies with constant twiddles.
- Pass twiddles: `sincospif(-2 k / (Ns R))` of the exact fraction, raised to
  powers `r < R` by recurrence. No tables are needed, and the arithmetic is
  FP32.
- It serves the batched transforms. The fused FFA and EP kernels used it
  before `ffa_mixed_fft.cuh`.

## Why not cuFFTDx, or cuFFT callbacks

- **cuFFT** is a host library. It cannot run inside a kernel, so it cannot be
  fused with the merge and the scorer. (It does run preprocessing's whole-series
  transforms and, in batches, the profiles too long for the kernels
  (`RowsRealFFT`), where nothing needs to fuse.)
  - Load callbacks could fold the last merge into the transform. Scoring
    needs whole profiles, though, so the time series would still be written
    out and read back.
  - Legacy callbacks need static cuFFT and are deprecated. LTO callbacks need
    nvJitLink.
- **cuFFTDx** (MathDX) was the first implementation and was dropped.
  - It requires sm_70+, and loki supports sm_50+.
  - Its sizes are compile-time, so arbitrary `nbins` still needed Bluestein
    on top.
  - It is built for a single `SM<>`, so a fat binary had to guard its device
    code per architecture and fall back elsewhere.
  - Measured on an L40S, it was only 3% (power of two) to 7% (Bluestein)
    faster on the fused kernels. Dropping it costs about 2-7% of wall time on
    Fourier accel sweeps.
- MathDX is still used for cuRANDDx (EP device RNG, sm_70+).

## Portability

- **CUDA requirements:** the fused path needs only CUDA intrinsics that exist
  on sm_50: `__syncthreads`, `__syncwarp`, `__shfl_sync`, `sincospif`,
  `atomicAdd` and opt-in shared memory below 48 KiB. CUDA 13 removed sm_50 to
  sm_72, so pre-Volta builds need a CUDA 12 toolkit.
- **Testing on a newer GPU:** build with
  `-DLOKI_CUDA_ARCHITECTURES=60` (or `50`). The binary carries compute_60
  PTX, which a newer GPU JIT-compiles. The first run is slow; set
  `CUDA_CACHE_MAXSIZE` to keep the JIT cache.
- **HIP:** `PortableFFT` needs no vendor FFT library, so it carries over.
  `sincospif`, `__syncthreads` and the register DFTs exist in HIP as they
  are. Two things need care:
  - the warp-barrier assumption: a transform of 32 threads or fewer lies in
    one 32-lane warp. That also holds in a 64-lane wavefront, but needs a
    wavefront barrier or `__syncthreads`;
  - the scorers' 32-lane shuffles and masks (`ffa_score_device.cuh`).

## Tests and benchmarks

- `tests/cpp/internal/ffa_final_score_cuda_t.cpp`:
  - the fused Fourier scorer against the unfused merge kernels, the batched
    C2R (`irfft_batch_cuda`) and `score_and_filter_cuda_d`, at a tolerance
    of 1e-5;
  - power-of-two and other `nbins`;
  - depth 1 and 2, freq-only and accel;
  - a sweep over every `nbins` from 2 to 1024, and a few lengths above.
- `tests/cpp/internal/ffa_mixed_fft_cuda_t.cpp`: the transform of the fused
  kernels against a DFT in double.
- `tests/cpp/internal/ep_score_cuda_t.cpp`: the fused EP step against the
  unfused chain (shift-add, batched C2R, `snr_boxcar_3d_max_cuda_d`):
  - Fourier: every `nbins` from 2 to 1024; both scorer regimes; more than
    32 widths;
  - time domain: bit for bit;
  - row scoring (seeds, ascend) against the batched C2R +
    `snr_boxcar_3d_max_cuda_d`.

  It checks the merged folds bit for bit, the S/N within 1e-5, the masks,
  counts and min/max, and, in direct mode, the survivors' slots, leaves,
  folds and scores. Its spectra keep DC and Nyquist real, where every C2R
  is well defined.
- Validate a change end to end with an injection study at 2^25, not only
  2^23. Chunk widths change the search grid (`docs/memory.md`).

Measured on an L40S (`nthreads = 1`, 10 GB budget, wall time, 2^25
samples, accel search, Fourier folds). The previous release ran these
unfused (cuFFT inverse plus a separate scorer), and every other stage of the
sweep was also slower then. The fused kernels have since moved from PortableFFT
to `ffa_mixed_fft.cuh`, which is faster. A cuFFTDx version of the fused kernel was 2-7%
faster than PortableFFT.

| `nbins` | Previous release | Fused, PortableFFT |
| --- | --- | --- |
| 64-1024 (power of two, direct) | 60.0 s | 9.4 s |
| 50-800 (Bluestein) | 29.4 s | 8.5 s |
