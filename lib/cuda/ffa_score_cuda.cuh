#pragma once

/**
 * @file ffa_score_cuda.cuh
 * @brief The last FFA merge level fused with the boxcar scorer (CUDA only).
 *
 * The frequency sweep only needs the scores of the final fold, so the final
 * level is merged into shared memory and scored there; the final fold is
 * never written to global memory. The merge arithmetic matches
 * kernel_ffa_iter / kernel_ffa_freq_iter, and the scoring arithmetic matches
 * score_and_filter_cuda_d (thread kernel for nbins <= 64 with at least 2^16
 * profiles, warp kernel otherwise), so the scores are bit-identical to the
 * unfused path. Passing (profile, width) pairs are compacted with an atomic
 * slot claim, as in score_and_filter_cuda_d.
 */

#include <algorithm>
#include <cstdint>
#include <vector>

#include <cuda_runtime.h>
#include <thrust/device_vector.h>

#include "loki/common/types.hpp"
#include "loki/detection/score.hpp"

#include "lib/cuda/coord_cuda.cuh"
#include "lib/cuda/ffa_level_window.cuh"
#include "lib/cuda/ffa_mixed_fft.cuh"
#include "lib/cuda/taylor_ffa_cuda.cuh"
#include "lib/cuda/types_cuda.cuh"
#include "lib/detail/error_check.hpp"

namespace loki::math {
class GpuFFTManager;
} // namespace loki::math

namespace loki::core {

struct FFAFinalScoreArgs {
    const uint32_t* widths{nullptr};
    uint32_t nwidths{0};
    // With widths a part of those of the search (a launch takes up to 64): the
    // index of the first and their number in the search (0: nwidths).
    uint32_t width_first{0};
    uint32_t width_stride{0};
    // Lossless first pass (kadane_gate_device.cuh) in front of the boxcar
    // scorer: the same output, faster where few profiles pass. Not used for
    // the double boxcar and for thresholds below 1.
    bool first_pass{false};
    // Largest entry of widths, for the first pass; 0: unknown (it then
    // assumes nbins - 1, which is safe but rejects fewer profiles).
    uint32_t wmax{0};
    float threshold{0.0F};
    // Multiplies every e and v value before scoring (deferred IRFFT 1/nbins).
    float fold_scale{1.0F};
    float* scores{nullptr};
    uint32_t* indices{nullptr};
    uint32_t* counter{nullptr};
    // Slots in scores / indices. The counter still counts every passing
    // pair, so a count above capacity tells the caller to score again in
    // smaller profile ranges.
    uint32_t capacity{UINT32_MAX};
    // Final-level profiles [profile_begin, profile_end) to score (clamped
    // to the level size). Indices are always global.
    uint32_t profile_begin{0};
    uint32_t profile_end{UINT32_MAX};
    // Traversal order of the final level for an (accel, freq) grid of
    // grid_rows x grid_cols coordinates (row-major): tile_rows consecutive
    // accel rows are visited together, freq-major within a tile, so final
    // coordinates that share ancestors run together and their source rows
    // stay in L2. grid_rows = 1 (or tile_rows <= 1) only adds col_first. The
    // emitted indices are the true coordinates either way.
    uint32_t grid_rows{1};
    uint32_t grid_cols{0};
    uint32_t tile_rows{1};
    // With a grid of which only grid_cols columns are scored: the first of
    // them and the columns of the whole grid (0: grid_cols).
    uint32_t col_first{0};
    uint32_t col_stride{0};
    // Rows of the source level that are stored (without `first`: all).
    FFALevelWindow source{};
    // Fourier scorers: ffa_fourier_fft_table(nbins) on the device.
    const ComplexTypeCUDA* fft_table{nullptr};
    detection::ScoreMode score_mode{detection::ScoreMode::kBoxcarGlrt};
    float double_c2{0.0F};
    // Final profiles to score (FFAParentBound), or null for all of them in
    // traversal order; the profile range counts entries of this list.
    const uint32_t* survivors{nullptr};
    // Device memory for profiles of more bins than fit in shared memory (at
    // least one: its rows, for Fourier folds also their spectra), and the
    // transforms for those.
    void* scratch{nullptr};
    SizeType scratch_bytes{0};
    math::GpuFFTManager* fft{nullptr};
};

/// Number of score indices: those of the whole grid, not only of the columns
/// that are scored. Hits hold them in 32 bits.
[[nodiscard]] inline SizeType final_score_indices(SizeType ncoords,
                                                  const FFAFinalScoreArgs& a) {
    const SizeType cols    = a.col_stride != 0 ? a.col_stride : a.grid_cols;
    const SizeType nwidths = a.width_stride != 0 ? a.width_stride : a.nwidths;
    return std::max(ncoords, a.grid_rows * cols) * nwidths;
}

/// Whether the rows of a time-domain profile of @p nbins fit in the shared
/// memory of a block of the fused scorer.
[[nodiscard]] bool ffa_final_score_time_on_chip(SizeType nbins) noexcept;

/// Scores rows [nprofiles][e, v][nbins] in device memory, which it
/// overwrites: the final profiles from position @p begin on.
void ffa_score_rows_cuda(float* rows,
                         SizeType begin,
                         SizeType nprofiles,
                         SizeType nbins,
                         const FFAFinalScoreArgs& args,
                         cudaStream_t stream);

/**
 * @brief The final profiles up to @p end that do not fit in shared memory:
 * @p fill(begin, count, rows) writes the rows of as many as args.scratch
 * holds with @p profile_bytes each, then they are scored.
 */
template <class Fill>
void ffa_score_through_rows(SizeType end,
                            SizeType nbins,
                            SizeType profile_bytes,
                            const FFAFinalScoreArgs& args,
                            cudaStream_t stream,
                            const Fill& fill) {
    const SizeType batch = args.scratch_bytes / profile_bytes;
    error_check::check_greater(batch, SizeType{0},
                               "ffa_final_score: no room for a profile");
    auto* rows = static_cast<float*>(args.scratch);
    for (SizeType p = args.profile_begin; p < end; p += batch) {
        const SizeType count = std::min(batch, end - p);
        fill(p, count, rows);
        ffa_score_rows_cuda(rows, p, count, nbins, args, stream);
    }
}

/**
 * @brief Final level(s) of a time-domain FFA fused with the scorer.
 *
 * depth 1: @p fold_in is the level below the final one (two segments,
 * ncoords_prev coordinates); @p coords_prev is unused and ncoords_src must
 * equal ncoords_prev. depth 2: @p fold_in is two levels below the final one
 * (four segments, ncoords_src coordinates); the level in between
 * (@p coords_prev, ncoords_prev coordinates) is merged on chip too.
 */
void ffa_final_score_cuda(const float* __restrict__ fold_in,
                          coord::FFACoordDPtrs coords_final,
                          coord::FFACoordDPtrs coords_prev,
                          SizeType ncoords_cur,
                          SizeType ncoords_prev,
                          SizeType ncoords_src,
                          int depth,
                          SizeType nbins,
                          const FFAFinalScoreArgs& args,
                          cudaStream_t stream);

/// Accel variant of ffa_final_score_cuda with the final-level coordinates,
/// and with depth 2 those below, resolved on the fly.
void ffa_final_score_cuda(const float* __restrict__ fold_in,
                          const FFAAccelResolveLevel& final_level,
                          const FFAAccelResolveLevel& prev_level,
                          SizeType ncoords_cur,
                          SizeType ncoords_prev,
                          SizeType ncoords_src,
                          int depth,
                          SizeType nbins,
                          const FFAFinalScoreArgs& args,
                          cudaStream_t stream);

/// Frequency-only variant of ffa_final_score_cuda.
void ffa_freq_final_score_cuda(const float* __restrict__ fold_in,
                               coord::FFACoordFreqDPtrs coords_final,
                               coord::FFACoordFreqDPtrs coords_prev,
                               SizeType ncoords_cur,
                               SizeType ncoords_prev,
                               SizeType ncoords_src,
                               int depth,
                               SizeType nbins,
                               const FFAFinalScoreArgs& args,
                               cudaStream_t stream);

/// Whether the inverse FFT of the fused Fourier final level runs on chip (every
/// architecture): any nbins in [2, 2048], and above some up to 4096, such as
/// 4096. Others go through device memory (args.scratch).
[[nodiscard]] bool ffa_final_score_fourier_supported(SizeType nbins) noexcept;

/**
 * @brief Table of the inverse FFT of the fused FFA scorer and of the parent
 * bound (ffa_mixed_fft.cuh) for @p nbins = n that has one, built in double.
 *
 * Layout: the roots exp(-2 pi i k / m), k < m. If the length m of the
 * transform is not n (Bluestein's algorithm), the chirp c[j] =
 * exp(i pi j^2 / n), j < n, and the m-point forward DFT of conj(c[|j|])
 * (wrapped circularly) divided by m, in the order of the passes.
 */
[[nodiscard]] std::vector<ComplexTypeCUDA>
ffa_fourier_fft_table(SizeType nbins);

/// The inverse FFT for @p nbins, with its table uploaded into @p table.
[[nodiscard]] detail::MixedFFT
ffa_fourier_fft(SizeType nbins, thrust::device_vector<ComplexTypeCUDA>& table);

/// Whether the fused EP scorer needs a Bluestein table for @p nbins (every
/// nbins except a power of two in [32, 1024], which has a direct on-chip C2R).
[[nodiscard]] bool ffa_fourier_needs_bluestein(SizeType nbins) noexcept;

/**
 * @brief Bluestein table of the fused EP scorer and of the batched GPU
 * FFTs (fft_cuda.cuh) for @p nbins = N in [2, math::kGpuFFTMaxN].
 *
 * The inverse DFT of length N runs on chip as a circular convolution of
 * power-of-two length M = max(32, bit_ceil(2N - 1)). Layout: the chirp
 * c[j] = exp(i pi j^2 / N) for j < N, then the M-point forward DFT of
 * conj(c[|j|]) (wrapped circularly) divided by M. Built in double.
 */
[[nodiscard]] std::vector<ComplexTypeCUDA>
ffa_fourier_bluestein_table(SizeType nbins);

/**
 * @brief Final level(s) of a Fourier-domain FFA (complex folds), inverse
 * real FFT on chip (unnormalized; set args.fold_scale = 1 / nbins), then
 * scored. Depth and level counts as in ffa_final_score_cuda.
 */
void ffa_final_score_fourier_cuda(const ComplexTypeCUDA* __restrict__ fold_in,
                                  coord::FFACoordDPtrs coords_final,
                                  coord::FFACoordDPtrs coords_prev,
                                  SizeType ncoords_cur,
                                  SizeType ncoords_prev,
                                  SizeType ncoords_src,
                                  int depth,
                                  SizeType nbins,
                                  const FFAFinalScoreArgs& args,
                                  cudaStream_t stream);

/// Accel variant of ffa_final_score_fourier_cuda with the final-level
/// coordinates, and with depth 2 those below, resolved on the fly.
void ffa_final_score_fourier_cuda(const ComplexTypeCUDA* __restrict__ fold_in,
                                  const FFAAccelResolveLevel& final_level,
                                  const FFAAccelResolveLevel& prev_level,
                                  SizeType ncoords_cur,
                                  SizeType ncoords_prev,
                                  SizeType ncoords_src,
                                  int depth,
                                  SizeType nbins,
                                  const FFAFinalScoreArgs& args,
                                  cudaStream_t stream);

/// Frequency-only variant of ffa_final_score_fourier_cuda.
void ffa_freq_final_score_fourier_cuda(
    const ComplexTypeCUDA* __restrict__ fold_in,
    coord::FFACoordFreqDPtrs coords_final,
    coord::FFACoordFreqDPtrs coords_prev,
    SizeType ncoords_cur,
    SizeType ncoords_prev,
    SizeType ncoords_src,
    int depth,
    SizeType nbins,
    const FFAFinalScoreArgs& args,
    cudaStream_t stream);

/// Parents of a merge of @p ways segments at once (FFAMergeRow). @p level:
/// the output level's tables (its frequencies and the parents' count).
void ffa_merge_resolve_cuda(const FFAMergeRow* rows,
                            const FFAAccelResolveLevel& level,
                            SizeType ways,
                            const FFAMergeCoords& coords,
                            cudaStream_t stream);

/// One accel merge of @p ways (2 or 4) segments at once in the time domain,
/// between levels that store windows of columns. @p nsegments: of the output.
void ffa_merge_cuda(const float* __restrict__ fold_in,
                    float* __restrict__ fold_out,
                    const FFAMergeRow* rows,
                    const FFAMergeCoords& coords,
                    const FFALevelWindow& in,
                    const FFALevelWindow& out,
                    SizeType ways,
                    SizeType nsegments,
                    SizeType nbins,
                    cudaStream_t stream);

/// Fourier counterpart of ffa_merge_cuda.
void ffa_complex_merge_cuda(const ComplexTypeCUDA* __restrict__ fold_in,
                            ComplexTypeCUDA* __restrict__ fold_out,
                            const FFAMergeRow* rows,
                            const FFAMergeCoords& coords,
                            const FFALevelWindow& in,
                            const FFALevelWindow& out,
                            SizeType ways,
                            SizeType nsegments,
                            SizeType nbins_f,
                            cudaStream_t stream);

/// One complex merge level for the frequency sweep: FP32 phasors computed
/// once per (coordinate, harmonic) and reused across segments. Same layout
/// as ffa_complex_iter_cuda; the phase rounding differs at float level.
void ffa_complex_iter_sweep_cuda(const ComplexTypeCUDA* __restrict__ fold_in,
                                 ComplexTypeCUDA* __restrict__ fold_out,
                                 coord::FFACoordDPtrs coords,
                                 SizeType ncoords_cur,
                                 SizeType ncoords_prev,
                                 SizeType nsegments,
                                 SizeType nbins_f,
                                 SizeType nbins,
                                 cudaStream_t stream);

/// Frequency-only variant of ffa_complex_iter_sweep_cuda.
void ffa_complex_iter_freq_sweep_cuda(
    const ComplexTypeCUDA* __restrict__ fold_in,
    ComplexTypeCUDA* __restrict__ fold_out,
    coord::FFACoordFreqDPtrs coords,
    SizeType ncoords_cur,
    SizeType ncoords_prev,
    SizeType nsegments,
    SizeType nbins_f,
    SizeType nbins,
    cudaStream_t stream);

/// Whether a k-level complex frequency-only fused tile fits the per-block
/// (opt-in) shared memory.
[[nodiscard]] bool ffa_complex_freq_fuse_fits_smem(int k, SizeType nbins_f);

/**
 * @brief k (2 to 5) complex frequency-only merge levels in one launch,
 * intermediates in shared memory; valid where ffa_freq_fuse_check_levels_cuda
 * reports clean levels (plan with plan_ffa_freq_fuse_groups). Merges as
 * ffa_complex_iter_freq_sweep_cuda does.
 */
void ffa_complex_freq_fused_sweep_cuda(const ComplexTypeCUDA* fold_in,
                                       ComplexTypeCUDA* fold_out,
                                       const uint32_t* const* level_idx,
                                       const float* const* level_shift,
                                       const uint32_t* level_ncoords,
                                       uint32_t ncoords_in,
                                       uint32_t ncoords_out,
                                       uint32_t nsegments_in,
                                       uint32_t nbins_f,
                                       uint32_t nbins,
                                       int k,
                                       cudaStream_t stream);

} // namespace loki::core
