#pragma once

/**
 * @file planner_cost.hpp
 * @brief Run-time model of an FFA frequency-sweep chunk. Internal.
 */

#include <cstddef>
#include <span>
#include <type_traits>

#include "loki/common/plans.hpp"
#include "loki/common/types.hpp"

#include "lib/algorithms/ffa_windows.hpp"
#include "lib/algorithms/planner_memory.hpp"

namespace loki::algorithms::detail {

/// Whether @p n factors over 2 and the odd radices (3, 5, 7, 11, 13) of the
/// direct Stockham FFT (`lane_fft::EVTransform`); larger prime factors use
/// Bluestein's algorithm.
[[nodiscard]] constexpr bool is_direct_fft(SizeType n) noexcept {
    if (n < 2) {
        return false;
    }
    while ((n & 1U) == 0U) {
        n >>= 1U;
    }
    for (const SizeType r :
         {SizeType{3}, SizeType{5}, SizeType{7}, SizeType{11}, SizeType{13}}) {
        while (n % r == 0) {
            n /= r;
        }
    }
    return n == 1;
}

/**
 * @brief Seconds per work unit of each FFA stage, plus a fixed cost per chunk.
 *
 * The work unit of a level is one output element of the (e, v) pair,
 * nsegments * ncoords * 2 * nbins. The weights are times of accel searches
 * (2^23 to 2^25 samples, 32 to 512 bins, threshold 7) divided by their units:
 * kernel times on an RTX 6000 Ada, LOKI_FFA_LEVEL_TIMING times the threads on
 * an EPYC 9654. They set the trade-off between chunks, so their ratios matter
 * more than their values.
 */
struct ChunkCostModel {
    double brute_s;     ///< brute fold, per level-0 unit
    double merge_s;     ///< stored levels above it
    double final_s;     ///< the levels merged and scored at once, per unit of
                        ///< the final one
    double per_chunk_s; ///< fixed cost of a chunk (plan, tables, engine)
};

/// CPU sweep cost model for the time or the Fourier domain (one thread).
[[nodiscard]] constexpr ChunkCostModel
cpu_chunk_cost_model(bool use_fourier) noexcept {
    if (use_fourier) {
        return {.brute_s     = 2.5e-9,
                .merge_s     = 1.9e-9,
                .final_s     = 1.0e-9,
                .per_chunk_s = 0.03};
    }
    return {.brute_s     = 2.0e-9,
            .merge_s     = 1.5e-9,
            .final_s     = 0.2e-9,
            .per_chunk_s = 0.03};
}

/// GPU sweep cost model for the time or the Fourier domain.
[[nodiscard]] constexpr ChunkCostModel
gpu_chunk_cost_model(bool use_fourier) noexcept {
    if (use_fourier) {
        return {.brute_s     = 0.15e-9,
                .merge_s     = 0.008e-9,
                .final_s     = 0.0025e-9,
                .per_chunk_s = 0.001};
    }
    return {.brute_s     = 0.10e-9,
            .merge_s     = 0.006e-9,
            .final_s     = 0.001e-9,
            .per_chunk_s = 0.001};
}

/**
 * @brief Modelled run time (seconds) of one chunk from its plan.
 *
 * Counts the levels the sweep stores and the final one on the chunk's own
 * grid, so it sees what a wider chunk costs: an accel (jerk) grid designed at
 * the chunk's highest frequency oversamples the low end, and the trial count
 * grows with the width. @p windows: the columns of each level that are
 * computed; null: all.
 */
template <SupportedFoldType FoldType>
[[nodiscard]] double
estimate_chunk_cost(const plans::FFAPlan<FoldType>& plan,
                    const ChunkCostModel& model,
                    const LevelWindows* windows = nullptr) {
    const std::span<const SizeType> nsegments = plan.get_nsegments();
    const std::span<const SizeType> ncoords   = plan.get_ncoords();
    const auto& counts                        = plan.get_param_counts();
    const SizeType last                       = plan.get_n_levels() - 1;
    const SizeType nbins                      = plan.get_config().get_nbins();
    // Units of a level with `width` of its columns (0: all).
    const auto units = [&](SizeType level, SizeType width) {
        const SizeType cols = counts[level].back();
        return static_cast<double>(nsegments[level]) *
               static_cast<double>(ncoords[level] / cols) *
               static_cast<double>(width == 0 ? cols : width) * 2.0 *
               static_cast<double>(nbins);
    };
    constexpr bool kFourier = std::is_same_v<FoldType, ComplexType>;
    const double fft        = kFourier && !is_direct_fft(nbins) ? 2.0 : 1.0;
    double cost = model.per_chunk_s + (model.brute_s * units(0, 0)) +
                  (fft * model.final_s *
                   units(last, windows != nullptr ? windows->final.count : 0));
    const auto levels = sweep_levels(plan);
    for (SizeType i = 2; i + 1 < levels.size(); ++i) {
        cost +=
            model.merge_s *
            units(levels[i],
                  windows != nullptr ? windows->levels[levels[i]].width : 0);
    }
    return cost;
}

} // namespace loki::algorithms::detail
