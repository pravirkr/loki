#pragma once

/**
 * @file ffa_merge.hpp
 * @brief Merging 2 or 4 segments of an accel FFA at once (both backends).
 *
 * Part q of an output segment has its middle at time t from that of the
 * segment. A trial (a, f) of the output reads there the trial nearest to
 * (a, f (1 - a t / c)), turned by f (t - a t^2 / 2c).
 */

#include <cstdint>

namespace loki::core {

/// Columns [lo, hi] of an accel trial in a segment; none if lo > hi.
struct FFAColumnSpan {
    std::uint32_t lo{UINT32_MAX};
    std::uint32_t hi{0};
};

/// The parents of one accel trial.
struct FFAMergeRow {
    static constexpr std::uint32_t kMaxWays = 4;
    std::uint32_t parent; ///< accel row in every part
    /// Turn from one column to the next, in units of 2^-32 turns: whole turns
    /// wrap around, and multiples of it stay exact.
    std::uint32_t step[kMaxWays];
    double w[kMaxWays]; ///< 1 - a t / c
    double u[kMaxWays]; ///< t - a t^2 / 2c
};

} // namespace loki::core
