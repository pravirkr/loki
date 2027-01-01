#pragma once

/**
 * @file ffa_level_window.cuh
 * @brief The columns (frequencies) of an accel FFA level that a chunk needs.
 *
 * A chunk's grid is wider than its nominal band by the largest Doppler drift
 * on both sides. A segment away from the middle needs a shifted band, not a
 * wider one: for one accel trial, only the columns that some final profile
 * of the nominal band reaches. So a level stores `width` columns per
 * (segment, accel row), from first[segment * rows + row] on. The grid itself,
 * and with it every index and phase shift, stays that of the whole chunk.
 */

#include <cstdint>

#include <cuda_runtime.h>

#include "lib/core/ffa_merge.hpp"

namespace loki::core {

struct FFALevelWindow {
    /// Marks a (segment, accel row) that no final profile reaches.
    static constexpr uint32_t kUnused = UINT32_MAX;

    const uint32_t* first{nullptr}; ///< null: every column is stored
    uint32_t rows{1};               ///< accel trials
    uint32_t cols{0};               ///< columns of the grid
    uint32_t width{0};              ///< columns stored (cols without first)

    /// Rows stored per segment.
    [[nodiscard]] __host__ __device__ uint32_t per_segment() const {
        return rows * width;
    }
    /// Stored row of grid coordinate @p icoord of a segment.
    [[nodiscard]] __device__ __forceinline__ uint32_t
    at(uint32_t segment, uint32_t icoord) const {
        if (first == nullptr) {
            return (segment * rows * width) + icoord;
        }
        const uint32_t row = icoord / cols;
        const uint32_t r   = (segment * rows) + row;
        // Columns outside the window belong to unread output: stay inside.
        return (r * width) + min(icoord - (row * cols) - first[r], width - 1U);
    }
    /// Grid coordinate of stored row @p i of a segment, or kUnused.
    [[nodiscard]] __device__ __forceinline__ uint32_t coord(uint32_t segment,
                                                            uint32_t i) const {
        if (first == nullptr) {
            return i;
        }
        const uint32_t row = i / width;
        const uint32_t f   = first[(segment * rows) + row];
        return f == kUnused ? kUnused : (row * cols) + f + (i - (row * width));
    }
};

/// Per output coordinate of a merge (FFAMergeRow): the columns of the parents
/// and their turns (units of 2^-32 turns), parts 0 and 1 in the first array
/// of each.
struct FFAMergeCoords {
    uint2* cols[2];
    uint2* turns[2];
};

} // namespace loki::core
