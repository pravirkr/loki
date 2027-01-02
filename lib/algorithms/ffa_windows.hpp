#pragma once

/**
 * @file ffa_windows.hpp
 * @brief The part of every level of an accel FFA that the final profiles of a
 * frequency band depend on. Internal.
 */

#include <cstdint>
#include <vector>

#include "loki/common/plans.hpp"
#include "loki/common/types.hpp"

#include "lib/core/ffa_merge.hpp"

namespace loki::algorithms::detail {

/// The final columns (frequencies) of an accel plan that a band touches.
struct FinalColumns {
    SizeType first{0};
    SizeType count{0};
};
/// What both backends score of a chunk whose nominal band is @p band.
template <SupportedFoldType FoldType>
[[nodiscard]] FinalColumns final_columns(const plans::FFAPlan<FoldType>& plan,
                                         ParamLimit band);

/**
 * @brief Columns (frequencies) needed per (segment, accel row) of a level.
 *
 * The planner widens a chunk by the largest Doppler drift on both sides, and
 * its grid covers all of it at every level. Only the final profiles of the
 * nominal band are wanted. Going down the tree, a segment and an accel trial
 * need that band shifted by their own drift, so every level can store about
 * the nominal width. The grids stay as planned, so the profiles do not change.
 */
struct LevelWindows {
    /// Marks a (segment, row) that no final profile reaches.
    static constexpr std::uint32_t kUnused = UINT32_MAX;
    struct Level {
        SizeType offset{0}; ///< of its [segment * rows + row] in `first`
        SizeType width{0};  ///< columns per row; 0: all of them
    };
    std::vector<Level> levels;        ///< per plan level
    std::vector<std::uint32_t> first; ///< first column of each window
    /// The columns wanted of each window, in the order of `first`. A window
    /// has the same width in every row, so it can hold more.
    std::vector<core::FFAColumnSpan> wanted;
    FinalColumns final; ///< final columns in the band
};

/// Windows of every level of a sweep (sweep_levels) with more than one accel
/// trial, for final profiles with a frequency in @p band. Accel plans (two
/// parameters) only. @p estimate: only the widths of the stored levels, and
/// quickly, from the first segment of each (the windows are widest at both
/// ends of the observation).
template <SupportedFoldType FoldType>
[[nodiscard]] LevelWindows
plan_level_windows(const plans::FFAPlan<FoldType>& plan,
                   ParamLimit band,
                   bool estimate = false);

/**
 * @brief Elements of each of the two fold buffers of a sweep that merges four
 * segments at once (sweep_merges_four): its largest stored level, as wide as
 * the windows. The two levels below the last are merged on the fly.
 */
template <SupportedFoldType FoldType>
[[nodiscard]] SizeType sweep_buffer_size(const plans::FFAPlan<FoldType>& plan,
                                         const LevelWindows& windows);

/// One merge of 2 or 4 segments of a sweep with sweep_merges_four.
struct SweepMerge {
    SizeType level; ///< written
    SizeType below; ///< read
    SizeType ways;
    std::vector<core::FFAMergeRow> rows; ///< per accel trial of `level`
};
/// The merges from level 0 up to the one the final scorer reads.
template <SupportedFoldType FoldType>
[[nodiscard]] std::vector<SweepMerge>
sweep_merges(const plans::FFAPlan<FoldType>& plan);

} // namespace loki::algorithms::detail
