#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string_view>

#include "loki/common/types.hpp"
#include "loki/detection/score.hpp"
#include "loki/search/configs.hpp"

#include "lib/detail/utils.hpp"

namespace loki::search::detail {

/**
 * Cells of frequency and acceleration around a bright source.
 *
 * A bright source keeps every leaf near it above the threshold and overflows
 * the tree. Once a level is scored, a leaf below kFraction of the highest score
 * in the 3 x 3 cells around it is dropped. Only peaks from min_score up count,
 * so that noise never sets a floor. The peaks are all found before the first
 * leaf is dropped: the result does not depend on the order of the leaves.
 */
struct PeakCells {
    static constexpr float kFraction    = 0.7F;
    static constexpr float kMinScore    = 10.0F;
    static constexpr float kMinRatio    = 1.5F; // to the level's threshold
    static constexpr double kPhaseTurns = 0.5;  // width of a cell

    double inv_df;
    double inv_da;
    float min_score;

    /// Cell of a Taylor leaf (d_n .. d_1, d_0, f_0, as value and step).
    LOKI_HD std::uint64_t key(const double* leaf, SizeType nparams) const {
        const double doppler = 1.0 - (leaf[2 * (nparams - 1)] / utils::kCval);
        const double f       = leaf[2 * (nparams + 1)] * doppler;
        const double a       = leaf[2 * (nparams - 2)] / doppler;
        // The bias keeps the lower half positive, also for the neighbours.
        return (static_cast<std::uint64_t>(f * inv_df) << 32U) +
               static_cast<std::uint64_t>(std::floor((a * inv_da) + 0.5) +
                                          2147483648.0);
    }

    /// Cell number @p i of the 3 x 3 cells around @p key.
    LOKI_HD static std::uint64_t neighbour(std::uint64_t key, unsigned i) {
        return key + (static_cast<std::uint64_t>(i / 3) << 32U) + (i % 3) -
               ((std::uint64_t{1} << 32U) + 1);
    }
};

/// The cells for a level whose highest score is @p score_max, if a source is
/// bright enough. @p half_span: half of the time covered so far.
/// Only for searches in acceleration or jerk with S/N scores.
[[nodiscard]] inline std::optional<PeakCells>
make_peak_cells(const PulsarSearchConfig& cfg,
                std::string_view poly_basis,
                float threshold,
                float score_max,
                double half_span) {
    const auto nparams = cfg.get_nparams();
    const float min_score =
        std::max(PeakCells::kMinRatio * threshold, PeakCells::kMinScore);
    if (score_max < min_score || (nparams != 2 && nparams != 3) ||
        poly_basis != "taylor" ||
        detection::is_wlse_score_mode(cfg.get_score_mode())) {
        return std::nullopt;
    }
    const double f_max = cfg.get_param_limits()[nparams - 1].max;
    const double tobs  = 2.0 * half_span;
    return PeakCells{.inv_df    = tobs / PeakCells::kPhaseTurns,
                     .inv_da    = f_max * tobs * tobs /
                                  (PeakCells::kPhaseTurns * 8.0 * utils::kCval),
                     .min_score = min_score};
}

} // namespace loki::search::detail
