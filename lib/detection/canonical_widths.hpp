#pragma once

/**
 * @file canonical_widths.hpp
 * @brief Mirrored log-odds boxcar width helpers and canonical dual-extrema
 * grouping (k <= nbins / 2 with complement mapping w <-> nbins - w). Internal.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "loki/common/types.hpp"

namespace loki::detection::detail {

inline constexpr uint8_t kCanonNeedPos = 1U;
inline constexpr uint8_t kCanonNeedNeg = 2U;

struct CanonicalWidth {
    uint32_t k{1};      // canonical width in [1, nbins / 2]
    int32_t pos_iw{-1}; // original index where widths[pos_iw] == k, or -1
    int32_t neg_iw{-1}; // original index where widths[neg_iw] == nbins - k (if
                        // != k), or -1
    uint8_t flags{0};   // bitmask of kCanonNeedPos | kCanonNeedNeg
};

struct CanonicalWidthPlan {
    std::vector<CanonicalWidth> entries;
    SizeType max_k{1};
    bool has_wide{false}; // true iff any width > nbins / 2
};

/// Generate mirrored log-odds boxcar widths in [1, min(floor(ducy_max *
/// fold_bins), fold_bins - 1)] using floor stepping (guarantees worst-case
/// nearest-template correlation >= r^(-1/4) > 0.90 across all nbins).
inline std::vector<SizeType> generate_box_width_trials_impl(SizeType fold_bins,
                                                            double ducy_max,
                                                            double wtsp) {
    const SizeType max_allowed = fold_bins > 1 ? fold_bins - 1 : SizeType{1};
    const auto raw_l           = static_cast<SizeType>(
        std::max(1.0, std::floor(ducy_max * static_cast<double>(fold_bins))));
    const SizeType l_cap = std::min(raw_l, max_allowed);
    const SizeType half  = fold_bins / 2;
    const SizeType cap = std::min(l_cap, std::max<SizeType>(SizeType{1}, half));

    std::vector<SizeType> narrow = {1};
    const auto n                 = static_cast<double>(fold_bins);
    while (narrow.back() < cap) {
        const SizeType w_cur  = narrow.back();
        const auto w          = static_cast<double>(w_cur);
        const double denom    = n + ((wtsp - 1.0) * w);
        const double raw      = (denom > 0.0) ? ((wtsp * n * w) / denom)
                                              : static_cast<double>(w_cur + 1);
        const auto stepped    = static_cast<SizeType>(std::floor(raw));
        const SizeType next_w = std::max(w_cur + 1, stepped);
        narrow.push_back(std::min(next_w, cap));
    }

    if (l_cap <= half) {
        return narrow;
    }

    std::vector<SizeType> widths = narrow;
    widths.reserve(narrow.size() * 2);
    for (auto it = narrow.rbegin(); it != narrow.rend(); ++it) {
        const SizeType cw = fold_bins - *it;
        if (cw > half && cw <= l_cap && cw > widths.back()) {
            widths.push_back(cw);
        }
    }
    if (widths.back() < l_cap) {
        widths.push_back(l_cap);
    }
    return widths;
}

/// Throws unless every width is in [1, nbins - 1]. Call it before an OpenMP
/// region that builds scorers: an exception must not leave the region.
inline void validate_box_widths(std::span<const SizeType> widths,
                                SizeType nbins) {
    for (const SizeType w : widths) {
        if (w < 1 || w >= nbins) {
            throw std::invalid_argument(
                "boxcar widths must be in [1, nbins - 1]");
        }
    }
}

inline CanonicalWidthPlan
build_canonical_widths(std::span<const SizeType> widths, SizeType nbins) {
    validate_box_widths(widths, nbins);
    CanonicalWidthPlan plan;
    const SizeType half = nbins / 2;
    plan.entries.reserve(widths.size());
    for (SizeType iw = 0; iw < widths.size(); ++iw) {
        const SizeType w   = widths[iw];
        const bool is_wide = w > half;
        const auto k       = static_cast<uint32_t>(is_wide ? (nbins - w) : w);
        plan.max_k         = std::max(plan.max_k, SizeType{k});
        plan.has_wide      = plan.has_wide || is_wide;
        auto it            = std::ranges::find_if(
            plan.entries, [k](const CanonicalWidth& e) { return e.k == k; });
        if (it == plan.entries.end()) {
            plan.entries.push_back(CanonicalWidth{
                .k      = k,
                .pos_iw = is_wide ? -1 : static_cast<int32_t>(iw),
                .neg_iw = is_wide ? static_cast<int32_t>(iw) : -1,
                .flags  = is_wide ? kCanonNeedNeg : kCanonNeedPos,
            });
        } else if (is_wide) {
            it->neg_iw = static_cast<int32_t>(iw);
            it->flags |= kCanonNeedNeg;
        } else {
            it->pos_iw = static_cast<int32_t>(iw);
            it->flags |= kCanonNeedPos;
        }
    }
    return plan;
}

} // namespace loki::detection::detail
