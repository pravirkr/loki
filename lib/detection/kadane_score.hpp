#pragma once

/**
 * @file kadane_score.hpp
 * @brief The Kadane score of a folded profile: its scans, their biases and the
 * reference implementation for profiles of uniform variance. Internal.
 *
 * With x the profile minus its mean, in units of the noise of a bin, one scan
 * finds the circular window with the largest sum of (x - bias), and its S/N is
 * the boxcar S/N of that window. The score is the largest S/N over the scans:
 * never above that of the boxcar with every width, and the biases are chosen
 * so that it passes a threshold where that boxcar does (make_kadane_plan()).
 * Every search kernel must give this score.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "loki/common/types.hpp"

namespace loki::detection::detail {

/// One pass over the profile, or over its negative (sign = -1: the window is
/// the off-pulse part of a wide pulse). Only windows of w_min to w_max bins
/// count.
struct KadaneScan {
    float bias{0.0F}; ///< in S/N per bin of unit variance, >= 0
    float sign{1.0F};
    uint32_t w_min{1};
    uint32_t w_max{1};
};

struct KadanePlan {
    static constexpr uint32_t kMaxScans = 8;
    uint32_t nbins{0};
    uint32_t nscans{0};            ///< 0: the boxcars score
    KadaneScan scans[kMaxScans]{}; // NOLINT: read in device code
};

/**
 * The scans for windows of 1 to @p max_width bins (the widest boxcar of the
 * bank, below @p nbins) at the S/N threshold @p threshold.
 *
 * A window of w of the N bins with S/N Z sums to Z g(w), g(w) =
 * sqrt(w (1 - w / N)). g is concave: with the slope threshold g'(w0) as the
 * bias, every profile that has a window of w0 bins at the threshold passes. In
 * u(w) = ln(w / (N - w)) / 2, that slope is -threshold sinh(u) / sqrt(N), and a
 * window at u needs cosh(u - u(w0)) times the threshold. Hence kSlopes values
 * of w0 evenly spaced in u, and a window needs at most cosh(d) times the
 * threshold, d = (u(max_width) - u(1)) / (2 kSlopes). This holds while the
 * windows that a scan finds are not wider than max_width.
 * Beyond N/2 the slope is negative: scans of the negated profile look for the
 * off-pulse part instead.
 *
 * A window that starts at a weak bump some bins before the pulse can grow past
 * max_width and hide it, if the sum stays positive in between (a gap in the
 * data, or a max_width of a few bins). Such a profile may fail at any S/N.
 *
 * The slopes need a positive threshold: at or below 0 the plan has no scans,
 * and the boxcars score the stage.
 */
inline KadanePlan
make_kadane_plan(SizeType nbins, SizeType max_width, double threshold) {
    constexpr uint32_t kSlopes = 4;
    const auto n               = static_cast<uint32_t>(nbins);
    const auto cap             = static_cast<uint32_t>(max_width);
    KadanePlan plan{.nbins = n};
    if (threshold <= 0.0) {
        return plan;
    }
    const auto u = [n](uint32_t w) {
        return 0.5 *
               std::log(static_cast<double>(w) / static_cast<double>(n - w));
    };
    const auto add = [&](double u_lo, double u_hi, float sign, uint32_t lo,
                         uint32_t hi) {
        for (uint32_t j = 0; j < kSlopes; ++j) {
            const double u0 = u_lo + ((u_hi - u_lo) * (j + 0.5) / kSlopes);
            const double bias =
                -threshold * std::sinh(u0) / std::sqrt(static_cast<double>(n));
            plan.scans[plan.nscans++] =
                KadaneScan{.bias  = static_cast<float>(std::max(0.0, bias)),
                           .sign  = sign,
                           .w_min = lo,
                           .w_max = hi};
        }
    };
    const bool wide = 2 * cap > n;
    add(u(1), wide ? 0.0 : u(cap), 1.0F, 1, cap);
    if (wide) {
        add(u(n - cap), 0.0, -1.0F, n - cap, n / 2);
    }
    return plan;
}

/// Score of the plan.nbins values @p x with noise standard deviation
/// 1 / @p inv_std per bin. Ties: the first window in scan order.
LOKI_HD inline float
kadane_snr(const float* x, const KadanePlan& plan, float inv_std) {
    const uint32_t n = plan.nbins;
    const auto fn    = static_cast<float>(n);
    float mean       = 0.0F;
    for (uint32_t j = 0; j < n; ++j) {
        mean += x[j];
    }
    mean /= fn;
    float snr = 0.0F;
    for (uint32_t is = 0; is < plan.nscans; ++is) {
        const KadaneScan& scan = plan.scans[is];
        const float scale      = scan.sign * inv_std;
        float sum              = 0.0F;
        uint32_t w             = 0U;
        float best             = 0.0F;
        uint32_t w_best        = 0U;
        for (uint32_t j = 0; j < n + scan.w_max - 1U; ++j) {
            sum += ((x[j < n ? j : j - n] - mean) * scale) - scan.bias;
            ++w;
            if ((w_best == 0U || sum > best) && w >= scan.w_min &&
                w <= scan.w_max) {
                best   = sum;
                w_best = w;
            }
            if (sum < 0.0F) {
                sum = 0.0F;
                w   = 0U;
            }
        }
        if (w_best > 0U) {
            const auto fw = static_cast<float>(w_best);
            const float z =
                (best + (scan.bias * fw)) * sqrtf(fn / (fw * (fn - fw)));
            snr = z > snr ? z : snr;
        }
    }
    return snr;
}

} // namespace loki::detection::detail
