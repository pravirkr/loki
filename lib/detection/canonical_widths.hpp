#pragma once

/**
 * @file canonical_widths.hpp
 * @brief Mirrored log-odds boxcar width helpers and canonical dual-extrema
 * grouping (k <= nbins / 2 with complement mapping w <-> nbins - w). Internal.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

#include "loki/common/types.hpp"
#include "loki/detection/score.hpp"

#include "lib/detail/utils.hpp"

namespace loki::detection::detail {

inline constexpr uint8_t kCanonNeedPos = 1U;
inline constexpr uint8_t kCanonNeedNeg = 2U;

struct CanonicalWidth {
    uint32_t k{1};      // canonical width in [1, nbins / 2]
    int32_t pos_iw{-1}; // original index where widths[pos_iw] == k, or -1
    int32_t neg_iw{-1}; // original index where widths[neg_iw] == nbins - k (if
                        // != k), or -1
    uint8_t flags{0};   // bitmask of kCanonNeedPos | kCanonNeedNeg

    /// The WLSE priors of width k and of its complement, from one prior per
    /// original width (0: not a width).
    [[nodiscard]] float prior_pos(std::span<const float> priors) const {
        return pos_iw >= 0 ? priors[static_cast<SizeType>(pos_iw)] : 0.0F;
    }
    [[nodiscard]] float prior_neg(std::span<const float> priors) const {
        return neg_iw >= 0 ? priors[static_cast<SizeType>(neg_iw)] : 0.0F;
    }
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

/// Calibration-version tag for WLSE (covers analytic prior formulas, stage
/// temperature law with 0.5 floor, and score semantics).
inline constexpr uint32_t kWlseVersion = 1U;

/// Validate WLSE temperature scale multiplier (> 0 and finite).
inline void validate_wlse_tau_scale(double tau_scale) {
    if (!utils::is_finite(tau_scale) || !(tau_scale > 0.0)) {
        throw std::invalid_argument(
            "wlse_tau_scale must be finite and positive");
    }
}

/// Validate optional WLSE prior values (every entry finite and strictly > 0).
inline void validate_wlse_prior_values(std::span<const float> custom_priors) {
    for (const float p : custom_priors) {
        if (!utils::is_finite(p) || !(p > 0.0F)) {
            throw std::invalid_argument(
                "wlse_priors entries must be finite and strictly positive");
        }
    }
}

/// Validate that non-default WLSE overrides are not attached to a non-WLSE
/// ScoreMode.
inline void validate_wlse_mode_compat(ScoreMode mode,
                                      double tau_scale,
                                      std::span<const float> custom_priors) {
    validate_wlse_tau_scale(tau_scale);
    validate_wlse_prior_values(custom_priors);
    if (!is_wlse_score_mode(mode)) {
        if (tau_scale != 1.0 || !custom_priors.empty()) {
            throw std::invalid_argument(
                "wlse_tau_scale and wlse_priors require a WLSE score_mode "
                "('boxcar_wlse_oup4' or 'boxcar_wlse_ush6')");
        }
    }
}

/// Nominal stage temperature tau_s = max(0.5, tau_scale * snr_ref *
/// sqrt((stage + 2) / (nstages + 1))), computed in double and cast to float.
[[nodiscard]] inline float wlse_stage_tau(double snr_ref,
                                          SizeType stage,
                                          SizeType nstages,
                                          double tau_scale = 1.0) {
    if (!utils::is_finite(snr_ref) || !(snr_ref > 0.0)) {
        throw std::invalid_argument(
            "wlse_stage_tau: snr_ref must be finite and positive");
    }
    validate_wlse_tau_scale(tau_scale);
    if (nstages == 0 || stage >= nstages) {
        throw std::invalid_argument(
            "wlse_stage_tau: stage must be in [0, nstages - 1]");
    }
    const double frac =
        static_cast<double>(stage + 2) / static_cast<double>(nstages + 1);
    const double tau = std::max(0.5, tau_scale * snr_ref * std::sqrt(frac));
    const auto tau_f = static_cast<float>(tau);
    if (!utils::is_finite(tau_f) || !(tau_f >= 0.5F)) {
        throw std::invalid_argument("wlse_stage_tau: computed tau is invalid");
    }
    return tau_f;
}

/// True when a stage prunes on the width-marginalised score. The host and the
/// kernels must agree: the raw scores for reporting exist only then.
[[nodiscard]] inline bool wlse_prunes(ScoreMode mode, float tau) noexcept {
    return is_wlse_score_mode(mode) && tau > 0.0F;
}

/// Compute normalized FP32 WLSE width priors aligned 1:1 with @p widths.
/// Normalizes in double precision, casts to float, and verifies every stored
/// weight is a finite positive normal FP32 value (>= FLT_MIN) so FTZ under
/// -use_fast_math can never zero a prior.
[[nodiscard]] inline std::vector<float>
compute_wlse_priors(SizeType nbins,
                    std::span<const SizeType> widths,
                    ScoreMode mode,
                    std::span<const float> custom_priors = {}) {
    if (!is_wlse_score_mode(mode)) {
        throw std::invalid_argument(
            "compute_wlse_priors: requires a WLSE ScoreMode");
    }
    if (widths.empty()) {
        throw std::invalid_argument("compute_wlse_priors: widths is empty");
    }
    validate_box_widths(widths, nbins);
    const SizeType k = widths.size();

    auto finalize_f64 = [k](const std::vector<double>& u) {
        double sum = 0.0;
        for (const double v : u) {
            sum += v;
        }
        if (!utils::is_finite(sum) || !(sum > 0.0)) {
            throw std::invalid_argument(
                "compute_wlse_priors: prior sum must be finite and positive");
        }
        std::vector<float> out(k);
        constexpr float kMinNormal = std::numeric_limits<float>::min();
        for (SizeType i = 0; i < k; ++i) {
            const auto pf = static_cast<float>(u[i] / sum);
            if (!utils::is_finite(pf) || !(pf >= kMinNormal)) {
                throw std::invalid_argument(
                    "compute_wlse_priors: normalized prior underflows normal "
                    "FP32 range");
            }
            out[i] = pf;
        }
        return out;
    };

    if (!custom_priors.empty()) {
        if (custom_priors.size() != k) {
            throw std::invalid_argument(
                "compute_wlse_priors: custom wlse_priors length must match "
                "widths length");
        }
        validate_wlse_prior_values(custom_priors);
        std::vector<double> u(k);
        for (SizeType i = 0; i < k; ++i) {
            u[i] = static_cast<double>(custom_priors[i]);
        }
        return finalize_f64(u);
    }

    if (k == 1) {
        return {1.0F};
    }

    // Sort indices by width to evaluate the exact correlation matrix on the
    // ordered deduplicated bank, then scatter back to the caller's width order.
    std::vector<SizeType> order(k);
    std::iota(order.begin(), order.end(), SizeType{0});
    std::sort(order.begin(), order.end(), [&widths](SizeType a, SizeType b) {
        return widths[a] < widths[b];
    });
    for (SizeType i = 1; i < k; ++i) {
        if (widths[order[i]] == widths[order[i - 1]]) {
            throw std::invalid_argument(
                "compute_wlse_priors: duplicate widths are not allowed");
        }
    }

    const auto n_d = static_cast<double>(nbins);
    const auto rho = [n_d](SizeType w1, SizeType w2) noexcept -> double {
        const auto wlo = static_cast<double>(std::min(w1, w2));
        const auto whi = static_cast<double>(std::max(w1, w2));
        return std::sqrt((wlo * (n_d - whi)) / (whi * (n_d - wlo)));
    };

    std::vector<double> u_sorted(k, 0.0);
    if (mode == ScoreMode::kBoxcarWlseOup4) {
        std::vector<double> r(k - 1);
        for (SizeType i = 0; i + 1 < k; ++i) {
            const double c  = rho(widths[order[i]], widths[order[i + 1]]);
            const double c2 = c * c;
            r[i]            = c2 * c2;
        }
        u_sorted[0]     = 1.0 / (1.0 + r[0]);
        u_sorted[k - 1] = 1.0 / (1.0 + r[k - 2]);
        for (SizeType i = 1; i + 1 < k; ++i) {
            u_sorted[i] = (1.0 / (1.0 + r[i - 1])) + (1.0 / (1.0 + r[i])) - 1.0;
        }
    } else {
        // ScoreMode::kBoxcarWlseUsh6: inverse 6th-power correlation row sum.
        for (SizeType i = 0; i < k; ++i) {
            const SizeType wi = widths[order[i]];
            double row_sum    = 0.0;
            for (SizeType j = 0; j < k; ++j) {
                const double c  = rho(wi, widths[order[j]]);
                const double c2 = c * c;
                row_sum += c2 * c2 * c2;
            }
            u_sorted[i] = 1.0 / row_sum;
        }
    }

    std::vector<double> u(k);
    for (SizeType i = 0; i < k; ++i) {
        u[order[i]] = u_sorted[i];
    }
    return finalize_f64(u);
}

struct WlseScores {
    float prune{0.0F};
    float report{0.0F};
};

/// Streaming 2-register WLSE accumulator shared by host scorers.
struct WlseAccumulator {
    bool has_valid{false};
    bool all_zero{true};
    float m_max{0.0F};
    float lse_acc{0.0F};

    void update(float snr, float prior, float tau) noexcept {
        if (!utils::is_finite(snr)) {
            snr = 0.0F;
        }
        all_zero = all_zero && (snr == 0.0F);
        if (!has_valid) {
            m_max     = snr;
            lse_acc   = prior;
            has_valid = true;
        } else if (snr > m_max) {
            lse_acc = (lse_acc * std::exp(tau * (m_max - snr))) + prior;
            m_max   = snr;
        } else {
            lse_acc += prior * std::exp(tau * (snr - m_max));
        }
    }

    [[nodiscard]] WlseScores
    finalize(float tau, bool single_width = false) const noexcept {
        if (!has_valid || all_zero) {
            return {.prune = 0.0F, .report = 0.0F};
        }
        if (single_width) {
            return {.prune = m_max, .report = m_max};
        }
        const float safe_acc =
            std::max(lse_acc, std::numeric_limits<float>::min());
        return {
            .prune  = m_max + (std::log(safe_acc) / tau),
            .report = m_max,
        };
    }
};

} // namespace loki::detection::detail
