#pragma once

/**
 * @file glrt_ref.hpp
 * @brief Shared double-precision heteroscedastic GLRT boxcar scorer,
 * Fourier Z^2_m diagnostic, and DTS reference-profile boxcar S/N helper.
 * Internal.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <span>
#include <vector>

#include "loki/common/types.hpp"
#include "loki/detection/score.hpp"

#include "lib/detection/canonical_widths.hpp"
#include "lib/detection/glrt_constants.hpp"

namespace loki::detection::detail {

struct GlrtBoxcarResult {
    double snr{0.0};
    SizeType width{0};
    SizeType start{0};
};

struct Z2mResult {
    double stat{0.0};
    SizeType harmonics{0};
};

/// Exact double-precision centered-E + centered-V heteroscedastic GLRT over
/// @p widths in [1, n - 1] (supports arbitrary widths up to n - 1).
/// Tie-break: first width in @p widths, then lowest start bin. A width with
/// no window passing the variance floors scores 0.0 (start 0), as in the
/// CPU and CUDA scorers; with no valid window at any width the result is
/// empty.
inline GlrtBoxcarResult
glrt_boxcar_profile_f64(std::span<const double> e,
                        std::span<const double> v,
                        std::span<const SizeType> widths,
                        double eta_floor = kGlrtDefaultEtaFloor64) {
    const SizeType n = e.size();
    if (n < 2 || v.size() != n || widths.empty()) {
        return {};
    }
    double e_tot = 0.0;
    double v_tot = 0.0;
    for (SizeType i = 0; i < n; ++i) {
        e_tot += e[i];
        v_tot += v[i];
    }
    if (!(v_tot > kGlrtFloorAbs64)) {
        return {};
    }
    const double mu_hat    = e_tot / v_tot;
    const double v_bar     = v_tot / static_cast<double>(n);
    const double sqrt_vtot = std::sqrt(v_tot);
    const double fl_base   = std::max(kGlrtFloorAbs64, kGlrtEpsRel64 * v_tot);

    const auto plan   = build_canonical_widths(widths, n);
    const SizeType nw = widths.size();
    std::vector<double> pc((2 * n) + 1, 0.0);
    std::vector<double> pd((2 * n) + 1, 0.0);
    for (SizeType i = 0; i < 2 * n; ++i) {
        const SizeType b = i % n;
        pc[i + 1]        = pc[i] + (e[b] - (mu_hat * v[b]));
        pd[i + 1]        = pd[i] + (v[b] - v_bar);
    }

    std::vector<GlrtBoxcarResult> per_width(nw);
    std::vector<uint8_t> has_row(nw, 0);

    for (const auto& entry : plan.entries) {
        const SizeType k    = entry.k;
        const double fk     = static_cast<double>(k);
        const double fnmk   = static_cast<double>(n - k);
        const double kvbar  = fk * v_bar;
        const double nkvbar = fnmk * v_bar;
        const double fl_w   = std::max(
            fl_base, eta_floor * (fk / static_cast<double>(n)) * v_tot);
        const double fl_off = std::max(
            fl_base, eta_floor * (fnmk / static_cast<double>(n)) * v_tot);

        double best_pos    = std::numeric_limits<double>::lowest();
        SizeType start_pos = 0;
        double best_neg    = std::numeric_limits<double>::lowest();
        SizeType start_neg = 0;
        bool valid_any     = false;

        for (SizeType j = 0; j < n; ++j) {
            const double cw   = pc[j + k] - pc[j];
            const double dw   = pd[j + k] - pd[j];
            const double vw   = kvbar + dw;
            const double voff = nkvbar - dw;
            if (!(vw > fl_w && voff > fl_off)) {
                continue;
            }
            const double z = (cw * sqrt_vtot) / std::sqrt(vw * voff);
            if (!valid_any || z > best_pos) {
                best_pos  = z;
                start_pos = j;
            }
            if (entry.neg_iw >= 0) {
                const double z_comp       = -z;
                const SizeType comp_start = (j + k) % n;
                if (!valid_any || z_comp > best_neg ||
                    (z_comp == best_neg && comp_start < start_neg)) {
                    best_neg  = z_comp;
                    start_neg = comp_start;
                }
            }
            valid_any = true;
        }
        if (valid_any) {
            if (entry.pos_iw >= 0) {
                const auto idx = static_cast<SizeType>(entry.pos_iw);
                per_width[idx] = {
                    .snr = best_pos, .width = k, .start = start_pos};
                has_row[idx] = 1;
            }
            if (entry.neg_iw >= 0) {
                const auto idx = static_cast<SizeType>(entry.neg_iw);
                per_width[idx] = {
                    .snr = best_neg, .width = n - k, .start = start_neg};
                has_row[idx] = 1;
            }
        }
    }

    if (std::ranges::find(has_row, uint8_t{1}) == has_row.end()) {
        return {};
    }
    for (SizeType iw = 0; iw < nw; ++iw) {
        if (has_row[iw] == 0) {
            per_width[iw] = {.snr = 0.0, .width = widths[iw], .start = 0};
            has_row[iw]   = 1;
        }
    }
    GlrtBoxcarResult best;
    bool any_valid = false;
    for (SizeType iw = 0; iw < nw; ++iw) {
        if (has_row[iw] != 0 && (!any_valid || per_width[iw].snr > best.snr)) {
            best      = per_width[iw];
            any_valid = true;
        }
    }
    return any_valid ? best : GlrtBoxcarResult{};
}

/// Exhaustive all-width (1..n-1) double-precision GLRT diagnostic.
inline GlrtBoxcarResult
glrt_boxcar_all_widths_f64(std::span<const double> e,
                           std::span<const double> v,
                           double eta_floor = kGlrtDefaultEtaFloor64) {
    const SizeType n = e.size();
    if (n < 2) {
        return {};
    }
    std::vector<SizeType> all_w(n - 1);
    for (SizeType w = 1; w < n; ++w) {
        all_w[w - 1] = w;
    }
    return glrt_boxcar_profile_f64(e, v, all_w, eta_floor);
}

/// Optional Fourier Z^2_m diagnostic on a centered heteroscedastic profile
/// (harmonics 1..min(max_h, (n - 1) / 2), excluding Nyquist on even n).
/// Returns the peak Z^2_m statistic and the harmonic order m that achieved it.
inline Z2mResult z2m_harmonic_diagnostic_f64(std::span<const double> e,
                                             std::span<const double> v,
                                             SizeType max_h = 16) {
    const SizeType n = e.size();
    if (n < 3 || v.size() != n) {
        return {};
    }
    const SizeType h_max = std::min(max_h, (n - 1) / 2);
    if (h_max == 0) {
        return {};
    }
    double e_tot = 0.0;
    double v_tot = 0.0;
    for (SizeType i = 0; i < n; ++i) {
        e_tot += e[i];
        v_tot += v[i];
    }
    if (!(v_tot > kGlrtFloorAbs64)) {
        return {};
    }
    const double mu_hat = e_tot / v_tot;
    std::vector<double> z(n, 0.0);
    SizeType n_valid = 0;
    for (SizeType i = 0; i < n; ++i) {
        if (v[i] > 0.0) {
            z[i] = (e[i] - (mu_hat * v[i])) / std::sqrt(v[i]);
            ++n_valid;
        }
    }
    if (n_valid < 2) {
        return {};
    }
    const double inv_n = 1.0 / static_cast<double>(n);
    const double scale = 2.0 / static_cast<double>(n_valid);
    double r_m         = 0.0;
    double best_score  = -1.0;
    SizeType best_m    = 1;
    for (SizeType k = 1; k <= h_max; ++k) {
        double re = 0.0;
        double im = 0.0;
        const double w =
            2.0 * std::numbers::pi * static_cast<double>(k) * inv_n;
        for (SizeType j = 0; j < n; ++j) {
            const double ang = w * static_cast<double>(j);
            re += z[j] * std::cos(ang);
            im -= z[j] * std::sin(ang);
        }
        r_m += scale * ((re * re) + (im * im));
        // H-test style penalized Z^2_m - 4*(m - 1) selects optimal harmonic
        // order
        const double h_val = r_m - (4.0 * static_cast<double>(k - 1));
        if (h_val > best_score) {
            best_score = h_val;
            best_m     = k;
        }
    }
    // Re-evaluate Z^2_{best_m} directly for reporting
    double z2_best = 0.0;
    for (SizeType k = 1; k <= best_m; ++k) {
        double re = 0.0;
        double im = 0.0;
        const double w =
            2.0 * std::numbers::pi * static_cast<double>(k) * inv_n;
        for (SizeType j = 0; j < n; ++j) {
            const double ang = w * static_cast<double>(j);
            re += z[j] * std::cos(ang);
            im -= z[j] * std::sin(ang);
        }
        z2_best += scale * ((re * re) + (im * im));
    }
    return {.stat = z2_best, .harmonics = best_m};
}

/// Deterministic noise-free boxcar S/N (s0) of a reference profile over the
/// search boxcar width set.
inline float compute_dts_profile_s0(std::span<const float> profile,
                                    std::span<const SizeType> widths) {
    const SizeType n = profile.size();
    if (n < 2 || widths.empty()) {
        return 1.0F;
    }
    double sum = 0.0;
    for (const float x : profile) {
        sum += static_cast<double>(x);
    }
    const double mean = sum / static_cast<double>(n);
    std::vector<float> p_zm(n);
    for (SizeType i = 0; i < n; ++i) {
        p_zm[i] = static_cast<float>(static_cast<double>(profile[i]) - mean);
    }
    std::vector<float> snrs(widths.size());
    snr_boxcar_1d(p_zm, widths, snrs, 1.0F);
    const float s0 = *std::ranges::max_element(snrs);
    return (s0 > 0.0F) ? s0 : 1.0F;
}

/// Bin-integrated wrapped Gaussian (erf) reference profile for DTS H1
/// simulation. Integrates the continuous Gaussian over each phase bin
/// [i/nbins, (i+1)/nbins] (preserving flux for sub-bin narrow pulses at small
/// nbins) and L2-normalizes the resulting discrete profile.
inline void fill_erf_dts_profile(std::span<float> profile,
                                 SizeType nbins,
                                 float ducy,
                                 float center = 0.5F) {
    const double sigma =
        static_cast<double>(ducy) / (2.0 * std::sqrt(2.0 * std::numbers::ln10));
    const double inv_s2 = 1.0 / (sigma * std::sqrt(2.0));
    const double db     = 1.0 / static_cast<double>(nbins);
    std::vector<double> vals(nbins, 0.0);
    for (SizeType i = 0; i < nbins; ++i) {
        const double lo = static_cast<double>(i) * db;
        const double hi = lo + db;
        double acc      = 0.0;
        for (int wrap = -1; wrap <= 1; ++wrap) {
            const double c =
                static_cast<double>(center) + static_cast<double>(wrap);
            acc += 0.5 *
                   (std::erf((hi - c) * inv_s2) - std::erf((lo - c) * inv_s2));
        }
        vals[i] = acc;
    }
    double norm2 = 0.0;
    for (const double x : vals) {
        norm2 += x * x;
    }
    const double inv_norm = (norm2 > 0.0) ? (1.0 / std::sqrt(norm2)) : 1.0;
    for (SizeType i = 0; i < nbins; ++i) {
        profile[i] = static_cast<float>(vals[i] * inv_norm);
    }
}

} // namespace loki::detection::detail
