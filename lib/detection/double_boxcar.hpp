#pragma once

/**
 * @file double_boxcar.hpp
 * @brief Shared helpers for opt-in double-peak heteroscedastic GLRT scoring:
 * per-width anchored same-width partner stride, offline-calibrated static c2
 * lookup table, exact FP64 exhaustive oracle (tests only), anchored FP64
 * reference evaluator, and DTS penalized amplitude inversion. Internal.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "loki/common/types.hpp"

#include "lib/detection/canonical_widths.hpp"
#include "lib/detection/glrt_constants.hpp"

namespace loki::detection::detail {

/// Decimated partner start-bin stride at high nbins (>= 256):
/// s_p = max(1, min(w / 4, nbins / 64)).
LOKI_HD constexpr uint32_t double_partner_stride(uint32_t nbins,
                                                 uint32_t w) noexcept {
    if (nbins < 256U) {
        return 1U;
    }
    const uint32_t a = w / 4U;
    const uint32_t b = nbins / 64U;
    const uint32_t m = (a < b) ? a : b;
    return (m > 1U) ? m : 1U;
}

/// Partner offsets of one width: 0, sp, 2 sp, ... and always the terminal
/// offset arc - 1 (arc = nbins - 2 w + 1 partner starts), so a decimated scan
/// never skips the last partner start. Number of offsets (arc >= 1).
LOKI_HD constexpr uint32_t double_partner_count(uint32_t arc,
                                                uint32_t sp) noexcept {
    return ((arc - 1U + sp - 1U) / sp) + 1U;
}

/// The t-th partner offset, t < double_partner_count(arc, sp).
LOKI_HD constexpr uint32_t
double_partner_offset(uint32_t t, uint32_t sp, uint32_t arc) noexcept {
    const uint32_t o = t * sp;
    return (o < arc - 1U) ? o : (arc - 1U);
}

/// Offline-calibrated static c2(nbins) lookup table for anchored same-width
/// double-boxcar GLRT (decimated partner stride at nbins >= 256).
/// Calibrated over N_H0 = 10^6 independent noise profiles (e ~ N(0, 1),
/// v = 1) per nbins with the CUDA scorer at ducy_max = 0.2, wtsp = 1.5:
///   c2(p) = max(0, Q_{1-p}(max(Z_{1,+}^2, S_2)) - Q_{1-p}(Z_{1,+}^2))
/// at p = 1e-4 (single-stage FFA / refold) and p = 1e-1 (multi-stage EP /
/// DTS). Reproduced by bench/scripts/score/calibrate_double_c2.py (default
/// seed). Seed-to-seed scatter is ~0.1-0.3 at p = 1e-4 and ~0.005 at
/// p = 1e-1. The same table serves every width grid: at p = 1e-4, ducy_max
/// in [0.05, 0.8] moves c2 by -1.9..+0.6 (docs/performance.md).
struct DoubleC2Node {
    double log2_nb;
    float ffa;
    float ep;
};

inline constexpr std::array<DoubleC2Node, 7> kDoubleC2Table = {{
    {.log2_nb = 4.0, .ffa = 5.11F, .ep = 3.44F},
    {.log2_nb = 5.0, .ffa = 6.31F, .ep = 4.56F},
    {.log2_nb = 6.0, .ffa = 7.28F, .ep = 5.66F},
    {.log2_nb = 7.0, .ffa = 8.41F, .ep = 6.80F},
    {.log2_nb = 8.0, .ffa = 9.23F, .ep = 7.92F},
    {.log2_nb = 9.0, .ffa = 11.04F, .ep = 9.14F},
    {.log2_nb = 10.0, .ffa = 12.17F, .ep = 10.42F},
}};

/// Look up static double-boxcar penalty c2(nbins) interpolated in log2(nbins).
/// Set @p multi_stage = true for EP/DTS (early-stage quantile balanced,
/// FAP = 1e-1) and false for single-stage FFA/refold (rare-event tail balanced,
/// FAP = 1e-4).
inline float lookup_double_c2(SizeType nbins,
                              std::span<const SizeType> widths,
                              bool multi_stage = false) noexcept {
    const SizeType half = nbins / 2;
    bool has_pair       = false;
    for (const SizeType w : widths) {
        if (w <= half && (2 * w) <= half) {
            has_pair = true;
            break;
        }
    }
    if (!has_pair || nbins < 4) {
        return 0.0F;
    }

    const auto pick = [multi_stage](const DoubleC2Node& node) -> float {
        return multi_stage ? node.ep : node.ffa;
    };

    const double lx = std::log2(static_cast<double>(nbins));
    if (lx <= kDoubleC2Table.front().log2_nb) {
        return pick(kDoubleC2Table.front());
    }
    if (lx >= kDoubleC2Table.back().log2_nb) {
        return pick(kDoubleC2Table.back());
    }
    for (SizeType i = 1; i < kDoubleC2Table.size(); ++i) {
        if (lx <= kDoubleC2Table[i].log2_nb) {
            const double t =
                (lx - kDoubleC2Table[i - 1].log2_nb) /
                (kDoubleC2Table[i].log2_nb - kDoubleC2Table[i - 1].log2_nb);
            const float v0 = pick(kDoubleC2Table[i - 1]);
            const float v1 = pick(kDoubleC2Table[i]);
            return static_cast<float>(((1.0 - t) * static_cast<double>(v0)) +
                                      (t * static_cast<double>(v1)));
        }
    }
    return pick(kDoubleC2Table.back());
}

struct DoubleGlrtResult {
    double combined_snr{0.0};
    double single_snr{0.0};
    double double_s2{0.0};
    SizeType single_width{0};
    SizeType single_start{0};
    SizeType w1{0};
    SizeType s1{0};
    SizeType w2{0};
    SizeType s2{0};
    SizeType winning_width{0};
    bool double_won{false};
};

/// Evaluate exact heteroscedastic 2-window ANOVA GLRT S_2 for disjoint windows
/// (c1, v1) and (c2, v2) with v0 = v_tot - v1 - v2. Returns 0.0 if any
/// variance floor fails or either solved amplitude is <= 0.
inline double
eval_double_anova_s2_f64(double c1,
                         double v1,
                         double c2,
                         double v2,
                         double v_tot,
                         double floor_base,
                         double eta_floor = kGlrtDefaultEtaFloor64,
                         double f1        = 0.0,
                         double f2        = 0.0) noexcept {
    const double v0  = v_tot - v1 - v2;
    const double f0  = std::max(0.0, 1.0 - f1 - f2);
    const double fl1 = std::max(floor_base, eta_floor * f1 * v_tot);
    const double fl2 = std::max(floor_base, eta_floor * f2 * v_tot);
    const double fl0 = std::max(floor_base, eta_floor * f0 * v_tot);
    if (!(v1 > fl1 && v2 > fl2 && v0 > fl0)) {
        return 0.0;
    }
    const double csum = c1 + c2;
    if (!(((c1 * v0) + (csum * v1)) > 0.0 && ((c2 * v0) + (csum * v2)) > 0.0)) {
        return 0.0;
    }
    return ((c1 * c1) / v1) + ((c2 * c2) / v2) + ((csum * csum) / v0);
}

/// Exhaustive O(N_b^2 n_w^2) FP64 double-boxcar GLRT oracle over all disjoint
/// pairs with w1 + w2 <= nbins / 2. Used by the tests only; refold uses
/// double_boxcar_glrt_anchored_f64.
inline DoubleGlrtResult
double_boxcar_glrt_oracle_f64(std::span<const double> e,
                              std::span<const double> v,
                              std::span<const SizeType> widths,
                              double c2,
                              double eta_floor = kGlrtDefaultEtaFloor64) {
    const SizeType n = e.size();
    if (n < 4 || v.size() != n || widths.empty()) {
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
    const double inv_n     = 1.0 / static_cast<double>(n);

    std::vector<double> pc((2 * n) + 1, 0.0);
    std::vector<double> pd((2 * n) + 1, 0.0);
    for (SizeType i = 0; i < 2 * n; ++i) {
        const SizeType b = i % n;
        pc[i + 1]        = pc[i] + (e[b] - (mu_hat * v[b]));
        pd[i + 1]        = pd[i] + (v[b] - v_bar);
    }

    DoubleGlrtResult res;
    res.single_width = widths.front();

    double best_z1 = std::numeric_limits<double>::lowest();
    bool has_z1    = false;
    for (const SizeType w : widths) {
        const double fk   = static_cast<double>(w);
        const double fnmk = static_cast<double>(n - w);
        const double fl_w = std::max(fl_base, eta_floor * (fk * inv_n) * v_tot);
        const double fl_o =
            std::max(fl_base, eta_floor * (fnmk * inv_n) * v_tot);
        for (SizeType i = 0; i < n; ++i) {
            const double cw   = pc[i + w] - pc[i];
            const double dw   = pd[i + w] - pd[i];
            const double vw   = (fk * v_bar) + dw;
            const double voff = (fnmk * v_bar) - dw;
            if (!(vw > fl_w && voff > fl_o)) {
                continue;
            }
            const double z = (cw * sqrt_vtot) / std::sqrt(vw * voff);
            if (!has_z1 || z > best_z1) {
                best_z1          = z;
                res.single_width = w;
                res.single_start = i;
                has_z1           = true;
            }
        }
    }
    res.single_snr = has_z1 ? best_z1 : 0.0;

    const SizeType half = n / 2;
    std::vector<SizeType> narrow;
    for (const SizeType w : widths) {
        if (w <= half) {
            narrow.push_back(w);
        }
    }

    for (SizeType a = 0; a < narrow.size(); ++a) {
        const SizeType w1 = narrow[a];
        const double fw1  = static_cast<double>(w1);
        for (SizeType b = a; b < narrow.size(); ++b) {
            const SizeType w2 = narrow[b];
            if (w1 + w2 > half) {
                continue;
            }
            const double fw2   = static_cast<double>(w2);
            const SizeType arc = n - w1 - w2 + 1;
            for (SizeType i = 0; i < n; ++i) {
                const double c1 = pc[i + w1] - pc[i];
                const double v1 = (fw1 * v_bar) + (pd[i + w1] - pd[i]);
                for (SizeType offs = 0; offs < arc; ++offs) {
                    const SizeType j    = (i + w1 + offs) % n;
                    const double c2_sum = pc[j + w2] - pc[j];
                    const double v2     = (fw2 * v_bar) + (pd[j + w2] - pd[j]);
                    const double s2     = eval_double_anova_s2_f64(
                        c1, v1, c2_sum, v2, v_tot, fl_base, eta_floor,
                        fw1 * inv_n, fw2 * inv_n);
                    if (s2 > res.double_s2) {
                        res.double_s2 = s2;
                        res.w1        = w1;
                        res.s1        = i;
                        res.w2        = w2;
                        res.s2        = j;
                    }
                }
            }
        }
    }

    const double z1_pos = std::max(0.0, res.single_snr);
    const double z1_sq  = z1_pos * z1_pos;
    const double d2_pen = res.double_s2 - c2;
    if (d2_pen > z1_sq) {
        res.combined_snr  = std::sqrt(d2_pen);
        res.double_won    = true;
        res.winning_width = res.w1 + res.w2;
    } else {
        res.combined_snr  = z1_pos;
        res.double_won    = false;
        res.winning_width = res.single_width;
    }
    return res;
}

/// Fast anchored same-width FP64 double-boxcar GLRT reference (exact match to
/// deployed CPU/CUDA kernels, including decimated partner stride at nb >= 256).
inline DoubleGlrtResult
double_boxcar_glrt_anchored_f64(std::span<const double> e,
                                std::span<const double> v,
                                std::span<const SizeType> widths,
                                double c2,
                                double eta_floor = kGlrtDefaultEtaFloor64) {
    const SizeType n = e.size();
    if (n < 4 || v.size() != n || widths.empty()) {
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
    const double inv_n     = 1.0 / static_cast<double>(n);
    const SizeType half    = n / 2;

    std::vector<double> pc((2 * n) + 1, 0.0);
    std::vector<double> pd((2 * n) + 1, 0.0);
    for (SizeType i = 0; i < 2 * n; ++i) {
        const SizeType b = i % n;
        pc[i + 1]        = pc[i] + (e[b] - (mu_hat * v[b]));
        pd[i + 1]        = pd[i] + (v[b] - v_bar);
    }

    const auto plan = build_canonical_widths(widths, n);

    DoubleGlrtResult res;
    res.single_width = widths.front();
    double best_z1   = std::numeric_limits<double>::lowest();
    bool has_z1      = false;
    // Exact ties go to the first configured width, as in the CPU and CUDA
    // scorers, whatever the canonical traversal order.
    int32_t best_iw      = 0;
    const auto better_z1 = [&](double z, int32_t iw) {
        return !has_z1 || z > best_z1 || (z == best_z1 && iw < best_iw);
    };

    for (const auto& entry : plan.entries) {
        const SizeType k  = entry.k;
        const double fk   = static_cast<double>(k);
        const double fnmk = static_cast<double>(n - k);
        const double fl_w = std::max(fl_base, eta_floor * (fk * inv_n) * v_tot);
        const double fl_o =
            std::max(fl_base, eta_floor * (fnmk * inv_n) * v_tot);

        double max_z   = std::numeric_limits<double>::lowest();
        double min_z   = std::numeric_limits<double>::max();
        SizeType i_max = 0;
        SizeType i_min = 0;
        double c_max   = 0.0;
        double v_max   = 0.0;
        bool valid_any = false;

        for (SizeType i = 0; i < n; ++i) {
            const double cw   = pc[i + k] - pc[i];
            const double dw   = pd[i + k] - pd[i];
            const double vw   = (fk * v_bar) + dw;
            const double voff = (fnmk * v_bar) - dw;
            if (!(vw > fl_w && voff > fl_o)) {
                continue;
            }
            const double z = (cw * sqrt_vtot) / std::sqrt(vw * voff);
            if (!valid_any || z > max_z) {
                max_z = z;
                i_max = i;
                c_max = cw;
                v_max = vw;
            }
            if (entry.neg_iw >= 0 && (!valid_any || z < min_z)) {
                min_z = z;
                i_min = (i + k) % n;
            }
            valid_any = true;
        }
        if (!valid_any) {
            continue;
        }
        if (entry.pos_iw >= 0) {
            if (better_z1(max_z, entry.pos_iw)) {
                best_z1          = max_z;
                best_iw          = entry.pos_iw;
                res.single_width = k;
                res.single_start = i_max;
                has_z1           = true;
            }
            // Pass 2: same-width disjoint partner when 2 * k <= n / 2
            if ((2 * k) <= half) {
                const SizeType sp = double_partner_stride(
                    static_cast<uint32_t>(n), static_cast<uint32_t>(k));
                const SizeType arc = n - (2 * k) + 1;
                const auto npart   = double_partner_count(
                    static_cast<uint32_t>(arc), static_cast<uint32_t>(sp));
                for (uint32_t t = 0; t < npart; ++t) {
                    const SizeType offs =
                        double_partner_offset(t, static_cast<uint32_t>(sp),
                                              static_cast<uint32_t>(arc));
                    const SizeType j  = (i_max + k + offs) % n;
                    const double c2_s = pc[j + k] - pc[j];
                    const double v2   = (fk * v_bar) + (pd[j + k] - pd[j]);
                    const double s2   = eval_double_anova_s2_f64(
                        c_max, v_max, c2_s, v2, v_tot, fl_base, eta_floor,
                        fk * inv_n, fk * inv_n);
                    if (s2 > res.double_s2) {
                        res.double_s2 = s2;
                        res.w1        = k;
                        res.s1        = i_max;
                        res.w2        = k;
                        res.s2        = j;
                    }
                }
            }
        }
        if (entry.neg_iw >= 0) {
            const double z_neg = -min_z;
            if (better_z1(z_neg, entry.neg_iw)) {
                best_z1          = z_neg;
                best_iw          = entry.neg_iw;
                res.single_width = n - k;
                res.single_start = i_min;
                has_z1           = true;
            }
        }
    }

    res.single_snr      = has_z1 ? best_z1 : 0.0;
    const double z1_pos = std::max(0.0, res.single_snr);
    const double z1_sq  = z1_pos * z1_pos;
    const double d2_pen = res.double_s2 - c2;
    if (d2_pen > z1_sq) {
        res.combined_snr  = std::sqrt(d2_pen);
        res.double_won    = true;
        res.winning_width = res.w1 + res.w2;
    } else {
        res.combined_snr  = z1_pos;
        res.double_won    = false;
        res.winning_width = res.single_width;
    }
    return res;
}

/// Exact penalized amplitude inversion for double_boxcar_glrt:
/// Finds amplitude `a` such that noise-free combined score
/// T(a * p_zm) = sqrt(max(0, (a * Z1)^2, a^2 * S2 - c2)) == target_snr:
///   a = min(target_snr / Z1, sqrt((target_snr^2 + c2) / S2)).
inline float compute_dts_double_amplitude(std::span<const float> profile,
                                          std::span<const SizeType> widths,
                                          float target_snr,
                                          float c2) {
    const SizeType n = profile.size();
    if (n < 4 || widths.empty()) {
        return target_snr;
    }
    std::vector<double> e(n);
    std::vector<double> v(n, 1.0);
    double sum = 0.0;
    for (SizeType i = 0; i < n; ++i) {
        sum += static_cast<double>(profile[i]);
    }
    const double mean = sum / static_cast<double>(n);
    for (SizeType i = 0; i < n; ++i) {
        e[i] = static_cast<double>(profile[i]) - mean;
    }
    const auto res =
        double_boxcar_glrt_anchored_f64(e, v, widths, static_cast<double>(c2));
    if (res.single_snr <= 0.0 && res.double_s2 <= 0.0) {
        throw std::invalid_argument(
            "compute_dts_double_amplitude: reference profile has no positive "
            "single or double boxcar score (constant profile?)");
    }
    const double t  = static_cast<double>(target_snr);
    const double a1 = (res.single_snr > 0.0) ? (t / res.single_snr) : t;
    if (res.double_s2 > 0.0) {
        const double a2 =
            std::sqrt(((t * t) + static_cast<double>(c2)) / res.double_s2);
        return static_cast<float>(std::min(a1, a2));
    }
    return static_cast<float>(a1);
}

} // namespace loki::detection::detail
