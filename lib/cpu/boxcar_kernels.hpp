#pragma once

/**
 * @file boxcar_kernels.hpp
 * @brief CPU boxcar S/N kernels shared by lib/detection/score.cpp and
 * lib/cpu/score_cpu.cpp. Internal.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include <omp.h>

#if defined(__AVX2__) && defined(__FMA__)
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#pragma GCC diagnostic ignored "-Wuninitialized"
#endif
#include <immintrin.h>
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
#endif

#include "loki/common/types.hpp"
#include "loki/detection/score.hpp"

#include "lib/cpu/simd_utils.hpp"
#include "lib/detail/utils.hpp"
#include "lib/detection/canonical_widths.hpp"
#include "lib/detection/score_variant.hpp"

namespace loki::detection::detail {

#if defined(__AVX2__) && defined(__FMA__)
/// 1 / sqrt(x) for x > 0 via legacy rsqrtss + 1 Newton-Raphson step.
/// Matches inv_sqrt_nr_avx2() bit for bit per lane.
[[gnu::always_inline]] inline float inv_sqrt_nr_scalar(float x) noexcept {
    const __m128 vx = _mm_set_ss(x);
    const __m128 r  = _mm_rsqrt_ss(vx);
    const __m128 t1 = _mm_mul_ss(vx, r);
    const __m128 t2 = _mm_fmadd_ss(r, t1, _mm_set_ss(-3.0F));
    const __m128 y  = _mm_mul_ss(t2, _mm_mul_ss(r, _mm_set_ss(-0.5F)));
    return _mm_cvtss_f32(y);
}

/// 1 / sqrt(x) for x > 0 via legacy rsqrtps + 1 Newton-Raphson step.
[[gnu::always_inline]] inline __m256 inv_sqrt_nr_avx2(__m256 x) noexcept {
    const __m256 r  = _mm256_rsqrt_ps(x);
    const __m256 t1 = _mm256_mul_ps(x, r);
    const __m256 t2 = _mm256_fmadd_ps(r, t1, _mm256_set1_ps(-3.0F));
    return _mm256_mul_ps(t2, _mm256_mul_ps(r, _mm256_set1_ps(-0.5F)));
}
#else
[[gnu::always_inline]] inline float inv_sqrt_nr_scalar(float x) noexcept {
    return 1.0F / std::sqrt(x);
}
#endif

[[gnu::always_inline]] inline float inv_sigma_scalar(float v) noexcept {
    return (v > 0.0F) ? inv_sqrt_nr_scalar(v) : 0.0F;
}

struct EvTotals {
    double e_tot{0.0};
    double v_tot{0.0};
};

/// FP64 profile totals sum_b E_b and sum_b V_b in strict bin order.
inline EvTotals ev_totals_f64(const float* __restrict__ ts_e,
                              const float* __restrict__ ts_v,
                              SizeType nbins) noexcept {
#if defined(__AVX2__) && defined(__FMA__)
    __m128d e_acc = _mm_setzero_pd();
    __m128d v_acc = _mm_setzero_pd();
    for (SizeType j = 0; j < nbins; ++j) {
        e_acc = _mm_add_sd(e_acc, _mm_cvtss_sd(e_acc, _mm_load_ss(ts_e + j)));
        v_acc = _mm_add_sd(v_acc, _mm_cvtss_sd(v_acc, _mm_load_ss(ts_v + j)));
    }
    return {.e_tot = _mm_cvtsd_f64(e_acc), .v_tot = _mm_cvtsd_f64(v_acc)};
#else
    double e_tot = 0.0;
    double v_tot = 0.0;
    for (SizeType j = 0; j < nbins; ++j) {
        e_tot += static_cast<double>(ts_e[j]);
        v_tot += static_cast<double>(ts_v[j]);
    }
    return {.e_tot = e_tot, .v_tot = v_tot};
#endif
}

struct GlrtProfileParams {
    float mu_hat{0.0F};
    float v_bar{0.0F};
    float sqrt_vtot{0.0F};
    float v_tot_f{0.0F};
    float floor_base{kGlrtEpsAbs32};
    bool valid{false};
};

/// Out-of-line so scalar and SIMD scorers see bit-identical profile params
/// under -ffast-math.
[[gnu::noinline]] inline GlrtProfileParams compute_glrt_profile_params(
    double e_tot, double v_tot, SizeType nbins) noexcept {
    if (!(v_tot > static_cast<double>(kGlrtEpsAbs32))) {
        return {};
    }
    const auto v_tot_f = static_cast<float>(v_tot);
    return {
        .mu_hat     = static_cast<float>(e_tot / v_tot),
        .v_bar      = static_cast<float>(v_tot / static_cast<double>(nbins)),
        .sqrt_vtot  = static_cast<float>(std::sqrt(v_tot)),
        .v_tot_f    = v_tot_f,
        .floor_base = std::max(kGlrtEpsAbs32, kGlrtEpsRel32 * v_tot_f),
        .valid      = true,
    };
}

struct GlrtWidthEtaFrac {
    float w{0.0F};
    float off{0.0F};
};

/// Precomputed eta_floor * (k / nbins) and eta_floor * ((nbins - k) / nbins).
/// Out-of-line for consistent rounding under -ffast-math.
[[gnu::noinline]] inline GlrtWidthEtaFrac
glrt_eta_frac(SizeType nbins, SizeType k, float eta_floor) noexcept {
    const auto fn = static_cast<float>(nbins);
    return {
        .w   = eta_floor * (static_cast<float>(k) / fn),
        .off = eta_floor * (static_cast<float>(nbins - k) / fn),
    };
}

/// Branchless e/sqrt(v) folded into the circular prefix sum. The first
/// `nbins` entries match `circular_prefix_sum` of the normalised profile, so
/// `diff_max` sees the same values as the two-pass form.
inline void ev_circular_prefix(const float* __restrict__ ts_e,
                               const float* __restrict__ ts_v,
                               float* __restrict__ psum,
                               SizeType nbins,
                               SizeType nsum) noexcept {
    float run = 0.0F;
    for (SizeType j = 0; j < nbins; ++j) {
        const float variance = ts_v[j];
        const float sample =
            (variance > 0.0F) ? (ts_e[j] / std::sqrt(variance)) : 0.0F;
        run += sample;
        psum[j] = run;
    }
    if (nsum <= nbins) {
        return;
    }
    const float last_sum          = psum[nbins - 1];
    const SizeType first_wrap_end = std::min(nsum, 2 * nbins);
    for (SizeType i = nbins; i < first_wrap_end; ++i) {
        psum[i] = psum[i - nbins] + last_sum;
    }
    if (nsum > 2 * nbins) {
        for (SizeType i = 2 * nbins; i < nsum; ++i) {
            const auto wrap_count   = i / nbins;
            const auto pos_in_cycle = i % nbins;
            psum[i] = psum[pos_in_cycle] +
                      (static_cast<float>(wrap_count) * last_sum);
        }
    }
}

/// Centered-E alpha circular prefix sum (benchmark/fallback arm):
///   mu_hat = E_tot / V_tot (FP64),
///   z_b = (V_b > 0) ? (E_b - mu_hat * V_b) * inv_sigma(V_b) : 0.
/// Returns false when !(V_tot > kGlrtEpsAbs32), in which case caller emits 0.
inline bool ev_centred_circular_prefix(const float* __restrict__ ts_e,
                                       const float* __restrict__ ts_v,
                                       float* __restrict__ psum,
                                       SizeType nbins,
                                       SizeType nsum) noexcept {
    const auto [e_tot, v_tot] = ev_totals_f64(ts_e, ts_v, nbins);
    const auto params = compute_glrt_profile_params(e_tot, v_tot, nbins);
    if (!params.valid) {
        return false;
    }
    const float mu_hat = params.mu_hat;
#if defined(__AVX2__) && defined(__FMA__)
    const __m128 mu = _mm_set_ss(mu_hat);
    __m128 run      = _mm_setzero_ps();
    for (SizeType j = 0; j < nbins; ++j) {
        const float variance = ts_v[j];
        const __m128 e_cen =
            _mm_fnmadd_ss(mu, _mm_set_ss(variance), _mm_load_ss(ts_e + j));
        run = _mm_fmadd_ss(e_cen, _mm_set_ss(inv_sigma_scalar(variance)), run);
        _mm_store_ss(psum + j, run);
    }
#else
    float run = 0.0F;
    for (SizeType j = 0; j < nbins; ++j) {
        const float variance = ts_v[j];
        const float e_cen    = std::fma(-mu_hat, variance, ts_e[j]);
        run                  = std::fma(e_cen, inv_sigma_scalar(variance), run);
        psum[j]              = run;
    }
#endif
    if (nsum <= nbins) {
        return true;
    }
    const float last_sum          = psum[nbins - 1];
    const SizeType first_wrap_end = std::min(nsum, 2 * nbins);
    for (SizeType i = nbins; i < first_wrap_end; ++i) {
        psum[i] = psum[i - nbins] + last_sum;
    }
    if (nsum > 2 * nbins) {
        for (SizeType i = 2 * nbins; i < nsum; ++i) {
            const auto wrap_count   = static_cast<float>(i / nbins);
            const auto pos_in_cycle = i % nbins;
            psum[i] = std::fma(wrap_count, last_sum, psum[pos_in_cycle]);
        }
    }
    return true;
}

/// Centered-E + Centered-V circular prefix sums P_c and P_d for the
/// heteroscedastic GLRT. Returns params.valid == false when
/// !(V_tot > kGlrtEpsAbs32).
inline GlrtProfileParams ev_glrt_circular_prefix(const float* __restrict__ ts_e,
                                                 const float* __restrict__ ts_v,
                                                 float* __restrict__ pc,
                                                 float* __restrict__ pd,
                                                 SizeType nbins,
                                                 SizeType nsum) noexcept {
    const auto [e_tot, v_tot] = ev_totals_f64(ts_e, ts_v, nbins);
    const auto params = compute_glrt_profile_params(e_tot, v_tot, nbins);
    if (!params.valid) {
        return params;
    }
    const float mu_hat = params.mu_hat;
    const float v_bar  = params.v_bar;
#if defined(__AVX2__) && defined(__FMA__)
    const __m128 mu = _mm_set_ss(mu_hat);
    const __m128 vb = _mm_set_ss(v_bar);
    __m128 run_c    = _mm_setzero_ps();
    __m128 run_d    = _mm_setzero_ps();
    for (SizeType j = 0; j < nbins; ++j) {
        const __m128 ev = _mm_load_ss(ts_e + j);
        const __m128 vv = _mm_load_ss(ts_v + j);
        run_c           = _mm_add_ss(run_c, _mm_fnmadd_ss(mu, vv, ev));
        run_d           = _mm_add_ss(run_d, _mm_sub_ss(vv, vb));
        _mm_store_ss(pc + j, run_c);
        _mm_store_ss(pd + j, run_d);
    }
#else
    float run_c = 0.0F;
    float run_d = 0.0F;
    for (SizeType j = 0; j < nbins; ++j) {
        const float v_val = ts_v[j];
        const float c_val = std::fma(-mu_hat, v_val, ts_e[j]);
        const float d_val = v_val - v_bar;
        run_c += c_val;
        run_d += d_val;
        pc[j] = run_c;
        pd[j] = run_d;
    }
#endif
    if (nsum <= nbins) {
        return params;
    }
    const float last_c            = pc[nbins - 1];
    const float last_d            = pd[nbins - 1];
    const SizeType first_wrap_end = std::min(nsum, 2 * nbins);
    for (SizeType i = nbins; i < first_wrap_end; ++i) {
        pc[i] = pc[i - nbins] + last_c;
        pd[i] = pd[i - nbins] + last_d;
    }
    if (nsum > 2 * nbins) {
        for (SizeType i = 2 * nbins; i < nsum; ++i) {
            const auto wrap_count   = static_cast<float>(i / nbins);
            const auto pos_in_cycle = i % nbins;
            pc[i] = std::fma(wrap_count, last_c, pc[pos_in_cycle]);
            pd[i] = std::fma(wrap_count, last_d, pd[pos_in_cycle]);
        }
    }
    return params;
}

struct GlrtWidthResult {
    float snr_pos{0.0F};
    float snr_neg{0.0F};
};

/// Single canonical width k <= nbins / 2 GLRT scan over start bins [0, nbins).
/// Computes max_j Z_W for width k and (when NeedNeg) -min_j Z_W for complement
/// width nbins - k. Emits 0.0F when no start bin satisfies both variance
/// floors.
template <bool NeedNeg>
inline GlrtWidthResult glrt_scan_width(const float* __restrict__ pc,
                                       const float* __restrict__ pd,
                                       SizeType nbins,
                                       SizeType k,
                                       const GlrtProfileParams& params,
                                       float eta_frac_w,
                                       float eta_frac_off) noexcept {
    const float floor_w =
        std::max(params.floor_base, eta_frac_w * params.v_tot_f);
    const float floor_off =
        std::max(params.floor_base, eta_frac_off * params.v_tot_f);

    float max_q = std::numeric_limits<float>::lowest();
    // NOLINTNEXTLINE(misc-const-correctness): written when NeedNeg
    float min_q    = std::numeric_limits<float>::max();
    bool has_valid = false;

    const float* __restrict__ pc_hi = pc + k;
    const float* __restrict__ pd_hi = pd + k;

#if defined(__AVX2__) && defined(__FMA__)
    const __m128 fk_s   = _mm_set_ss(static_cast<float>(k));
    const __m128 fnmk_s = _mm_set_ss(static_cast<float>(nbins - k));
    const __m128 vb_s   = _mm_set_ss(params.v_bar);
    const __m128 mhalf  = _mm_set_ss(-0.5F);
    const __m128 mthree = _mm_set_ss(-3.0F);
    for (SizeType j = 0; j < nbins; ++j) {
        const __m128 cw_s =
            _mm_sub_ss(_mm_load_ss(pc_hi + j), _mm_load_ss(pc + j));
        const __m128 dw_s =
            _mm_sub_ss(_mm_load_ss(pd_hi + j), _mm_load_ss(pd + j));
        const __m128 vw_s   = _mm_fmadd_ss(fk_s, vb_s, dw_s);
        const __m128 voff_s = _mm_fmsub_ss(fnmk_s, vb_s, dw_s);
        const float vw      = _mm_cvtss_f32(vw_s);
        const float voff    = _mm_cvtss_f32(voff_s);
        if (vw > floor_w && voff > floor_off) {
            const __m128 prod_s = _mm_mul_ss(vw_s, voff_s);
            const __m128 r      = _mm_rsqrt_ss(prod_s);
            const __m128 t1     = _mm_mul_ss(prod_s, r);
            const __m128 t2     = _mm_fmadd_ss(r, t1, mthree);
            const __m128 q_s =
                _mm_mul_ss(_mm_mul_ss(cw_s, mhalf), _mm_mul_ss(t2, r));
            const float q = _mm_cvtss_f32(q_s);
            has_valid     = true;
            max_q         = std::max(max_q, q);
            if constexpr (NeedNeg) {
                min_q = std::min(min_q, q);
            }
        }
    }
#else
    const float k_vbar   = static_cast<float>(k) * params.v_bar;
    const float nmk_vbar = static_cast<float>(nbins - k) * params.v_bar;
    for (SizeType j = 0; j < nbins; ++j) {
        const float cw   = pc_hi[j] - pc[j];
        const float dw   = pd_hi[j] - pd[j];
        const float vw   = k_vbar + dw;
        const float voff = nmk_vbar - dw;
        if (vw > floor_w && voff > floor_off) {
            const float q = cw * inv_sqrt_nr_scalar(vw * voff);
            has_valid     = true;
            max_q         = std::max(max_q, q);
            if constexpr (NeedNeg) {
                min_q = std::min(min_q, q);
            }
        }
    }
#endif
    if (!has_valid) {
        return {.snr_pos = 0.0F, .snr_neg = 0.0F};
    }
    if constexpr (NeedNeg) {
        return {
            .snr_pos = max_q * params.sqrt_vtot,
            .snr_neg = (-min_q) * params.sqrt_vtot,
        };
    }
    return {
        .snr_pos = max_q * params.sqrt_vtot,
        .snr_neg = 0.0F,
    };
}

/// Height h and baseline b of a boxcar of width w bins (zero mean, unit
/// square sum): snr = (h + b) * dmax - b * sum. Scalar and out of line on
/// purpose: under -ffast-math GCC vectorises float division and square root
/// with reciprocal estimates and a Newton step, a few ULPs off the exact
/// result, and whether a loop over widths is vectorised depends on the call
/// site and the target. Every scorer must see the same constants.
struct BoxcarTemplate {
    float h;
    float b;
};

[[gnu::noinline]] inline BoxcarTemplate boxcar_template(SizeType nbins,
                                                        SizeType w) noexcept {
    const float h = std::sqrt(static_cast<float>(nbins - w) /
                              static_cast<float>(nbins * w));
    return {.h = h,
            .b = static_cast<float>(w) * h / static_cast<float>(nbins - w)};
}

/// boxcar_template() for every width.
inline void boxcar_template_consts(SizeType nbins,
                                   const SizeType* __restrict__ widths,
                                   SizeType nwidths,
                                   float* __restrict__ h_vals,
                                   float* __restrict__ b_vals) noexcept {
    for (SizeType iw = 0; iw < nwidths; ++iw) {
        const auto [h, b] = boxcar_template(nbins, widths[iw]);
        h_vals[iw]        = h;
        b_vals[iw]        = b;
    }
}

struct DiffMinMax {
    float min_val;
    float max_val;
};

/// Single-pass min and max of x[i] - y[i] over i in [0, size).
inline DiffMinMax diff_min_max(const float* __restrict__ x,
                               const float* __restrict__ y,
                               SizeType size) noexcept {
    float lo = std::numeric_limits<float>::max();
    float hi = std::numeric_limits<float>::lowest();
    for (SizeType i = 0; i < size; ++i) {
        const float d = x[i] - y[i];
        lo            = std::min(lo, d);
        hi            = std::max(hi, d);
    }
    return {.min_val = lo, .max_val = hi};
}

template <bool Is3D, bool FindMax>
void snr_boxcar_impl(const float* __restrict__ folds,
                     SizeType nprofiles,
                     SizeType nbins,
                     const SizeType* __restrict__ widths,
                     SizeType nwidths,
                     float* __restrict__ scores,
                     float stdnoise      = 1.0F, // stdnoise is only used for 2D
                     int nthreads        = 1,
                     SingleBoxcarArm arm = active_single_boxcar_arm(),
                     float eta_floor     = active_glrt_eta_floor()) {
    nthreads              = std::max(nthreads, 1);
    const auto plan       = build_canonical_widths({widths, nwidths}, nbins);
    const SizeType wmax   = plan.max_k;
    const SizeType ncanon = plan.entries.size();
    const bool has_wide   = plan.has_wide;

    if constexpr (Is3D) {
        if (arm == SingleBoxcarArm::kGlrt) {
            std::vector<float> eta_frac_w(ncanon);
            std::vector<float> eta_frac_off(ncanon);
            for (SizeType ic = 0; ic < ncanon; ++ic) {
                const auto ef =
                    glrt_eta_frac(nbins, plan.entries[ic].k, eta_floor);
                eta_frac_w[ic]   = ef.w;
                eta_frac_off[ic] = ef.off;
            }
#pragma omp parallel num_threads(nthreads) default(none)                       \
    shared(folds, scores, nbins, nprofiles, nwidths, wmax, ncanon, plan,       \
               eta_frac_w, eta_frac_off)
            {
                std::vector<float> pc(nbins + wmax, 0.0F);
                std::vector<float> pd(nbins + wmax, 0.0F);
#pragma omp for
                for (SizeType i = 0; i < nprofiles; ++i) {
                    const SizeType base_idx            = i * 2 * nbins;
                    const float* __restrict__ ts_e_ptr = folds + base_idx;
                    const float* __restrict__ ts_v_ptr =
                        folds + base_idx + nbins;
                    const auto params =
                        ev_glrt_circular_prefix(ts_e_ptr, ts_v_ptr, pc.data(),
                                                pd.data(), nbins, nbins + wmax);
                    if (!params.valid) {
                        if constexpr (FindMax) {
                            scores[i] = 0.0F;
                        } else {
                            std::fill_n(scores + (i * nwidths), nwidths, 0.0F);
                        }
                        continue;
                    }
                    // NOLINTNEXTLINE(misc-const-correctness): written when FindMax
                    float max_snr = (ncanon > 0)
                                        ? std::numeric_limits<float>::lowest()
                                        : 0.0F;
                    for (SizeType ic = 0; ic < ncanon; ++ic) {
                        const auto& entry = plan.entries[ic];
                        if (entry.neg_iw >= 0) {
                            const auto [snr_pos, snr_neg] =
                                glrt_scan_width<true>(
                                    pc.data(), pd.data(), nbins, entry.k,
                                    params, eta_frac_w[ic], eta_frac_off[ic]);
                            if (entry.pos_iw >= 0) {
                                if constexpr (FindMax) {
                                    max_snr = std::max(max_snr, snr_pos);
                                } else {
                                    scores[(i * nwidths) +
                                           static_cast<SizeType>(
                                               entry.pos_iw)] = snr_pos;
                                }
                            }
                            if constexpr (FindMax) {
                                max_snr = std::max(max_snr, snr_neg);
                            } else {
                                scores[(i * nwidths) +
                                       static_cast<SizeType>(entry.neg_iw)] =
                                    snr_neg;
                            }
                        } else {
                            const auto [snr_pos, snr_neg] =
                                glrt_scan_width<false>(
                                    pc.data(), pd.data(), nbins, entry.k,
                                    params, eta_frac_w[ic], eta_frac_off[ic]);
                            (void)snr_neg;
                            if constexpr (FindMax) {
                                max_snr = std::max(max_snr, snr_pos);
                            } else {
                                scores[(i * nwidths) +
                                       static_cast<SizeType>(entry.pos_iw)] =
                                    snr_pos;
                            }
                        }
                    }
                    if constexpr (FindMax) {
                        scores[i] = max_snr;
                    }
                }
            }
            return;
        }
    } else {
        (void)arm;
        (void)eta_floor;
    }

    // Precompute template parameters (h, b) for canonical widths
    std::vector<SizeType> cwidths(ncanon);
    for (SizeType ic = 0; ic < ncanon; ++ic) {
        cwidths[ic] = plan.entries[ic].k;
    }
    std::vector<float> h_vals(ncanon);
    std::vector<float> b_vals(ncanon);
    boxcar_template_consts(nbins, cwidths.data(), ncanon, h_vals.data(),
                           b_vals.data());
    const float inv_stdnoise = Is3D ? 1.0F : (1.0F / stdnoise);
    const bool centred_alpha = Is3D && (arm == SingleBoxcarArm::kCentredAlpha);

#pragma omp parallel num_threads(nthreads) default(none)                       \
    shared(folds, scores, nbins, nprofiles, nwidths, wmax, ncanon, has_wide,   \
               plan, cwidths, h_vals, b_vals, inv_stdnoise, centred_alpha)
    {
        // Thread-local buffers
        std::vector<float> psum(nbins + wmax, 0.0F);

#pragma omp for
        for (SizeType i = 0; i < nprofiles; ++i) {
            if constexpr (Is3D) {
                const SizeType base_idx            = i * 2 * nbins;
                const float* __restrict__ ts_e_ptr = folds + base_idx;
                const float* __restrict__ ts_v_ptr = folds + base_idx + nbins;
                if (centred_alpha) {
                    if (!ev_centred_circular_prefix(ts_e_ptr, ts_v_ptr,
                                                    psum.data(), nbins,
                                                    nbins + wmax)) {
                        if constexpr (FindMax) {
                            scores[i] = 0.0F;
                        } else {
                            std::fill_n(scores + (i * nwidths), nwidths, 0.0F);
                        }
                        continue;
                    }
                } else {
                    ev_circular_prefix(ts_e_ptr, ts_v_ptr, psum.data(), nbins,
                                       nbins + wmax);
                }
            } else {
                const float* fold_ptr = folds + (i * nbins);
                utils::circular_prefix_sum(fold_ptr, psum.data(), nbins,
                                           nbins + wmax);
            }
            const float sum                    = psum[nbins - 1];
            const float* __restrict__ psum_ptr = psum.data();

            // Compute SNR for each width, find maximum
            // NOLINTNEXTLINE(misc-const-correctness): written when FindMax
            float max_snr = std::numeric_limits<float>::lowest();
            if (!has_wide) {
                for (SizeType iw = 0; iw < ncanon; ++iw) {
                    const auto dmax = utils::diff_max(psum_ptr + cwidths[iw],
                                                      psum_ptr, nbins);
                    const float snr_base =
                        ((h_vals[iw] + b_vals[iw]) * dmax) - (b_vals[iw] * sum);
                    const float snr = snr_base * inv_stdnoise;
                    if constexpr (FindMax) {
                        max_snr = std::max(max_snr, snr);
                    } else {
                        scores[(i * nwidths) + iw] = snr;
                    }
                }
            } else {
                for (SizeType ic = 0; ic < ncanon; ++ic) {
                    const auto& entry = plan.entries[ic];
                    const float hb    = h_vals[ic] + b_vals[ic];
                    const float b_sum = b_vals[ic] * sum;
                    if (entry.neg_iw >= 0) {
                        const auto [dmin, dmax] =
                            diff_min_max(psum_ptr + entry.k, psum_ptr, nbins);
                        if (entry.pos_iw >= 0) {
                            const float snr_pos =
                                ((hb * dmax) - b_sum) * inv_stdnoise;
                            if constexpr (FindMax) {
                                max_snr = std::max(max_snr, snr_pos);
                            } else {
                                scores[(i * nwidths) +
                                       static_cast<SizeType>(entry.pos_iw)] =
                                    snr_pos;
                            }
                        }
                        const float snr_neg =
                            (b_sum - (hb * dmin)) * inv_stdnoise;
                        if constexpr (FindMax) {
                            max_snr = std::max(max_snr, snr_neg);
                        } else {
                            scores[(i * nwidths) + static_cast<SizeType>(
                                                       entry.neg_iw)] = snr_neg;
                        }
                    } else {
                        const auto dmax = utils::diff_max(psum_ptr + entry.k,
                                                          psum_ptr, nbins);
                        const float snr = ((hb * dmax) - b_sum) * inv_stdnoise;
                        if constexpr (FindMax) {
                            max_snr = std::max(max_snr, snr);
                        } else {
                            scores[(i * nwidths) +
                                   static_cast<SizeType>(entry.pos_iw)] = snr;
                        }
                    }
                }
            }
            if constexpr (FindMax) {
                scores[i] = max_snr;
            }
        }
    }
}

/**
 * @brief Boxcar S/N of (e, v) profiles, several profiles per SIMD register.
 *
 * Per profile the arithmetic is the scalar scorer's (`ev_circular_prefix` +
 * `diff_max`) as GCC emits it under -ffast-math: x = e * rsqrt(v) with the
 * legacy `rsqrtps` estimate and one Newton step, fused into the running
 * prefix sum (one FMA per bin). Each SIMD lane owns one profile, so the
 * sequential scan is kept bit for bit, and its latency is hidden across 16
 * profiles in flight. Holds per-thread scratch for one (nbins, widths);
 * reuse it across calls. Without AVX2/FMA it scores profile by profile.
 */
class BoxcarScorer3D {
public:
    BoxcarScorer3D(SizeType nbins,
                   const SizeType* widths,
                   SizeType nwidths,
                   SingleBoxcarArm arm = active_single_boxcar_arm(),
                   float eta_floor     = active_glrt_eta_floor())
        : m_nbins(nbins),
          m_widths(widths, widths + nwidths),
          m_canon(build_canonical_widths({widths, nwidths}, nbins)),
          m_wmax(m_canon.max_k),
          m_arm(arm),
          m_psum((nbins + m_wmax) * kGroup) {
        const SizeType nc = m_canon.entries.size();
        if (m_arm == SingleBoxcarArm::kGlrt) {
            m_eta_frac_w.resize(nc);
            m_eta_frac_off.resize(nc);
            for (SizeType ic = 0; ic < nc; ++ic) {
                const auto ef =
                    glrt_eta_frac(nbins, m_canon.entries[ic].k, eta_floor);
                m_eta_frac_w[ic]   = ef.w;
                m_eta_frac_off[ic] = ef.off;
            }
            m_psum_d.resize((nbins + m_wmax) * kGroup);
        } else {
            m_hb.resize(nc);
            m_b.resize(nc);
            std::vector<SizeType> cwidths(nc);
            for (SizeType ic = 0; ic < nc; ++ic) {
                cwidths[ic] = m_canon.entries[ic].k;
            }
            std::vector<float> h(nc);
            boxcar_template_consts(nbins, cwidths.data(), nc, h.data(),
                                   m_b.data());
            for (SizeType ic = 0; ic < nc; ++ic) {
                m_hb[ic] = h[ic] + m_b[ic];
            }
            m_max.resize(nc * kGroup);
            if (m_canon.has_wide) {
                m_min.resize(nc * kGroup);
            }
#if defined(__AVX2__) && defined(__FMA__)
            if (m_arm == SingleBoxcarArm::kCentredAlpha) {
                m_psum_d.resize(nbins * kGroup);
            }
#endif
        }
        m_snr.resize(nwidths * kGroup);
        m_dummy.assign(2 * nbins, 1.0F);
        std::fill_n(m_dummy.begin(), nbins, 0.0F);
    }

    [[nodiscard]] SizeType nwidths() const noexcept { return m_widths.size(); }

    /// Calls emit(profile, iw, snr) for every profile in [0, nprofiles) and
    /// width, in (profile, width) order. Profiles are [n][e, v][nbins].
    template <typename Emit>
    void
    score(const float* __restrict__ folds, SizeType nprofiles, Emit&& emit) {
        const SizeType nw = m_widths.size();
        for (SizeType p0 = 0; p0 < nprofiles; p0 += kGroup) {
            const SizeType nvalid = std::min(kGroup, nprofiles - p0);
            score_group(folds + (p0 * 2 * m_nbins), nvalid);
            for (SizeType lane = 0; lane < nvalid; ++lane) {
                for (SizeType iw = 0; iw < nw; ++iw) {
                    emit(p0 + lane, iw, m_snr[(iw * kGroup) + lane]);
                }
            }
        }
    }

    /// Max over widths of score(): out[p] for every profile in
    /// [0, nprofiles). Bit-identical to the scalar max scorer
    /// (`snr_boxcar_3d_max*`), whose per-width S/N score() reproduces.
    void score_max(const float* __restrict__ folds,
                   SizeType nprofiles,
                   float* __restrict__ out) {
        for (SizeType p0 = 0; p0 < nprofiles; p0 += kGroup) {
            const SizeType nvalid = std::min(kGroup, nprofiles - p0);
            score_group(folds + (p0 * 2 * m_nbins), nvalid);
            group_max(out + p0, nvalid);
        }
    }

    /// Lane stride of score_lanes() input.
    static constexpr SizeType kLaneStride = 16;

    /// As score(), for nvalid <= kLaneStride profiles given in lane layout:
    /// e and v are [nbins][kLaneStride], lane = profile (lane_fft output).
    /// The same arithmetic per profile, without the transposes.
    template <typename Emit>
    void score_lanes(const float* __restrict__ e,
                     const float* __restrict__ v,
                     SizeType nvalid,
                     Emit&& emit) {
        const SizeType nw = m_widths.size();
#if defined(__AVX2__) && defined(__FMA__)
        static_assert(kGroup == kLaneStride);
        scan_lanes(e, v);
        finish_group();
        for (SizeType lane = 0; lane < nvalid; ++lane) {
            for (SizeType iw = 0; iw < nw; ++iw) {
                emit(lane, iw, m_snr[(iw * kGroup) + lane]);
            }
        }
#else
        const SizeType nbins = m_nbins;
        for (SizeType lane = 0; lane < nvalid; ++lane) {
            for (SizeType j = 0; j < nbins; ++j) {
                m_row[j]         = e[(j * kLaneStride) + lane];
                m_row[nbins + j] = v[(j * kLaneStride) + lane];
            }
            score_group(m_row.data(), 1);
            for (SizeType iw = 0; iw < nw; ++iw) {
                emit(lane, iw, m_snr[iw]);
            }
        }
#endif
    }

    /// Max over widths of score_lanes(): out[lane] for lane < nvalid.
    void score_lanes_max(const float* __restrict__ e,
                         const float* __restrict__ v,
                         SizeType nvalid,
                         float* __restrict__ out) {
#if defined(__AVX2__) && defined(__FMA__)
        scan_lanes(e, v);
        finish_group();
        group_max(out, nvalid);
#else
        const SizeType nbins = m_nbins;
        for (SizeType lane = 0; lane < nvalid; ++lane) {
            for (SizeType j = 0; j < nbins; ++j) {
                m_row[j]         = e[(j * kLaneStride) + lane];
                m_row[nbins + j] = v[(j * kLaneStride) + lane];
            }
            score_group(m_row.data(), 1);
            group_max(out + lane, 1);
        }
#endif
    }

private:
#if defined(__AVX2__) && defined(__FMA__)
    static constexpr SizeType kGroup = 16; // two 8-lane chains in flight
#else
    static constexpr SizeType kGroup = 1;
#endif
    SizeType m_nbins;
    std::vector<SizeType> m_widths;
    CanonicalWidthPlan m_canon;
    SizeType m_wmax;
    SingleBoxcarArm m_arm;
    std::vector<float>
        m_hb; // h + b per canonical width (alpha / centred_alpha)
    std::vector<float> m_b;
    std::vector<float> m_eta_frac_w;   // eta_floor * (k / nbins) (glrt)
    std::vector<float> m_eta_frac_off; // eta_floor * ((nbins - k) / nbins)
    // 64-byte aligned, so a [kGroup] row is one cache line (no split loads).
    utils::UninitVector<float> m_psum;   // [nbins + wmax][kGroup] (P_z or P_c)
    utils::UninitVector<float> m_psum_d; // [nbins + wmax][kGroup] (P_d or v_t)
    utils::UninitVector<float> m_snr;    // [width][kGroup]
    utils::UninitVector<float> m_max;    // [canon_width][kGroup] running maxima
    utils::UninitVector<float>
        m_min; // [canon_width][kGroup] running minima (if has_wide)
    std::vector<float> m_dummy; // e = 0, v = 1: pads the last group
#if defined(__AVX2__) && defined(__FMA__)
    std::array<float, kGroup> m_lane_v_bar{};
    std::array<float, kGroup> m_lane_sqrt_vtot{};
    std::array<float, kGroup> m_lane_v_tot{};
    std::array<float, kGroup> m_lane_floor_base{};
    std::array<uint32_t, kGroup> m_lane_valid_mask{};
#else
    std::vector<float> m_row = std::vector<float>(2 * m_nbins);
#endif

    /// Max over widths of the scored group in m_snr (exact in any order).
    void group_max(float* __restrict__ out, SizeType nvalid) const noexcept {
        std::array<float, kGroup> mx{};
        mx.fill(std::numeric_limits<float>::lowest());
        for (SizeType iw = 0; iw < m_widths.size(); ++iw) {
            const float* snr = m_snr.data() + (iw * kGroup);
            for (SizeType lane = 0; lane < kGroup; ++lane) {
                mx[lane] = std::max(mx[lane], snr[lane]);
            }
        }
        // nvalid <= kGroup at every call; the min lets GCC see the bound.
        std::copy_n(mx.begin(), std::min(nvalid, kGroup), out);
    }

#if defined(__AVX2__) && defined(__FMA__)
    /// Transpose an 8 x 8 block: rows[r][c0 + c] -> dst[c * stride + r].
    [[gnu::always_inline]] static void transpose8(const float* const* rows,
                                                  SizeType c0,
                                                  float* dst,
                                                  SizeType stride) noexcept {
        std::array<const float*, 8> in{};
        std::array<float*, 8> out{};
        for (SizeType r = 0; r < 8; ++r) {
            in[r]  = rows[r] + c0;
            out[r] = dst + (r * stride);
        }
        simd_utils::transpose8x8(in.data(), out.data());
    }

    /// Normalised sample e * y, y = rsqrt(v) refined: the scalar lowering.
    static __m256 inv_sigma(__m256 v) noexcept {
        // v <= 0 contributes nothing (the scalar code skips the add).
        return _mm256_and_ps(inv_sqrt_nr_avx2(v),
                             _mm256_cmp_ps(v, _mm256_setzero_ps(), _CMP_GT_OQ));
    }

    [[gnu::noinline]] static void scan_block(float* __restrict__ ps_block,
                                             const float* __restrict__ vt_block,
                                             SizeType ncol,
                                             __m256& run0,
                                             __m256& run1) noexcept {
        for (SizeType c = 0; c < ncol; ++c) {
            float* row        = ps_block + (c * kGroup);
            const float* vrow = vt_block + (c * kGroup);
            run0 = _mm256_fmadd_ps(_mm256_loadu_ps(row),
                                   inv_sigma(_mm256_loadu_ps(vrow)), run0);
            run1 = _mm256_fmadd_ps(_mm256_loadu_ps(row + 8),
                                   inv_sigma(_mm256_loadu_ps(vrow + 8)), run1);
            _mm256_storeu_ps(row, run0);
            _mm256_storeu_ps(row + 8, run1);
        }
    }

    void score_group(const float* __restrict__ folds, SizeType nvalid) {
        const SizeType nbins = m_nbins;
        std::array<const float*, kGroup> rows_e{};
        std::array<const float*, kGroup> rows_v{};
        for (SizeType lane = 0; lane < kGroup; ++lane) {
            const float* row =
                lane < nvalid ? folds + (lane * 2 * nbins) : m_dummy.data();
            rows_e[lane] = row;
            rows_v[lane] = row + nbins;
        }
        float* ps            = m_psum.data();
        const SizeType nfull = nbins - (nbins % 8);
        if (m_arm == SingleBoxcarArm::kAlpha) {
            // Transpose e into psum[bin][lane] and v into the scratch tail; the
            // scan then overwrites psum in place. Blocks are 8 columns: a 16x16
            // transpose step measured 1-4% slower (Zen 4, nbins 64..256).
            __m256 run0 = _mm256_setzero_ps();
            __m256 run1 = _mm256_setzero_ps();
            std::array<float, 8 * kGroup> vt{};
            for (SizeType c0 = 0; c0 < nbins;) {
                const SizeType ncol = std::min<SizeType>(8, nbins - c0);
                if (c0 < nfull) {
                    transpose8(rows_e.data(), c0, ps + (c0 * kGroup), kGroup);
                    transpose8(rows_e.data() + 8, c0, ps + (c0 * kGroup) + 8,
                               kGroup);
                    transpose8(rows_v.data(), c0, vt.data(), kGroup);
                    transpose8(rows_v.data() + 8, c0, vt.data() + 8, kGroup);
                } else {
                    for (SizeType c = 0; c < ncol; ++c) {
                        for (SizeType lane = 0; lane < kGroup; ++lane) {
                            ps[((c0 + c) * kGroup) + lane] =
                                rows_e[lane][c0 + c];
                            vt[(c * kGroup) + lane] = rows_v[lane][c0 + c];
                        }
                    }
                }
                scan_block(ps + (c0 * kGroup), vt.data(), ncol, run0, run1);
                c0 += ncol;
            }
            finish_group_alpha();
            return;
        }

        // Transpose e -> m_psum and v -> m_psum_d, then run the lane scanner
        // in place so row-layout and lane-layout share identical arithmetic.
        float* pv = m_psum_d.data();
        for (SizeType c0 = 0; c0 < nbins;) {
            const SizeType ncol = std::min<SizeType>(8, nbins - c0);
            if (c0 < nfull) {
                transpose8(rows_e.data(), c0, ps + (c0 * kGroup), kGroup);
                transpose8(rows_e.data() + 8, c0, ps + (c0 * kGroup) + 8,
                           kGroup);
                transpose8(rows_v.data(), c0, pv + (c0 * kGroup), kGroup);
                transpose8(rows_v.data() + 8, c0, pv + (c0 * kGroup) + 8,
                           kGroup);
            } else {
                for (SizeType c = 0; c < ncol; ++c) {
                    for (SizeType lane = 0; lane < kGroup; ++lane) {
                        ps[((c0 + c) * kGroup) + lane] = rows_e[lane][c0 + c];
                        pv[((c0 + c) * kGroup) + lane] = rows_v[lane][c0 + c];
                    }
                }
            }
            c0 += ncol;
        }
        scan_lanes(ps, pv);
        finish_group();
    }

    /// Accumulate FP64 totals and populate per-lane GLRT profile parameters.
    void compute_lane_params(const float* e,
                             const float* v,
                             std::array<float, kGroup>& mu_out) noexcept {
        __m256d et0 = _mm256_setzero_pd();
        __m256d et1 = _mm256_setzero_pd();
        __m256d et2 = _mm256_setzero_pd();
        __m256d et3 = _mm256_setzero_pd();
        __m256d vt0 = _mm256_setzero_pd();
        __m256d vt1 = _mm256_setzero_pd();
        __m256d vt2 = _mm256_setzero_pd();
        __m256d vt3 = _mm256_setzero_pd();
        for (SizeType j = 0; j < m_nbins; ++j) {
            const float* erow = e + (j * kGroup);
            const float* vrow = v + (j * kGroup);
            et0 = _mm256_add_pd(et0, _mm256_cvtps_pd(_mm_loadu_ps(erow)));
            et1 = _mm256_add_pd(et1, _mm256_cvtps_pd(_mm_loadu_ps(erow + 4)));
            et2 = _mm256_add_pd(et2, _mm256_cvtps_pd(_mm_loadu_ps(erow + 8)));
            et3 = _mm256_add_pd(et3, _mm256_cvtps_pd(_mm_loadu_ps(erow + 12)));
            vt0 = _mm256_add_pd(vt0, _mm256_cvtps_pd(_mm_loadu_ps(vrow)));
            vt1 = _mm256_add_pd(vt1, _mm256_cvtps_pd(_mm_loadu_ps(vrow + 4)));
            vt2 = _mm256_add_pd(vt2, _mm256_cvtps_pd(_mm_loadu_ps(vrow + 8)));
            vt3 = _mm256_add_pd(vt3, _mm256_cvtps_pd(_mm_loadu_ps(vrow + 12)));
        }
        std::array<double, kGroup> e_tot{};
        std::array<double, kGroup> v_tot{};
        _mm256_storeu_pd(e_tot.data(), et0);
        _mm256_storeu_pd(e_tot.data() + 4, et1);
        _mm256_storeu_pd(e_tot.data() + 8, et2);
        _mm256_storeu_pd(e_tot.data() + 12, et3);
        _mm256_storeu_pd(v_tot.data(), vt0);
        _mm256_storeu_pd(v_tot.data() + 4, vt1);
        _mm256_storeu_pd(v_tot.data() + 8, vt2);
        _mm256_storeu_pd(v_tot.data() + 12, vt3);
        for (SizeType lane = 0; lane < kGroup; ++lane) {
            const auto p =
                compute_glrt_profile_params(e_tot[lane], v_tot[lane], m_nbins);
            mu_out[lane]            = p.mu_hat;
            m_lane_v_bar[lane]      = p.v_bar;
            m_lane_sqrt_vtot[lane]  = p.sqrt_vtot;
            m_lane_v_tot[lane]      = p.v_tot_f;
            m_lane_floor_base[lane] = p.floor_base;
            m_lane_valid_mask[lane] = p.valid ? 0xFFFFFFFFU : 0U;
        }
    }

    /// The prefix scan of score_group() on lane-layout e and v.
    /// Supports in-place scanning (e == m_psum.data(), v == m_psum_d.data()).
    void scan_lanes(const float* e, const float* v) noexcept {
        if (m_arm == SingleBoxcarArm::kGlrt) {
            std::array<float, kGroup> mu_arr{};
            compute_lane_params(e, v, mu_arr);
            const __m256 mu0 = _mm256_loadu_ps(mu_arr.data());
            const __m256 mu1 = _mm256_loadu_ps(mu_arr.data() + 8);
            const __m256 vb0 = _mm256_loadu_ps(m_lane_v_bar.data());
            const __m256 vb1 = _mm256_loadu_ps(m_lane_v_bar.data() + 8);
            __m256 rc0       = _mm256_setzero_ps();
            __m256 rc1       = _mm256_setzero_ps();
            __m256 rd0       = _mm256_setzero_ps();
            __m256 rd1       = _mm256_setzero_ps();
            float* pc        = m_psum.data();
            float* pd        = m_psum_d.data();
            for (SizeType j = 0; j < m_nbins; ++j) {
                const SizeType at = j * kGroup;
                const __m256 e0   = _mm256_loadu_ps(e + at);
                const __m256 e1   = _mm256_loadu_ps(e + at + 8);
                const __m256 v0   = _mm256_loadu_ps(v + at);
                const __m256 v1   = _mm256_loadu_ps(v + at + 8);
                rc0 = _mm256_add_ps(rc0, _mm256_fnmadd_ps(mu0, v0, e0));
                rc1 = _mm256_add_ps(rc1, _mm256_fnmadd_ps(mu1, v1, e1));
                rd0 = _mm256_add_ps(rd0, _mm256_sub_ps(v0, vb0));
                rd1 = _mm256_add_ps(rd1, _mm256_sub_ps(v1, vb1));
                _mm256_storeu_ps(pc + at, rc0);
                _mm256_storeu_ps(pc + at + 8, rc1);
                _mm256_storeu_ps(pd + at, rd0);
                _mm256_storeu_ps(pd + at + 8, rd1);
            }
            return;
        }
        if (m_arm == SingleBoxcarArm::kCentredAlpha) {
            std::array<float, kGroup> mu_arr{};
            compute_lane_params(e, v, mu_arr);
            const __m256 mu0 = _mm256_loadu_ps(mu_arr.data());
            const __m256 mu1 = _mm256_loadu_ps(mu_arr.data() + 8);
            __m256 run0      = _mm256_setzero_ps();
            __m256 run1      = _mm256_setzero_ps();
            float* ps        = m_psum.data();
            for (SizeType j = 0; j < m_nbins; ++j) {
                const SizeType at = j * kGroup;
                const __m256 e0   = _mm256_loadu_ps(e + at);
                const __m256 e1   = _mm256_loadu_ps(e + at + 8);
                const __m256 v0   = _mm256_loadu_ps(v + at);
                const __m256 v1   = _mm256_loadu_ps(v + at + 8);
                const __m256 c0   = _mm256_fnmadd_ps(mu0, v0, e0);
                const __m256 c1   = _mm256_fnmadd_ps(mu1, v1, e1);
                run0              = _mm256_fmadd_ps(c0, inv_sigma(v0), run0);
                run1              = _mm256_fmadd_ps(c1, inv_sigma(v1), run1);
                _mm256_storeu_ps(ps + at, run0);
                _mm256_storeu_ps(ps + at + 8, run1);
            }
            return;
        }
        float* ps   = m_psum.data();
        __m256 run0 = _mm256_setzero_ps();
        __m256 run1 = _mm256_setzero_ps();
        for (SizeType j = 0; j < m_nbins; ++j) {
            const SizeType at = j * kGroup;
            run0 = _mm256_fmadd_ps(_mm256_loadu_ps(e + at),
                                   inv_sigma(_mm256_loadu_ps(v + at)), run0);
            run1 =
                _mm256_fmadd_ps(_mm256_loadu_ps(e + at + 8),
                                inv_sigma(_mm256_loadu_ps(v + at + 8)), run1);
            _mm256_storeu_ps(ps + at, run0);
            _mm256_storeu_ps(ps + at + 8, run1);
        }
    }

    void finish_group() noexcept {
        if (m_arm == SingleBoxcarArm::kGlrt) {
            finish_group_glrt();
        } else {
            finish_group_alpha();
        }
    }

    /// Circular extension and per-width heteroscedastic GLRT scan across all 16
    /// lanes in parallel.
    void finish_group_glrt() noexcept {
        const SizeType nbins     = m_nbins;
        float* __restrict__ pc   = m_psum.data();
        float* __restrict__ pd   = m_psum_d.data();
        const SizeType nsum      = nbins + m_wmax;
        const SizeType first_end = std::min(nsum, 2 * nbins);
        const float* last_c      = pc + ((nbins - 1) * kGroup);
        const float* last_d      = pd + ((nbins - 1) * kGroup);
        for (SizeType i = nbins; i < first_end; ++i) {
            for (SizeType lane = 0; lane < kGroup; ++lane) {
                pc[(i * kGroup) + lane] =
                    pc[((i - nbins) * kGroup) + lane] + last_c[lane];
                pd[(i * kGroup) + lane] =
                    pd[((i - nbins) * kGroup) + lane] + last_d[lane];
            }
        }
        for (SizeType i = 2 * nbins; i < nsum; ++i) {
            const auto wraps = static_cast<float>(i / nbins);
            for (SizeType lane = 0; lane < kGroup; ++lane) {
                pc[(i * kGroup) + lane] = std::fma(
                    wraps, last_c[lane], pc[((i % nbins) * kGroup) + lane]);
                pd[(i * kGroup) + lane] = std::fma(
                    wraps, last_d[lane], pd[((i % nbins) * kGroup) + lane]);
            }
        }

        const __m256 vb0  = _mm256_loadu_ps(m_lane_v_bar.data());
        const __m256 vb1  = _mm256_loadu_ps(m_lane_v_bar.data() + 8);
        const __m256 sqv0 = _mm256_loadu_ps(m_lane_sqrt_vtot.data());
        const __m256 sqv1 = _mm256_loadu_ps(m_lane_sqrt_vtot.data() + 8);
        const __m256 vt0  = _mm256_loadu_ps(m_lane_v_tot.data());
        const __m256 vt1  = _mm256_loadu_ps(m_lane_v_tot.data() + 8);
        const __m256 fb0  = _mm256_loadu_ps(m_lane_floor_base.data());
        const __m256 fb1  = _mm256_loadu_ps(m_lane_floor_base.data() + 8);
        const __m256 vp0  = _mm256_castsi256_ps(_mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(m_lane_valid_mask.data())));
        const __m256 vp1  = _mm256_castsi256_ps(_mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(m_lane_valid_mask.data() + 8)));
        const __m256 lowest_v =
            _mm256_set1_ps(std::numeric_limits<float>::lowest());
        const __m256 max_v = _mm256_set1_ps(std::numeric_limits<float>::max());
        const __m256 one_v = _mm256_set1_ps(1.0F);
        const __m256 mhalf_v  = _mm256_set1_ps(-0.5F);
        const __m256 mthree_v = _mm256_set1_ps(-3.0F);
        const __m256 sign_v = _mm256_castsi256_ps(_mm256_set1_epi32(INT32_MIN));

        const SizeType nc = m_canon.entries.size();
        for (SizeType ic = 0; ic < nc; ++ic) {
            const auto& entry   = m_canon.entries[ic];
            const SizeType k    = entry.k;
            const SizeType off  = k * kGroup;
            const __m256 fk_v   = _mm256_set1_ps(static_cast<float>(k));
            const __m256 fnmk_v = _mm256_set1_ps(static_cast<float>(nbins - k));
            const __m256 ew_v   = _mm256_set1_ps(m_eta_frac_w[ic]);
            const __m256 eo_v   = _mm256_set1_ps(m_eta_frac_off[ic]);
            const __m256 fw0    = _mm256_max_ps(fb0, _mm256_mul_ps(ew_v, vt0));
            const __m256 fw1    = _mm256_max_ps(fb1, _mm256_mul_ps(ew_v, vt1));
            const __m256 fo0    = _mm256_max_ps(fb0, _mm256_mul_ps(eo_v, vt0));
            const __m256 fo1    = _mm256_max_ps(fb1, _mm256_mul_ps(eo_v, vt1));

            __m256 acc_max0 = lowest_v;
            __m256 acc_max1 = lowest_v;
            __m256 hv0      = _mm256_setzero_ps();
            __m256 hv1      = _mm256_setzero_ps();

            if (entry.neg_iw >= 0) {
                __m256 acc_min0 = max_v;
                __m256 acc_min1 = max_v;
                for (SizeType j = 0; j < nbins; ++j) {
                    const SizeType at = j * kGroup;
                    const __m256 cw0 =
                        _mm256_sub_ps(_mm256_loadu_ps(pc + at + off),
                                      _mm256_loadu_ps(pc + at));
                    const __m256 cw1 =
                        _mm256_sub_ps(_mm256_loadu_ps(pc + at + off + 8),
                                      _mm256_loadu_ps(pc + at + 8));
                    const __m256 dw0 =
                        _mm256_sub_ps(_mm256_loadu_ps(pd + at + off),
                                      _mm256_loadu_ps(pd + at));
                    const __m256 dw1 =
                        _mm256_sub_ps(_mm256_loadu_ps(pd + at + off + 8),
                                      _mm256_loadu_ps(pd + at + 8));
                    const __m256 vw0   = _mm256_fmadd_ps(fk_v, vb0, dw0);
                    const __m256 vw1   = _mm256_fmadd_ps(fk_v, vb1, dw1);
                    const __m256 voff0 = _mm256_fmsub_ps(fnmk_v, vb0, dw0);
                    const __m256 voff1 = _mm256_fmsub_ps(fnmk_v, vb1, dw1);

                    const __m256 valid0 = _mm256_and_ps(
                        vp0,
                        _mm256_and_ps(_mm256_cmp_ps(vw0, fw0, _CMP_GT_OQ),
                                      _mm256_cmp_ps(voff0, fo0, _CMP_GT_OQ)));
                    const __m256 valid1 = _mm256_and_ps(
                        vp1,
                        _mm256_and_ps(_mm256_cmp_ps(vw1, fw1, _CMP_GT_OQ),
                                      _mm256_cmp_ps(voff1, fo1, _CMP_GT_OQ)));

                    const __m256 prod0 = _mm256_blendv_ps(
                        one_v, _mm256_mul_ps(vw0, voff0), valid0);
                    const __m256 prod1 = _mm256_blendv_ps(
                        one_v, _mm256_mul_ps(vw1, voff1), valid1);
                    const __m256 r0 = _mm256_rsqrt_ps(prod0);
                    const __m256 r1 = _mm256_rsqrt_ps(prod1);
                    const __m256 t20 =
                        _mm256_fmadd_ps(r0, _mm256_mul_ps(prod0, r0), mthree_v);
                    const __m256 t21 =
                        _mm256_fmadd_ps(r1, _mm256_mul_ps(prod1, r1), mthree_v);
                    const __m256 q0 = _mm256_mul_ps(_mm256_mul_ps(cw0, mhalf_v),
                                                    _mm256_mul_ps(t20, r0));
                    const __m256 q1 = _mm256_mul_ps(_mm256_mul_ps(cw1, mhalf_v),
                                                    _mm256_mul_ps(t21, r1));

                    hv0      = _mm256_or_ps(hv0, valid0);
                    hv1      = _mm256_or_ps(hv1, valid1);
                    acc_max0 = _mm256_max_ps(
                        acc_max0, _mm256_blendv_ps(lowest_v, q0, valid0));
                    acc_max1 = _mm256_max_ps(
                        acc_max1, _mm256_blendv_ps(lowest_v, q1, valid1));
                    acc_min0 = _mm256_min_ps(
                        acc_min0, _mm256_blendv_ps(max_v, q0, valid0));
                    acc_min1 = _mm256_min_ps(
                        acc_min1, _mm256_blendv_ps(max_v, q1, valid1));
                }
                if (entry.pos_iw >= 0) {
                    float* dst = m_snr.data() +
                                 (static_cast<SizeType>(entry.pos_iw) * kGroup);
                    _mm256_storeu_ps(
                        dst, _mm256_mul_ps(_mm256_and_ps(hv0, acc_max0), sqv0));
                    _mm256_storeu_ps(
                        dst + 8,
                        _mm256_mul_ps(_mm256_and_ps(hv1, acc_max1), sqv1));
                }
                float* dst_neg = m_snr.data() +
                                 (static_cast<SizeType>(entry.neg_iw) * kGroup);
                _mm256_storeu_ps(
                    dst_neg,
                    _mm256_mul_ps(
                        _mm256_and_ps(hv0, _mm256_xor_ps(acc_min0, sign_v)),
                        sqv0));
                _mm256_storeu_ps(
                    dst_neg + 8,
                    _mm256_mul_ps(
                        _mm256_and_ps(hv1, _mm256_xor_ps(acc_min1, sign_v)),
                        sqv1));
            } else {
                for (SizeType j = 0; j < nbins; ++j) {
                    const SizeType at = j * kGroup;
                    const __m256 cw0 =
                        _mm256_sub_ps(_mm256_loadu_ps(pc + at + off),
                                      _mm256_loadu_ps(pc + at));
                    const __m256 cw1 =
                        _mm256_sub_ps(_mm256_loadu_ps(pc + at + off + 8),
                                      _mm256_loadu_ps(pc + at + 8));
                    const __m256 dw0 =
                        _mm256_sub_ps(_mm256_loadu_ps(pd + at + off),
                                      _mm256_loadu_ps(pd + at));
                    const __m256 dw1 =
                        _mm256_sub_ps(_mm256_loadu_ps(pd + at + off + 8),
                                      _mm256_loadu_ps(pd + at + 8));
                    const __m256 vw0   = _mm256_fmadd_ps(fk_v, vb0, dw0);
                    const __m256 vw1   = _mm256_fmadd_ps(fk_v, vb1, dw1);
                    const __m256 voff0 = _mm256_fmsub_ps(fnmk_v, vb0, dw0);
                    const __m256 voff1 = _mm256_fmsub_ps(fnmk_v, vb1, dw1);

                    const __m256 valid0 = _mm256_and_ps(
                        vp0,
                        _mm256_and_ps(_mm256_cmp_ps(vw0, fw0, _CMP_GT_OQ),
                                      _mm256_cmp_ps(voff0, fo0, _CMP_GT_OQ)));
                    const __m256 valid1 = _mm256_and_ps(
                        vp1,
                        _mm256_and_ps(_mm256_cmp_ps(vw1, fw1, _CMP_GT_OQ),
                                      _mm256_cmp_ps(voff1, fo1, _CMP_GT_OQ)));

                    const __m256 prod0 = _mm256_blendv_ps(
                        one_v, _mm256_mul_ps(vw0, voff0), valid0);
                    const __m256 prod1 = _mm256_blendv_ps(
                        one_v, _mm256_mul_ps(vw1, voff1), valid1);
                    const __m256 r0 = _mm256_rsqrt_ps(prod0);
                    const __m256 r1 = _mm256_rsqrt_ps(prod1);
                    const __m256 t20 =
                        _mm256_fmadd_ps(r0, _mm256_mul_ps(prod0, r0), mthree_v);
                    const __m256 t21 =
                        _mm256_fmadd_ps(r1, _mm256_mul_ps(prod1, r1), mthree_v);
                    const __m256 q0 = _mm256_mul_ps(_mm256_mul_ps(cw0, mhalf_v),
                                                    _mm256_mul_ps(t20, r0));
                    const __m256 q1 = _mm256_mul_ps(_mm256_mul_ps(cw1, mhalf_v),
                                                    _mm256_mul_ps(t21, r1));

                    hv0      = _mm256_or_ps(hv0, valid0);
                    hv1      = _mm256_or_ps(hv1, valid1);
                    acc_max0 = _mm256_max_ps(
                        acc_max0, _mm256_blendv_ps(lowest_v, q0, valid0));
                    acc_max1 = _mm256_max_ps(
                        acc_max1, _mm256_blendv_ps(lowest_v, q1, valid1));
                }
                float* dst = m_snr.data() +
                             (static_cast<SizeType>(entry.pos_iw) * kGroup);
                _mm256_storeu_ps(
                    dst, _mm256_mul_ps(_mm256_and_ps(hv0, acc_max0), sqv0));
                _mm256_storeu_ps(
                    dst + 8, _mm256_mul_ps(_mm256_and_ps(hv1, acc_max1), sqv1));
            }
        }
    }

    /// Circular extension, width maxima and S/N of the scanned group in psum
    /// (alpha and centred_alpha arms).
    void finish_group_alpha() noexcept {
        const SizeType nbins   = m_nbins;
        float* __restrict__ ps = m_psum.data();
        // Circular extension, as ev_circular_prefix.
        const SizeType nsum      = nbins + m_wmax;
        const SizeType first_end = std::min(nsum, 2 * nbins);
        const float* last        = ps + ((nbins - 1) * kGroup);
        for (SizeType i = nbins; i < first_end; ++i) {
            for (SizeType lane = 0; lane < kGroup; ++lane) {
                ps[(i * kGroup) + lane] =
                    ps[((i - nbins) * kGroup) + lane] + last[lane];
            }
        }
        for (SizeType i = 2 * nbins; i < nsum; ++i) {
            const auto wraps = static_cast<float>(i / nbins);
            for (SizeType lane = 0; lane < kGroup; ++lane) {
                ps[(i * kGroup) + lane] = std::fma(
                    wraps, last[lane], ps[((i % nbins) * kGroup) + lane]);
            }
        }
        // Per width: max over start bins of psum[j + w] - psum[j] (exact in any
        // order), then snr = fma(h + b, dmax, -(b * sum)). Start bins outer and
        // a block of widths inner, one accumulator per width: the max chains
        // run in parallel instead of one latency-bound chain per width. The
        // difference is psum[j + w] + (-psum[j]) with an exact sign flip,
        // which rounds as the subtraction does.
        const SizeType nc      = m_canon.entries.size();
        float* __restrict__ mx = m_max.data();
        if (!m_canon.has_wide) {
#if defined(__AVX512F__)
            constexpr SizeType kBlock = 8;
            const __m512i sign        = _mm512_set1_epi32(INT32_MIN);
            for (SizeType k0 = 0; k0 < nc; k0 += kBlock) {
                const SizeType kk = std::min(kBlock, nc - k0);
                std::array<SizeType, kBlock> off{};
                // NOLINTNEXTLINE(modernize-avoid-c-arrays): std::array drops __m512's alignment attribute
                __m512 acc[kBlock];
                for (SizeType k = 0; k < kBlock; ++k) {
                    // Lanes past kk repeat the last width; they are not stored.
                    off[k] =
                        m_canon.entries[k0 + std::min(k, kk - 1)].k * kGroup;
                    acc[k] =
                        _mm512_set1_ps(std::numeric_limits<float>::lowest());
                }
                for (SizeType j = 0; j < nbins; ++j) {
                    const float* row = ps + (j * kGroup);
                    const __m512 nlo = _mm512_castsi512_ps(_mm512_xor_si512(
                        _mm512_castps_si512(_mm512_loadu_ps(row)), sign));
#pragma GCC unroll 8
                    for (SizeType k = 0; k < kBlock; ++k) {
                        acc[k] = _mm512_max_ps(
                            acc[k],
                            _mm512_add_ps(nlo, _mm512_loadu_ps(row + off[k])));
                    }
                }
                for (SizeType k = 0; k < kk; ++k) {
                    _mm512_storeu_ps(mx + ((k0 + k) * kGroup), acc[k]);
                }
            }
#else
            constexpr SizeType kBlock = 6; // two halves: 12 accumulators
            const __m256 sign =
                _mm256_castsi256_ps(_mm256_set1_epi32(INT32_MIN));
            for (SizeType k0 = 0; k0 < nc; k0 += kBlock) {
                const SizeType kk = std::min(kBlock, nc - k0);
                std::array<SizeType, kBlock> off{};
                // NOLINTBEGIN(modernize-avoid-c-arrays): std::array drops the vector alignment attribute
                __m256 acc0[kBlock];
                __m256 acc1[kBlock];
                // NOLINTEND(modernize-avoid-c-arrays)
                for (SizeType k = 0; k < kBlock; ++k) {
                    off[k] =
                        m_canon.entries[k0 + std::min(k, kk - 1)].k * kGroup;
                    acc0[k] =
                        _mm256_set1_ps(std::numeric_limits<float>::lowest());
                    acc1[k] = acc0[k];
                }
                for (SizeType j = 0; j < nbins; ++j) {
                    const float* row = ps + (j * kGroup);
                    const __m256 nlo0 =
                        _mm256_xor_ps(_mm256_loadu_ps(row), sign);
                    const __m256 nlo1 =
                        _mm256_xor_ps(_mm256_loadu_ps(row + 8), sign);
#pragma GCC unroll 6
                    for (SizeType k = 0; k < kBlock; ++k) {
                        acc0[k] = _mm256_max_ps(
                            acc0[k],
                            _mm256_add_ps(nlo0, _mm256_loadu_ps(row + off[k])));
                        acc1[k] = _mm256_max_ps(
                            acc1[k],
                            _mm256_add_ps(nlo1,
                                          _mm256_loadu_ps(row + off[k] + 8)));
                    }
                }
                for (SizeType k = 0; k < kk; ++k) {
                    _mm256_storeu_ps(mx + ((k0 + k) * kGroup), acc0[k]);
                    _mm256_storeu_ps(mx + ((k0 + k) * kGroup) + 8, acc1[k]);
                }
            }
#endif
            for (SizeType iw = 0; iw < nc; ++iw) {
                const __m256 hb = _mm256_set1_ps(m_hb[iw]);
                const __m256 b  = _mm256_set1_ps(m_b[iw]);
                for (SizeType half = 0; half < kGroup; half += 8) {
                    const __m256 dmax =
                        _mm256_loadu_ps(mx + (iw * kGroup) + half);
                    _mm256_storeu_ps(
                        m_snr.data() + (iw * kGroup) + half,
                        _mm256_fmsub_ps(
                            hb, dmax,
                            _mm256_mul_ps(b, _mm256_loadu_ps(last + half))));
                }
            }
            if (m_arm == SingleBoxcarArm::kCentredAlpha) {
                mask_invalid_lanes();
            }
            return;
        }

        // Dual-extrema canonical scan (max + min in one pass over j).
        float* __restrict__ mn = m_min.data();
#if defined(__AVX512F__)
        constexpr SizeType kBlock = 6;
        const __m512i sign        = _mm512_set1_epi32(INT32_MIN);
        for (SizeType k0 = 0; k0 < nc; k0 += kBlock) {
            const SizeType kk = std::min(kBlock, nc - k0);
            std::array<SizeType, kBlock> off{};
            // NOLINTBEGIN(modernize-avoid-c-arrays): std::array drops __m512's alignment attribute
            __m512 acc_max[kBlock];
            __m512 acc_min[kBlock];
            // NOLINTEND(modernize-avoid-c-arrays)
            for (SizeType k = 0; k < kBlock; ++k) {
                off[k] = m_canon.entries[k0 + std::min(k, kk - 1)].k * kGroup;
                acc_max[k] =
                    _mm512_set1_ps(std::numeric_limits<float>::lowest());
                acc_min[k] = _mm512_set1_ps(std::numeric_limits<float>::max());
            }
            for (SizeType j = 0; j < nbins; ++j) {
                const float* row = ps + (j * kGroup);
                const __m512 nlo = _mm512_castsi512_ps(_mm512_xor_si512(
                    _mm512_castps_si512(_mm512_loadu_ps(row)), sign));
#pragma GCC unroll 6
                for (SizeType k = 0; k < kBlock; ++k) {
                    const __m512 diff =
                        _mm512_add_ps(nlo, _mm512_loadu_ps(row + off[k]));
                    acc_max[k] = _mm512_max_ps(acc_max[k], diff);
                    acc_min[k] = _mm512_min_ps(acc_min[k], diff);
                }
            }
            for (SizeType k = 0; k < kk; ++k) {
                _mm512_storeu_ps(mx + ((k0 + k) * kGroup), acc_max[k]);
                _mm512_storeu_ps(mn + ((k0 + k) * kGroup), acc_min[k]);
            }
        }
#else
        constexpr SizeType kBlock = 3; // 2 halves * (max + min) = 12 regs
        const __m256 sign = _mm256_castsi256_ps(_mm256_set1_epi32(INT32_MIN));
        for (SizeType k0 = 0; k0 < nc; k0 += kBlock) {
            const SizeType kk = std::min(kBlock, nc - k0);
            std::array<SizeType, kBlock> off{};
            // NOLINTBEGIN(modernize-avoid-c-arrays): std::array drops the vector alignment attribute
            __m256 max0[kBlock];
            __m256 max1[kBlock];
            __m256 min0[kBlock];
            __m256 min1[kBlock];
            // NOLINTEND(modernize-avoid-c-arrays)
            for (SizeType k = 0; k < kBlock; ++k) {
                off[k]  = m_canon.entries[k0 + std::min(k, kk - 1)].k * kGroup;
                max0[k] = _mm256_set1_ps(std::numeric_limits<float>::lowest());
                max1[k] = max0[k];
                min0[k] = _mm256_set1_ps(std::numeric_limits<float>::max());
                min1[k] = min0[k];
            }
            for (SizeType j = 0; j < nbins; ++j) {
                const float* row  = ps + (j * kGroup);
                const __m256 nlo0 = _mm256_xor_ps(_mm256_loadu_ps(row), sign);
                const __m256 nlo1 =
                    _mm256_xor_ps(_mm256_loadu_ps(row + 8), sign);
#pragma GCC unroll 3
                for (SizeType k = 0; k < kBlock; ++k) {
                    const __m256 d0 =
                        _mm256_add_ps(nlo0, _mm256_loadu_ps(row + off[k]));
                    const __m256 d1 =
                        _mm256_add_ps(nlo1, _mm256_loadu_ps(row + off[k] + 8));
                    max0[k] = _mm256_max_ps(max0[k], d0);
                    max1[k] = _mm256_max_ps(max1[k], d1);
                    min0[k] = _mm256_min_ps(min0[k], d0);
                    min1[k] = _mm256_min_ps(min1[k], d1);
                }
            }
            for (SizeType k = 0; k < kk; ++k) {
                _mm256_storeu_ps(mx + ((k0 + k) * kGroup), max0[k]);
                _mm256_storeu_ps(mx + ((k0 + k) * kGroup) + 8, max1[k]);
                _mm256_storeu_ps(mn + ((k0 + k) * kGroup), min0[k]);
                _mm256_storeu_ps(mn + ((k0 + k) * kGroup) + 8, min1[k]);
            }
        }
#endif
        for (SizeType ic = 0; ic < nc; ++ic) {
            const auto& entry = m_canon.entries[ic];
            const __m256 hb   = _mm256_set1_ps(m_hb[ic]);
            const __m256 b    = _mm256_set1_ps(m_b[ic]);
            for (SizeType half = 0; half < kGroup; half += 8) {
                const __m256 b_sum =
                    _mm256_mul_ps(b, _mm256_loadu_ps(last + half));
                if (entry.pos_iw >= 0) {
                    const __m256 dmax =
                        _mm256_loadu_ps(mx + (ic * kGroup) + half);
                    _mm256_storeu_ps(
                        m_snr.data() +
                            (static_cast<SizeType>(entry.pos_iw) * kGroup) +
                            half,
                        _mm256_fmsub_ps(hb, dmax, b_sum));
                }
                if (entry.neg_iw >= 0) {
                    const __m256 dmin =
                        _mm256_loadu_ps(mn + (ic * kGroup) + half);
                    _mm256_storeu_ps(
                        m_snr.data() +
                            (static_cast<SizeType>(entry.neg_iw) * kGroup) +
                            half,
                        _mm256_fnmadd_ps(hb, dmin, b_sum));
                }
            }
        }
        if (m_arm == SingleBoxcarArm::kCentredAlpha) {
            mask_invalid_lanes();
        }
    }

    void mask_invalid_lanes() noexcept {
        const __m256 vm0 = _mm256_castsi256_ps(_mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(m_lane_valid_mask.data())));
        const __m256 vm1 = _mm256_castsi256_ps(_mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(m_lane_valid_mask.data() + 8)));
        for (SizeType iw = 0; iw < m_widths.size(); ++iw) {
            float* row = m_snr.data() + (iw * kGroup);
            _mm256_storeu_ps(row, _mm256_and_ps(vm0, _mm256_loadu_ps(row)));
            _mm256_storeu_ps(row + 8,
                             _mm256_and_ps(vm1, _mm256_loadu_ps(row + 8)));
        }
    }
#else
#if defined(__GNUC__) && !defined(__clang__)
#define LOKI_NOIPA __attribute__((noipa))
#else
#define LOKI_NOIPA
#endif
    [[gnu::noinline]] LOKI_NOIPA void
    score_group(const float* __restrict__ folds, SizeType /*nvalid*/) {
        const SizeType nbins = m_nbins;
        const SizeType nc    = m_canon.entries.size();
        if (m_arm == SingleBoxcarArm::kGlrt) {
            const auto params =
                ev_glrt_circular_prefix(folds, folds + nbins, m_psum.data(),
                                        m_psum_d.data(), nbins, nbins + m_wmax);
            if (!params.valid) {
                std::fill_n(m_snr.data(), m_widths.size(), 0.0F);
                return;
            }
            for (SizeType ic = 0; ic < nc; ++ic) {
                const auto& entry = m_canon.entries[ic];
                if (entry.neg_iw >= 0) {
                    const auto [snr_pos, snr_neg] = glrt_scan_width<true>(
                        m_psum.data(), m_psum_d.data(), nbins, entry.k, params,
                        m_eta_frac_w[ic], m_eta_frac_off[ic]);
                    if (entry.pos_iw >= 0) {
                        m_snr[static_cast<SizeType>(entry.pos_iw)] = snr_pos;
                    }
                    m_snr[static_cast<SizeType>(entry.neg_iw)] = snr_neg;
                } else {
                    const auto [snr_pos, snr_neg] = glrt_scan_width<false>(
                        m_psum.data(), m_psum_d.data(), nbins, entry.k, params,
                        m_eta_frac_w[ic], m_eta_frac_off[ic]);
                    (void)snr_neg;
                    m_snr[static_cast<SizeType>(entry.pos_iw)] = snr_pos;
                }
            }
            return;
        }
        if (m_arm == SingleBoxcarArm::kCentredAlpha) {
            if (!ev_centred_circular_prefix(folds, folds + nbins, m_psum.data(),
                                            nbins, nbins + m_wmax)) {
                std::fill_n(m_snr.data(), m_widths.size(), 0.0F);
                return;
            }
        } else {
            ev_circular_prefix(folds, folds + nbins, m_psum.data(), nbins,
                               nbins + m_wmax);
        }
        const float sum = m_psum[nbins - 1];
        if (!m_canon.has_wide) {
            for (SizeType iw = 0; iw < nc; ++iw) {
                const float dmax =
                    utils::diff_max(m_psum.data() + m_canon.entries[iw].k,
                                    m_psum.data(), nbins);
                m_snr[iw] = (m_hb[iw] * dmax) - (m_b[iw] * sum);
            }
            return;
        }
        for (SizeType ic = 0; ic < nc; ++ic) {
            const auto& entry = m_canon.entries[ic];
            const float b_sum = m_b[ic] * sum;
            if (entry.neg_iw >= 0) {
                const auto [dmin, dmax] =
                    diff_min_max(m_psum.data() + entry.k, m_psum.data(), nbins);
                if (entry.pos_iw >= 0) {
                    m_snr[static_cast<SizeType>(entry.pos_iw)] =
                        (m_hb[ic] * dmax) - b_sum;
                }
                m_snr[static_cast<SizeType>(entry.neg_iw)] =
                    b_sum - (m_hb[ic] * dmin);
            } else {
                const float dmax = utils::diff_max(m_psum.data() + entry.k,
                                                   m_psum.data(), nbins);
                m_snr[static_cast<SizeType>(entry.pos_iw)] =
                    (m_hb[ic] * dmax) - b_sum;
            }
        }
    }
#undef LOKI_NOIPA
#endif
};

/// Score profiles [n][e, v][nbins] and append the (profile_base + p) *
/// nwidths + iw indices of S/N >= threshold, in index order.
inline void append_boxcar_hits(BoxcarScorer3D& scorer,
                               const float* folds,
                               SizeType profile_base,
                               SizeType nprofiles,
                               float threshold,
                               std::vector<SnrHit>& hits) {
    const SizeType nwidths = scorer.nwidths();
    scorer.score(folds, nprofiles,
                 [&hits, threshold, profile_base,
                  nwidths](SizeType p, SizeType iw, float snr) {
                     if (snr >= threshold) {
                         hits.push_back(SnrHit{
                             .score_index = static_cast<uint32_t>(
                                 ((profile_base + p) * nwidths) + iw),
                             .snr = snr,
                         });
                     }
                 });
}

} // namespace loki::detection::detail
