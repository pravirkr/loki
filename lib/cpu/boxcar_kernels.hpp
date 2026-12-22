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
#include <span>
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
#include "lib/detection/double_boxcar.hpp"
#include "lib/detection/glrt_constants.hpp"

namespace loki::detection::detail {

#if !defined(__AVX2__) || !defined(__FMA__)
[[gnu::always_inline]] inline float inv_sqrt_nr_scalar(float x) noexcept {
    return 1.0F / std::sqrt(x);
}
#endif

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
                     float stdnoise  = 1.0F, // stdnoise is only used for 2D
                     int nthreads    = 1,
                     float eta_floor = kGlrtDefaultEtaFloor) {
    nthreads              = std::max(nthreads, 1);
    const auto plan       = build_canonical_widths({widths, nwidths}, nbins);
    const SizeType wmax   = plan.max_k;
    const SizeType ncanon = plan.entries.size();
    const bool has_wide   = plan.has_wide;

    if constexpr (Is3D) {
        (void)stdnoise;
        (void)has_wide;
        std::vector<float> eta_frac_w(ncanon);
        std::vector<float> eta_frac_off(ncanon);
        for (SizeType ic = 0; ic < ncanon; ++ic) {
            const auto ef = glrt_eta_frac(nbins, plan.entries[ic].k, eta_floor);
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
                const float* __restrict__ ts_v_ptr = folds + base_idx + nbins;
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
                float max_snr =
                    (ncanon > 0) ? std::numeric_limits<float>::lowest() : 0.0F;
                for (SizeType ic = 0; ic < ncanon; ++ic) {
                    const auto& entry = plan.entries[ic];
                    if (entry.neg_iw >= 0) {
                        const auto [snr_pos, snr_neg] = glrt_scan_width<true>(
                            pc.data(), pd.data(), nbins, entry.k, params,
                            eta_frac_w[ic], eta_frac_off[ic]);
                        if (entry.pos_iw >= 0) {
                            if constexpr (FindMax) {
                                max_snr = std::max(max_snr, snr_pos);
                            } else {
                                scores[(i * nwidths) +
                                       static_cast<SizeType>(entry.pos_iw)] =
                                    snr_pos;
                            }
                        }
                        if constexpr (FindMax) {
                            max_snr = std::max(max_snr, snr_neg);
                        } else {
                            scores[(i * nwidths) + static_cast<SizeType>(
                                                       entry.neg_iw)] = snr_neg;
                        }
                    } else {
                        const auto [snr_pos, snr_neg] = glrt_scan_width<false>(
                            pc.data(), pd.data(), nbins, entry.k, params,
                            eta_frac_w[ic], eta_frac_off[ic]);
                        (void)snr_neg;
                        if constexpr (FindMax) {
                            max_snr = std::max(max_snr, snr_pos);
                        } else {
                            scores[(i * nwidths) + static_cast<SizeType>(
                                                       entry.pos_iw)] = snr_pos;
                        }
                    }
                }
                if constexpr (FindMax) {
                    scores[i] = max_snr;
                }
            }
        }
        return;
    } else {
        (void)eta_floor;
    }

    // Precompute template parameters (h, b) for canonical widths (2D only)
    std::vector<SizeType> cwidths(ncanon);
    for (SizeType ic = 0; ic < ncanon; ++ic) {
        cwidths[ic] = plan.entries[ic].k;
    }
    std::vector<float> h_vals(ncanon);
    std::vector<float> b_vals(ncanon);
    boxcar_template_consts(nbins, cwidths.data(), ncanon, h_vals.data(),
                           b_vals.data());
    const float inv_stdnoise = 1.0F / stdnoise;

#pragma omp parallel num_threads(nthreads) default(none)                       \
    shared(folds, scores, nbins, nprofiles, nwidths, wmax, ncanon, has_wide,   \
               plan, cwidths, h_vals, b_vals, inv_stdnoise)
    {
        // Thread-local buffers
        std::vector<float> psum(nbins + wmax, 0.0F);

#pragma omp for
        for (SizeType i = 0; i < nprofiles; ++i) {
            const float* fold_ptr = folds + (i * nbins);
            utils::circular_prefix_sum(fold_ptr, psum.data(), nbins,
                                       nbins + wmax);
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
 * @brief Heteroscedastic GLRT (and opt-in double-boxcar GLRT) S/N scorer of
 * (e, v) profiles, several profiles per SIMD register.
 *
 * Each SIMD lane owns one profile, so the prefix scan is kept bit-exact with
 * the scalar GLRT scorer (`ev_glrt_circular_prefix` + `glrt_scan_width`), and
 * its latency is hidden across 16 profiles in flight. Holds per-thread scratch
 * for one (nbins, widths, score_mode); reuse it across calls. Without AVX2/FMA
 * it scores profile by profile.
 */
class BoxcarScorer3D {
public:
    BoxcarScorer3D(SizeType nbins,
                   const SizeType* widths,
                   SizeType nwidths,
                   ScoreMode score_mode = ScoreMode::kBoxcarGlrt,
                   bool multi_stage     = false,
                   float eta_floor      = kGlrtDefaultEtaFloor,
                   std::span<const float> custom_priors = {})
        : m_nbins(nbins),
          m_widths(widths, widths + nwidths),
          m_canon(build_canonical_widths({widths, nwidths}, nbins)),
          m_wmax(m_canon.max_k),
          m_score_mode(score_mode),
          m_eta_floor(eta_floor),
          m_psum((nbins + m_wmax) * kGroup),
          m_psum_d((nbins + m_wmax) * kGroup),
          m_snr(nwidths * kGroup),
          m_dummy(2 * nbins, 1.0F) {
        if (is_wlse_score_mode(m_score_mode)) {
            m_wlse_priors = compute_wlse_priors(nbins, m_widths, m_score_mode,
                                                custom_priors);
        } else if (!custom_priors.empty()) {
            throw std::invalid_argument(
                "BoxcarScorer3D: custom_priors require a WLSE ScoreMode");
        }
        const SizeType nc = m_canon.entries.size();
        m_eta_frac_w.resize(nc);
        m_eta_frac_off.resize(nc);
        for (SizeType ic = 0; ic < nc; ++ic) {
            const auto ef =
                glrt_eta_frac(nbins, m_canon.entries[ic].k, eta_floor);
            m_eta_frac_w[ic]   = ef.w;
            m_eta_frac_off[ic] = ef.off;
        }
        if (m_score_mode == ScoreMode::kDoubleBoxcarGlrt) {
            m_c2 = lookup_double_c2(nbins, m_widths, multi_stage);
            const SizeType half = nbins / 2;
            const auto fn       = static_cast<float>(nbins);
            m_eta_frac_2k_off.resize(nc);
            for (SizeType ic = 0; ic < nc; ++ic) {
                const auto& entry = m_canon.entries[ic];
                const SizeType k  = entry.k;
                m_eta_frac_2k_off[ic] =
                    (2 * k <= nbins)
                        ? (m_eta_floor *
                           (static_cast<float>(nbins - (2 * k)) / fn))
                        : 0.0F;
                if (entry.pos_iw >= 0 && (2 * k) <= half) {
                    m_double_widths.push_back(DoublePass2Width{
                        .k  = entry.k,
                        .sp = double_partner_stride(
                            static_cast<uint32_t>(nbins), entry.k),
                        .arc     = nbins - (2 * k) + 1,
                        .ew_frac = m_eta_frac_w[ic],
                        .e0_frac = m_eta_frac_2k_off[ic],
                    });
                }
            }
            m_sum_width_to_iw.resize(half + 1, 0);
            if (!m_widths.empty()) {
                for (SizeType w_tot = 0; w_tot <= half; ++w_tot) {
                    SizeType mapped = m_widths.size() - 1;
                    for (SizeType iw = 0; iw < m_widths.size(); ++iw) {
                        if (m_widths[iw] >= w_tot) {
                            mapped = iw;
                            break;
                        }
                    }
                    m_sum_width_to_iw[w_tot] = mapped;
                }
            }
#if defined(__AVX2__) && defined(__FMA__)
            const SizeType nd = m_double_widths.size();
            if (nd > 0) {
                m_anc_j.resize(nd * kGroup);
                m_anc_c.resize(nd * kGroup);
                m_anc_v.resize(nd * kGroup);
                m_anc_hv.resize(nd * kGroup);
                m_pc_lane.resize(2 * nbins);
                m_pd_lane.resize(2 * nbins);
            }
#endif
        }
        std::fill_n(m_dummy.begin(), nbins, 0.0F);
    }

    [[nodiscard]] SizeType nwidths() const noexcept { return m_widths.size(); }

    /// Replace the double-boxcar penalty c2 (double_boxcar_glrt only; the
    /// constructor sets lookup_double_c2).
    void set_double_c2(float c2) noexcept { m_c2 = c2; }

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

    /// Max over widths of score() and the corresponding winning width:
    /// out_scores[p] and out_widths[p] for every profile in [0, nprofiles).
    /// In double_boxcar_glrt mode, out_widths[p] is w1 + w2 when the double
    /// branch wins, otherwise the winning single-boxcar width.
    void score_max_with_widths(const float* __restrict__ folds,
                               SizeType nprofiles,
                               float* __restrict__ out_scores,
                               std::uint32_t* __restrict__ out_widths) {
        for (SizeType p0 = 0; p0 < nprofiles; p0 += kGroup) {
            const SizeType nvalid = std::min(kGroup, nprofiles - p0);
            score_group(folds + (p0 * 2 * m_nbins), nvalid);
            group_max_with_widths(out_scores + p0, out_widths + p0, nvalid);
        }
    }

    /// Stage-tempered WLSE pruning score (and optional raw M_max report score)
    /// for [nprofiles][2][nbins] profiles.
    void score_wlse(const float* __restrict__ folds,
                    SizeType nprofiles,
                    float wlse_tau,
                    float* __restrict__ prune_out,
                    float* __restrict__ report_out = nullptr) {
        for (SizeType p0 = 0; p0 < nprofiles; p0 += kGroup) {
            const SizeType nvalid = std::min(kGroup, nprofiles - p0);
            score_group(folds + (p0 * 2 * m_nbins), nvalid);
            group_wlse(wlse_tau, prune_out + p0,
                       report_out != nullptr ? (report_out + p0) : nullptr,
                       nvalid);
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
        finish_group(nvalid);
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
        finish_group(nvalid);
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

    /// Max over widths of score_lanes() and the corresponding winning width:
    /// out_scores[lane] and out_widths[lane] for lane < nvalid.
    void score_lanes_max_with_widths(const float* __restrict__ e,
                                     const float* __restrict__ v,
                                     SizeType nvalid,
                                     float* __restrict__ out_scores,
                                     std::uint32_t* __restrict__ out_widths) {
#if defined(__AVX2__) && defined(__FMA__)
        scan_lanes(e, v);
        finish_group(nvalid);
        group_max_with_widths(out_scores, out_widths, nvalid);
#else
        const SizeType nbins = m_nbins;
        for (SizeType lane = 0; lane < nvalid; ++lane) {
            for (SizeType j = 0; j < nbins; ++j) {
                m_row[j]         = e[(j * kLaneStride) + lane];
                m_row[nbins + j] = v[(j * kLaneStride) + lane];
            }
            score_group(m_row.data(), 1);
            group_max_with_widths(out_scores + lane, out_widths + lane, 1);
        }
#endif
    }

    /// Stage-tempered WLSE pruning score (and optional raw M_max report score)
    /// for lane-layout profiles.
    void score_lanes_wlse(const float* __restrict__ e,
                          const float* __restrict__ v,
                          SizeType nvalid,
                          float wlse_tau,
                          float* __restrict__ prune_out,
                          float* __restrict__ report_out = nullptr) {
#if defined(__AVX2__) && defined(__FMA__)
        scan_lanes(e, v);
        finish_group(nvalid);
        group_wlse(wlse_tau, prune_out, report_out, nvalid);
#else
        const SizeType nbins = m_nbins;
        for (SizeType lane = 0; lane < nvalid; ++lane) {
            for (SizeType j = 0; j < nbins; ++j) {
                m_row[j]         = e[(j * kLaneStride) + lane];
                m_row[nbins + j] = v[(j * kLaneStride) + lane];
            }
            score_group(m_row.data(), 1);
            group_wlse(wlse_tau, prune_out + lane,
                       report_out != nullptr ? (report_out + lane) : nullptr,
                       1);
        }
#endif
    }

private:
#if defined(__AVX2__) && defined(__FMA__)
    static constexpr SizeType kGroup = 16; // two 8-lane chains in flight
#else
    static constexpr SizeType kGroup = 1;
#endif
    struct DoublePass2Width {
        uint32_t k{0};
        uint32_t sp{1};
        SizeType arc{0};
        float ew_frac{0.0F};
        float e0_frac{0.0F};
    };

    SizeType m_nbins;
    std::vector<SizeType> m_widths;
    CanonicalWidthPlan m_canon;
    SizeType m_wmax;
    ScoreMode m_score_mode{ScoreMode::kBoxcarGlrt};
    float m_eta_floor{kGlrtDefaultEtaFloor};
    float m_c2{0.0F};
    std::vector<float> m_wlse_priors;
    std::vector<float> m_eta_frac_w;      // eta_floor * (k / nbins)
    std::vector<float> m_eta_frac_off;    // eta_floor * ((nbins - k) / nbins)
    std::vector<float> m_eta_frac_2k_off; // eta_floor * ((nbins - 2k) / nbins)
    std::vector<DoublePass2Width> m_double_widths;
    std::vector<SizeType> m_sum_width_to_iw; // w1 + w2 -> configured iw
    // 64-byte aligned, so a [kGroup] row is one cache line (no split loads).
    utils::UninitVector<float> m_psum;   // [nbins + wmax][kGroup] (P_c)
    utils::UninitVector<float> m_psum_d; // [nbins + wmax][kGroup] (P_d)
    utils::UninitVector<float> m_snr;    // [width][kGroup]
    std::vector<float> m_dummy;          // e = 0, v = 1: pads the last group
    std::array<float, kGroup> m_double_max{};
    std::array<std::uint32_t, kGroup> m_double_win_w{};
#if defined(__AVX2__) && defined(__FMA__)
    std::array<float, kGroup> m_lane_v_bar{};
    std::array<float, kGroup> m_lane_sqrt_vtot{};
    std::array<float, kGroup> m_lane_v_tot{};
    std::array<float, kGroup> m_lane_floor_base{};
    std::array<uint32_t, kGroup> m_lane_valid_mask{};
    utils::UninitVector<uint32_t> m_anc_j;  // [ndouble][kGroup]
    utils::UninitVector<float> m_anc_c;     // [ndouble][kGroup]
    utils::UninitVector<float> m_anc_v;     // [ndouble][kGroup]
    utils::UninitVector<uint32_t> m_anc_hv; // [ndouble][kGroup]
    utils::UninitVector<float> m_pc_lane;   // [2 * nbins] contiguous lane P_c
    utils::UninitVector<float> m_pd_lane;   // [2 * nbins] contiguous lane P_d
#else
    std::array<uint32_t, kGroup> m_lane_valid_mask{};
    std::vector<float> m_row = std::vector<float>(2 * m_nbins);
#endif

    /// Stage-tempered WLSE reduction across widths for each lane in the group.
    void group_wlse(float wlse_tau,
                    float* __restrict__ prune_out,
                    float* __restrict__ report_out,
                    SizeType nvalid) const noexcept {
        const SizeType n  = std::min(nvalid, kGroup);
        const SizeType nw = m_widths.size();
        const bool one_w  = nw == 1;
        for (SizeType lane = 0; lane < n; ++lane) {
            if (m_lane_valid_mask[lane] == 0U) {
                prune_out[lane] = 0.0F;
                if (report_out != nullptr) {
                    report_out[lane] = 0.0F;
                }
                continue;
            }
            WlseAccumulator acc;
            for (SizeType iw = 0; iw < nw; ++iw) {
                acc.update(m_snr[(iw * kGroup) + lane], m_wlse_priors[iw],
                           wlse_tau);
            }
            const auto res  = acc.finalize(wlse_tau, one_w);
            prune_out[lane] = res.prune;
            if (report_out != nullptr) {
                report_out[lane] = res.report;
            }
        }
    }

    /// Max over widths of the scored group in m_snr (exact in any order).
    void group_max(float* __restrict__ out, SizeType nvalid) const noexcept {
        if (m_score_mode == ScoreMode::kDoubleBoxcarGlrt) {
            std::copy_n(m_double_max.begin(), std::min(nvalid, kGroup), out);
            return;
        }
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

    /// Max over widths and winning width (first configured width wins exact
    /// ties; in double_boxcar_glrt mode, returns w1 + w2 when double wins).
    void group_max_with_widths(float* __restrict__ out_scores,
                               std::uint32_t* __restrict__ out_widths,
                               SizeType nvalid) const noexcept {
        const SizeType n = std::min(nvalid, kGroup);
        if (m_score_mode == ScoreMode::kDoubleBoxcarGlrt) {
            std::copy_n(m_double_max.begin(), n, out_scores);
            std::copy_n(m_double_win_w.begin(), n, out_widths);
            return;
        }
        std::array<float, kGroup> mx{};
        std::array<std::uint32_t, kGroup> mw{};
        mx.fill(std::numeric_limits<float>::lowest());
        mw.fill(m_widths.empty()
                    ? 0U
                    : static_cast<std::uint32_t>(m_widths.front()));
        for (SizeType iw = 0; iw < m_widths.size(); ++iw) {
            const float* snr = m_snr.data() + (iw * kGroup);
            const auto w_u32 = static_cast<std::uint32_t>(m_widths[iw]);
            for (SizeType lane = 0; lane < kGroup; ++lane) {
                if (snr[lane] > mx[lane]) {
                    mx[lane] = snr[lane];
                    mw[lane] = w_u32;
                }
            }
        }
        std::copy_n(mx.begin(), n, out_scores);
        std::copy_n(mw.begin(), n, out_widths);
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
        // Transpose e -> m_psum and v -> m_psum_d, then run the lane scanner
        // in place so row-layout and lane-layout share identical arithmetic.
        float* ps            = m_psum.data();
        float* pv            = m_psum_d.data();
        const SizeType nfull = nbins - (nbins % 8);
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
        finish_group(nvalid);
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
    }

    void finish_group(SizeType nvalid) noexcept {
        if (m_score_mode == ScoreMode::kDoubleBoxcarGlrt) {
            finish_group_double_glrt(nvalid);
        } else {
            finish_group_glrt();
        }
    }

    /// Circular extension and anchored same-width double-peak heteroscedastic
    /// ANOVA GLRT (Pass 1 single-boxcar + anchor across 16 lanes, Pass 2
    /// contiguous AVX2 same-width disjoint partner per valid lane).
    void finish_group_double_glrt(SizeType nvalid) noexcept {
        const SizeType nbins = m_nbins;
        const SizeType nv    = std::min(nvalid, kGroup);
        if (nbins == 0 || nv == 0) {
            return;
        }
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
        const __m256 ones_v = _mm256_castsi256_ps(_mm256_set1_epi32(-1));

        const SizeType nc   = m_canon.entries.size();
        const SizeType half = nbins / 2;
        const auto default_w =
            m_widths.empty() ? std::uint32_t{0}
                             : static_cast<std::uint32_t>(m_widths.front());

        std::array<float, kGroup> best_z1{};
        best_z1.fill(std::numeric_limits<float>::lowest());
        std::array<bool, kGroup> has_z1{};
        std::array<std::uint32_t, kGroup> w_best1{};
        w_best1.fill(default_w);
        // Exact ties go to the first configured width.
        std::array<int32_t, kGroup> iw_best1{};

        std::array<float, kGroup> best_s2{};
        std::array<std::uint32_t, kGroup> double_w_tot{};

        // Pass 1: single-boxcar GLRT and per-width anchor extraction across
        // all 16 lanes.
        SizeType id = 0;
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
            __m256 acc_min0 = max_v;
            __m256 acc_min1 = max_v;
            __m256 hv0      = _mm256_setzero_ps();
            __m256 hv1      = _mm256_setzero_ps();
            __m256 best_c0  = _mm256_setzero_ps();
            __m256 best_c1  = _mm256_setzero_ps();
            __m256 best_v0  = _mm256_setzero_ps();
            __m256 best_v1  = _mm256_setzero_ps();
            __m256i best_j0 = _mm256_setzero_si256();
            __m256i best_j1 = _mm256_setzero_si256();

            const bool need_pos    = (entry.pos_iw >= 0);
            const bool need_neg    = (entry.neg_iw >= 0);
            const bool need_anchor = need_pos && ((2 * k) <= half);

            auto eval_bin = [&](SizeType j) noexcept {
                const SizeType at = j * kGroup;
                const __m256 cw0 = _mm256_sub_ps(_mm256_loadu_ps(pc + at + off),
                                                 _mm256_loadu_ps(pc + at));
                const __m256 cw1 =
                    _mm256_sub_ps(_mm256_loadu_ps(pc + at + off + 8),
                                  _mm256_loadu_ps(pc + at + 8));
                const __m256 dw0 = _mm256_sub_ps(_mm256_loadu_ps(pd + at + off),
                                                 _mm256_loadu_ps(pd + at));
                const __m256 dw1 =
                    _mm256_sub_ps(_mm256_loadu_ps(pd + at + off + 8),
                                  _mm256_loadu_ps(pd + at + 8));
                const __m256 vw0   = _mm256_fmadd_ps(fk_v, vb0, dw0);
                const __m256 vw1   = _mm256_fmadd_ps(fk_v, vb1, dw1);
                const __m256 voff0 = _mm256_fmsub_ps(fnmk_v, vb0, dw0);
                const __m256 voff1 = _mm256_fmsub_ps(fnmk_v, vb1, dw1);

                const __m256 valid0 = _mm256_and_ps(
                    vp0, _mm256_and_ps(_mm256_cmp_ps(vw0, fw0, _CMP_GT_OQ),
                                       _mm256_cmp_ps(voff0, fo0, _CMP_GT_OQ)));
                const __m256 valid1 = _mm256_and_ps(
                    vp1, _mm256_and_ps(_mm256_cmp_ps(vw1, fw1, _CMP_GT_OQ),
                                       _mm256_cmp_ps(voff1, fo1, _CMP_GT_OQ)));

                const __m256 prod0 =
                    _mm256_blendv_ps(one_v, _mm256_mul_ps(vw0, voff0), valid0);
                const __m256 prod1 =
                    _mm256_blendv_ps(one_v, _mm256_mul_ps(vw1, voff1), valid1);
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

                if (need_anchor) {
                    const __m256 better0 = _mm256_and_ps(
                        valid0,
                        _mm256_or_ps(_mm256_andnot_ps(hv0, ones_v),
                                     _mm256_cmp_ps(q0, acc_max0, _CMP_GT_OQ)));
                    const __m256 better1 = _mm256_and_ps(
                        valid1,
                        _mm256_or_ps(_mm256_andnot_ps(hv1, ones_v),
                                     _mm256_cmp_ps(q1, acc_max1, _CMP_GT_OQ)));
                    const __m256i jv =
                        _mm256_set1_epi32(static_cast<int32_t>(j));
                    acc_max0 = _mm256_blendv_ps(acc_max0, q0, better0);
                    acc_max1 = _mm256_blendv_ps(acc_max1, q1, better1);
                    best_c0  = _mm256_blendv_ps(best_c0, cw0, better0);
                    best_c1  = _mm256_blendv_ps(best_c1, cw1, better1);
                    best_v0  = _mm256_blendv_ps(best_v0, vw0, better0);
                    best_v1  = _mm256_blendv_ps(best_v1, vw1, better1);
                    best_j0  = _mm256_castps_si256(
                        _mm256_blendv_ps(_mm256_castsi256_ps(best_j0),
                                         _mm256_castsi256_ps(jv), better0));
                    best_j1 = _mm256_castps_si256(
                        _mm256_blendv_ps(_mm256_castsi256_ps(best_j1),
                                         _mm256_castsi256_ps(jv), better1));
                } else if (need_pos) {
                    acc_max0 = _mm256_max_ps(
                        acc_max0, _mm256_blendv_ps(lowest_v, q0, valid0));
                    acc_max1 = _mm256_max_ps(
                        acc_max1, _mm256_blendv_ps(lowest_v, q1, valid1));
                }
                if (need_neg) {
                    acc_min0 = _mm256_min_ps(
                        acc_min0, _mm256_blendv_ps(max_v, q0, valid0));
                    acc_min1 = _mm256_min_ps(
                        acc_min1, _mm256_blendv_ps(max_v, q1, valid1));
                }
                hv0 = _mm256_or_ps(hv0, valid0);
                hv1 = _mm256_or_ps(hv1, valid1);
            };

            // Visit j = nbins - 1 (start bin 0) first, then j = 0 .. nbins - 2
            // (start bins 1 .. nbins - 1) for exact lowest-start-bin tie-break.
            eval_bin(nbins - 1);
            for (SizeType j = 0; j + 1 < nbins; ++j) {
                eval_bin(j);
            }

            std::array<uint32_t, kGroup> hv_arr{};
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(hv_arr.data()),
                                _mm256_castps_si256(hv0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(hv_arr.data() + 8),
                                _mm256_castps_si256(hv1));

            if (need_pos) {
                float* dst = m_snr.data() +
                             (static_cast<SizeType>(entry.pos_iw) * kGroup);
                _mm256_storeu_ps(
                    dst, _mm256_mul_ps(_mm256_and_ps(hv0, acc_max0), sqv0));
                _mm256_storeu_ps(
                    dst + 8, _mm256_mul_ps(_mm256_and_ps(hv1, acc_max1), sqv1));

                for (SizeType lane = 0; lane < nv; ++lane) {
                    if (hv_arr[lane] == 0U) {
                        continue;
                    }
                    const float zp = dst[lane];
                    if (!has_z1[lane] || zp > best_z1[lane] ||
                        (zp == best_z1[lane] &&
                         entry.pos_iw < iw_best1[lane])) {
                        best_z1[lane]  = zp;
                        w_best1[lane]  = static_cast<std::uint32_t>(k);
                        iw_best1[lane] = entry.pos_iw;
                        has_z1[lane]   = true;
                    }
                }

                if (need_anchor) {
                    const SizeType row_off = id * kGroup;
                    _mm256_storeu_si256(
                        reinterpret_cast<__m256i*>(m_anc_j.data() + row_off),
                        best_j0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(
                                            m_anc_j.data() + row_off + 8),
                                        best_j1);
                    _mm256_storeu_ps(m_anc_c.data() + row_off, best_c0);
                    _mm256_storeu_ps(m_anc_c.data() + row_off + 8, best_c1);
                    _mm256_storeu_ps(m_anc_v.data() + row_off, best_v0);
                    _mm256_storeu_ps(m_anc_v.data() + row_off + 8, best_v1);
                    _mm256_storeu_si256(
                        reinterpret_cast<__m256i*>(m_anc_hv.data() + row_off),
                        _mm256_castps_si256(hv0));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(
                                            m_anc_hv.data() + row_off + 8),
                                        _mm256_castps_si256(hv1));
                    ++id;
                }
            }

            if (need_neg) {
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
                const auto w_comp = static_cast<std::uint32_t>(nbins - k);
                for (SizeType lane = 0; lane < nv; ++lane) {
                    if (hv_arr[lane] == 0U) {
                        continue;
                    }
                    const float zn = dst_neg[lane];
                    if (!has_z1[lane] || zn > best_z1[lane] ||
                        (zn == best_z1[lane] &&
                         entry.neg_iw < iw_best1[lane])) {
                        best_z1[lane]  = zn;
                        w_best1[lane]  = w_comp;
                        iw_best1[lane] = entry.neg_iw;
                        has_z1[lane]   = true;
                    }
                }
            }
        }

        // Pass 2: deinterleave each valid lane once into contiguous length-2*n
        // scratch arrays (zero modulo, zero wrap branches) and vectorize sp==1
        // partner scans 8-wide in AVX2.
        if (!m_double_widths.empty()) {
            float* __restrict__ pc_lane = m_pc_lane.data();
            float* __restrict__ pd_lane = m_pd_lane.data();
            const __m256 v_zero         = _mm256_setzero_ps();
            const SizeType nd           = m_double_widths.size();

            for (SizeType lane = 0; lane < nv; ++lane) {
                if (m_lane_valid_mask[lane] == 0U) {
                    continue;
                }
                const float lc = pc[((nbins - 1) * kGroup) + lane];
                const float ld = pd[((nbins - 1) * kGroup) + lane];
                for (SizeType i = 0; i < nbins; ++i) {
                    const float cv     = pc[(i * kGroup) + lane];
                    const float dv     = pd[(i * kGroup) + lane];
                    pc_lane[i]         = cv;
                    pd_lane[i]         = dv;
                    pc_lane[i + nbins] = cv + lc;
                    pd_lane[i + nbins] = dv + ld;
                }

                const float v_tot        = m_lane_v_tot[lane];
                const float v_bar        = m_lane_v_bar[lane];
                const float fb           = m_lane_floor_base[lane];
                float lane_best_s2       = 0.0F;
                std::uint32_t lane_dbl_w = 0U;

                for (SizeType iw_d = 0; iw_d < nd; ++iw_d) {
                    const SizeType slot = (iw_d * kGroup) + lane;
                    if (m_anc_hv[slot] == 0U) {
                        continue;
                    }
                    const auto& dw   = m_double_widths[iw_d];
                    const float fl_w = std::max(fb, dw.ew_frac * v_tot);
                    const float fl_0 = std::max(fb, dw.e0_frac * v_tot);
                    const float c1   = m_anc_c[slot];
                    const float v1   = m_anc_v[slot];
                    if (!(v1 > fl_w)) {
                        continue;
                    }
                    const SizeType k    = dw.k;
                    const SizeType sp   = dw.sp;
                    const SizeType arc  = dw.arc;
                    const float c1sq_v1 = (c1 * c1) / v1;
                    const float k_vbar  = static_cast<float>(k) * v_bar;
                    const float v_rem   = v_tot - v1;
                    SizeType j0 = static_cast<SizeType>(m_anc_j[slot]) + k;
                    if (j0 >= nbins) {
                        j0 -= nbins;
                    }
                    const float* __restrict__ c_lo = pc_lane + j0;
                    const float* __restrict__ c_hi = c_lo + k;
                    const float* __restrict__ d_lo = pd_lane + j0;
                    const float* __restrict__ d_hi = d_lo + k;

                    bool improved = false;
                    SizeType offs = 0;

                    if (sp == 1 && arc >= 8) {
                        const __m256 v_c1      = _mm256_set1_ps(c1);
                        const __m256 v_v1      = _mm256_set1_ps(v1);
                        const __m256 v_c1sq_v1 = _mm256_set1_ps(c1sq_v1);
                        const __m256 v_kvbar   = _mm256_set1_ps(k_vbar);
                        const __m256 v_vrem    = _mm256_set1_ps(v_rem);
                        const __m256 v_flw     = _mm256_set1_ps(fl_w);
                        const __m256 v_fl0     = _mm256_set1_ps(fl_0);
                        __m256 v_best          = v_zero;

                        for (; offs + 8 <= arc; offs += 8) {
                            const __m256 c2 =
                                _mm256_sub_ps(_mm256_loadu_ps(c_hi + offs),
                                              _mm256_loadu_ps(c_lo + offs));
                            const __m256 d2 =
                                _mm256_sub_ps(_mm256_loadu_ps(d_hi + offs),
                                              _mm256_loadu_ps(d_lo + offs));
                            const __m256 v2 = _mm256_add_ps(v_kvbar, d2);
                            const __m256 v0 = _mm256_sub_ps(v_vrem, v2);

                            const __m256 m_fl = _mm256_and_ps(
                                _mm256_cmp_ps(v2, v_flw, _CMP_GT_OQ),
                                _mm256_cmp_ps(v0, v_fl0, _CMP_GT_OQ));
                            const __m256 csum = _mm256_add_ps(v_c1, c2);
                            const __m256 a1   = _mm256_fmadd_ps(
                                v_c1, v0, _mm256_mul_ps(csum, v_v1));
                            const __m256 a2 = _mm256_fmadd_ps(
                                c2, v0, _mm256_mul_ps(csum, v2));
                            const __m256 m_amp = _mm256_and_ps(
                                _mm256_cmp_ps(a1, v_zero, _CMP_GT_OQ),
                                _mm256_cmp_ps(a2, v_zero, _CMP_GT_OQ));
                            const __m256 valid = _mm256_and_ps(m_fl, m_amp);

                            // Guard denominators so invalid lanes never divide
                            // by <= 0 under -ffast-math.
                            const __m256 v2_safe = _mm256_max_ps(v2, v_flw);
                            const __m256 v0_safe = _mm256_max_ps(v0, v_fl0);
                            const __m256 term2 =
                                _mm256_div_ps(_mm256_mul_ps(c2, c2), v2_safe);
                            const __m256 term0 = _mm256_div_ps(
                                _mm256_mul_ps(csum, csum), v0_safe);
                            const __m256 s2 = _mm256_add_ps(
                                v_c1sq_v1, _mm256_add_ps(term2, term0));
                            v_best =
                                _mm256_max_ps(v_best, _mm256_and_ps(valid, s2));
                        }

                        const __m128 hi = _mm256_extractf128_ps(v_best, 1);
                        const __m128 lo = _mm256_castps256_ps128(v_best);
                        __m128 m4       = _mm_max_ps(lo, hi);
                        m4              = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
                        m4 = _mm_max_ps(m4, _mm_shuffle_ps(m4, m4, 1));
                        const float vec_best = _mm_cvtss_f32(m4);
                        if (vec_best > lane_best_s2) {
                            lane_best_s2 = vec_best;
                            improved     = true;
                        }
                    }

                    // Stride sp and the terminal offset arc - 1. With
                    // sp == 1 the t-th offset is t, so the vector loop above
                    // covered t < offs.
                    const auto npart = double_partner_count(
                        static_cast<uint32_t>(arc), static_cast<uint32_t>(sp));
                    for (auto t = static_cast<uint32_t>(offs); t < npart; ++t) {
                        const SizeType o =
                            double_partner_offset(t, static_cast<uint32_t>(sp),
                                                  static_cast<uint32_t>(arc));
                        const float c2 = c_hi[o] - c_lo[o];
                        const float d2 = d_hi[o] - d_lo[o];
                        const float v2 = k_vbar + d2;
                        const float v0 = v_rem - v2;
                        if (v2 > fl_w && v0 > fl_0) {
                            const float csum = c1 + c2;
                            if (((c1 * v0) + (csum * v1)) > 0.0F &&
                                ((c2 * v0) + (csum * v2)) > 0.0F) {
                                const float s2 = c1sq_v1 + ((c2 * c2) / v2) +
                                                 ((csum * csum) / v0);
                                if (s2 > lane_best_s2) {
                                    lane_best_s2 = s2;
                                    improved     = true;
                                }
                            }
                        }
                    }

                    if (improved) {
                        lane_dbl_w = static_cast<std::uint32_t>(2 * k);
                    }
                }

                best_s2[lane]      = lane_best_s2;
                double_w_tot[lane] = lane_dbl_w;
            }
        }

        // Combine single- and double-peak branches on loki's S/N scale.
        for (SizeType lane = 0; lane < nv; ++lane) {
            const float z1_raw   = has_z1[lane] ? best_z1[lane] : 0.0F;
            const float z1_pos   = std::max(0.0F, z1_raw);
            const float d2_pen   = best_s2[lane] - m_c2;
            const bool dbl_won   = d2_pen > (z1_pos * z1_pos);
            const float combined = dbl_won ? std::sqrt(d2_pen) : z1_pos;
            m_double_max[lane]   = combined;
            m_double_win_w[lane] = dbl_won ? double_w_tot[lane] : w_best1[lane];
            if (dbl_won && !m_widths.empty()) {
                const SizeType w_tot =
                    std::min<SizeType>(double_w_tot[lane], half);
                const SizeType iw_mapped = m_sum_width_to_iw[w_tot];
                float& slot              = m_snr[(iw_mapped * kGroup) + lane];
                slot                     = std::max(slot, combined);
            }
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

#else
#if defined(__GNUC__) && !defined(__clang__)
#define LOKI_NOIPA __attribute__((noipa))
#else
#define LOKI_NOIPA
#endif
    void
    finish_group_double_glrt_scalar(const GlrtProfileParams& params) noexcept {
        const SizeType nbins = m_nbins;
        if (nbins == 0) {
            return;
        }
        const float* __restrict__ pc = m_psum.data();
        const float* __restrict__ pd = m_psum_d.data();
        const SizeType nc            = m_canon.entries.size();
        const SizeType half          = nbins / 2;
        const auto default_w =
            m_widths.empty() ? std::uint32_t{0}
                             : static_cast<std::uint32_t>(m_widths.front());

        float best_z1              = std::numeric_limits<float>::lowest();
        bool has_z1                = false;
        std::uint32_t w_best1      = default_w;
        int32_t iw_best1           = 0; // exact ties: first configured width
        float best_s2              = 0.0F;
        std::uint32_t double_w_tot = 0;

        for (SizeType ic = 0; ic < nc; ++ic) {
            const auto& entry  = m_canon.entries[ic];
            const SizeType k   = entry.k;
            const float fk     = static_cast<float>(k);
            const float fnmk   = static_cast<float>(nbins - k);
            const float k_vbar = fk * params.v_bar;
            const float o_vbar = fnmk * params.v_bar;
            const float fl_w =
                std::max(params.floor_base, m_eta_frac_w[ic] * params.v_tot_f);
            const float fl_o = std::max(params.floor_base,
                                        m_eta_frac_off[ic] * params.v_tot_f);

            float max_q    = std::numeric_limits<float>::lowest();
            float min_q    = std::numeric_limits<float>::max();
            bool has_valid = false;
            SizeType j_max = 0;
            float c_max    = 0.0F;
            float v_max    = 0.0F;

            auto eval_bin = [&](SizeType j) noexcept {
                const float cw   = pc[j + k] - pc[j];
                const float dw   = pd[j + k] - pd[j];
                const float vw   = k_vbar + dw;
                const float voff = o_vbar - dw;
                if (vw > fl_w && voff > fl_o) {
                    const float q = cw * inv_sqrt_nr_scalar(vw * voff);
                    if (!has_valid || q > max_q) {
                        max_q = q;
                        j_max = j;
                        c_max = cw;
                        v_max = vw;
                    }
                    if (entry.neg_iw >= 0 && (!has_valid || q < min_q)) {
                        min_q = q;
                    }
                    has_valid = true;
                }
            };

            eval_bin(nbins - 1);
            for (SizeType j = 0; j + 1 < nbins; ++j) {
                eval_bin(j);
            }

            if (entry.pos_iw >= 0) {
                const float snr_pos =
                    has_valid ? (max_q * params.sqrt_vtot) : 0.0F;
                m_snr[static_cast<SizeType>(entry.pos_iw)] = snr_pos;
                if (has_valid) {
                    if (!has_z1 || snr_pos > best_z1 ||
                        (snr_pos == best_z1 && entry.pos_iw < iw_best1)) {
                        best_z1  = snr_pos;
                        w_best1  = static_cast<std::uint32_t>(k);
                        iw_best1 = entry.pos_iw;
                        has_z1   = true;
                    }
                    if ((2 * k) <= half && v_max > fl_w) {
                        const float fl_0 =
                            std::max(params.floor_base,
                                     m_eta_frac_2k_off[ic] * params.v_tot_f);
                        const float c1sq_v1 = (c_max * c_max) / v_max;
                        const SizeType sp =
                            double_partner_stride(static_cast<uint32_t>(nbins),
                                                  static_cast<uint32_t>(k));
                        const SizeType arc = nbins - (2 * k) + 1;
                        const SizeType j0  = j_max + k;
                        const auto npart =
                            double_partner_count(static_cast<uint32_t>(arc),
                                                 static_cast<uint32_t>(sp));
                        for (uint32_t t = 0; t < npart; ++t) {
                            SizeType jp = j0 + double_partner_offset(
                                                   t, static_cast<uint32_t>(sp),
                                                   static_cast<uint32_t>(arc));
                            if (jp >= nbins) {
                                jp -= nbins;
                            }
                            const float c2 = pc[jp + k] - pc[jp];
                            const float d2 = pd[jp + k] - pd[jp];
                            const float v2 = k_vbar + d2;
                            const float v0 = params.v_tot_f - v_max - v2;
                            if (v2 > fl_w && v0 > fl_0) {
                                const float csum = c_max + c2;
                                if (((c_max * v0) + (csum * v_max)) > 0.0F &&
                                    ((c2 * v0) + (csum * v2)) > 0.0F) {
                                    const float s2 = c1sq_v1 +
                                                     ((c2 * c2) / v2) +
                                                     ((csum * csum) / v0);
                                    if (s2 > best_s2) {
                                        best_s2 = s2;
                                        double_w_tot =
                                            static_cast<std::uint32_t>(2 * k);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (entry.neg_iw >= 0) {
                const float snr_neg =
                    has_valid ? ((-min_q) * params.sqrt_vtot) : 0.0F;
                m_snr[static_cast<SizeType>(entry.neg_iw)] = snr_neg;
                if (has_valid &&
                    (!has_z1 || snr_neg > best_z1 ||
                     (snr_neg == best_z1 && entry.neg_iw < iw_best1))) {
                    best_z1  = snr_neg;
                    w_best1  = static_cast<std::uint32_t>(nbins - k);
                    iw_best1 = entry.neg_iw;
                    has_z1   = true;
                }
            }
        }

        const float z1_raw   = has_z1 ? best_z1 : 0.0F;
        const float z1_pos   = std::max(0.0F, z1_raw);
        const float d2_pen   = best_s2 - m_c2;
        const bool dbl_won   = d2_pen > (z1_pos * z1_pos);
        const float combined = dbl_won ? std::sqrt(d2_pen) : z1_pos;
        m_double_max[0]      = combined;
        m_double_win_w[0]    = dbl_won ? double_w_tot : w_best1;
        if (dbl_won && !m_widths.empty()) {
            const SizeType w_tot     = std::min<SizeType>(double_w_tot, half);
            const SizeType iw_mapped = m_sum_width_to_iw[w_tot];
            m_snr[iw_mapped]         = std::max(m_snr[iw_mapped], combined);
        }
    }

    [[gnu::noinline]] LOKI_NOIPA void
    score_group(const float* __restrict__ folds, SizeType /*nvalid*/) {
        const SizeType nbins = m_nbins;
        const SizeType nc    = m_canon.entries.size();
        const auto params =
            ev_glrt_circular_prefix(folds, folds + nbins, m_psum.data(),
                                    m_psum_d.data(), nbins, nbins + m_wmax);
        m_lane_valid_mask[0] = params.valid ? 0xFFFFFFFFU : 0U;
        if (!params.valid) {
            std::fill_n(m_snr.data(), m_widths.size(), 0.0F);
            m_double_max[0] = 0.0F;
            m_double_win_w[0] =
                m_widths.empty() ? std::uint32_t{0}
                                 : static_cast<std::uint32_t>(m_widths.front());
            return;
        }
        if (m_score_mode == ScoreMode::kDoubleBoxcarGlrt) {
            finish_group_double_glrt_scalar(params);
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
    }
#undef LOKI_NOIPA
#endif
};

/// Score 3D (E, V) profiles into dense [nprofiles][nwidths] scores with a
/// chosen ScoreMode.
inline void snr_boxcar_3d_cpu_with_mode(std::span<const float> folds,
                                        std::span<const SizeType> widths,
                                        std::span<float> scores,
                                        SizeType nprofiles,
                                        SizeType nbins,
                                        int nthreads,
                                        ScoreMode score_mode,
                                        bool multi_stage = false) {
    const auto nwidths = widths.size();
    validate_box_widths(widths, nbins);
    nthreads                  = std::max(nthreads, 1);
    const float* folds_ptr    = folds.data();
    float* scores_ptr         = scores.data();
    const SizeType* width_ptr = widths.data();
    if (nthreads == 1) {
        BoxcarScorer3D scorer(nbins, width_ptr, nwidths, score_mode,
                              multi_stage);
        scorer.score(folds_ptr, nprofiles,
                     [scores_ptr, nwidths](SizeType p, SizeType iw, float snr) {
                         scores_ptr[(p * nwidths) + iw] = snr;
                     });
        return;
    }
#pragma omp parallel num_threads(nthreads) default(none)                       \
    firstprivate(folds_ptr, scores_ptr, width_ptr, nprofiles, nbins, nwidths,  \
                     score_mode, multi_stage)
    {
        const auto tid   = static_cast<SizeType>(omp_get_thread_num());
        const auto nthr  = static_cast<SizeType>(omp_get_num_threads());
        const auto begin = (nprofiles * tid) / nthr;
        const auto end   = (nprofiles * (tid + 1)) / nthr;
        BoxcarScorer3D scorer(nbins, width_ptr, nwidths, score_mode,
                              multi_stage);
        float* out = scores_ptr + (begin * nwidths);
        scorer.score(folds_ptr + (begin * 2 * nbins), end - begin,
                     [out, nwidths](SizeType p, SizeType iw, float snr) {
                         out[(p * nwidths) + iw] = snr;
                     });
    }
}

/// Score 3D (E, V) profiles into max-over-width scores [nprofiles] with a
/// chosen ScoreMode.
inline void snr_boxcar_3d_max_cpu_with_mode(std::span<const float> folds,
                                            std::span<const SizeType> widths,
                                            std::span<float> scores,
                                            SizeType nprofiles,
                                            SizeType nbins,
                                            int nthreads,
                                            ScoreMode score_mode,
                                            bool multi_stage = false) {
    const auto nwidths = widths.size();
    validate_box_widths(widths, nbins);
    nthreads                  = std::max(nthreads, 1);
    const float* folds_ptr    = folds.data();
    float* scores_ptr         = scores.data();
    const SizeType* width_ptr = widths.data();
    if (nthreads == 1) {
        BoxcarScorer3D scorer(nbins, width_ptr, nwidths, score_mode,
                              multi_stage);
        scorer.score_max(folds_ptr, nprofiles, scores_ptr);
        return;
    }
#pragma omp parallel num_threads(nthreads) default(none)                       \
    firstprivate(folds_ptr, scores_ptr, width_ptr, nprofiles, nbins, nwidths,  \
                     score_mode, multi_stage)
    {
        const auto tid   = static_cast<SizeType>(omp_get_thread_num());
        const auto nthr  = static_cast<SizeType>(omp_get_num_threads());
        const auto begin = (nprofiles * tid) / nthr;
        const auto end   = (nprofiles * (tid + 1)) / nthr;
        BoxcarScorer3D scorer(nbins, width_ptr, nwidths, score_mode,
                              multi_stage);
        scorer.score_max(folds_ptr + (begin * 2 * nbins), end - begin,
                         scores_ptr + begin);
    }
}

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
