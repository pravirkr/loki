#pragma once

/**
 * @file screened_bank.hpp
 * @brief The boxcar bank of BoxcarScorer3D on 16 profiles in lane layout
 * with fewer evaluated scores, bit-identical. Internal.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <vector>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

#include "loki/common/types.hpp"

#include "lib/cpu/boxcar_kernels.hpp"
#include "lib/cpu/lane_simd.hpp"
#include "lib/cpu/simd_utils.hpp"
#include "lib/detail/utils.hpp"
#include "lib/detection/canonical_widths.hpp"
#include "lib/detection/glrt_constants.hpp"

namespace loki::detection::detail {

/// Builds without FMA keep the plain scorer: its arithmetic differs there.
#if defined(__AVX2__) && defined(__FMA__)
inline constexpr bool kScreenedBankExact = true;
#else
inline constexpr bool kScreenedBankExact = false;
#endif

/// Totals and the per-lane parameters of the GLRT, bit-identical to
/// BoxcarScorer3D::compute_lane_params.
struct alignas(64) LanePrep {
    std::array<float, kLaneGroup> mu;
    std::array<float, kLaneGroup> vb;
    std::array<float, kLaneGroup> sv;
    std::array<float, kLaneGroup> vt;
    std::array<float, kLaneGroup> fb;
    unsigned valid{0};
};

[[gnu::noinline]] inline void
lane_prep(const float* e, const float* v, SizeType n, LanePrep& p) noexcept {
#ifdef __AVX512F__
    if constexpr (LaneSimd::W == 16) {
        __m512d e0 = _mm512_setzero_pd();
        __m512d e1 = e0;
        __m512d v0 = e0;
        __m512d v1 = e0;
        for (SizeType j = 0; j < n; ++j) {
            const float* er = e + (j * kLaneGroup);
            const float* vr = v + (j * kLaneGroup);
            e0 = _mm512_add_pd(e0, _mm512_cvtps_pd(_mm256_loadu_ps(er)));
            e1 = _mm512_add_pd(e1, _mm512_cvtps_pd(_mm256_loadu_ps(er + 8)));
            v0 = _mm512_add_pd(v0, _mm512_cvtps_pd(_mm256_loadu_ps(vr)));
            v1 = _mm512_add_pd(v1, _mm512_cvtps_pd(_mm256_loadu_ps(vr + 8)));
        }
        const __m512d eps = _mm512_set1_pd(static_cast<double>(kGlrtEpsAbs32));
        const __m512d dn  = _mm512_set1_pd(static_cast<double>(n));
        const auto half   = [&](__m512d es, __m512d vs, SizeType o) {
            const __mmask8 ok = _mm512_cmp_pd_mask(vs, eps, _CMP_NLE_UQ);
            _mm256_store_ps(p.mu.data() + o,
                            _mm512_cvtpd_ps(_mm512_maskz_div_pd(ok, es, vs)));
            _mm256_store_ps(p.vb.data() + o,
                            _mm512_cvtpd_ps(_mm512_maskz_div_pd(ok, vs, dn)));
            _mm256_store_ps(p.sv.data() + o,
                            _mm512_cvtpd_ps(_mm512_maskz_sqrt_pd(ok, vs)));
            _mm256_store_ps(p.vt.data() + o,
                            _mm512_cvtpd_ps(_mm512_maskz_mov_pd(ok, vs)));
            return static_cast<unsigned>(ok);
        };
        p.valid = half(e0, v0, 0) | (half(e1, v1, 8) << 8U);
        _mm512_store_ps(
            p.fb.data(),
            _mm512_max_ps(_mm512_set1_ps(kGlrtEpsAbs32),
                          _mm512_mul_ps(_mm512_set1_ps(kGlrtEpsRel32),
                                        _mm512_load_ps(p.vt.data()))));
        return;
    }
#endif
    alignas(64) std::array<double, kLaneGroup> et{};
    alignas(64) std::array<double, kLaneGroup> vt{};
#if defined(__AVX2__) && defined(__FMA__)
    {
        for (SizeType h = 0; h < kLaneGroup; h += 8) {
            __m256d e0 = _mm256_setzero_pd();
            __m256d e1 = e0;
            __m256d v0 = e0;
            __m256d v1 = e0;
            for (SizeType j = 0; j < n; ++j) {
                const float* er = e + (j * kLaneGroup) + h;
                const float* vr = v + (j * kLaneGroup) + h;
                e0 = _mm256_add_pd(e0, _mm256_cvtps_pd(_mm_loadu_ps(er)));
                e1 = _mm256_add_pd(e1, _mm256_cvtps_pd(_mm_loadu_ps(er + 4)));
                v0 = _mm256_add_pd(v0, _mm256_cvtps_pd(_mm_loadu_ps(vr)));
                v1 = _mm256_add_pd(v1, _mm256_cvtps_pd(_mm_loadu_ps(vr + 4)));
            }
            _mm256_store_pd(et.data() + h, e0);
            _mm256_store_pd(et.data() + h + 4, e1);
            _mm256_store_pd(vt.data() + h, v0);
            _mm256_store_pd(vt.data() + h + 4, v1);
        }
    }
#else
    {
        for (SizeType j = 0; j < n; ++j) {
#pragma omp simd
            for (SizeType l = 0; l < kLaneGroup; ++l) {
                et[l] += static_cast<double>(e[(j * kLaneGroup) + l]);
                vt[l] += static_cast<double>(v[(j * kLaneGroup) + l]);
            }
        }
    }
#endif
    p.valid = 0;
    for (SizeType l = 0; l < kLaneGroup; ++l) {
        const auto q = compute_glrt_profile_params(et[l], vt[l], n);
        p.mu[l]      = q.mu_hat;
        p.vb[l]      = q.v_bar;
        p.sv[l]      = q.sqrt_vtot;
        p.vt[l]      = q.v_tot_f;
        p.fb[l]      = q.floor_base;
        p.valid |= (q.valid ? 1U : 0U) << l;
    }
}

/**
 * The boxcar bank, bit-identical to BoxcarScorer3D (kBoxcarGlrt).
 *
 * For each canonical width k the first pass takes only the largest window sum
 * C (and the smallest, for the complement width). The window exposure
 * k v_bar + D lies in a range known from the prefix sums and the largest and
 * smallest V, so each width has a lower and an upper bound of its score. The
 * second pass evaluates Z with the arithmetic of BoxcarScorer3D for the
 * windows whose C can still give the maximum (or reach the threshold), or for
 * all windows of a width if many starts remain (bright profiles).
 */
class ScreenedBank {
public:
    using T = LaneSimd;
    using F = typename T::F;
    using M = typename T::M;

    ScreenedBank(SizeType nbins, std::span<const SizeType> widths, float eta)
        : m_n(nbins),
          m_nw(widths.size()),
          m_canon(build_canonical_widths(widths, nbins)),
          m_wmax(m_canon.max_k),
          m_pc((nbins + m_wmax) * kLaneGroup),
          m_pd((nbins + m_wmax) * kLaneGroup),
          m_cmax(m_canon.entries.size() * kLaneGroup),
          m_cmin(m_canon.entries.size() * kLaneGroup),
          m_rhi(m_canon.entries.size() * kLaneGroup),
          m_rows(nbins + 64),
          m_snr(widths.size() * kLaneGroup),
          m_hit(widths.size()) {
        for (const auto& en : m_canon.entries) {
            const auto ef = glrt_eta_frac(nbins, en.k, eta);
            m_ew.push_back(ef.w);
            m_eo.push_back(ef.off);
        }
    }

    [[nodiscard]] SizeType nwidths() const noexcept { return m_nw; }

    /// Largest score over the widths. False: a window may miss the exposure
    /// floors, use the plain scorer.
    bool lanes_max(const float* e,
                   const float* v,
                   const LanePrep& p,
                   float* out) noexcept {
        prefix(e, v, p);
        alignas(64) std::array<float, kLaneGroup> best;
        if (!screen(p, best.data())) {
            return false;
        }
        alignas(64) std::array<float, kLaneGroup> q;
        q.fill(std::numeric_limits<float>::lowest());
        const SizeType nc = m_canon.entries.size();
        for (SizeType ic = 0; ic < nc; ++ic) {
            const auto& en = m_canon.entries[ic];
            if (en.pos_iw >= 0) {
                rescan(ic, p, best.data(), false, q.data());
            }
            if (en.neg_iw >= 0) {
                rescan(ic, p, best.data(), true, q.data());
            }
            for (SizeType o = 0; o < kLaneGroup; o += T::W) {
                T::store(best.data() + o,
                         T::max(T::load(best.data() + o),
                                T::mul(T::load(q.data() + o),
                                       T::set(1.0F - 1.0e-6F))));
            }
        }
        for (SizeType l = 0; l < kLaneGroup; ++l) {
            out[l] = ((p.valid >> l) & 1U) != 0U ? q[l] * p.sv[l] : 0.0F;
        }
        return true;
    }

    /// Scores at or above @p thresh > 0, per width: emit(lane, iw, snr) in
    /// (lane, width) order. Returns false as lanes_max().
    template <typename Emit>
    bool lanes_hits(const float* e,
                    const float* v,
                    const LanePrep& p,
                    SizeType nvalid,
                    float thresh,
                    Emit&& emit) {
        prefix(e, v, p);
        alignas(64) std::array<float, kLaneGroup> best;
        if (!screen(p, best.data())) {
            return false;
        }
        // Lowest q = Z / sqrt(V_tot) of a hit, with room for its rounding.
        alignas(64) std::array<float, kLaneGroup> tq;
        for (SizeType l = 0; l < kLaneGroup; ++l) {
            tq[l] = ((p.valid >> l) & 1U) != 0U
                        ? (thresh * (1.0F - 1.0e-5F)) / p.sv[l]
                        : std::numeric_limits<float>::max();
        }
        std::ranges::fill(m_hit, std::uint16_t{0});
        unsigned any      = 0;
        const SizeType nc = m_canon.entries.size();
        for (SizeType ic = 0; ic < nc; ++ic) {
            const auto& en = m_canon.entries[ic];
            for (const bool neg : {false, true}) {
                const int32_t iw = neg ? en.neg_iw : en.pos_iw;
                if (iw < 0) {
                    continue;
                }
                alignas(64) std::array<float, kLaneGroup> q;
                q.fill(std::numeric_limits<float>::lowest());
                if (!rescan(ic, p, tq.data(), neg, q.data())) {
                    continue;
                }
                float* snr   = m_snr.data() + (iw * kLaneGroup);
                unsigned hit = 0;
                for (SizeType o = 0; o < kLaneGroup; o += T::W) {
                    const F z =
                        T::mul(T::load(q.data() + o), T::load(p.sv.data() + o));
                    T::store(snr + o, z);
                    hit |= T::bits(T::ge(z, T::set(thresh))) << o;
                }
                hit &= p.valid & ((1U << nvalid) - 1U);
                m_hit[iw] = static_cast<std::uint16_t>(hit);
                any |= hit;
            }
        }
        for (; any != 0U; any &= any - 1U) {
            const auto l = static_cast<SizeType>(__builtin_ctz(any));
            for (SizeType iw = 0; iw < m_nw; ++iw) {
                if (((m_hit[iw] >> l) & 1U) != 0U) {
                    emit(l, iw, m_snr[(iw * kLaneGroup) + l]);
                }
            }
        }
        return true;
    }

private:
    SizeType m_n;
    SizeType m_nw;
    CanonicalWidthPlan m_canon;
    SizeType m_wmax;
    std::vector<float> m_ew;
    std::vector<float> m_eo;
    utils::UninitVector<float> m_pc;
    utils::UninitVector<float> m_pd;
    utils::UninitVector<float> m_cmax;
    utils::UninitVector<float> m_cmin;
    utils::UninitVector<float> m_rhi; ///< upper bound of 1 / sqrt(V_W V_off)
    std::vector<std::uint16_t> m_rows;
    utils::UninitVector<float> m_snr; ///< lanes_hits: [width][lane]
    std::vector<std::uint16_t> m_hit; ///< lanes_hits: lanes with a hit
    /// A width that keeps more than 1 / kDenseStarts of its starts is
    /// evaluated at every start: about the cost of a start picked out of a mask
    /// over that of one in a plain loop. Only the speed depends on it.
    static constexpr SizeType kDenseStarts = 8;
    alignas(64) std::array<float, kLaneGroup> m_vlo{};
    alignas(64) std::array<float, kLaneGroup> m_vhi{};
    alignas(64) std::array<float, kLaneGroup> m_rng{};

    /// Centred circular prefix sums, as BoxcarScorer3D, with the range of V
    /// and of the exposure prefix.
    [[gnu::noinline]] void
    prefix(const float* e, const float* v, const LanePrep& p) noexcept {
        float* __restrict__ pc = m_pc.data();
        float* __restrict__ pd = m_pd.data();
        for (SizeType o = 0; o < kLaneGroup; o += T::W) {
            const F mu = T::load(p.mu.data() + o);
            const F vb = T::load(p.vb.data() + o);
            F rc       = T::set(0.0F);
            F rd       = rc;
            F lo       = T::load(v + o);
            F hi       = lo;
            F dl       = T::set(std::numeric_limits<float>::max());
            F dh       = T::set(std::numeric_limits<float>::lowest());
            for (SizeType j = 0; j < m_n; ++j) {
                const F x = T::load(e + (j * kLaneGroup) + o);
                const F y = T::load(v + (j * kLaneGroup) + o);
                rc        = T::add(rc, T::fnma(mu, y, x));
                rd        = T::add(rd, T::fixed(T::sub(y, vb)));
                lo        = T::min(lo, y);
                hi        = T::max(hi, y);
                dl        = T::min(dl, rd);
                dh        = T::max(dh, rd);
                T::store(pc + (j * kLaneGroup) + o, rc);
                T::store(pd + (j * kLaneGroup) + o, rd);
            }
            for (SizeType j = 0; j < m_wmax; ++j) {
                T::store(pc + ((m_n + j) * kLaneGroup) + o,
                         T::add(T::load(pc + (j * kLaneGroup) + o), rc));
                const F d = T::add(T::load(pd + (j * kLaneGroup) + o), rd);
                dl        = T::min(dl, d);
                dh        = T::max(dh, d);
                T::store(pd + ((m_n + j) * kLaneGroup) + o, d);
            }
            T::store(m_vlo.data() + o, lo);
            T::store(m_vhi.data() + o, hi);
            T::store(m_rng.data() + o, T::sub(dh, dl));
        }
    }

    /// Largest (and with Neg smallest) window sum of k bins over the starts.
    template <bool Neg>
    [[gnu::always_inline]] void
    extremes(const float* a, SizeType k, F& cm, F& cn) const noexcept {
        const float* b = a + (k * kLaneGroup);
        F m0           = T::sub(T::load(b), T::load(a));
        F m1           = m0;
        F n0           = m0;
        F n1           = m0;
        SizeType j     = 0;
        if constexpr (!Neg) {
            F m2 = m0;
            F m3 = m0;
            for (; j + 4 <= m_n; j += 4) {
                const float* aj = a + (j * kLaneGroup);
                const float* bj = b + (j * kLaneGroup);
                m0              = T::max(m0, T::sub(T::load(bj), T::load(aj)));
                m1              = T::max(m1, T::sub(T::load(bj + kLaneGroup),
                                                    T::load(aj + kLaneGroup)));
                m2 = T::max(m2, T::sub(T::load(bj + (2 * kLaneGroup)),
                                       T::load(aj + (2 * kLaneGroup))));
                m3 = T::max(m3, T::sub(T::load(bj + (3 * kLaneGroup)),
                                       T::load(aj + (3 * kLaneGroup))));
            }
            m1 = T::max(m1, T::max(m2, m3));
        } else {
            for (; j + 2 <= m_n; j += 2) {
                const float* aj = a + (j * kLaneGroup);
                const float* bj = b + (j * kLaneGroup);
                const F c0      = T::sub(T::load(bj), T::load(aj));
                const F c1 =
                    T::sub(T::load(bj + kLaneGroup), T::load(aj + kLaneGroup));
                m0 = T::max(m0, c0);
                m1 = T::max(m1, c1);
                n0 = T::min(n0, c0);
                n1 = T::min(n1, c1);
            }
        }
        for (; j < m_n; ++j) {
            const F c0 = T::sub(T::load(b + (j * kLaneGroup)),
                                T::load(a + (j * kLaneGroup)));
            m0         = T::max(m0, c0);
            n0         = T::min(n0, c0);
        }
        cm = T::max(m0, m1);
        cn = T::sub(T::set(0.0F), T::min(n0, n1));
    }

    /// Per width: extreme window sums and bounds. @p best gets the largest
    /// lower bound of q. False when some window may miss an exposure floor.
    [[gnu::noinline]] bool screen(const LanePrep& p, float* best) noexcept {
        const SizeType nc = m_canon.entries.size();
        const float* pc   = m_pc.data();
        unsigned ok       = 0xFFFFU;
        const float u     = std::numeric_limits<float>::epsilon();
        for (SizeType o = 0; o < kLaneGroup; o += T::W) {
            const F vt  = T::load(p.vt.data() + o);
            const F vb  = T::load(p.vb.data() + o);
            const F fb  = T::load(p.fb.data() + o);
            const F lo  = T::load(m_vlo.data() + o);
            const F hi  = T::load(m_vhi.data() + o);
            const F rng = T::load(m_rng.data() + o);
            // Rounding of a difference of exposure prefix sums.
            const F slk = T::mul(
                rng, T::set(2.0F * u * static_cast<float>(m_n + m_wmax)));
            const F half = T::mul(vt, T::set(0.5F));
            const F zero = T::set(0.0F);
            const F tiny = T::set(1.0e-30F);
            const F down = T::max(T::sub(vb, lo), zero);
            const F up   = T::max(T::sub(hi, vb), zero);
            F top        = zero;
            // V_W V_off <= half^2 must not overflow.
            unsigned okh = T::bits(T::gt(T::set(1.0e38F), T::mul(half, half)));
            for (SizeType ic = 0; ic < nc; ++ic) {
                const auto& en   = m_canon.entries[ic];
                const SizeType k = en.k;
                const bool neg   = en.neg_iw >= 0;
                F cm             = zero;
                F cn             = zero;
                if (neg) {
                    extremes<true>(pc + o, k, cm, cn);
                    T::store(m_cmin.data() + (ic * kLaneGroup) + o, cn);
                } else {
                    extremes<false>(pc + o, k, cm, cn);
                }
                T::store(m_cmax.data() + (ic * kLaneGroup) + o, cm);
                // Exposure of the windows: k v_bar + D, -dlo <= D <= dhi.
                const F fkv = T::set(static_cast<float>(k));
                const F fok = T::set(static_cast<float>(m_n - k));
                const F dlo = T::min(rng, T::fma(fkv, down, slk));
                const F dhi = T::min(rng, T::fma(fkv, up, slk));
                const F kv  = T::mul(fkv, vb);
                const F ov  = T::mul(fok, vb);
                const F w0  = T::sub(kv, dlo);
                const F w1  = T::add(kv, dhi);
                const F f0  = T::add(ov, dlo);
                const F f1  = T::sub(ov, dhi);
                const F s   = T::set(1.0F + 1.0e-5F);
                const F fw  = T::max(fb, T::mul(T::set(m_ew[ic]), vt));
                const F fo  = T::max(fb, T::mul(T::set(m_eo[ic]), vt));
                okh &= T::bits(T::mand(T::gt(w0, T::mul(fw, s)),
                                       T::gt(f1, T::mul(fo, s))));
                if ((~okh & (p.valid >> o) & ((1U << T::W) - 1U)) != 0U) {
                    return false; // usually at the first width
                }
                // V_W V_off is concave in V_W: least at an end of the range,
                // largest at an end or at V_tot / 2.
                const F p0   = T::mul(w0, f0);
                const F p1   = T::mul(w1, f1);
                const F pmin = T::max(T::min(p0, p1), tiny);
                const F ptop = T::max(p0, p1);
                const F pmax = T::sel(T::mand(T::gt(half, w0), T::gt(w1, half)),
                                      T::max(ptop, T::mul(half, half)), ptop);
                const F rlo =
                    T::mul(T::rsq(T::max(pmax, tiny)),
                           T::set((1.0F - T::kRsqErr) * (1.0F - 1.0e-5F)));
                const F rhi = T::mul(T::rsq(pmin), T::set((1.0F + T::kRsqErr) *
                                                          (1.0F + 1.0e-5F)));
                T::store(m_rhi.data() + (ic * kLaneGroup) + o, rhi);
                if (en.pos_iw >= 0) {
                    top = T::max(top, T::mul(cm, rlo));
                }
                if (neg) {
                    top = T::max(top, T::mul(cn, rlo));
                }
            }
            // Some positive sum in every lane, so the bounds are ordered.
            okh &= T::bits(T::gt(top, zero));
            ok &= (okh << o) | ~(((1U << T::W) - 1U) << o);
            T::store(best + o, top);
        }
        if (p.valid != 0xFFFFU) {
            for (SizeType l = 0; l < kLaneGroup; ++l) {
                if (((p.valid >> l) & 1U) == 0U) {
                    best[l] = std::numeric_limits<float>::max();
                }
            }
        }
        return ((ok | ~p.valid) & 0xFFFFU) == 0xFFFFU;
    }

    /// Exact q for the windows of width entry @p ic with q possibly >=
    /// floor_q; @p q keeps the per-lane maximum. True if any was evaluated.
    bool rescan(SizeType ic,
                const LanePrep& p,
                const float* floor_q,
                bool neg,
                float* q) noexcept {
        const float* cm = (neg ? m_cmin : m_cmax).data() + (ic * kLaneGroup);
        const float* rh = m_rhi.data() + (ic * kLaneGroup);
        unsigned lanes  = 0;
        for (SizeType o = 0; o < kLaneGroup; o += T::W) {
            lanes |= T::bits(T::ge(T::mul(T::load(cm + o), T::load(rh + o)),
                                   T::load(floor_q + o)))
                     << o;
        }
        if (lanes == 0) {
            return false;
        }
        // Every lane keeps a start: many lanes, many starts.
        const auto nlanes = static_cast<SizeType>(__builtin_popcount(lanes));
        if (nlanes * kDenseStarts > m_n ||
            !rescan_rows(ic, p, floor_q, neg, lanes, q)) {
            eval_width(ic, p, neg, lanes, q);
        }
        return true;
    }

    /// False, with nothing evaluated, if too many starts remain.
    [[gnu::noinline]] bool rescan_rows(SizeType ic,
                                       const LanePrep& p,
                                       const float* floor_q,
                                       bool neg,
                                       unsigned lanes,
                                       float* q) noexcept {
        const SizeType k    = m_canon.entries[ic].k;
        const float* a      = m_pc.data() + (neg ? k * kLaneGroup : 0);
        const float* b      = m_pc.data() + (neg ? 0 : k * kLaneGroup);
        const float* rh     = m_rhi.data() + (ic * kLaneGroup);
        std::uint16_t* rows = m_rows.data();
        if constexpr (T::W != kLaneGroup) {
            std::fill_n(rows, m_n, std::uint16_t{0});
        }
        for (SizeType o = 0; o < kLaneGroup; o += T::W) {
            if (((lanes >> o) & ((1U << T::W) - 1U)) == 0U) {
                continue;
            }
            // C >= floor_q / rhi
            const F thr = T::mul(T::div(T::load(floor_q + o), T::load(rh + o)),
                                 T::set(1.0F - 1.0e-5F));
            for (SizeType j = 0; j < m_n; ++j) {
                const unsigned x =
                    T::bits(T::ge(T::sub(T::load(b + (j * kLaneGroup) + o),
                                         T::load(a + (j * kLaneGroup) + o)),
                                  thr));
                if constexpr (T::W == kLaneGroup) {
                    rows[j] = static_cast<std::uint16_t>(x);
                } else {
                    rows[j] |= static_cast<std::uint16_t>(x << o);
                }
            }
        }
        SizeType nrows = 0;
        for (SizeType j = 0; j < m_n; ++j) {
            nrows += rows[j] != 0 ? 1 : 0;
        }
        if (nrows * kDenseStarts > m_n) {
            return false;
        }
        for (SizeType j = 0; j < m_n; j += 4) {
            std::uint64_t four = 0;
            std::memcpy(&four, rows + j, sizeof(four));
            if (four == 0) {
                continue;
            }
            for (SizeType i = j; i < std::min(j + 4, m_n); ++i) {
                if (rows[i] != 0) {
                    eval_row(ic, i, p, neg, rows[i], q);
                }
            }
        }
        return true;
    }

    /// eval_row() of every start bin.
    [[gnu::noinline]] void eval_width(SizeType ic,
                                      const LanePrep& p,
                                      bool neg,
                                      unsigned lanes,
                                      float* q) noexcept {
#if defined(__AVX2__) && defined(__FMA__)
        const SizeType k  = m_canon.entries[ic].k;
        const __m256 fk   = _mm256_set1_ps(static_cast<float>(k));
        const __m256 fnk  = _mm256_set1_ps(static_cast<float>(m_n - k));
        const __m256 half = _mm256_set1_ps(neg ? 0.5F : -0.5F);
        for (SizeType o = 0; o < kLaneGroup; o += 8) {
            if (((lanes >> o) & 0xFFU) == 0U) {
                continue;
            }
            const float* c  = m_pc.data() + o;
            const float* d  = m_pd.data() + o;
            const __m256 vb = _mm256_loadu_ps(p.vb.data() + o);
            __m256 top = _mm256_set1_ps(std::numeric_limits<float>::lowest());
#pragma GCC unroll 4
            for (SizeType j = 0; j < m_n; ++j) {
                top = _mm256_max_ps(top, window_q(c + (j * kLaneGroup),
                                                  d + (j * kLaneGroup), k, fk,
                                                  fnk, vb, half));
            }
            alignas(32) std::array<float, 8> zz;
            _mm256_store_ps(zz.data(), top);
            for (unsigned m = (lanes >> o) & 0xFFU; m != 0U; m &= m - 1U) {
                const auto l = static_cast<SizeType>(__builtin_ctz(m));
                q[o + l]     = std::max(q[o + l], zz[l]);
            }
        }
#else
        for (SizeType j = 0; j < m_n; ++j) {
            eval_row(ic, j, p, neg, lanes, q);
        }
#endif
    }

#if defined(__AVX2__) && defined(__FMA__)
    /// q = +-C / sqrt(V_W V_off) of one window in 8 lanes, @p half = -+0.5:
    /// the arithmetic of BoxcarScorer3D::finish_group_glrt.
    [[gnu::always_inline]] static __m256 window_q(const float* c,
                                                  const float* d,
                                                  SizeType k,
                                                  __m256 fk,
                                                  __m256 fnk,
                                                  __m256 vb,
                                                  __m256 half) noexcept {
        const __m256 cw   = _mm256_sub_ps(_mm256_loadu_ps(c + (k * kLaneGroup)),
                                          _mm256_loadu_ps(c));
        const __m256 dw   = _mm256_sub_ps(_mm256_loadu_ps(d + (k * kLaneGroup)),
                                          _mm256_loadu_ps(d));
        const __m256 prod = fixed(_mm256_mul_ps(_mm256_fmadd_ps(fk, vb, dw),
                                                _mm256_fmsub_ps(fnk, vb, dw)));
        const __m256 r    = _mm256_rsqrt_ps(prod);
        const __m256 t2 =
            _mm256_fmadd_ps(r, _mm256_mul_ps(prod, r), _mm256_set1_ps(-3.0F));
        return _mm256_mul_ps(_mm256_mul_ps(cw, half),
                             fixed(_mm256_mul_ps(t2, r)));
    }
#endif

    /// The arithmetic of BoxcarScorer3D::finish_group_glrt for one start bin.
    void eval_row(SizeType ic,
                  SizeType j,
                  const LanePrep& p,
                  bool neg,
                  unsigned lanes,
                  float* q) noexcept {
        const SizeType k = m_canon.entries[ic].k;
        const float* a   = m_pc.data() + (j * kLaneGroup);
        const float* c   = m_pd.data() + (j * kLaneGroup);
#if defined(__AVX2__) && defined(__FMA__)
        const __m256 fk   = _mm256_set1_ps(static_cast<float>(k));
        const __m256 fnk  = _mm256_set1_ps(static_cast<float>(m_n - k));
        const __m256 half = _mm256_set1_ps(neg ? 0.5F : -0.5F);
        for (SizeType o = 0; o < kLaneGroup; o += 8) {
            const unsigned lm = (lanes >> o) & 0xFFU;
            if (lm == 0U) {
                continue;
            }
            alignas(32) std::array<float, 8> zz;
            _mm256_store_ps(zz.data(),
                            window_q(a + o, c + o, k, fk, fnk,
                                     _mm256_loadu_ps(p.vb.data() + o), half));
            for (unsigned m = lm; m != 0U; m &= m - 1U) {
                const auto l = static_cast<SizeType>(__builtin_ctz(m));
                q[o + l]     = std::max(q[o + l], zz[l]);
            }
        }
#else
        const float* b = a + (k * kLaneGroup);
        const float* d = c + (k * kLaneGroup);
        for (unsigned m = lanes; m != 0U; m &= m - 1U) {
            const auto l   = static_cast<SizeType>(__builtin_ctz(m));
            const float dw = d[l] - c[l];
            const float vw = (static_cast<float>(k) * p.vb[l]) + dw;
            const float vo = (static_cast<float>(m_n - k) * p.vb[l]) - dw;
            const float z  = (b[l] - a[l]) * inv_sqrt_nr_scalar(vw * vo);
            q[l]           = std::max(q[l], neg ? -z : z);
        }
#endif
    }
};

/// Rows [n][e, v][nbins] of nvalid <= 16 profiles into lane layout; absent
/// profiles get V = 0 (an invalid lane, score 0).
inline void rows_to_lanes(const float* folds,
                          SizeType nbins,
                          SizeType nvalid,
                          float* e,
                          float* v) noexcept {
#if defined(__AVX2__) && defined(__FMA__)
    if (nvalid == kLaneGroup) {
        const SizeType nfull = nbins - (nbins % 8);
        std::array<const float*, 8> in{};
        std::array<float*, 8> out{};
        for (SizeType h = 0; h < kLaneGroup; h += 8) {
            for (SizeType c0 = 0; c0 < nfull; c0 += 8) {
                for (SizeType s = 0; s < 2; ++s) {
                    for (SizeType r = 0; r < 8; ++r) {
                        in[r] =
                            folds + ((h + r) * 2 * nbins) + (s * nbins) + c0;
                        out[r] = (s == 0 ? e : v) + ((c0 + r) * kLaneGroup) + h;
                    }
                    simd_utils::transpose8x8(in.data(), out.data());
                }
            }
            for (SizeType j = nfull; j < nbins; ++j) {
                for (SizeType r = h; r < h + 8; ++r) {
                    e[(j * kLaneGroup) + r] = folds[(r * 2 * nbins) + j];
                    v[(j * kLaneGroup) + r] =
                        folds[(r * 2 * nbins) + nbins + j];
                }
            }
        }
        return;
    }
#endif
    for (SizeType j = 0; j < nbins; ++j) {
        for (SizeType r = 0; r < kLaneGroup; ++r) {
            e[(j * kLaneGroup) + r] =
                r < nvalid ? folds[(r * 2 * nbins) + j] : 0.0F;
            v[(j * kLaneGroup) + r] =
                r < nvalid ? folds[(r * 2 * nbins) + nbins + j] : 0.0F;
        }
    }
}

} // namespace loki::detection::detail
