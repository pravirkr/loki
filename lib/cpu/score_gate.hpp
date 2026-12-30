#pragma once

/**
 * @file score_gate.hpp
 * @brief First pass of the two-pass FFA scorer: a value-only Kadane scan that
 * rejects profiles no boxcar can lift to the threshold. Internal.
 */

#include <algorithm>
#include <array>

#include "loki/common/types.hpp"

#include "lib/cpu/lane_simd.hpp"
#include "lib/cpu/screened_bank.hpp"

namespace loki::detection::detail {

/// Smallest and largest V and the sum of |E| of every lane.
struct alignas(64) LaneRange {
    std::array<float, kLaneGroup> lo;
    std::array<float, kLaneGroup> hi;
    std::array<float, kLaneGroup> abs_e;
};

[[gnu::noinline]] inline void
lane_range(const float* e, const float* v, SizeType n, LaneRange& r) noexcept {
    using T = LaneSimd;
    for (SizeType o = 0; o < kLaneGroup; o += T::W) {
        auto lo0       = T::load(v + o);
        auto hi0       = lo0;
        auto lo1       = lo0;
        auto hi1       = lo0;
        auto sum0      = T::set(0.0F);
        auto sum1      = sum0;
        const auto bin = [&](SizeType j, auto& lo, auto& hi, auto& sum) {
            const auto y = T::load(v + (j * kLaneGroup) + o);
            lo           = T::min(lo, y);
            hi           = T::max(hi, y);
            sum = T::add(sum, T::abs(T::load(e + (j * kLaneGroup) + o)));
        };
        SizeType j = 0;
        for (; j + 2 <= n; j += 2) {
            bin(j, lo0, hi0, sum0);
            bin(j + 1, lo1, hi1, sum1);
        }
        if (j < n) {
            bin(j, lo0, hi0, sum0);
        }
        T::store(r.lo.data() + o, T::min(lo0, lo1));
        T::store(r.hi.data() + o, T::max(hi0, hi1));
        T::store(r.abs_e.data() + o, T::add(sum0, sum1));
    }
}

/// Exposure ranges of the gate at @p n bins: a second one pays from 32 bins.
inline SizeType gate_nranges(SizeType n, float thresh) {
    return (n <= 16 || (n <= 32 && thresh >= 6.0F)) ? 1 : 2;
}

/**
 * First pass of the two-pass scorer: the largest tilted sum over all circular
 * windows of up to @p wmax bins, M = max(c), c = max(c, 0) + E_j -
 * (mu + beta) V_j, for K ranges of the window exposure. A profile is rejected
 * when no window of any range can reach @p thresh in the boxcar scorer.
 *
 * With vb = V_tot / n, sigma = sqrt(vb), x the exposure of a window over vb
 * and g(x) = sqrt(x (1 - x / n)): a window with Z >= T has
 * M / sigma >= T g(x) - b x (b = beta sigma), concave in x, so at least the
 * smaller value at the ends of the range.
 *
 * delta bounds the FP32 rounding of both passes for any order of the
 * additions, given the FP64 totals of LanePrep:
 *   [9 u n (m + b) + 2 (n + L) u B + b ev + 8 u (c / n) A
 *    + u (n + L + 2) (min(2 A, 2 n m) + n b) + (8 u A if L > n / 2)]
 *   * (1 + 2 (n + L) (n / L + 2) u),
 * with L = wmax, m = max(cut, 0), c the upper end of the range, A the sum of
 * |E_j| over sigma, B = min(2 A, min over the ranges of
 * [(n / L + 2) m + 2 n b]), and ev the error of a window's exposure. A
 * negative V (ringing at the edge of a gap) makes sum |V| larger than V, by a
 * factor of at most k = 1 + 2 max(-min(V), 0) / vb, which multiplies delta.
 */
template <SizeType K>
[[gnu::noinline]] unsigned gate_scan(const float* e,
                                     const float* v,
                                     SizeType n,
                                     SizeType wmax,
                                     const LanePrep& p,
                                     const LaneRange& range,
                                     float thresh,
                                     float eta) noexcept {
    using T       = LaneSimd;
    using F       = T::F;
    unsigned pass = 0;
    const F zero  = T::set(0.0F);
    const F one   = T::set(1.0F);
    const float u = 0x1p-24F;
    const auto fn = static_cast<float>(n);
    const auto fl = static_cast<float>(wmax);
    const F bins  = T::set(fn);
    const F inv_n = T::set(1.0F / fn);
    const F tt    = T::set(
        thresh *
        (1.0F - (u * std::max(128.0F, 16.0F + (10.0F * fn / (fn - fl))))));
    const float sw = 2.0F * (fn + fl) * u;
    const auto g   = [&](F x) {
        return T::sqrt(T::max(T::mul(x, T::fnma(x, inv_n, one)), zero));
    };
    for (SizeType o = 0; o < kLaneGroup; o += T::W) {
        const F vb0   = T::load(p.vb.data() + o);
        const F vb    = T::sel(T::gt(vb0, zero), vb0, one);
        const F ivb   = T::div(one, vb);
        const F sigma = T::sqrt(vb);
        const F isig  = T::mul(sigma, ivb);
        const F mu    = T::load(p.mu.data() + o);
        const F rlo   = T::mul(T::load(range.lo.data() + o), ivb);
        const F rhi   = T::mul(T::load(range.hi.data() + o), ivb);
        const F ringing =
            T::fma(T::set(2.0F), T::max(T::sub(zero, rlo), zero), one);
        // Exposure of the windows that pass the floors, in units of vb.
        const F ev =
            T::mul(T::set(sw),
                   T::fma(bins, T::max(T::sub(one, rlo), zero), T::set(4.0F)));
        const F feta = T::set(eta);
        const F vlo =
            T::sel(T::gt(rlo, feta), T::max(T::sub(rlo, ev), feta), feta);
        const F vhi =
            T::min(T::set(fn - (eta * (fn - fl))), T::fma(T::set(fl), rhi, ev));
        F edge[K + 1];
        edge[0] = vlo;
        edge[K] = vhi;
        if constexpr (K == 2) {
            const F mid = T::mul(T::set(1.4F), T::sqrt(T::mul(vlo, vhi)));
            edge[1]     = T::min(T::max(mid, vlo), vhi);
        }
        F ge[K + 1];
        for (SizeType k = 0; k <= K; ++k) {
            ge[k] = g(edge[k]);
        }
        F beta[K];
        F b[K];
        F cut[K];
        F c[K];
        F m[K];
        // Slightly above the sum of |E|, for its own rounding.
        const F abs_e  = T::mul(T::mul(T::load(range.abs_e.data() + o), isig),
                                T::set(1.001F));
        const F abs_e2 = T::add(abs_e, abs_e);
        F big          = abs_e2;
        for (SizeType k = 0; k < K; ++k) {
            const F a       = edge[k];
            const F wd      = T::sub(edge[k + 1], a);
            const auto thin = T::ge(T::mul(edge[k + 1], T::set(1.0e-3F)), wd);
            const F chord =
                T::div(T::sub(ge[k + 1], ge[k]), T::sel(thin, one, wd));
            const F tangent =
                T::div(T::fnma(T::mul(T::set(2.0F), a), inv_n, one),
                       T::mul(T::set(2.0F), ge[k]));
            b[k] = T::max(T::mul(T::set(thresh), T::sel(thin, tangent, chord)),
                          zero);
            beta[k] = T::fma(b[k], isig, mu);
            cut[k]  = T::min(T::fms(tt, ge[k], T::mul(b[k], a)),
                             T::fms(tt, ge[k + 1], T::mul(b[k], edge[k + 1])));
            const F mk = T::max(cut[k], zero);
            big        = T::min(big, T::fma(T::set((fn / fl) + 2.0F), mk,
                                            T::mul(T::set(2.0F * fn), b[k])));
            c[k]       = zero;
            m[k]       = zero;
        }
        for (SizeType j = 0; j < n; ++j) {
            const F x = T::load(e + (j * kLaneGroup) + o);
            const F y = T::load(v + (j * kLaneGroup) + o);
#pragma GCC unroll 4
            for (SizeType k = 0; k < K; ++k) {
                c[k] = T::max(T::add(c[k], T::fnma(beta[k], y, x)), zero);
                m[k] = T::max(m[k], c[k]);
            }
        }
        // The wrap: until every run that crossed it has restarted. A later
        // window lies inside the first lap.
        F alive[K];
        for (SizeType k = 0; k < K; ++k) {
            alive[k] = c[k];
        }
        for (SizeType j = 0; j + 1 < wmax;) {
            const SizeType end = std::min(j + 4, wmax - 1);
            for (; j < end; ++j) {
                const F x = T::load(e + (j * kLaneGroup) + o);
                const F y = T::load(v + (j * kLaneGroup) + o);
#pragma GCC unroll 4
                for (SizeType k = 0; k < K; ++k) {
                    c[k] = T::max(T::add(c[k], T::fnma(beta[k], y, x)), zero);
                    m[k] = T::max(m[k], c[k]);
                    alive[k] = T::min(alive[k], c[k]);
                }
            }
            F any = alive[0];
            for (SizeType k = 1; k < K; ++k) {
                any = T::max(any, alive[k]);
            }
            if (T::bits(T::gt(any, zero)) == 0U) {
                break;
            }
        }
        for (SizeType k = 0; k < K; ++k) {
            const F mk = T::max(cut[k], zero);
            const F nb = T::mul(bins, b[k]);
            F delta    = T::mul(T::set(9.0F * u * fn), T::add(mk, b[k]));
            delta      = T::fma(T::set(sw), big, delta);
            delta      = T::fma(b[k], ev, delta);
            delta      = T::fma(
                T::set(u * (fn + fl + 2.0F)),
                T::add(T::min(abs_e2, T::mul(T::set(2.0F * fn), mk)), nb),
                delta);
            delta = T::fma(
                T::mul(T::set(8.0F * u), abs_e),
                T::fma(edge[k + 1], inv_n, T::set(2 * wmax > n ? 1.0F : 0.0F)),
                delta);
            delta = T::mul(delta, T::set(1.0F + (sw * ((fn / fl) + 2.0F))));
            delta = T::mul(delta, ringing);
            // A NaN passes.
            const unsigned below =
                T::bits(T::gt(T::sub(cut[k], delta), T::mul(m[k], isig)));
            pass |= (~below & ((1U << T::W) - 1U)) << o;
        }
    }
    return pass & p.valid;
}

/// FP64 totals and the range of V, then the gate: the lanes that may hold a
/// window at @p thresh or above.
inline unsigned gate_pass(const float* e,
                          const float* v,
                          SizeType n,
                          SizeType wmax,
                          LanePrep& p,
                          float thresh,
                          float eta) noexcept {
    LaneRange range;
    lane_prep(e, v, n, p);
    lane_range(e, v, n, range);
    return gate_nranges(n, thresh) == 1
               ? gate_scan<1>(e, v, n, wmax, p, range, thresh, eta)
               : gate_scan<2>(e, v, n, wmax, p, range, thresh, eta);
}

} // namespace loki::detection::detail
