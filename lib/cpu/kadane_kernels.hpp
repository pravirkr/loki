#pragma once

/**
 * @file kadane_kernels.hpp
 * @brief CPU Kadane S/N scorer of circular (e, v) profiles with a variance
 * per bin. Internal.
 *
 * Statistic (the same as lib/cuda/kadane_glrt_device.cuh). With V = sum v,
 * mu = sum e / V and a bias b in S/N per sqrt(bin variance), beta =
 * b / sqrt(V / n): scan t_j = e_j - (mu + beta) v_j over the n + cap - 1 bins
 * j = 0, 1, .. mod n. Add t_j to the running sum c; keep the window if c is
 * strictly larger than the best so far, it has at most cap bins and it passes
 * the exposure floors; restart after bin j if c < 0. The S/N of the best
 * window W is (c + beta V_W) / sqrt(V_W (V - V_W) / V), and the profile's is
 * the largest over the biases (the first bias on a tie).
 *
 * Floors (as the boxcar bank): V_W > eta |W| V / n, and the same for the
 * complement. A bin with v <= 1e-2 V / n is empty: a window neither begins
 * nor ends in one. A profile without a valid window scores 0.
 *
 * Caps above n / 2 add scans of the negated profile (kadane_score_lanes_dip)
 * for windows of n - cap to n / 2 bins; the winner is their complement.
 */

#include <algorithm>
#include <array>
#include <span>
#include <vector>

#include "loki/common/types.hpp"

#include "lib/cpu/lane_simd.hpp"
#include "lib/detection/glrt_constants.hpp"
#include "lib/detection/kadane_score.hpp"

namespace loki::detection::detail {

/// Largest variance of an empty bin, over the mean one.
inline constexpr float kKadaneEmptyBin = 1.0e-2F;

/// Kadane scan of 16 profiles in lane layout, e and v `[n][16]`, with K
/// biases. S is the SIMD type.
template <typename S, SizeType K> struct KadaneLanes {
    static constexpr SizeType kLanes = 16;
    using F                          = typename S::F;
    using M                          = typename S::M;

    /// Running and best windows; u is the exposure above the floor,
    /// sum (v - eta V / n), and w the number of bins.
    struct Scan {
        F c[K];
        F u[K];
        F w[K];
        F best_c[K];
        F best_u[K];
        F best_w[K];
    };

    struct Profile {
        F mu;
        F vt;
        F ivt;
        F floor;
        F empty;
        F umax;
        F wmin;
        F wmax;
        F beta[K]; ///< per unit of variance, with the rest of the mean
    };

    /// One bin. Checked: some window could miss an exposure floor or begin or
    /// end in an empty bin. Neg: scan mu v - e, windows of >= wmin bins.
    template <bool Checked, bool Neg>
    [[gnu::always_inline]] static void
    step(const F e, const F v, const Profile& p, Scan& s) {
        const F zero = S::set(0.0F);
        const F one  = S::set(1.0F);
        // Apart from beta, which holds the rest of the mean.
        const F x = S::fixed(Neg ? S::fms(p.mu, v, e) : S::fnma(p.mu, v, e));
        const F y = S::sub(v, p.floor);
#pragma GCC unroll 4
        for (SizeType k = 0; k < K; ++k) {
            const M run = S::ge(s.c[k], zero);
            s.c[k]      = S::addif(run, s.c[k], S::fnma(p.beta[k], v, x));
            s.u[k]      = S::addif(run, s.u[k], y);
            s.w[k]      = S::addif(run, s.w[k], one);
            M take = S::mand(S::gt(s.c[k], s.best_c[k]), S::gt(p.wmax, s.w[k]));
            if constexpr (Neg) {
                take = S::mand(take, S::gt(s.w[k], p.wmin));
            }
            if constexpr (Checked) {
                take = S::mand(
                    take, S::mand(S::gt(s.u[k], zero), S::gt(p.umax, s.u[k])));
                take = S::mand(take, S::gt(v, p.empty));
            }
            s.best_c[k] = S::sel(take, s.c[k], s.best_c[k]);
            s.best_u[k] = S::sel(take, s.u[k], s.best_u[k]);
            s.best_w[k] = S::sel(take, s.w[k], s.best_w[k]);
            if constexpr (Checked) {
                // An empty first bin: restart.
                const M skip = S::mand(S::ge(one, s.w[k]), S::ge(p.empty, v));
                s.c[k]       = S::sel(skip, S::set(-1.0F), s.c[k]);
            }
        }
    }

    template <bool Checked, bool Neg>
    static void laps(const float* e,
                     const float* v,
                     SizeType n,
                     SizeType cap,
                     const Profile& p,
                     Scan& s) {
        for (SizeType j = 0; j < n; ++j) {
            step<Checked, Neg>(S::load(e + (j * kLanes)),
                               S::load(v + (j * kLanes)), p, s);
        }
        // Windows that wrap. Once a run restarts, every later window was
        // already seen in the first lap.
        std::array<unsigned, K> alive;
        alive.fill(~0U);
        for (SizeType j = 0; j + 1 < cap; ++j) {
            unsigned any = 0U;
            for (SizeType k = 0; k < K; ++k) {
                alive[k] &= S::bits(S::ge(s.c[k], S::set(0.0F)));
                any |= alive[k];
            }
            if (any == 0U) {
                break;
            }
            step<Checked, Neg>(S::load(e + (j * kLanes)),
                               S::load(v + (j * kLanes)), p, s);
        }
    }

    /// Raises top (and its width) to the best score of these biases.
    /// @p lo, @p hi: fewest and most bins of a window.
    template <bool Neg>
    static void score(const float* e,
                      const float* v,
                      SizeType n,
                      SizeType lo,
                      SizeType hi,
                      const float* biases,
                      float eta,
                      float* top_snr,
                      float* top_width) {
        const F zero        = S::set(0.0F);
        const F one         = S::set(1.0F);
        const auto fn       = static_cast<float>(n);
        const F bins        = S::set(fn);
        const unsigned full = (1U << S::W) - 1U;
        for (SizeType o = 0; o < kLanes; o += S::W) {
            const float* eo = e + o;
            const float* vo = v + o;
            // Totals in two steps: plain sums, then the rest of the mean.
            F e0       = zero;
            F e1       = zero;
            F v0       = zero;
            F v1       = zero;
            F vmin     = S::load(vo);
            SizeType j = 0;
            for (; j + 2 <= n; j += 2) {
                const F va = S::load(vo + (j * kLanes));
                const F vb = S::load(vo + ((j + 1) * kLanes));
                e0         = S::add(e0, S::load(eo + (j * kLanes)));
                e1         = S::add(e1, S::load(eo + ((j + 1) * kLanes)));
                v0         = S::add(v0, va);
                v1         = S::add(v1, vb);
                vmin       = S::min(vmin, S::min(va, vb));
            }
            if (j < n) {
                const F va = S::load(vo + (j * kLanes));
                e0         = S::add(e0, S::load(eo + (j * kLanes)));
                v0         = S::add(v0, va);
                vmin       = S::min(vmin, va);
            }
            const F vt   = S::add(v0, v1);
            const M live = S::gt(vt, S::set(kGlrtEpsAbs32));
            Profile p;
            p.vt    = S::sel(live, vt, one);
            p.ivt   = S::div(one, p.vt);
            p.mu    = S::mul(S::add(e0, e1), p.ivt);
            p.floor = S::mul(S::set(eta / fn), p.vt);
            p.empty = S::mul(S::set(kKadaneEmptyBin / fn), p.vt);
            p.umax  = S::mul(S::set(1.0F - eta), p.vt);
            p.wmin  = S::set(static_cast<float>(lo) - 0.5F);
            p.wmax  = S::set(static_cast<float>(hi) + 0.5F);
            F r0    = zero;
            F r1    = zero;
            for (j = 0; j + 2 <= n; j += 2) {
                r0 = S::add(r0, S::fnma(p.mu, S::load(vo + (j * kLanes)),
                                        S::load(eo + (j * kLanes))));
                r1 = S::add(r1, S::fnma(p.mu, S::load(vo + ((j + 1) * kLanes)),
                                        S::load(eo + ((j + 1) * kLanes))));
            }
            if (j < n) {
                r0 = S::add(r0, S::fnma(p.mu, S::load(vo + (j * kLanes)),
                                        S::load(eo + (j * kLanes))));
            }
            const F rest  = S::mul(S::add(r0, r1), p.ivt);
            const F scale = S::sqrt(S::mul(bins, p.ivt));
            F beta[K];
            Scan s;
            for (SizeType k = 0; k < K; ++k) {
                beta[k]   = S::mul(S::set(biases[k]), scale);
                p.beta[k] = Neg ? S::sub(beta[k], rest) : S::add(beta[k], rest);
                s.c[k]    = zero;
                s.u[k]    = zero;
                s.w[k]    = zero;
                s.best_c[k] = S::set(-3.0e38F);
                s.best_u[k] = zero;
                s.best_w[k] = zero;
            }
            // With every bin above the floor all windows pass the floors, and
            // no bin is empty.
            const M above = S::gt(vmin, S::mul(p.floor, S::set(1.001F)));
            if (((S::bits(above) | ~S::bits(live)) & full) == full) {
                laps<false, Neg>(eo, vo, n, hi, p, s);
            } else {
                laps<true, Neg>(eo, vo, n, hi, p, s);
            }
            F top  = S::load(top_snr + o);
            F topw = S::load(top_width + o);
            for (SizeType k = 0; k < K; ++k) {
                const F vw   = S::fma(s.best_w[k], p.floor, s.best_u[k]);
                const M some = S::mand(live, S::gt(s.best_w[k], zero));
                const F prod =
                    S::sel(some, S::mul(vw, S::fnma(vw, p.ivt, one)), one);
                const F z =
                    S::div(S::fma(beta[k], vw, s.best_c[k]), S::sqrt(prod));
                const M up = S::mand(some, S::gt(z, top));
                top        = S::sel(up, z, top);
                topw = S::sel(up, Neg ? S::sub(bins, s.best_w[k]) : s.best_w[k],
                              topw);
            }
            S::store(top_snr + o, top);
            S::store(top_width + o, topw);
        }
    }
};

/// Calls KadaneLanes::score for the number of biases (1 to 4).
template <typename S, bool Neg>
void kadane_scan_lanes(const float* e,
                       const float* v,
                       SizeType nbins,
                       SizeType lo,
                       SizeType hi,
                       std::span<const float> biases,
                       float eta_floor,
                       std::span<float, 16> snr,
                       std::span<float, 16> width) {
    const auto run = [&]<SizeType K>() {
        KadaneLanes<S, K>::template score<Neg>(e, v, nbins, lo, hi,
                                               biases.data(), eta_floor,
                                               snr.data(), width.data());
    };
    switch (biases.size()) {
    case 1:
        run.template operator()<1>();
        break;
    case 2:
        run.template operator()<2>();
        break;
    case 3:
        run.template operator()<3>();
        break;
    default:
        run.template operator()<4>();
        break;
    }
}

/**
 * @brief Kadane S/N and winning width of 16 profiles in lane layout.
 *
 * @p cap is the widest window in bins; @p biases are in S/N per sqrt(bin
 * variance), the largest first (1 to 4). Absent profiles hold v = 0; they and
 * profiles without a valid window get score and width 0.
 */
template <typename S>
void kadane_score_lanes(const float* e,
                        const float* v,
                        SizeType nbins,
                        SizeType cap,
                        std::span<const float> biases,
                        float eta_floor,
                        std::span<float, 16> snr,
                        std::span<float, 16> width) {
    std::ranges::fill(snr, 0.0F);
    std::ranges::fill(width, 0.0F);
    kadane_scan_lanes<S, false>(e, v, nbins, 1, cap, biases, eta_floor, snr,
                                width);
}

/// As above for windows of n - cap .. n / 2 bins of the negated profile (caps
/// above n / 2), raising @p snr and @p width.
template <typename S>
void kadane_score_lanes_dip(const float* e,
                            const float* v,
                            SizeType nbins,
                            SizeType cap,
                            std::span<const float> biases,
                            float eta_floor,
                            std::span<float, 16> snr,
                            std::span<float, 16> width) {
    kadane_scan_lanes<S, true>(e, v, nbins, nbins - cap, nbins / 2, biases,
                               eta_floor, snr, width);
}

/// The Kadane score of a search: the scans of make_kadane_plan() with
/// windows of up to @p cap bins.
class KadaneScorer {
public:
    KadaneScorer(SizeType nbins, SizeType cap, double threshold)
        : m_nbins(nbins),
          m_cap(cap) {
        set_threshold(threshold);
    }

    /// Takes the scans for the S/N threshold @p threshold (of an EP stage).
    void set_threshold(double threshold) {
        const KadanePlan plan = make_kadane_plan(m_nbins, m_cap, threshold);
        m_biases.clear();
        m_dip_biases.clear();
        for (SizeType is = 0; is < plan.nscans; ++is) {
            const KadaneScan& scan = plan.scans[is];
            (scan.sign > 0.0F ? m_biases : m_dip_biases).push_back(scan.bias);
        }
    }

    /// False: no scans for this threshold, the boxcars score the stage.
    [[nodiscard]] bool active() const noexcept { return !m_biases.empty(); }

    /// S/N and winning width of 16 profiles in lane layout.
    void score(const float* e,
               const float* v,
               std::span<float, 16> snr,
               std::span<float, 16> width) const {
        kadane_score_lanes<LaneSimd>(e, v, m_nbins, m_cap, m_biases,
                                     kGlrtDefaultEtaFloor, snr, width);
        if (!m_dip_biases.empty()) {
            kadane_score_lanes_dip<LaneSimd>(e, v, m_nbins, m_cap, m_dip_biases,
                                             kGlrtDefaultEtaFloor, snr, width);
        }
    }

private:
    SizeType m_nbins;
    SizeType m_cap;
    std::vector<float> m_biases;
    std::vector<float> m_dip_biases;
};

} // namespace loki::detection::detail
