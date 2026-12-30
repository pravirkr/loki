#pragma once

/**
 * @file kadane_glrt_device.cuh
 * @brief Kadane scorer of a circular profile with a variance per bin, shared
 * by the fused FFA and EP kernels and the standalone ones. CUDA only.
 *
 * Statistic (one for every form in this file, and for the CPU). With
 * V = sum v, mu = sum e / V and a bias beta per unit of variance, scan
 * t_j = e_j - (mu + beta) v_j over the n + w_max - 1 bins j = 0, 1, .. mod n:
 * add t_j to the running sum c, keep it as the best window if it is larger
 * (strictly) than the best so far, has w_min to w_max bins and passes the
 * exposure floors, then restart the window after bin j if c < 0. The S/N of
 * the best window W is (c + beta V_W) / sqrt(V_W (V - V_W) / V), and the
 * profile's S/N is the largest over the biases (the first bias on a tie).
 *
 * Floors (as the boxcar bank): V_W > eta |W| V / n, and the same for the
 * complement. A profile without a valid window scores 0.
 *
 * Empty bins, v_j <= 1e-2 V / n (a gap in the data): a window neither begins
 * nor ends in one. They add nothing to c, so without this rule the width of
 * the winner would depend on rounding and on the form of the scan.
 *
 * A scan (KadaneScan) with sign -1 looks for the largest window of -e: the
 * off-pulse part of a wide pulse. Only windows of w_min to w_max bins count.
 *
 * Forms: kadane_scan is one lane, one bias. kadane_scan_runs splits the scan
 * of one bias over S lanes of a warp (two passes: the state at the start of
 * every run, then the scan), and gives the same window up to rounding.
 */

#include <cstdint>

#include <cuda_runtime.h>

#include "lib/detection/kadane_score.hpp"

namespace loki::detection::detail {

/// Constants of a profile. @p scale-free: e and v may carry a common factor
/// s; the S/N then carries sqrt(s), and so must the biases.
struct KadaneProfile {
    float v_tot;
    float mu;      // e_tot / v_tot
    float rsqrt_v; // 1 / sqrt(v_tot)
    float floor_v; // eta v_tot / n, the floor per bin
    float u_max;   // (1 - eta) v_tot
    float v_empty; // a bin of at most this variance is empty
};

__device__ __forceinline__ KadaneProfile kadane_profile(float e_tot,
                                                        float v_tot,
                                                        int n,
                                                        float eta_floor) {
    const float rs = rsqrtf(v_tot);
    return {.v_tot   = v_tot,
            .mu      = e_tot / v_tot,
            .rsqrt_v = rs,
            .floor_v = eta_floor * v_tot / static_cast<float>(n),
            .u_max   = (1.0F - eta_floor) * v_tot,
            .v_empty = 1.0e-2F * v_tot / static_cast<float>(n)};
}

/// Bias per unit of variance of scan @p k, whose bias b is in S/N per bin
/// (V_j = 1): beta = b / sqrt(v_tot / n), as left by the rounding of mu + sign
/// beta. The scan takes off that sum, so this is what the S/N must add back
/// where mu is large.
__device__ __forceinline__ float
kadane_beta(const KadaneProfile& p, const KadaneScan& k, float sqrt_n) {
    const float beta  = k.sign * k.bias * sqrt_n * p.rsqrt_v;
    const float shift = p.mu + beta;
    return k.sign * (shift - p.mu);
}

/// Best window of a scan: biased sum, exposure above the floor
/// (V_W - |W| floor_v), bins. w = 0: no valid window.
struct KadaneWindow {
    float c{-3.0e38F};
    float u{0.0F};
    int w{0};
};

/// Running window (after the reset rule).
struct KadaneState {
    float c{0.0F};
    float u{0.0F};
    int w{0};
};

__device__ __forceinline__ void kadane_step(float e,
                                            float v,
                                            float shift, // mu + sign beta
                                            const KadaneScan& k,
                                            const KadaneProfile& p,
                                            KadaneState& s,
                                            KadaneWindow& best) {
    s.c = fmaf(k.sign, fmaf(-shift, v, e), s.c);
    s.u += v - p.floor_v;
    s.w += 1;
    const bool full = v > p.v_empty;
    const bool fits = static_cast<uint32_t>(s.w) - k.w_min <= k.w_max - k.w_min;
    const bool take =
        full && s.c > best.c && fits && s.u > 0.0F && s.u < p.u_max;
    best.c           = take ? s.c : best.c;
    best.u           = take ? s.u : best.u;
    best.w           = take ? s.w : best.w;
    const bool reset = s.c < 0.0F || (s.w == 1 && !full);
    s.c              = reset ? 0.0F : s.c;
    s.u              = reset ? 0.0F : s.u;
    s.w              = reset ? 0 : s.w;
}

__device__ __forceinline__ float
kadane_window_snr(const KadaneProfile& p, const KadaneWindow& b, float beta) {
    if (b.w == 0) {
        return 0.0F;
    }
    const float v = fmaf(static_cast<float>(b.w), p.floor_v, b.u);
    // sqrt(V) / sqrt(v (V - v)), one rsqrt.
    return fmaf(beta, v, b.c) *
           rsqrtf(v * (1.0F - (v * p.rsqrt_v * p.rsqrt_v)));
}

/// One lane, one scan. Rows e and v of @p n bins.
__device__ __forceinline__ KadaneWindow kadane_scan(const float* e,
                                                    const float* v,
                                                    int n,
                                                    const KadaneScan& k,
                                                    const KadaneProfile& p,
                                                    float beta) {
    const float shift = p.mu + (k.sign * beta);
    KadaneState s;
    KadaneWindow best;
    for (int j = 0; j < n; ++j) {
        kadane_step(e[j], v[j], shift, k, p, s, best);
    }
    // Windows that wrap. Once the run restarts, every later window was
    // already seen in the first lap.
    const int wrapped = static_cast<int>(k.w_max) - 1;
    for (int j = 0; j < wrapped && s.w != 0; ++j) {
        kadane_step(e[j], v[j], shift, k, p, s, best);
    }
    return best;
}

/**
 * One scan over @p S lanes of a warp: lane @p seg (0 .. S - 1) scans the bins
 * [seg m, seg m + m) of the n + w_max - 1 of the scan. Every lane of the warp
 * calls it (groups of S consecutive lanes, first lane @p lane - @p seg; lanes
 * of no group pass active = false and any seg). Returns the best window of
 * the scan on lane seg = 0; on the others an equal sum may win a tie.
 */
template <uint32_t S>
__device__ __forceinline__ KadaneWindow kadane_scan_runs(const float* e,
                                                         const float* v,
                                                         int n,
                                                         const KadaneScan& k,
                                                         const KadaneProfile& p,
                                                         float beta,
                                                         uint32_t seg,
                                                         uint32_t lane,
                                                         bool active) {
    static_assert(S >= 1 && S <= 32, "the runs of a scan share a warp");
    constexpr uint32_t kMask = 0xFFFFFFFFU;
    const float shift        = p.mu + (k.sign * beta);
    const int len            = n + static_cast<int>(k.w_max) - 1;
    const int m         = (len + static_cast<int>(S) - 1) / static_cast<int>(S);
    const int j0        = static_cast<int>(seg) * m;
    const int j1        = active ? min(j0 + m, len) : 0;
    const uint32_t base = lane - seg;

    // Pass 1: totals of the run, and the prefix minimum inside it (the last
    // bin after which the window would restart) with its exposure and place.
    // Empty bins at its start move that minimum up, but a window that comes
    // in open still restarts at the lowest prefix, pl.
    float pc = 0.0F, pu = 0.0F;
    float mc = 0.0F, mu_at = 0.0F;
    float pl = 0.0F;
    int mj   = j0;
    if (S > 1) {
        for (int j = j0; j < j1; ++j) {
            const int a    = j < n ? j : j - n;
            const float vj = v[a];
            pc             = fmaf(k.sign, fmaf(-shift, vj, e[a]), pc);
            pu += vj - p.floor_v;
            const bool low = pc < mc || (mj == j && !(vj > p.v_empty));
            mc             = low ? pc : mc;
            mu_at          = low ? pu : mu_at;
            mj             = low ? j + 1 : mj;
            pl             = fminf(pl, pc);
        }
    }
    // Exclusive scan over the runs: (sums, lowest prefix), left to right.
    KadaneState s;
    if (S > 1) {
        float tc = pc, tu = pu; // sums of the lanes covered so far
        float lc = mc, lu = mu_at;
        float ll = pl; // lowest prefix of those lanes
        int lj   = mj;
        int jb   = j0; // first bin of the lanes covered so far
#pragma unroll
        for (uint32_t o = 1; o < S; o <<= 1U) {
            const bool have    = active && seg >= o;
            const uint32_t src = have ? lane - o : lane;
            const float c2     = __shfl_sync(kMask, tc, src);
            const float u2     = __shfl_sync(kMask, tu, src);
            const float lc2    = __shfl_sync(kMask, lc, src);
            const float lu2    = __shfl_sync(kMask, lu, src);
            const float ll2    = __shfl_sync(kMask, ll, src);
            const int lj2      = __shfl_sync(kMask, lj, src);
            if (have) {
                // The later part restarts the window, or finds it closed.
                const bool right = c2 + fminf(lc, ll) < lc2 || lj2 == jb;
                ll               = fminf(ll2, c2 + ll);
                lc               = right ? c2 + lc : lc2;
                lu               = right ? u2 + lu : lu2;
                lj               = right ? lj : lj2;
                tc += c2;
                tu += u2;
                jb = (static_cast<int>(seg - min(seg, (2U * o) - 1U))) * m;
            }
        }
        // State at the end of the previous run is that at the start of mine.
        const bool have    = active && seg > 0;
        const uint32_t src = have ? lane - 1 : lane;
        const float c2     = __shfl_sync(kMask, tc - lc, src);
        const float u2     = __shfl_sync(kMask, tu - lu, src);
        const int lj2      = __shfl_sync(kMask, lj, src);
        if (have) {
            s = {c2, u2, j0 - lj2};
        }
    }
    // Pass 2: the scan itself.
    KadaneWindow best;
    for (int j = j0; j < j1; ++j) {
        const int a = j < n ? j : j - n;
        kadane_step(e[a], v[a], shift, k, p, s, best);
    }
    // The first of the largest sums, as in one lane.
#pragma unroll
    for (uint32_t o = 1; o < S; o <<= 1U) {
        const uint32_t nx  = seg + o;
        const uint32_t to  = base + (nx < S ? nx : nx - S);
        const uint32_t src = active ? to : lane;
        const float c2     = __shfl_sync(kMask, best.c, src);
        const float u2     = __shfl_sync(kMask, best.u, src);
        const int w2       = __shfl_sync(kMask, best.w, src);
        const bool earlier = nx >= S; // that block starts before mine
        const bool take    = earlier ? c2 >= best.c : c2 > best.c;
        best.c             = take ? c2 : best.c;
        best.u             = take ? u2 : best.u;
        best.w             = take ? w2 : best.w;
    }
    return best;
}

} // namespace loki::detection::detail
