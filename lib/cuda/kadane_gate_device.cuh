#pragma once

/**
 * @file kadane_gate_device.cuh
 * @brief Lossless first pass of the fused FFA scorers: a value-only Kadane
 * scan that rejects a profile only if no boxcar window can reach the
 * threshold. The present scorer then runs on the others. CUDA only.
 *
 * Let vb = V / n, sigma = sqrt(vb), v = V_W / vb and g(v) = sqrt(v (1 - v/n)).
 * A window with S/N >= T has a sum C_W >= T sigma g(v), so for any slope b
 * the largest biased sum of the profile is M >= sigma (T g(v) - b v). That is
 * concave in v, so over a range of v its minimum is at an end: a profile
 * with M / sigma below it, in each of two ranges that cover the admissible v,
 * holds no such window. The slopes only decide how many profiles pass.
 *
 * Rounding margin: the scan has its own FP32 mean and its own order of
 * additions, so the margin has a part in sum |e| (see gate_range).
 */

#include <cstdint>

#include <cuda_runtime.h>

namespace loki::core::detail {

/// Launch constants of the gate, for rows that carry a common factor s
/// (threshold = T / sqrt(s)).
struct GateParams {
    bool on{false};
    float threshold{0.0F};
    float eta{0.1F};  // exposure floor of the boxcar scorer
    uint32_t wmax{1}; // largest boxcar width
};

/// Sums of a profile, or of a run of its bins.
struct GateSums {
    float e{0.0F};
    float v{0.0F};
    float abs_e{0.0F};
    float vmin{3.0e38F};
    float vmax{0.0F};

    __device__ __forceinline__ void add(float ej, float vj) {
        e += ej;
        v += vj;
        abs_e += fabsf(ej);
        vmin = fminf(vmin, vj);
        vmax = fmaxf(vmax, vj);
    }
};

/// Slope and threshold of one range of the exposure.
struct GateRange {
    float shift;     // mean + slope, per unit of variance
    float rsigma;    // 1 / sigma
    float threshold; // reject if M rsigma is below
};

/**
 * Range @p r (0 or 1) of the exposure. @p adds: additions on the longest path
 * of a sum (of the totals and of the scan), h below. The margin bounds the
 * rounding of the scan (its own FP32 mean, any order of additions) and of the
 * boxcar scorer, whose totals must be FP64 or compensated. u = 2^-24, in
 * units of sigma, with A = sum|e|, m = max(cut, 0), c the end of the range:
 *   9 u n (m + b) + 2 (n + L) u B + b ev       the boxcar scorer
 *   (2 h + 8) u (c / n) A                      the mean of the scan
 *   (h + 2) u (min(2 A, 2 n m) + n b)          the additions of the scan
 *   8 u A, if L > n / 2                        complements in the scorer
 * It holds only if each step of the scan is one fused operation. A negative V
 * (ringing at the edge of a gap) makes sum |V| larger than V, by a factor of
 * at most k = 1 + 2 max(-min(V), 0) / vb: so are the errors relative to V.
 */
__device__ __forceinline__ GateRange gate_range(const GateSums& s,
                                                const GateParams& p,
                                                float n,
                                                float inv_n,
                                                float adds,
                                                uint32_t r) {
    constexpr float u  = 5.9604645e-8F;
    const float wmax   = static_cast<float>(p.wmax);
    const float inv_vb = n / s.v;
    const float rsigma = sqrtf(inv_vb);
    const float rmin   = s.vmin * inv_vb;
    const float k      = 1.0F + (2.0F * fmaxf(-rmin, 0.0F));
    adds *= k;
    const float t =
        p.threshold *
        (1.0F - (u * fmaxf(128.0F, 16.0F + ((adds + 10.0F) * n / (n - wmax)))));
    // Exposure of an admissible window. ev: rounding of the scorer's V_W.
    const float ev  = 2.0F * (n + wmax) * u * (n * (1.0F - rmin) + 4.0F);
    const float vlo = fmaxf(p.eta * (1.0F - (4.0F * adds * u)), rmin - ev);
    const float vhi =
        fmaxf(vlo, fminf(n - (p.eta * (n - wmax)) + (2.0F * adds * u * n),
                         (wmax * s.vmax * inv_vb) + ev));
    const float mid = fminf(fmaxf(1.4F * sqrtf(vlo * vhi), vlo), vhi);
    const float a   = r == 0 ? vlo : mid;
    const float c   = r == 0 ? mid : vhi;
    const float ga  = sqrtf(fmaxf(a * (1.0F - (a * inv_n)), 0.0F));
    const float gc  = sqrtf(fmaxf(c * (1.0F - (c * inv_n)), 0.0F));
    const float b =
        fmaxf(0.0F, (c - a > 1.0e-3F * c)
                        ? t * (gc - ga) / (c - a)
                        : t * (1.0F - (2.0F * a * inv_n)) / (2.0F * ga));
    const float cut = fminf((t * ga) - (b * a), (t * gc) - (b * c));
    const float m   = fmaxf(cut, 0.0F);
    const float ae  = s.abs_e * rsigma;
    const float big = (((n / wmax) + 2.0F) * m) + (2.0F * n * b);
    float margin =
        (9.0F * u * n * (m + b)) + (2.0F * (n + wmax) * u * big) + (b * ev) +
        (u * (((2.0F * adds) + 8.0F) * (c * inv_n) * ae +
              ((adds + 2.0F) * (fminf(2.0F * ae, 2.0F * n * m) + (n * b)))));
    if (2.0F * wmax > n) {
        margin += u * 8.0F * ae;
    }
    margin *= k * (1.0F + (2.0F * (n + wmax) * ((n / wmax) + 2.0F) * u));
    return {.shift  = (s.e / s.v) + (b * rsigma),
            .rsigma = rsigma,
            // No bound for a V that is not positive or mostly ringing.
            .threshold = s.v > 0.0F && k < 3.0F ? cut - margin : -3.0e38F};
}

/// Largest biased sum, best sum of a prefix, of a suffix, and total of a run.
struct GateRun {
    float best{-1.0e30F};
    float pre{-1.0e30F};
    float suf{-1.0e30F};
    float tot{0.0F};
};

/**
 * Whether the profile of dense rows @p e and @p v may hold a window at the
 * threshold; scored by a warp, two ranges of 16 runs. Every lane calls it
 * and gets the same answer. The odd run length puts the lanes on distinct
 * shared-memory banks.
 */
__device__ __forceinline__ bool gate_warp(const float* e,
                                          const float* v,
                                          uint32_t n,
                                          uint32_t lane,
                                          const GateParams& p) {
    constexpr uint32_t S     = 16;
    constexpr uint32_t kMask = 0xFFFFFFFFU;
    const uint32_t m         = ((n + S - 1U) / S) | 1U;
    const uint32_t seg       = lane % S;
    const uint32_t s0        = seg * m;
    const uint32_t cnt       = s0 >= n ? 0U : min(m, n - s0);
    e += s0;
    v += s0;
    GateSums s;
#pragma unroll 4
    for (uint32_t i = 0; i < cnt; ++i) {
        s.add(e[i], v[i]);
    }
    uint32_t steps = 0;
#pragma unroll
    for (uint32_t o = 1; o < S; o <<= 1U) {
        s.e += __shfl_xor_sync(kMask, s.e, o);
        s.v += __shfl_xor_sync(kMask, s.v, o);
        s.abs_e += __shfl_xor_sync(kMask, s.abs_e, o);
        s.vmin = fminf(s.vmin, __shfl_xor_sync(kMask, s.vmin, o));
        s.vmax = fmaxf(s.vmax, __shfl_xor_sync(kMask, s.vmax, o));
        ++steps;
    }
    const float nf    = static_cast<float>(n);
    const GateRange g = gate_range(
        s, p, nf, 1.0F / nf, static_cast<float>(m + steps + 2U), lane / S);
    GateRun a;
    float c = -1.0e30F;
#pragma unroll 4
    for (uint32_t i = 0; i < cnt; ++i) {
        const float t = fmaf(-g.shift, v[i], e[i]);
        c             = fmaxf(c, 0.0F) + t;
        a.best        = fmaxf(a.best, c);
        a.tot += t;
        a.pre = fmaxf(a.pre, a.tot);
    }
    a.suf = c;
#pragma unroll
    for (uint32_t o = 1; o < S; o <<= 1U) {
        const float b2   = __shfl_xor_sync(kMask, a.best, o);
        const float p2   = __shfl_xor_sync(kMask, a.pre, o);
        const float s2   = __shfl_xor_sync(kMask, a.suf, o);
        const float t2   = __shfl_xor_sync(kMask, a.tot, o);
        const bool right = (seg & o) != 0; // the later half
        const float pr   = right ? a.pre : p2;
        const float sl   = right ? s2 : a.suf;
        const float tl   = right ? t2 : a.tot;
        const float tr   = right ? a.tot : t2;
        a.best           = fmaxf(fmaxf(a.best, b2), sl + pr);
        a.pre            = fmaxf(right ? p2 : a.pre, tl + pr);
        a.suf            = fmaxf(right ? a.suf : s2, tr + sl);
        a.tot            = tl + tr;
    }
    // A window that wraps is a suffix and a prefix; where they overlap the
    // sum is no window, but only ever adds profiles to the second pass.
    // A NaN passes.
    const bool below = fmaxf(a.best, a.suf + a.pre) * g.rsigma < g.threshold;
    return __ballot_sync(kMask, !below) != 0U;
}

/// One dense profile in one lane, the wrap by scanning wmax - 1 more bins.
__device__ __forceinline__ bool
gate_lane(const float* e, const float* v, uint32_t n, const GateParams& p) {
    GateSums s;
#pragma unroll 8
    for (uint32_t j = 0; j < n; ++j) {
        s.add(e[j], v[j]);
    }
    const float nf       = static_cast<float>(n);
    constexpr uint32_t R = 2;
    GateRange g[R];
    float c[R];
    float best[R];
#pragma unroll
    for (uint32_t r = 0; r < R; ++r) {
        g[r] =
            gate_range(s, p, nf, 1.0F / nf, static_cast<float>(n + p.wmax), r);
        c[r]    = 0.0F;
        best[r] = -1.0e30F;
    }
#pragma unroll 8
    for (uint32_t j = 0; j < n; ++j) {
        const float ej = e[j];
        const float vj = v[j];
#pragma unroll
        for (uint32_t r = 0; r < R; ++r) {
            c[r]    = fmaxf(c[r], 0.0F) + fmaf(-g[r].shift, vj, ej);
            best[r] = fmaxf(best[r], c[r]);
        }
    }
    for (uint32_t j = 0; j + 1 < p.wmax; ++j) {
        const float ej = e[j];
        const float vj = v[j];
#pragma unroll
        for (uint32_t r = 0; r < R; ++r) {
            c[r]    = fmaxf(c[r], 0.0F) + fmaf(-g[r].shift, vj, ej);
            best[r] = fmaxf(best[r], c[r]);
        }
    }
    bool pass = false;
#pragma unroll
    for (uint32_t r = 0; r < R; ++r) {
        pass = pass || !(best[r] * g[r].rsigma < g[r].threshold);
    }
    return pass;
}

} // namespace loki::core::detail
