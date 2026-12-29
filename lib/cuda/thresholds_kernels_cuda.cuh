#pragma once

/**
 * @file thresholds_kernels_cuda.cuh
 * @brief Scorers, device helpers and scorer-templated kernels of the CUDA
 * DynamicThresholdScheme. Internal.
 *
 * Each scorer type instantiates heavy, fully unrolled kernels. To keep
 * compile time down they are compiled in their own translation units:
 * thresholds_reg_cuda.cu (RegScorer) and thresholds_generic_cuda.cu
 * (GenericScorer). thresholds_cuda.cu reaches them only through
 * ScorerLaunch<Scorer>, whose instantiations are declared extern below.
 */

#include <cfloat>
#include <cstdint>
#include <stdexcept>
#include <utility>

#include <cuda/std/limits>
#include <cuda_runtime.h>

#include "loki/common/types.hpp"

#include "lib/cuda/cuda_utils.cuh"
#include "lib/cuda/device_rng.cuh"
#include "lib/cuda/kernel_utils.cuh"
#include "lib/detection/canonical_widths.hpp"
#include "lib/detection/double_boxcar.hpp"

namespace loki::detection::detail {

using RNG = loki::device_rng::DefaultDeviceRNG;

// Philox stream of one simulated trial: subsequence = an eval_subseq() base,
// offset 0.
__device__ __forceinline__ typename RNG::Generator make_rng(uint64_t seed,
                                                            uint64_t base) {
    return typename RNG::Generator(seed, base, 0);
}

// Unique subsequence of one draw. purpose, stage, parent, branch and
// trial each occupy a disjoint bit field, so streams do not overlap.
__device__ __forceinline__ uint64_t eval_subseq(uint32_t purpose,
                                                uint32_t stage,
                                                uint32_t parent,
                                                uint32_t branch,
                                                uint32_t trial) {
    return (static_cast<uint64_t>(purpose & 7U) << 61U) |
           (static_cast<uint64_t>(parent & 0xFFFFFFU) << 37U) |
           (static_cast<uint64_t>(stage & 0xFFFFU) << 21U) |
           (static_cast<uint64_t>(branch & 1U) << 20U) |
           static_cast<uint64_t>(trial & 0xFFFFFU);
}

// Bitmask flags for canonical BoxWidth entries (w = k <= nbins / 2).
inline constexpr uint32_t kBoxNeedPos = kCanonNeedPos;
inline constexpr uint32_t kBoxNeedNeg = kCanonNeedNeg;

// Canonical boxcar template (w = k <= nbins / 2) with its normalisation
// precomputed on the host:
//   pos (width k):      ((h + b) * max_diff - b * total_sum) / sigma
//   neg (width nb - k): (b * total_sum - (h + b) * min_diff) / sigma
struct BoxWidth {
    uint32_t w{0};
    float hb{0.0F}; // h + b
    float b{0.0F};
    uint32_t flags{kBoxNeedPos}; // bitmask of kBoxNeedPos | kBoxNeedNeg
};
static_assert(sizeof(BoxWidth) == 16);

// 1 / sqrt(variance), correctly rounded (same bits in every kernel).
__device__ __forceinline__ float inv_stdnoise_of(float var_in, float var_add) {
    return __frsqrt_rn(__fadd_rn(var_in, var_add));
}

// The scorers below take the inclusive prefix sum of one profile (prefix[i] =
// x[0] + ... + x[i], summed in order). With kLanes = 1 one thread scores the
// profile; with kLanes = 32 the lanes of a warp share the start bins and all
// return the score. They use only exactly rounded operations, so both give
// the same bits however the caller is compiled or inlined.

// Sum of the w bins from start bin j, circular.
__device__ __forceinline__ float
box_diff_from_prefix(const float* __restrict__ prefix,
                     float total_sum,
                     uint32_t nbins,
                     uint32_t j,
                     uint32_t w) {
    if (j == 0U) {
        return prefix[w - 1U];
    }
    if (j <= nbins - w) {
        return __fsub_rn(prefix[j + w - 1U], prefix[j - 1U]);
    }
    return __fadd_rn(__fsub_rn(total_sum, prefix[j - 1U]),
                     prefix[j + w - 1U - nbins]);
}

// Extrema of the box sums of one width over all circular start bins; i_max is
// the first start bin of the maximum.
struct BoxExtrema {
    float max{cuda::std::numeric_limits<float>::lowest()};
    float min{cuda::std::numeric_limits<float>::max()};
    uint32_t i_max{0xFFFFFFFFU};

    template <bool kMin, bool kArgmax>
    __device__ __forceinline__ void
    merge(float other_max, float other_min, uint32_t other_i) {
        if constexpr (kArgmax) {
            if (other_max > max || (other_max == max && other_i < i_max)) {
                max   = other_max;
                i_max = other_i;
            }
        } else {
            max = fmaxf(max, other_max);
        }
        if constexpr (kMin) {
            min = fminf(min, other_min);
        }
    }
};

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(0xFFFFFFFFU, x, offset));
    }
    return x;
}

template <uint32_t kLanes, bool kMin, bool kArgmax>
__device__ __forceinline__ BoxExtrema
box_extrema(const float* __restrict__ prefix,
            float total_sum,
            uint32_t nbins,
            uint32_t w,
            uint32_t lane) {
    BoxExtrema e;
    if (lane == 0U) {
        const float w0 = prefix[w - 1U];
        e              = BoxExtrema{w0, w0, 0U};
    }
    const uint32_t loop_limit = nbins - w;
    for (uint32_t j = 1U + lane; j <= loop_limit; j += kLanes) {
        const float diff = __fsub_rn(prefix[j + w - 1U], prefix[j - 1U]);
        e.merge<kMin, kArgmax>(diff, diff, j);
    }
    for (uint32_t j = loop_limit + 1U + lane; j < nbins; j += kLanes) {
        const float diff = __fadd_rn(__fsub_rn(total_sum, prefix[j - 1U]),
                                     prefix[j + w - 1U - nbins]);
        e.merge<kMin, kArgmax>(diff, diff, j);
    }
    if constexpr (kLanes > 1U) {
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            e.merge<kMin, kArgmax>(
                __shfl_xor_sync(0xFFFFFFFFU, e.max, offset),
                kMin ? __shfl_xor_sync(0xFFFFFFFFU, e.min, offset) : 0.0F,
                kArgmax ? __shfl_xor_sync(0xFFFFFFFFU, e.i_max, offset) : 0U);
        }
    }
    return e;
}

// S/N of the width w box at its largest sum, and of its complement (width
// nbins - w) at the smallest.
__device__ __forceinline__ float box_snr_pos(const BoxWidth& box,
                                             float max_diff,
                                             float total_sum,
                                             float inv_stdnoise) {
    return __fmul_rn(
        __fsub_rn(__fmul_rn(box.hb, max_diff), __fmul_rn(box.b, total_sum)),
        inv_stdnoise);
}
__device__ __forceinline__ float box_snr_neg(const BoxWidth& box,
                                             float min_diff,
                                             float total_sum,
                                             float inv_stdnoise) {
    return __fmul_rn(
        __fsub_rn(__fmul_rn(box.b, total_sum), __fmul_rn(box.hb, min_diff)),
        inv_stdnoise);
}

// Calls use(snr, iw, is_neg) for the S/N of every boxcar, widths in order.
template <uint32_t kLanes, typename F>
__device__ __forceinline__ void
for_each_box_snr(const float* __restrict__ prefix,
                 uint32_t nbins,
                 const BoxWidth* __restrict__ widths,
                 uint32_t nwidths,
                 float inv_stdnoise,
                 uint32_t lane,
                 F&& use) {
    const float total_sum = prefix[nbins - 1U];
    for (uint32_t iw = 0U; iw < nwidths; ++iw) {
        const BoxWidth box = widths[iw];
        if ((box.flags & kBoxNeedNeg) == 0U) {
            const auto e = box_extrema<kLanes, false, false>(
                prefix, total_sum, nbins, box.w, lane);
            use(box_snr_pos(box, e.max, total_sum, inv_stdnoise), iw, false);
        } else {
            const auto e = box_extrema<kLanes, true, false>(prefix, total_sum,
                                                            nbins, box.w, lane);
            if ((box.flags & kBoxNeedPos) != 0U) {
                use(box_snr_pos(box, e.max, total_sum, inv_stdnoise), iw,
                    false);
            }
            use(box_snr_neg(box, e.min, total_sum, inv_stdnoise), iw, true);
        }
    }
}

// Homoscedastic double-boxcar GLRT.
template <uint32_t kLanes>
__device__ __forceinline__ float
double_boxcar_snr_from_prefix(const float* __restrict__ prefix,
                              uint32_t nbins,
                              const BoxWidth* __restrict__ widths,
                              uint32_t nwidths,
                              float inv_stdnoise,
                              float double_c2,
                              uint32_t lane) {
    const float total_sum = prefix[nbins - 1U];
    const float mean      = __fdiv_rn(total_sum, static_cast<float>(nbins));
    const float inv_var   = __fmul_rn(inv_stdnoise, inv_stdnoise);
    const uint32_t half   = nbins >> 1U;

    float best_z1 = cuda::std::numeric_limits<float>::lowest();
    float best_s2 = 0.0F;

    for (uint32_t iw = 0U; iw < nwidths; ++iw) {
        const BoxWidth box = widths[iw];
        const uint32_t w   = box.w;
        const float fw     = static_cast<float>(w);
        BoxExtrema e;
        if ((box.flags & kBoxNeedNeg) == 0U) {
            e = box_extrema<kLanes, false, true>(prefix, total_sum, nbins, w,
                                                 lane);
        } else {
            e = box_extrema<kLanes, true, true>(prefix, total_sum, nbins, w,
                                                lane);
            const float c_min = __fsub_rn(e.min, __fmul_rn(fw, mean));
            const float z_neg =
                __fmul_rn(__fmul_rn(box.hb, -c_min), inv_stdnoise);
            best_z1 = fmaxf(best_z1, z_neg);
        }
        if ((box.flags & kBoxNeedPos) == 0U) {
            continue;
        }
        const float c1    = __fsub_rn(e.max, __fmul_rn(fw, mean));
        const float z_pos = __fmul_rn(__fmul_rn(box.hb, c1), inv_stdnoise);
        best_z1           = fmaxf(best_z1, z_pos);
        if ((2U * w) > half) {
            continue;
        }
        // The best partner box of the same width that does not overlap.
        const uint32_t sp    = double_partner_stride(nbins, w);
        const uint32_t arc   = nbins - (2U * w) + 1U;
        const uint32_t npart = double_partner_count(arc, sp);
        float c2_raw_max     = cuda::std::numeric_limits<float>::lowest();
        for (uint32_t t = lane; t < npart; t += kLanes) {
            uint32_t j = e.i_max + w + double_partner_offset(t, sp, arc);
            if (j >= nbins) {
                j -= nbins;
            }
            c2_raw_max =
                fmaxf(c2_raw_max,
                      box_diff_from_prefix(prefix, total_sum, nbins, j, w));
        }
        if constexpr (kLanes > 1U) {
            c2_raw_max = warp_max(c2_raw_max);
        }
        const float c2_max = __fsub_rn(c2_raw_max, __fmul_rn(fw, mean));
        const float fv0    = static_cast<float>(nbins - (2U * w));
        const float csum   = __fadd_rn(c1, c2_max);
        if (__fadd_rn(__fmul_rn(c1, fv0), __fmul_rn(csum, fw)) > 0.0F &&
            __fadd_rn(__fmul_rn(c2_max, fv0), __fmul_rn(csum, fw)) > 0.0F) {
            const float s2 = __fmul_rn(
                __fadd_rn(__fdiv_rn(__fadd_rn(__fmul_rn(c1, c1),
                                              __fmul_rn(c2_max, c2_max)),
                                    fw),
                          __fdiv_rn(__fmul_rn(csum, csum), fv0)),
                inv_var);
            best_s2 = fmaxf(best_s2, s2);
        }
    }

    const float z1_pos = fmaxf(0.0F, best_z1);
    const float z1_sq  = __fmul_rn(z1_pos, z1_pos);
    const float d2_pen = __fsub_rn(best_s2, double_c2);
    return (d2_pen > z1_sq) ? __fsqrt_rn(d2_pen) : z1_pos;
}

// Streaming 2-register WLSE accumulator for CUDA DTS scorers.
// Release builds compile with -use_fast_math, so expf and logf are the hardware
// approximations __expf and __logf. The finite guards test bits and stay valid.
struct WlseDtsAccum {
    bool has_valid{false};
    bool all_zero{true};
    float m_max{0.0F};
    float lse_acc{0.0F};

    __device__ __forceinline__ void
    update(float snr, float prior, float tau) noexcept {
        if ((__float_as_uint(snr) & 0x7F800000U) == 0x7F800000U) {
            snr = 0.0F;
        }
        all_zero = all_zero && (snr == 0.0F);
        if (!has_valid) {
            m_max     = snr;
            lse_acc   = prior;
            has_valid = true;
        } else if (snr > m_max) {
            lse_acc = fmaf(lse_acc, expf(tau * (m_max - snr)), prior);
            m_max   = snr;
        } else {
            lse_acc = fmaf(prior, expf(tau * (snr - m_max)), lse_acc);
        }
    }

    __device__ __forceinline__ float
    finish(float tau, uint32_t logical_nwidths) const noexcept {
        if (!has_valid || all_zero) {
            return 0.0F;
        }
        if (logical_nwidths <= 1U) {
            return m_max;
        }
        const float safe_acc =
            fmaxf(lse_acc, cuda::std::numeric_limits<float>::min());
        return m_max + (logf(safe_acc) / tau);
    }
};

// Orders (score, trial) so that the largest key is the highest score, ties
// broken by the lowest trial index (as std::max_element). 0 is below every
// key, so it marks "no trial".
__device__ __forceinline__ unsigned long long score_trial_key(float score,
                                                              uint32_t trial) {
    const uint32_t bits = __float_as_uint(score);
    const uint32_t ord =
        (bits & 0x80000000U) != 0U ? ~bits : bits | 0x80000000U;
    return (static_cast<unsigned long long>(ord) << 32U) |
           (0xFFFFFFFFU - trial);
}

__device__ __forceinline__ uint32_t trial_of_key(unsigned long long key) {
    return 0xFFFFFFFFU - static_cast<uint32_t>(key & 0xFFFFFFFFULL);
}

inline constexpr uint32_t kInvalidIndex = 0xFFFFFFFFU;

// Parameters shared by every simulated trial of a stage.
struct TrialSimParams {
    const float* __restrict__ profile;
    const BoxWidth* __restrict__ widths;     // nwidths entries
    const BoxWidth* __restrict__ box_by_len; // nbins + 1 entries, w=0: unused
    uint32_t nwidths;
    uint32_t nbins;
    uint32_t nbins_padded;
    float bias_snr;
    float var_in;
    float var_add;
    uint64_t seed;
    float double_c2{0.0F};
    uint32_t use_double{0U};
    const float2* __restrict__ wlse_priors{nullptr};
    float wlse_tau{0.0F};
    uint32_t wlse_nwidths{0U};
};

// The survivor that quantile u in [0, 1] picks among nsurv: a slot in
// [0, nsurv), or 0 when there is none (the caller then has nothing to read).
__device__ __forceinline__ uint32_t survivor_slot(float u, uint32_t nsurv) {
    if (nsurv == 0U) {
        return 0U;
    }
    return min(static_cast<uint32_t>(__fmul_rn(u, static_cast<float>(nsurv))),
               nsurv - 1U);
}

// Score of the simulated fold whose prefix sum is @p prefix; see kLanes above.
template <uint32_t kLanes, bool kWlse>
__device__ __forceinline__ float score_prefix(const float* __restrict__ prefix,
                                              const TrialSimParams& p,
                                              uint32_t lane) {
    const float inv_stdnoise = inv_stdnoise_of(p.var_in, p.var_add);
    if constexpr (kWlse) {
        // Lane 0 alone accumulates.
        WlseDtsAccum acc;
        for_each_box_snr<kLanes>(
            prefix, p.nbins, p.widths, p.nwidths, inv_stdnoise, lane,
            [&](float snr, uint32_t iw, bool is_neg) {
                if (lane == 0U) {
                    const float2 priors = p.wlse_priors[iw];
                    acc.update(snr, is_neg ? priors.y : priors.x, p.wlse_tau);
                }
            });
        const float score =
            (lane == 0U) ? acc.finish(p.wlse_tau, p.wlse_nwidths) : 0.0F;
        return (kLanes > 1U) ? __shfl_sync(0xFFFFFFFFU, score, 0) : score;
    }
    if (p.use_double != 0U) {
        return double_boxcar_snr_from_prefix<kLanes>(prefix, p.nbins, p.widths,
                                                     p.nwidths, inv_stdnoise,
                                                     p.double_c2, lane);
    }
    float max_snr = cuda::std::numeric_limits<float>::lowest();
    for_each_box_snr<kLanes>(
        prefix, p.nbins, p.widths, p.nwidths, inv_stdnoise, lane,
        [&](float snr, uint32_t, bool) { max_snr = fmaxf(max_snr, snr); });
    return max_snr;
}

// The data of one simulated trial: out = in + noise + branch_scale * profile.
struct FoldStep {
    const float4* __restrict__ in;
    float4* __restrict__ out;
    const float4* __restrict__ profile;
    float branch_scale;

    __device__ __forceinline__ FoldStep(const float* in_row,
                                        float* out_row,
                                        const float* profile_row,
                                        float scale)
        : in(reinterpret_cast<const float4*>(in_row)),
          out(reinterpret_cast<float4*>(out_row)),
          profile(reinterpret_cast<const float4*>(profile_row)),
          branch_scale(scale) {}

    // Computes and stores bins [4 j, 4 j + 4). The loads come before the
    // noise, which hides their latency (30 % of the thread path otherwise).
    __device__ __forceinline__ float4
    operator()(uint32_t j,
               typename RNG::NormalFloat& dist_noise,
               typename RNG::Generator& rng_noise) const {
        const float4 data  = in[j];
        const float4 prof  = profile[j];
        const float4 noise = dist_noise.generate4(rng_noise);
        const float4 sum =
            make_float4(fmaf(prof.x, branch_scale, noise.x + data.x),
                        fmaf(prof.y, branch_scale, noise.y + data.y),
                        fmaf(prof.z, branch_scale, noise.z + data.z),
                        fmaf(prof.w, branch_scale, noise.w + data.w));
        out[j] = sum;
        return sum;
    }
};

// One simulated trial: a FoldStep and its score. Two implementations with
// identical arithmetic:
//  - RegScorer<NB, WMAX>: nbins == padded == NB, widths <= WMAX, single
//    boxcar; fully unrolled, the prefix sum lives in registers.
//  - GenericScorer<MAX_BINS>: any nbins <= MAX_BINS and score.
template <uint32_t NB, uint32_t WMAX> struct RegScorer {
    static_assert(NB % 4 == 0 && WMAX <= NB);
    static constexpr bool kHasWarpRun = false;

    __device__ __forceinline__ static float
    run(const float* __restrict__ in_row,
        float* __restrict__ out_row,
        float branch_scale,
        uint64_t noise_base,
        const TrialSimParams& p) {
        auto rng_noise = make_rng(p.seed, noise_base);
        typename RNG::NormalFloat dist_noise(0.0F, __fsqrt_rn(p.var_add));
        const FoldStep fold(in_row, out_row, p.profile, branch_scale);

        float prefix[NB];
#pragma unroll
        for (uint32_t j = 0; j < NB / 4; ++j) {
            const float4 out = fold(j, dist_noise, rng_noise);
            prefix[(4 * j) + 0] =
                (j == 0) ? out.x : prefix[(4 * j) - 1] + out.x;
            prefix[(4 * j) + 1] = prefix[(4 * j) + 0] + out.y;
            prefix[(4 * j) + 2] = prefix[(4 * j) + 1] + out.z;
            prefix[(4 * j) + 3] = prefix[(4 * j) + 2] + out.w;
        }

        const float total_sum    = prefix[NB - 1];
        const float inv_stdnoise = inv_stdnoise_of(p.var_in, p.var_add);
        float max_snr            = cuda::std::numeric_limits<float>::lowest();
#pragma unroll
        for (uint32_t w = 1; w <= WMAX; ++w) {
            const BoxWidth box = p.box_by_len[w];
            if (box.w == 0) {
                continue; // not a box width (uniform across the grid)
            }
            // box_extrema(), unrolled.
            const auto extrema = [&]<bool kMin>() {
                BoxExtrema e{prefix[w - 1], prefix[w - 1], 0U};
#pragma unroll
                for (uint32_t j = 1; j <= NB - w; ++j) {
                    const float diff = prefix[j + w - 1] - prefix[j - 1];
                    e.merge<kMin, false>(diff, diff, 0U);
                }
#pragma unroll
                for (uint32_t j = NB - w + 1; j < NB; ++j) {
                    const float diff =
                        (total_sum - prefix[j - 1]) + prefix[j + w - 1 - NB];
                    e.merge<kMin, false>(diff, diff, 0U);
                }
                return e;
            };
            if ((box.flags & kBoxNeedNeg) == 0U) {
                const auto e = extrema.template operator()<false>();
                max_snr      = fmaxf(
                    max_snr, box_snr_pos(box, e.max, total_sum, inv_stdnoise));
            } else {
                const auto e = extrema.template operator()<true>();
                if ((box.flags & kBoxNeedPos) != 0U) {
                    max_snr = fmaxf(max_snr, box_snr_pos(box, e.max, total_sum,
                                                         inv_stdnoise));
                }
                max_snr = fmaxf(
                    max_snr, box_snr_neg(box, e.min, total_sum, inv_stdnoise));
            }
        }
        return max_snr;
    }
};

template <uint32_t MAX_BINS, bool kWlse = false> struct GenericScorer {
    static constexpr uint32_t kMaxBins = MAX_BINS;
    static constexpr bool kHasWarpRun  = MAX_BINS >= 128;

    /// One thread per trial, the prefix sum in local memory.
    __device__ __forceinline__ static float
    run(const float* __restrict__ in_row,
        float* __restrict__ out_row,
        float branch_scale,
        uint64_t noise_base,
        const TrialSimParams& p) {
        auto rng_noise = make_rng(p.seed, noise_base);
        typename RNG::NormalFloat dist_noise(0.0F, __fsqrt_rn(p.var_add));
        const FoldStep fold(in_row, out_row, p.profile, branch_scale);

        // Prefix sum built in bin order while the fold is generated.
        float prefix[MAX_BINS];
        float acc                = 0.0F;
        const uint32_t vec_count = p.nbins_padded / 4;
#pragma unroll 4
        for (uint32_t j = 0; j < vec_count; ++j) {
            const float4 out    = fold(j, dist_noise, rng_noise);
            acc                 = (j == 0) ? out.x : acc + out.x;
            prefix[(4 * j) + 0] = acc;
            acc                 = acc + out.y;
            prefix[(4 * j) + 1] = acc;
            acc                 = acc + out.z;
            prefix[(4 * j) + 2] = acc;
            acc                 = acc + out.w;
            prefix[(4 * j) + 3] = acc;
        }
        return score_prefix<1U, kWlse>(prefix, p, 0U);
    }

    /// Warp-collaborative counterpart of run(), bit-identical to it: all 32
    /// lanes generate the fold coalesced in shared memory @p s_prefix
    /// (MAX_BINS floats for this warp, 16-byte aligned: it is written as
    /// float4), lane 0 forms the sequential IEEE prefix sum in bin order, and
    /// all 32 lanes scan the boxcar windows. Eliminates per-thread
    /// local-memory spilling at nbins >= 128.
    __device__ __forceinline__ static float
    run_warp(const float* __restrict__ in_row,
             float* __restrict__ out_row,
             float* __restrict__ s_prefix,
             float branch_scale,
             uint64_t noise_base,
             const TrialSimParams& p) {
        const uint32_t lane = threadIdx.x & 31U;
        typename RNG::NormalFloat dist_noise(0.0F, __fsqrt_rn(p.var_add));
        const FoldStep fold(in_row, out_row, p.profile, branch_scale);
        auto* sp4                = reinterpret_cast<float4*>(s_prefix);
        const uint32_t vec_count = p.nbins_padded / 4;
        for (uint32_t j = lane; j < vec_count; j += 32U) {
            auto rng_noise = RNG::make_vec4(p.seed, noise_base, j);
            sp4[j]         = fold(j, dist_noise, rng_noise);
        }
        __syncwarp();
        if (lane == 0U) {
            float acc = 0.0F;
#pragma unroll 8
            for (uint32_t j = 0; j < vec_count; ++j) {
                const float4 out = sp4[j];
                float4 pref;
                acc    = (j == 0U) ? out.x : __fadd_rn(acc, out.x);
                pref.x = acc;
                acc    = __fadd_rn(acc, out.y);
                pref.y = acc;
                acc    = __fadd_rn(acc, out.z);
                pref.z = acc;
                acc    = __fadd_rn(acc, out.w);
                pref.w = acc;
                sp4[j] = pref;
            }
        }
        __syncwarp();
        return score_prefix<32U, kWlse>(s_prefix, p, lane);
    }
};

// Calls f.template operator()<Scorer>() with the fastest scorer that covers
// (nbins, nbins_padded, max box width).
template <typename F>
void dispatch_scorer(SizeType nbins,
                     SizeType nbins_padded,
                     SizeType wmax,
                     bool allow_reg,
                     bool use_wlse,
                     F&& f) {
    // The smallest GenericScorer that holds the padded fold.
    const auto generic = [&]<bool kWlse>() {
        const auto try_size = [&]<uint32_t MAX_BINS>() {
            if (nbins_padded > MAX_BINS) {
                return false;
            }
            f.template operator()<GenericScorer<MAX_BINS, kWlse>>();
            return true;
        };
        if (!(try_size.template operator()<32>() ||
              try_size.template operator()<64>() ||
              try_size.template operator()<128>() ||
              try_size.template operator()<256>() ||
              try_size.template operator()<512>() ||
              try_size.template operator()<1024>())) {
            throw std::runtime_error("ThresholdsCuda: nbins exceeds the "
                                     "compiled limit of 1024");
        }
    };
    if (use_wlse) {
        return generic.template operator()<true>();
    }
    // Register path: NB in {32, 64, 128} and the smallest WMAX in
    // {16, 32, 64} covering the widest box. Canonical widths are at most
    // NB / 2, so a larger WMAX is not instantiated.
    auto by_wmax = [&]<uint32_t NB>() {
        if constexpr (NB >= 128) {
            if (wmax > 32) {
                return f.template operator()<RegScorer<NB, 64>>();
            }
        }
        if constexpr (NB >= 64) {
            if (wmax > 16) {
                return f.template operator()<RegScorer<NB, 32>>();
            }
        }
        return f.template operator()<RegScorer<NB, 16>>();
    };
    if (allow_reg && nbins == nbins_padded && wmax <= nbins / 2) {
        switch (nbins) {
        case 32:
            return by_wmax.template operator()<32>();
        case 64:
            return by_wmax.template operator()<64>();
        case 128:
            return by_wmax.template operator()<128>();
        default:
            break;
        }
    }
    generic.template operator()<false>();
}

__device__ __forceinline__ float eval_uniform(uint64_t seed, uint64_t subseq) {
    auto rng = typename RNG::Generator(seed, subseq, 0);
    typename RNG::UniformFloat dist(0.0F, 1.0F);
    const float u = dist.generate4(rng).x;
    return (u >= 1.0F) ? 0.0F : u;
}

// The stage kernels give every row of a grid to one thread, or to one warp for
// the scorers with a warp path.
inline constexpr uint32_t kStageBlock = 256;
template <typename Scorer>
inline constexpr uint32_t kRowLanes = Scorer::kHasWarpRun ? 32U : 1U;

template <typename Scorer> __device__ __forceinline__ uint64_t grid_row() {
    return (static_cast<uint64_t>(blockIdx.x) *
            (kStageBlock / kRowLanes<Scorer>)) +
           (threadIdx.x / kRowLanes<Scorer>);
}

template <typename Scorer>
__device__ __forceinline__ float run_row(const float* __restrict__ in_row,
                                         float* __restrict__ out_row,
                                         float branch_scale,
                                         uint64_t noise_base,
                                         const TrialSimParams& p) {
    if constexpr (Scorer::kHasWarpRun) {
        // run_warp stores float4 into it: 16-byte alignment is required.
        __shared__ alignas(
            16) float s_prefix[(kStageBlock / 32U) * Scorer::kMaxBins];
        return Scorer::run_warp(in_row, out_row,
                                s_prefix +
                                    ((threadIdx.x / 32U) * Scorer::kMaxBins),
                                branch_scale, noise_base, p);
    } else {
        return Scorer::run(in_row, out_row, branch_scale, noise_base, p);
    }
}

// One path, one cell. The first survivors are kept, then a uniform bootstrap
// fills the rest. Noise streams are (stage, branch, trial) with offset 0.
template <typename Scorer>
__global__ void evaluate_stage_kernel(const float* __restrict__ in_folds,
                                      const uint32_t* __restrict__ n_in,
                                      float* __restrict__ out_folds,
                                      float* __restrict__ scores,
                                      TrialSimParams p,
                                      uint32_t ntrials,
                                      uint32_t stage,
                                      uint32_t tid_offset,
                                      uint32_t trial_offset,
                                      uint32_t tid_limit,
                                      uint32_t row_offset) {
    // tid_offset = ntrials runs the H1 branch only; tid_limit = ntrials the
    // H0 branch only (2 * ntrials: both). trial_offset numbers the trials of
    // a chunk globally: their random streams are those of trials
    // trial_offset + [0, ntrials). row_offset shifts the fold/score rows when
    // only H1 is allocated.
    const uint32_t lane  = threadIdx.x % kRowLanes<Scorer>;
    const uint64_t tid64 = grid_row<Scorer>() + tid_offset;
    if (tid64 >= tid_limit) {
        return;
    }
    const auto tid          = static_cast<uint32_t>(tid64);
    const uint32_t branch   = tid / ntrials;
    const uint32_t trial_id = tid % ntrials;
    const uint32_t nsurv    = n_in[branch];
    const uint64_t out_row =
        (static_cast<uint64_t>(branch) * ntrials) + trial_id - row_offset;
    if (nsurv == 0U) {
        // An extinct branch stays extinct: no score passes a threshold.
        if (lane == 0U) {
            scores[out_row] = -FLT_MAX;
        }
        return;
    }
    uint32_t src = trial_id;
    if (lane == 0U && trial_id >= nsurv) {
        const float u =
            eval_uniform(p.seed, eval_subseq(3U, stage, 0U, branch,
                                             trial_id + trial_offset));
        src = survivor_slot(u, nsurv);
    }
    if constexpr (Scorer::kHasWarpRun) {
        src = __shfl_sync(0xFFFFFFFFU, src, 0);
    }
    const uint64_t noise_subseq =
        eval_subseq(2U, stage, 0U, branch, trial_id + trial_offset);
    const uint64_t src_row =
        (static_cast<uint64_t>(branch) * ntrials) + src - row_offset;
    const float score =
        run_row<Scorer>(in_folds + (src_row * p.nbins_padded),
                        out_folds + (out_row * p.nbins_padded),
                        (branch == 1) ? p.bias_snr : 0.0F, noise_subseq, p);
    if (lane == 0U) {
        scores[out_row] = score;
    }
}

template <typename Scorer>
__global__ void
h1_pruned_stage_kernel(const float* __restrict__ in_folds,
                       float* __restrict__ out_folds,
                       const uint32_t* __restrict__ active_slot,
                       const uint32_t* __restrict__ active_trial,
                       float* __restrict__ margins,
                       uint8_t* __restrict__ keep,
                       TrialSimParams p,
                       uint32_t n_active,
                       uint32_t stage,
                       uint32_t trial_offset,
                       float threshold,
                       float min_margin) {
    const uint32_t lane = threadIdx.x % kRowLanes<Scorer>;
    const uint64_t k64  = grid_row<Scorer>();
    if (k64 >= n_active) {
        return;
    }
    const auto k            = static_cast<uint32_t>(k64);
    const uint32_t trial_id = active_trial[k];
    float prev_m = (lane == 0U) ? margins[trial_offset + trial_id] : 0.0F;
    if constexpr (Scorer::kHasWarpRun) {
        prev_m = __shfl_sync(0xFFFFFFFFU, prev_m, 0);
    }
    if (prev_m <= min_margin) {
        if (lane == 0U) {
            keep[k] = 0U;
        }
        return;
    }
    const uint32_t slot_in = active_slot != nullptr ? active_slot[k] : k;
    const uint64_t noise_subseq =
        eval_subseq(2U, stage, 0U, 1U, trial_id + trial_offset);
    const float score = run_row<Scorer>(
        in_folds + (static_cast<uint64_t>(slot_in) * p.nbins_padded),
        out_folds + (static_cast<uint64_t>(k) * p.nbins_padded), p.bias_snr,
        noise_subseq, p);
    if (lane == 0U) {
        const float m                    = fminf(prev_m, score - threshold);
        margins[trial_offset + trial_id] = m;
        keep[k] = (m > min_margin) ? uint8_t{1} : uint8_t{0};
    }
}

// ---------------------------------------------------------------------------
// Host launchers for the scorer-templated kernels. Each launches exactly the
// kernel configuration the caller passes; the members are defined out of
// class so the extern declarations below keep every other TU from
// instantiating them (and the kernels).
// ---------------------------------------------------------------------------

template <typename Scorer> struct ScorerLaunch {
    static void evaluate_stage(cudaStream_t stream,
                               const float* in_folds,
                               const uint32_t* n_in,
                               float* out_folds,
                               float* scores,
                               TrialSimParams p,
                               uint32_t ntrials,
                               uint32_t stage,
                               uint32_t tid_offset,
                               uint32_t trial_offset,
                               uint32_t tid_limit,
                               uint32_t row_offset);

    static void h1_pruned_stage(cudaStream_t stream,
                                const float* in_folds,
                                float* out_folds,
                                const uint32_t* active_slot,
                                const uint32_t* active_trial,
                                float* margins,
                                uint8_t* keep,
                                TrialSimParams p,
                                uint32_t n_active,
                                uint32_t stage,
                                uint32_t trial_offset,
                                float threshold,
                                float min_margin);
};

template <typename Scorer> dim3 stage_grid(uint32_t nrows) {
    constexpr uint32_t kRows = kStageBlock / kRowLanes<Scorer>;
    return dim3((nrows + kRows - 1U) / kRows);
}

template <typename Scorer>
void ScorerLaunch<Scorer>::evaluate_stage(cudaStream_t stream,
                                          const float* in_folds,
                                          const uint32_t* n_in,
                                          float* out_folds,
                                          float* scores,
                                          TrialSimParams p,
                                          uint32_t ntrials,
                                          uint32_t stage,
                                          uint32_t tid_offset,
                                          uint32_t trial_offset,
                                          uint32_t tid_limit,
                                          uint32_t row_offset) {
    const dim3 grid = stage_grid<Scorer>(tid_limit - tid_offset);
    cuda_utils::check_kernel_launch_params(grid, dim3(kStageBlock));
    evaluate_stage_kernel<Scorer><<<grid, kStageBlock, 0, stream>>>(
        in_folds, n_in, out_folds, scores, p, ntrials, stage, tid_offset,
        trial_offset, tid_limit, row_offset);
}

template <typename Scorer>
void ScorerLaunch<Scorer>::h1_pruned_stage(cudaStream_t stream,
                                           const float* in_folds,
                                           float* out_folds,
                                           const uint32_t* active_slot,
                                           const uint32_t* active_trial,
                                           float* margins,
                                           uint8_t* keep,
                                           TrialSimParams p,
                                           uint32_t n_active,
                                           uint32_t stage,
                                           uint32_t trial_offset,
                                           float threshold,
                                           float min_margin) {
    if (n_active == 0U) {
        return;
    }
    const dim3 grid = stage_grid<Scorer>(n_active);
    cuda_utils::check_kernel_launch_params(grid, dim3(kStageBlock));
    h1_pruned_stage_kernel<Scorer><<<grid, kStageBlock, 0, stream>>>(
        in_folds, out_folds, active_slot, active_trial, margins, keep, p,
        n_active, stage, trial_offset, threshold, min_margin);
}

// Every scorer type dispatch_scorer can select. Instantiated in
// thresholds_reg_cuda.cu and thresholds_generic_cuda.cu.
extern template struct ScorerLaunch<RegScorer<32, 16>>;
extern template struct ScorerLaunch<RegScorer<64, 16>>;
extern template struct ScorerLaunch<RegScorer<64, 32>>;
extern template struct ScorerLaunch<RegScorer<128, 16>>;
extern template struct ScorerLaunch<RegScorer<128, 32>>;
extern template struct ScorerLaunch<RegScorer<128, 64>>;
extern template struct ScorerLaunch<GenericScorer<32>>;
extern template struct ScorerLaunch<GenericScorer<64>>;
extern template struct ScorerLaunch<GenericScorer<128>>;
extern template struct ScorerLaunch<GenericScorer<256>>;
extern template struct ScorerLaunch<GenericScorer<512>>;
extern template struct ScorerLaunch<GenericScorer<1024>>;
extern template struct ScorerLaunch<GenericScorer<32, true>>;
extern template struct ScorerLaunch<GenericScorer<64, true>>;
extern template struct ScorerLaunch<GenericScorer<128, true>>;
extern template struct ScorerLaunch<GenericScorer<256, true>>;
extern template struct ScorerLaunch<GenericScorer<512, true>>;
extern template struct ScorerLaunch<GenericScorer<1024, true>>;

} // namespace loki::detection::detail
