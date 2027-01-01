#pragma once

/**
 * @file ffa_score_device.cuh
 * @brief Device helpers shared by the fused final-level scorers
 * (ffa_score_cuda.cu, ffa_score_fourier_cuda.cu). CUDA only.
 *
 * The scoring arithmetic reproduces detection::kernel_snr_boxcar_thread and
 * kernel_snr_boxcar_warp (score_cuda.cu) expression for expression.
 */

#include <cmath>
#include <cstdint>

#include <cuda/std/complex>
#include <cuda/std/limits>
#include <cuda_runtime.h>

#include "lib/cuda/coord_cuda.cuh"
#include "lib/cuda/ffa_resolve_device.cuh"
#include "lib/cuda/ffa_score_cuda.cuh"
#include "lib/cuda/kadane_gate_device.cuh"
#include "lib/cuda/types_cuda.cuh"
#include "lib/detection/glrt_constants.hpp"

namespace loki::core::detail {

constexpr uint32_t kWarpSize = 32;

__device__ __forceinline__ double warp_allreduce_sum_f64(double val) {
    constexpr unsigned int kFullMask = 0xFFFFFFFFU;
    val += __shfl_xor_sync(kFullMask, val, 16);
    val += __shfl_xor_sync(kFullMask, val, 8);
    val += __shfl_xor_sync(kFullMask, val, 4);
    val += __shfl_xor_sync(kFullMask, val, 2);
    val += __shfl_xor_sync(kFullMask, val, 1);
    return val;
}

// Same as detection::warp_inclusive_scan (score_cuda.cu).
// lane_id is the linear lane (blocks may be 2D).
__device__ __forceinline__ float warp_inclusive_scan(float val, int lane_id) {
    constexpr unsigned int kFullMask = 0xFFFFFFFF;
#pragma unroll
    for (int offset = 1; offset < static_cast<int>(kWarpSize); offset <<= 1) {
        const float tmp =
            __shfl_up_sync(kFullMask, val, static_cast<unsigned int>(offset));
        if (lane_id >= offset) {
            val += tmp;
        }
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    constexpr unsigned int kFullMask = 0xFFFFFFFF;
    val = fmaxf(val, __shfl_down_sync(kFullMask, val, 16));
    val = fmaxf(val, __shfl_down_sync(kFullMask, val, 8));
    val = fmaxf(val, __shfl_down_sync(kFullMask, val, 4));
    val = fmaxf(val, __shfl_down_sync(kFullMask, val, 2));
    val = fmaxf(val, __shfl_down_sync(kFullMask, val, 1));
    return val;
}

__device__ __forceinline__ float warp_reduce_min(float val) {
    constexpr unsigned int kFullMask = 0xFFFFFFFF;
    val = fminf(val, __shfl_down_sync(kFullMask, val, 16));
    val = fminf(val, __shfl_down_sync(kFullMask, val, 8));
    val = fminf(val, __shfl_down_sync(kFullMask, val, 4));
    val = fminf(val, __shfl_down_sync(kFullMask, val, 2));
    val = fminf(val, __shfl_down_sync(kFullMask, val, 1));
    return val;
}

/// Maxima of P values per lane over the 32 lanes of a warp, P a power of
/// two <= 32, in P - 1 + log2(32 / P) shuffles (P separate reductions take
/// 5 P). Each step a lane keeps half of its values and takes the partner's
/// maxima of the same half; max is exact in any order, so every result
/// equals warp_reduce_max of that value. On return, vals[0] of lane L is
/// the maximum of value warp_max_owner(L, P).
template <uint32_t P>
__device__ __forceinline__ void warp_reduce_max_multi(float (&vals)[P],
                                                      int lane_id) {
    static_assert(P >= 1 && P <= 32 && (P & (P - 1)) == 0,
                  "P must be a power of two <= 32");
    constexpr unsigned int kFullMask = 0xFFFFFFFF;
    // log2(P) split steps; compile-time bounds keep vals in registers.
    constexpr int kSplits = P >= 32   ? 5
                            : P >= 16 ? 4
                            : P >= 8  ? 3
                            : P >= 4  ? 2
                            : P >= 2  ? 1
                                      : 0;
#pragma unroll
    for (int step = 0; step < kSplits; ++step) {
        const uint32_t half = P >> (step + 1);
        const int offset    = 16 >> step;
        const bool upper    = (lane_id & offset) != 0;
#pragma unroll
        for (uint32_t i = 0; i < P / 2; ++i) {
            if (i < half) {
                const float send = upper ? vals[i] : vals[i + half];
                const float keep = upper ? vals[i + half] : vals[i];
                vals[i] = fmaxf(keep, __shfl_xor_sync(kFullMask, send, offset));
            }
        }
    }
#pragma unroll
    for (int offset = 16 >> kSplits; offset > 0; offset >>= 1) {
        vals[0] = fmaxf(vals[0], __shfl_xor_sync(kFullMask, vals[0], offset));
    }
}

/// Minima counterpart of warp_reduce_max_multi<P>. On return, vals[0] of
/// lane L is the minimum of value warp_max_owner(L, P).
template <uint32_t P>
__device__ __forceinline__ void warp_reduce_min_multi(float (&vals)[P],
                                                      int lane_id) {
    static_assert(P >= 1 && P <= 32 && (P & (P - 1)) == 0,
                  "P must be a power of two <= 32");
    constexpr unsigned int kFullMask = 0xFFFFFFFF;
    constexpr int kSplits            = P >= 32   ? 5
                                       : P >= 16 ? 4
                                       : P >= 8  ? 3
                                       : P >= 4  ? 2
                                       : P >= 2  ? 1
                                                 : 0;
#pragma unroll
    for (int step = 0; step < kSplits; ++step) {
        const uint32_t half = P >> (step + 1);
        const int offset    = 16 >> step;
        const bool upper    = (lane_id & offset) != 0;
#pragma unroll
        for (uint32_t i = 0; i < P / 2; ++i) {
            if (i < half) {
                const float send = upper ? vals[i] : vals[i + half];
                const float keep = upper ? vals[i + half] : vals[i];
                vals[i] = fminf(keep, __shfl_xor_sync(kFullMask, send, offset));
            }
        }
    }
#pragma unroll
    for (int offset = 16 >> kSplits; offset > 0; offset >>= 1) {
        vals[0] = fminf(vals[0], __shfl_xor_sync(kFullMask, vals[0], offset));
    }
}

/// Index of the value whose maximum warp_reduce_max_multi<P> leaves in
/// lane @p lane_id: the lane bits of the split steps, high bit first.
template <uint32_t P>
__device__ __forceinline__ uint32_t warp_max_owner(int lane_id) {
    // log2(32 / P)
    constexpr uint32_t kSplitShift = P >= 32   ? 0
                                     : P >= 16 ? 1
                                     : P >= 8  ? 2
                                     : P >= 4  ? 3
                                     : P >= 2  ? 4
                                               : 5;
    return static_cast<uint32_t>(lane_id) >> kSplitShift;
}

__device__ __forceinline__ size_t profile_offset(uint32_t segment,
                                                 uint32_t ncoords,
                                                 uint32_t icoord,
                                                 uint32_t stride) {
    return ((static_cast<size_t>(segment) * ncoords) + icoord) * stride;
}

__device__ __forceinline__ uint32_t round_shift(float shift, uint32_t nbins) {
    const uint32_t s = __float2uint_rz(shift + 0.5F);
    return (s == nbins) ? 0U : s;
}

__device__ __forceinline__ uint32_t rotate_idx(uint32_t ibin,
                                               uint32_t shift,
                                               uint32_t nbins) {
    return (ibin < shift) ? (ibin + nbins - shift) : (ibin - shift);
}

struct TailHead {
    uint32_t i_tail;
    uint32_t shift_tail;
    uint32_t i_head;
    uint32_t shift_head;
};

// kernel_ffa_iter: both halves shifted.
struct AccelParents {
    coord::FFACoordDPtrs c;
    __device__ __forceinline__ TailHead get(uint32_t icoord,
                                            uint32_t nbins) const {
        return {.i_tail     = c.i_tail[icoord],
                .shift_tail = round_shift(c.shift_tail[icoord], nbins),
                .i_head     = c.i_head[icoord],
                .shift_head = round_shift(c.shift_head[icoord], nbins)};
    }
};

// Accel final level resolved on the fly from the level tables (the same
// arithmetic as the resolve kernel, so the same coordinates).
struct AccelParentsComputed {
    FFAAccelResolveLevel lvl;
    __device__ __forceinline__ TailHead get(uint32_t icoord,
                                            uint32_t nbins) const {
        const AccelCoord c = resolve_accel_coord(lvl, icoord);
        return {.i_tail     = c.i_tail,
                .shift_tail = round_shift(c.shift_tail, nbins),
                .i_head     = c.i_head,
                .shift_head = round_shift(c.shift_head, nbins)};
    }
};

// kernel_ffa_freq_iter: one parent, tail unshifted.
struct FreqParents {
    coord::FFACoordFreqDPtrs c;
    __device__ __forceinline__ TailHead get(uint32_t icoord,
                                            uint32_t nbins) const {
        const uint32_t idx = c.idx[icoord];
        return {.i_tail     = idx,
                .shift_tail = 0U,
                .i_head     = idx,
                .shift_head = round_shift(c.shift[icoord], nbins)};
    }
};

// Final coordinate of traversal position s (see FFAFinalScoreArgs).
__device__ __forceinline__ uint32_t tile_order(uint32_t s,
                                               const FFAFinalScoreArgs& args) {
    if (args.survivors != nullptr) {
        return args.survivors[s];
    }
    if (args.grid_rows <= 1 || args.tile_rows <= 1) {
        return args.col_first + s;
    }
    const uint32_t stride =
        args.col_stride != 0 ? args.col_stride : args.grid_cols;
    const uint32_t per_group = args.tile_rows * args.grid_cols;
    const uint32_t g         = s / per_group;
    uint32_t r               = s - (g * per_group);
    const uint32_t row0      = g * args.tile_rows;
    const uint32_t h         = min(args.tile_rows, args.grid_rows - row0);
    if (h == 16U && ((r & ~127U) + 128U) <= per_group) {
        const uint32_t x = ((r >> 3U) ^ r) & 0x0CU;
        r ^= x | (x << 3U);
    }
    const uint32_t f = r / h;
    const uint32_t a = row0 + (r - (f * h));
    return (a * stride) + args.col_first + f;
}

/// Score index of the first width of a launch for final coordinate @p icoord.
__device__ __forceinline__ uint32_t score_base(uint32_t icoord,
                                               const FFAFinalScoreArgs& args) {
    return (icoord *
            (args.width_stride != 0 ? args.width_stride : args.nwidths)) +
           args.width_first;
}

__device__ __forceinline__ void
emit(const FFAFinalScoreArgs& args, uint32_t index, float snr) {
    if (snr >= args.threshold) {
        const uint32_t slot = atomicAdd(args.counter, 1U);
        if (slot < args.capacity) {
            args.indices[slot] = index;
            args.scores[slot]  = snr;
        }
    }
}

// Widths per launch; mirrored ducy_max up to 1 can reach up to ~2x narrow
// widths. Per-pass register groups stay bounded by kMaxWidthGroup (<= 32).
constexpr uint32_t kMaxWidths     = 64;
constexpr uint32_t kMaxWidthGroup = 32;

struct WidthConsts {
    int w[kMaxWidths];
    int pos_iw[kMaxWidths];
    int neg_iw[kMaxWidths];
    uint32_t ncanon;
    uint32_t has_wide;

    __device__ __forceinline__ uint32_t get_ncanon() const { return ncanon; }
    __device__ __forceinline__ uint32_t get_has_wide() const {
        return has_wide;
    }
    __device__ __forceinline__ void set_meta(uint32_t nc, uint32_t hw) {
        ncanon   = nc;
        has_wide = hw;
    }
};

// Width constants of any count, in caller-provided (shared) memory: the
// same accessors as WidthConsts, with metadata stored in shared memory.
struct WidthConstsView {
    int* w;
    int* pos_iw;
    int* neg_iw;
    uint32_t* meta; // [0] = ncanon, [1] = has_wide

    __device__ __forceinline__ uint32_t get_ncanon() const { return meta[0]; }
    __device__ __forceinline__ uint32_t get_has_wide() const { return meta[1]; }
    __device__ __forceinline__ void set_meta(uint32_t nc, uint32_t hw) {
        meta[0] = nc;
        meta[1] = hw;
    }
};

__host__ __device__ constexpr uint32_t width_consts_bytes(uint32_t nwidths) {
    return ((nwidths * 3U) + 2U) * 4U;
}

__device__ __forceinline__ WidthConstsView width_consts_at(unsigned char* p,
                                                           uint32_t nwidths) {
    auto* w      = reinterpret_cast<int*>(p);
    auto* pos_iw = w + nwidths;
    auto* neg_iw = pos_iw + nwidths;
    auto* meta   = reinterpret_cast<uint32_t*>(neg_iw + nwidths);
    return {w, pos_iw, neg_iw, meta};
}

// Per-width canonical boxcar table.
// When any width > nb / 2, builds the deduplicated canonical table
// (k = min(w, nb - w) <= nb / 2) with pos_iw/neg_iw mapping back to original
// indices. When all widths <= nb / 2, has_wide == 0 and slots match widths[].
template <class WC>
__device__ __forceinline__ void load_width_consts(const uint32_t* widths,
                                                  uint32_t nwidths,
                                                  int nb,
                                                  WC& s_wc,
                                                  uint32_t tid,
                                                  uint32_t nthreads) {
    (void)nthreads;
    if (tid != 0U) {
        return;
    }
    const int half    = nb / 2;
    uint32_t has_wide = 0U;
    for (uint32_t iw = 0; iw < nwidths; ++iw) {
        if (static_cast<int>(widths[iw]) > half) {
            has_wide = 1U;
            break;
        }
    }
    if (has_wide == 0U) {
        for (uint32_t iw = 0; iw < nwidths; ++iw) {
            s_wc.w[iw]      = static_cast<int>(widths[iw]);
            s_wc.pos_iw[iw] = static_cast<int>(iw);
            s_wc.neg_iw[iw] = -1;
        }
        s_wc.set_meta(nwidths, 0U);
        return;
    }
    uint32_t ncanon = 0U;
    for (uint32_t iw = 0; iw < nwidths; ++iw) {
        const int w        = static_cast<int>(widths[iw]);
        const bool is_wide = w > half;
        const int k        = is_wide ? (nb - w) : w;
        uint32_t found     = ncanon;
        for (uint32_t ic = 0; ic < ncanon; ++ic) {
            if (s_wc.w[ic] == k) {
                found = ic;
                break;
            }
        }
        if (found == ncanon) {
            s_wc.w[ncanon]      = k;
            s_wc.pos_iw[ncanon] = is_wide ? -1 : static_cast<int>(iw);
            s_wc.neg_iw[ncanon] = is_wide ? static_cast<int>(iw) : -1;
            ++ncanon;
        } else if (is_wide) {
            s_wc.neg_iw[found] = static_cast<int>(iw);
        } else {
            s_wc.pos_iw[found] = static_cast<int>(iw);
        }
    }
    s_wc.set_meta(ncanon, 1U);
}

__device__ __forceinline__ void
load_width_consts(const FFAFinalScoreArgs& args,
                  int nb,
                  WidthConsts& s_wc,
                  uint32_t tid      = threadIdx.x,
                  uint32_t nthreads = blockDim.x) {
    load_width_consts(args.widths, args.nwidths, nb, s_wc, tid, nthreads);
}

// Sink of the FFA scorers: every passing (profile, width) pair.
struct EmitSink {
    const FFAFinalScoreArgs& args;
    uint32_t index_base;
    __device__ __forceinline__ void operator()(uint32_t iw, float snr) const {
        emit(args, index_base + iw, snr);
    }
};

// Centered-E + Centered-V heteroscedastic GLRT warp scorer over prefix sums
// pc[0..nb-1] (of c_b = e_b - mu_hat * v_b) and pd[0..nb-1] (of d_b = v_b -
// v_bar).
template <bool kSerialFormula,
          uint32_t NW,
          class WC,
          class Sink,
          bool kLaneSink = false>
__device__ __forceinline__ void score_profile_glrt_warp(const float* pc,
                                                        const float* pd,
                                                        float tot_c,
                                                        float tot_d,
                                                        float vtot_f,
                                                        float v_bar,
                                                        float sqrt_vtot,
                                                        float eta_floor,
                                                        int nb,
                                                        const WC& s_wc,
                                                        uint32_t nwidths,
                                                        Sink&& sink,
                                                        int lane_id,
                                                        uint32_t iw0 = 0) {
    constexpr float kInvalidLo     = cuda::std::numeric_limits<float>::lowest();
    constexpr float kInvalidHi     = cuda::std::numeric_limits<float>::max();
    constexpr float kValidLoThresh = kInvalidLo * 0.5F;
    constexpr float kValidHiThresh = kInvalidHi * 0.5F;
    const float nb_f               = static_cast<float>(nb);
    const float floor_base =
        fmaxf(loki::detection::detail::kGlrtEpsAbs32,
              loki::detection::detail::kGlrtEpsRel32 * vtot_f);
    const float eta_vbar = eta_floor * v_bar;

    if (s_wc.get_has_wide() == 0U) {
        nwidths -= iw0;
        float mx[NW];
        int wv[NW];
        int wmax = 1;
#pragma unroll
        for (uint32_t iw = 0; iw < NW; ++iw) {
            mx[iw] = kInvalidLo;
            wv[iw] = (iw < nwidths) ? s_wc.w[iw0 + iw] : 1;
            wmax   = max(wmax, wv[iw]);
        }
        for (int base = 0; base < nb; base += static_cast<int>(kWarpSize)) {
            const int j = base + lane_id;
            if (base + static_cast<int>(kWarpSize) + wmax - 2 < nb) {
                const float lo_c = (j > 0) ? pc[j - 1] : 0.0F;
                const float lo_d = (j > 0) ? pd[j - 1] : 0.0F;
#pragma unroll
                for (uint32_t iw = 0; iw < NW; ++iw) {
                    if (iw < nwidths) {
                        const int k       = wv[iw];
                        const float c_w   = pc[j + k - 1] - lo_c;
                        const float d_w   = pd[j + k - 1] - lo_d;
                        const float fk    = static_cast<float>(k);
                        const float fnk   = nb_f - fk;
                        const float v_w   = fmaf(fk, v_bar, d_w);
                        const float v_off = fmaf(fnk, v_bar, -d_w);
                        if (v_w > fmaxf(floor_base, fk * eta_vbar) &&
                            v_off > fmaxf(floor_base, fnk * eta_vbar)) {
                            const float z =
                                (c_w * sqrt_vtot) * rsqrtf(v_w * v_off);
                            mx[iw] = fmaxf(mx[iw], z);
                        }
                    }
                }
                continue;
            }
            if (j >= nb) {
                continue;
            }
            const float lo_c = (j > 0) ? pc[j - 1] : 0.0F;
            const float lo_d = (j > 0) ? pd[j - 1] : 0.0F;
#pragma unroll
            for (uint32_t iw = 0; iw < NW; ++iw) {
                if (iw < nwidths) {
                    const int k      = wv[iw];
                    const int idx    = j + k - 1;
                    const bool wrap  = idx >= nb;
                    const int hidx   = wrap ? (idx - nb) : idx;
                    const float hi_c = pc[hidx];
                    const float hi_d = pd[hidx];
                    float c_w;
                    float d_w;
                    if constexpr (kSerialFormula) {
                        c_w = wrap ? ((tot_c - lo_c) + hi_c) : (hi_c - lo_c);
                        d_w = wrap ? ((tot_d - lo_d) + hi_d) : (hi_d - lo_d);
                    } else {
                        c_w = wrap ? ((tot_c + hi_c) - lo_c) : (hi_c - lo_c);
                        d_w = wrap ? ((tot_d + hi_d) - lo_d) : (hi_d - lo_d);
                    }
                    const float fk    = static_cast<float>(k);
                    const float fnk   = nb_f - fk;
                    const float v_w   = fmaf(fk, v_bar, d_w);
                    const float v_off = fmaf(fnk, v_bar, -d_w);
                    if (v_w > fmaxf(floor_base, fk * eta_vbar) &&
                        v_off > fmaxf(floor_base, fnk * eta_vbar)) {
                        const float z = (c_w * sqrt_vtot) * rsqrtf(v_w * v_off);
                        mx[iw]        = fmaxf(mx[iw], z);
                    }
                }
            }
        }
        if constexpr (kLaneSink) {
            constexpr uint32_t P = NW <= 8 ? 8 : (NW <= 16 ? 16 : 32);
            static_assert(NW <= 32, "at most 32 widths per group");
            float vals[P];
#pragma unroll
            for (uint32_t iw = 0; iw < P; ++iw) {
                vals[iw] = iw < NW ? mx[iw] : kInvalidLo;
            }
            warp_reduce_max_multi<P>(vals, lane_id);
            const uint32_t iw = warp_max_owner<P>(lane_id);
            const bool owner  = (lane_id & static_cast<int>((32 / P) - 1)) == 0;
            if (owner && iw < nwidths && iw < NW) {
                const float snr = (vals[0] > kValidLoThresh) ? vals[0] : 0.0F;
                sink(iw0 + iw, snr);
            }
        } else {
#pragma unroll
            for (uint32_t iw = 0; iw < NW; ++iw) {
                if (iw < nwidths) {
                    const float max_z = warp_reduce_max(mx[iw]);
                    if (lane_id == 0) {
                        const float snr =
                            (max_z > kValidLoThresh) ? max_z : 0.0F;
                        sink(iw0 + iw, snr);
                    }
                }
            }
        }
        return;
    }

    // Dual-extrema canonical scan for wide widths (k <= nb / 2).
    const uint32_t rem = s_wc.get_ncanon() - iw0;
    float mx[NW];
    float mn[NW];
    int wv[NW];
    int wmax = 1;
#pragma unroll
    for (uint32_t ic = 0; ic < NW; ++ic) {
        mx[ic] = kInvalidLo;
        mn[ic] = kInvalidHi;
        wv[ic] = (ic < rem) ? s_wc.w[iw0 + ic] : 1;
        wmax   = max(wmax, wv[ic]);
    }
    for (int base = 0; base < nb; base += static_cast<int>(kWarpSize)) {
        const int j = base + lane_id;
        if (base + static_cast<int>(kWarpSize) + wmax - 2 < nb) {
            const float lo_c = (j > 0) ? pc[j - 1] : 0.0F;
            const float lo_d = (j > 0) ? pd[j - 1] : 0.0F;
#pragma unroll
            for (uint32_t ic = 0; ic < NW; ++ic) {
                if (ic < rem) {
                    const int k       = wv[ic];
                    const float c_w   = pc[j + k - 1] - lo_c;
                    const float d_w   = pd[j + k - 1] - lo_d;
                    const float fk    = static_cast<float>(k);
                    const float fnk   = nb_f - fk;
                    const float v_w   = fmaf(fk, v_bar, d_w);
                    const float v_off = fmaf(fnk, v_bar, -d_w);
                    if (v_w > fmaxf(floor_base, fk * eta_vbar) &&
                        v_off > fmaxf(floor_base, fnk * eta_vbar)) {
                        const float z = (c_w * sqrt_vtot) * rsqrtf(v_w * v_off);
                        mx[ic]        = fmaxf(mx[ic], z);
                        mn[ic]        = fminf(mn[ic], z);
                    }
                }
            }
            continue;
        }
        if (j >= nb) {
            continue;
        }
        const float lo_c = (j > 0) ? pc[j - 1] : 0.0F;
        const float lo_d = (j > 0) ? pd[j - 1] : 0.0F;
#pragma unroll
        for (uint32_t ic = 0; ic < NW; ++ic) {
            if (ic < rem) {
                const int k      = wv[ic];
                const int idx    = j + k - 1;
                const bool wrap  = idx >= nb;
                const int hidx   = wrap ? (idx - nb) : idx;
                const float hi_c = pc[hidx];
                const float hi_d = pd[hidx];
                float c_w;
                float d_w;
                if constexpr (kSerialFormula) {
                    c_w = wrap ? ((tot_c - lo_c) + hi_c) : (hi_c - lo_c);
                    d_w = wrap ? ((tot_d - lo_d) + hi_d) : (hi_d - lo_d);
                } else {
                    c_w = wrap ? ((tot_c + hi_c) - lo_c) : (hi_c - lo_c);
                    d_w = wrap ? ((tot_d + hi_d) - lo_d) : (hi_d - lo_d);
                }
                const float fk    = static_cast<float>(k);
                const float fnk   = nb_f - fk;
                const float v_w   = fmaf(fk, v_bar, d_w);
                const float v_off = fmaf(fnk, v_bar, -d_w);
                if (v_w > fmaxf(floor_base, fk * eta_vbar) &&
                    v_off > fmaxf(floor_base, fnk * eta_vbar)) {
                    const float z = (c_w * sqrt_vtot) * rsqrtf(v_w * v_off);
                    mx[ic]        = fmaxf(mx[ic], z);
                    mn[ic]        = fminf(mn[ic], z);
                }
            }
        }
    }
    if constexpr (kLaneSink) {
        constexpr uint32_t P = NW <= 8 ? 8 : (NW <= 16 ? 16 : 32);
        static_assert(NW <= 32, "at most 32 widths per group");
        float vals_max[P];
        float vals_min[P];
#pragma unroll
        for (uint32_t ic = 0; ic < P; ++ic) {
            vals_max[ic] = ic < NW ? mx[ic] : kInvalidLo;
            vals_min[ic] = ic < NW ? mn[ic] : kInvalidHi;
        }
        warp_reduce_max_multi<P>(vals_max, lane_id);
        warp_reduce_min_multi<P>(vals_min, lane_id);
        const uint32_t ic = warp_max_owner<P>(lane_id);
        const bool owner  = (lane_id & static_cast<int>((32 / P) - 1)) == 0;
        if (owner && ic < rem && ic < NW) {
            const int pos_iw = s_wc.pos_iw[iw0 + ic];
            const int neg_iw = s_wc.neg_iw[iw0 + ic];
            if (pos_iw >= 0) {
                const float snr_pos =
                    (vals_max[0] > kValidLoThresh) ? vals_max[0] : 0.0F;
                sink(static_cast<uint32_t>(pos_iw), snr_pos);
            }
            if (neg_iw >= 0) {
                const float snr_neg =
                    (vals_min[0] < kValidHiThresh) ? (-vals_min[0]) : 0.0F;
                sink(static_cast<uint32_t>(neg_iw), snr_neg);
            }
        }
    } else {
#pragma unroll
        for (uint32_t ic = 0; ic < NW; ++ic) {
            if (ic < rem) {
                const int pos_iw = s_wc.pos_iw[iw0 + ic];
                const int neg_iw = s_wc.neg_iw[iw0 + ic];
                const float max_z =
                    (pos_iw >= 0) ? warp_reduce_max(mx[ic]) : kInvalidLo;
                const float min_z =
                    (neg_iw >= 0) ? warp_reduce_min(mn[ic]) : kInvalidHi;
                if (lane_id == 0) {
                    if (pos_iw >= 0) {
                        const float snr_pos =
                            (max_z > kValidLoThresh) ? max_z : 0.0F;
                        sink(static_cast<uint32_t>(pos_iw), snr_pos);
                    }
                    if (neg_iw >= 0) {
                        const float snr_neg =
                            (min_z < kValidHiThresh) ? (-min_z) : 0.0F;
                        sink(static_cast<uint32_t>(neg_iw), snr_neg);
                    }
                }
            }
        }
    }
}

// Centered-E + Centered-V heteroscedastic GLRT serial scorer over prefix sums
// pc[0..nb-1] and pd[0..nb-1] for widths [iw0, iw0 + NW).
template <uint32_t NW, class WC, class Sink>
__device__ __forceinline__ void score_prefixed_glrt_serial(const float* pc,
                                                           const float* pd,
                                                           float tot_c,
                                                           float tot_d,
                                                           float vtot_f,
                                                           float v_bar,
                                                           float sqrt_vtot,
                                                           float eta_floor,
                                                           int nb,
                                                           const WC& s_wc,
                                                           uint32_t nwidths,
                                                           Sink&& sink,
                                                           uint32_t iw0 = 0) {
    constexpr float kInvalidLo     = cuda::std::numeric_limits<float>::lowest();
    constexpr float kInvalidHi     = cuda::std::numeric_limits<float>::max();
    constexpr float kValidLoThresh = kInvalidLo * 0.5F;
    constexpr float kValidHiThresh = kInvalidHi * 0.5F;
    const float nb_f               = static_cast<float>(nb);
    const float floor_base =
        fmaxf(loki::detection::detail::kGlrtEpsAbs32,
              loki::detection::detail::kGlrtEpsRel32 * vtot_f);
    const float eta_vbar = eta_floor * v_bar;

    if (s_wc.get_has_wide() == 0U) {
        nwidths -= iw0;
        float mx[NW];
        int wv[NW];
        int wmax = 1;
#pragma unroll
        for (uint32_t iw = 0; iw < NW; ++iw) {
            mx[iw] = kInvalidLo;
            wv[iw] = (iw < nwidths) ? s_wc.w[iw0 + iw] : 1;
            wmax   = max(wmax, wv[iw]);
            if (iw < nwidths) {
                const int k       = wv[iw];
                const float c_w   = pc[k - 1];
                const float d_w   = pd[k - 1];
                const float fk    = static_cast<float>(k);
                const float fnk   = nb_f - fk;
                const float v_w   = fmaf(fk, v_bar, d_w);
                const float v_off = fmaf(fnk, v_bar, -d_w);
                if (v_w > fmaxf(floor_base, fk * eta_vbar) &&
                    v_off > fmaxf(floor_base, fnk * eta_vbar)) {
                    mx[iw] = (c_w * sqrt_vtot) * rsqrtf(v_w * v_off);
                }
            }
        }
        const int no_wrap_end = nb - wmax + 1;
        int j                 = 1;
        for (; j < no_wrap_end; ++j) {
            const float lo_c    = pc[j - 1];
            const float lo_d    = pd[j - 1];
            const float* hi_c_p = pc + (j - 1);
            const float* hi_d_p = pd + (j - 1);
#pragma unroll
            for (uint32_t iw = 0; iw < NW; ++iw) {
                if (iw < nwidths) {
                    const int k       = wv[iw];
                    const float c_w   = hi_c_p[k] - lo_c;
                    const float d_w   = hi_d_p[k] - lo_d;
                    const float fk    = static_cast<float>(k);
                    const float fnk   = nb_f - fk;
                    const float v_w   = fmaf(fk, v_bar, d_w);
                    const float v_off = fmaf(fnk, v_bar, -d_w);
                    if (v_w > fmaxf(floor_base, fk * eta_vbar) &&
                        v_off > fmaxf(floor_base, fnk * eta_vbar)) {
                        const float z = (c_w * sqrt_vtot) * rsqrtf(v_w * v_off);
                        mx[iw]        = fmaxf(mx[iw], z);
                    }
                }
            }
        }
        for (; j < nb; ++j) {
            const float lo_c = pc[j - 1];
            const float lo_d = pd[j - 1];
#pragma unroll
            for (uint32_t iw = 0; iw < NW; ++iw) {
                if (iw < nwidths) {
                    const int k       = wv[iw];
                    const int idx     = j + k - 1;
                    const float c_w   = (idx < nb)
                                            ? (pc[idx] - lo_c)
                                            : ((tot_c - lo_c) + pc[idx - nb]);
                    const float d_w   = (idx < nb)
                                            ? (pd[idx] - lo_d)
                                            : ((tot_d - lo_d) + pd[idx - nb]);
                    const float fk    = static_cast<float>(k);
                    const float fnk   = nb_f - fk;
                    const float v_w   = fmaf(fk, v_bar, d_w);
                    const float v_off = fmaf(fnk, v_bar, -d_w);
                    if (v_w > fmaxf(floor_base, fk * eta_vbar) &&
                        v_off > fmaxf(floor_base, fnk * eta_vbar)) {
                        const float z = (c_w * sqrt_vtot) * rsqrtf(v_w * v_off);
                        mx[iw]        = fmaxf(mx[iw], z);
                    }
                }
            }
        }
#pragma unroll
        for (uint32_t iw = 0; iw < NW; ++iw) {
            if (iw < nwidths) {
                const float snr = (mx[iw] > kValidLoThresh) ? mx[iw] : 0.0F;
                sink(iw0 + iw, snr);
            }
        }
        return;
    }

    // Dual-extrema canonical scan for wide widths (k <= nb / 2).
    const uint32_t rem = s_wc.get_ncanon() - iw0;
    float mx[NW];
    float mn[NW];
    int wv[NW];
    int wmax = 1;
#pragma unroll
    for (uint32_t ic = 0; ic < NW; ++ic) {
        mx[ic] = kInvalidLo;
        mn[ic] = kInvalidHi;
        wv[ic] = (ic < rem) ? s_wc.w[iw0 + ic] : 1;
        wmax   = max(wmax, wv[ic]);
        if (ic < rem) {
            const int k       = wv[ic];
            const float c_w   = pc[k - 1];
            const float d_w   = pd[k - 1];
            const float fk    = static_cast<float>(k);
            const float fnk   = nb_f - fk;
            const float v_w   = fmaf(fk, v_bar, d_w);
            const float v_off = fmaf(fnk, v_bar, -d_w);
            if (v_w > fmaxf(floor_base, fk * eta_vbar) &&
                v_off > fmaxf(floor_base, fnk * eta_vbar)) {
                const float z = (c_w * sqrt_vtot) * rsqrtf(v_w * v_off);
                mx[ic]        = z;
                mn[ic]        = z;
            }
        }
    }
    const int no_wrap_end = nb - wmax + 1;
    int j                 = 1;
    for (; j < no_wrap_end; ++j) {
        const float lo_c    = pc[j - 1];
        const float lo_d    = pd[j - 1];
        const float* hi_c_p = pc + (j - 1);
        const float* hi_d_p = pd + (j - 1);
#pragma unroll
        for (uint32_t ic = 0; ic < NW; ++ic) {
            if (ic < rem) {
                const int k       = wv[ic];
                const float c_w   = hi_c_p[k] - lo_c;
                const float d_w   = hi_d_p[k] - lo_d;
                const float fk    = static_cast<float>(k);
                const float fnk   = nb_f - fk;
                const float v_w   = fmaf(fk, v_bar, d_w);
                const float v_off = fmaf(fnk, v_bar, -d_w);
                if (v_w > fmaxf(floor_base, fk * eta_vbar) &&
                    v_off > fmaxf(floor_base, fnk * eta_vbar)) {
                    const float z = (c_w * sqrt_vtot) * rsqrtf(v_w * v_off);
                    mx[ic]        = fmaxf(mx[ic], z);
                    mn[ic]        = fminf(mn[ic], z);
                }
            }
        }
    }
    for (; j < nb; ++j) {
        const float lo_c = pc[j - 1];
        const float lo_d = pd[j - 1];
#pragma unroll
        for (uint32_t ic = 0; ic < NW; ++ic) {
            if (ic < rem) {
                const int k     = wv[ic];
                const int idx   = j + k - 1;
                const float c_w = (idx < nb) ? (pc[idx] - lo_c)
                                             : ((tot_c - lo_c) + pc[idx - nb]);
                const float d_w = (idx < nb) ? (pd[idx] - lo_d)
                                             : ((tot_d - lo_d) + pd[idx - nb]);
                const float fk  = static_cast<float>(k);
                const float fnk = nb_f - fk;
                const float v_w = fmaf(fk, v_bar, d_w);
                const float v_off = fmaf(fnk, v_bar, -d_w);
                if (v_w > fmaxf(floor_base, fk * eta_vbar) &&
                    v_off > fmaxf(floor_base, fnk * eta_vbar)) {
                    const float z = (c_w * sqrt_vtot) * rsqrtf(v_w * v_off);
                    mx[ic]        = fmaxf(mx[ic], z);
                    mn[ic]        = fminf(mn[ic], z);
                }
            }
        }
    }
#pragma unroll
    for (uint32_t ic = 0; ic < NW; ++ic) {
        if (ic < rem) {
            const int pos_iw = s_wc.pos_iw[iw0 + ic];
            const int neg_iw = s_wc.neg_iw[iw0 + ic];
            if (pos_iw >= 0) {
                const float snr_pos = (mx[ic] > kValidLoThresh) ? mx[ic] : 0.0F;
                sink(static_cast<uint32_t>(pos_iw), snr_pos);
            }
            if (neg_iw >= 0) {
                const float snr_neg =
                    (mn[ic] < kValidHiThresh) ? (-mn[ic]) : 0.0F;
                sink(static_cast<uint32_t>(neg_iw), snr_neg);
            }
        }
    }
}

// Thread-per-profile GLRT score over separate (e_row, v_row) buffers in shared
// memory, overwritten in place with prefix sums P_c and P_d.
template <uint32_t NW, class WC, class Sink>
__device__ __forceinline__ void score_ev_serial_sink(
    float* e_row,
    float* v_row,
    float fold_scale,
    int nb,
    const WC& s_wc,
    uint32_t nwidths,
    Sink&& sink,
    float eta_floor = loki::detection::detail::kGlrtDefaultEtaFloor) {
    double e_tot = 0.0;
    double v_tot = 0.0;
#pragma unroll 8
    for (int i = 0; i < nb; ++i) {
        e_tot += static_cast<double>(e_row[i] * fold_scale);
        v_tot += static_cast<double>(v_row[i] * fold_scale);
    }
    if (!(v_tot >
          static_cast<double>(loki::detection::detail::kGlrtEpsAbs32))) {
        for (uint32_t iw = 0; iw < nwidths; ++iw) {
            sink(iw, 0.0F);
        }
        return;
    }
    const float mu_hat    = static_cast<float>(e_tot / v_tot);
    const float vtot_f    = static_cast<float>(v_tot);
    const float v_bar     = static_cast<float>(v_tot / static_cast<double>(nb));
    const float sqrt_vtot = static_cast<float>(sqrt(v_tot));
    float running_c       = 0.0F;
    float running_d       = 0.0F;
#pragma unroll 8
    for (int i = 0; i < nb; ++i) {
        const float e_val = e_row[i] * fold_scale;
        const float v_val = v_row[i] * fold_scale;
        running_c += fmaf(-mu_hat, v_val, e_val);
        running_d += v_val - v_bar;
        e_row[i] = running_c;
        v_row[i] = running_d;
    }
    const uint32_t n_entries =
        s_wc.get_has_wide() != 0U ? s_wc.get_ncanon() : nwidths;
    for (uint32_t iw0 = 0; iw0 < n_entries; iw0 += NW) {
        score_prefixed_glrt_serial<NW>(e_row, v_row, running_c, running_d,
                                       vtot_f, v_bar, sqrt_vtot, eta_floor, nb,
                                       s_wc, n_entries, sink, iw0);
    }
}

template <uint32_t NW>
__device__ __forceinline__ void score_ev_serial(
    float* e_row,
    float* v_row,
    float fold_scale,
    int nb,
    const WidthConsts& s_wc,
    uint32_t index_base,
    const FFAFinalScoreArgs& args,
    float eta_floor = loki::detection::detail::kGlrtDefaultEtaFloor) {
    score_ev_serial_sink<NW>(e_row, v_row, fold_scale, nb, s_wc, args.nwidths,
                             EmitSink{args, index_base}, eta_floor);
}

// Warp-per-profile GLRT score (kernel_snr_boxcar_warp): a warp scan in chunks
// of 32, written in place over e_ptr (P_c) and v_ptr (P_d).
template <uint32_t NW, class WC, class Sink, bool kLaneSink = false>
__device__ __forceinline__ void score_ev_warp_sink(
    float* e_ptr,
    float* v_ptr,
    float fold_scale,
    int nb,
    const WC& s_wc,
    uint32_t nwidths,
    Sink&& sink,
    int lane_id,
    float eta_floor = loki::detection::detail::kGlrtDefaultEtaFloor) {
    const int num_chunks =
        (nb + static_cast<int>(kWarpSize) - 1) / static_cast<int>(kWarpSize);
    double e_tot_lane = 0.0;
    double v_tot_lane = 0.0;
    for (int idx = lane_id; idx < nb; idx += static_cast<int>(kWarpSize)) {
        e_tot_lane += static_cast<double>(e_ptr[idx] * fold_scale);
        v_tot_lane += static_cast<double>(v_ptr[idx] * fold_scale);
    }
    const double e_tot = warp_allreduce_sum_f64(e_tot_lane);
    const double v_tot = warp_allreduce_sum_f64(v_tot_lane);
    if (!(v_tot >
          static_cast<double>(loki::detection::detail::kGlrtEpsAbs32))) {
        if (lane_id == 0) {
            for (uint32_t iw = 0; iw < nwidths; ++iw) {
                sink(iw, 0.0F);
            }
        }
        return;
    }
    const float mu_hat    = static_cast<float>(e_tot / v_tot);
    const float vtot_f    = static_cast<float>(v_tot);
    const float v_bar     = static_cast<float>(v_tot / static_cast<double>(nb));
    const float sqrt_vtot = static_cast<float>(sqrt(v_tot));
    float* s_pc           = e_ptr;
    float* s_pd           = v_ptr;
    float running_c       = 0.0F;
    float running_d       = 0.0F;
    for (int chunk = 0; chunk < num_chunks; ++chunk) {
        const int idx = (chunk * static_cast<int>(kWarpSize)) + lane_id;
        float c_val   = 0.0F;
        float d_val   = 0.0F;
        if (idx < nb) {
            const float e_val = e_ptr[idx] * fold_scale;
            const float v_val = v_ptr[idx] * fold_scale;
            c_val             = fmaf(-mu_hat, v_val, e_val);
            d_val             = v_val - v_bar;
        }
        c_val = warp_inclusive_scan(c_val, lane_id) + running_c;
        d_val = warp_inclusive_scan(d_val, lane_id) + running_d;
        if (idx < nb) {
            s_pc[idx] = c_val;
            s_pd[idx] = d_val;
        }
        running_c =
            __shfl_sync(0xFFFFFFFF, c_val, static_cast<int>(kWarpSize) - 1);
        running_d =
            __shfl_sync(0xFFFFFFFF, d_val, static_cast<int>(kWarpSize) - 1);
    }
    __syncwarp();
    const uint32_t n_entries =
        s_wc.get_has_wide() != 0U ? s_wc.get_ncanon() : nwidths;
    for (uint32_t iw0 = 0; iw0 < n_entries; iw0 += NW) {
        score_profile_glrt_warp</*kSerialFormula=*/false, NW, WC, Sink&,
                                kLaneSink>(
            s_pc, s_pd, running_c, running_d, vtot_f, v_bar, sqrt_vtot,
            eta_floor, nb, s_wc, n_entries, sink, lane_id, iw0);
    }
}

template <uint32_t NW>
__device__ __forceinline__ void
score_ev_warp(float* e_ptr,
              float* v_ptr,
              float fold_scale,
              int nb,
              const WidthConsts& s_wc,
              uint32_t index_base,
              const FFAFinalScoreArgs& args,
              int lane_id,
              float eta_floor = loki::detection::detail::kGlrtDefaultEtaFloor) {
    // EmitSink claims an output slot from any lane.
    score_ev_warp_sink<NW, WidthConsts, EmitSink, /*kLaneSink=*/true>(
        e_ptr, v_ptr, fold_scale, nb, s_wc, args.nwidths,
        EmitSink{args, index_base}, lane_id, eta_floor);
}

// --- Double-boxcar heteroscedastic GLRT device scorers ----------------------
//
// Reuses the exact same two shared-memory rows (e_ptr -> P_c, v_ptr -> P_d)
// in place with 0 bytes of extra shared memory and 3 registers (i*, c1, v1)
// for the per-width anchor. Matches double_boxcar_glrt_anchored_f64.

struct DoubleGlrtDeviceResult {
    float combined{0.0F};
    uint32_t winning_width{1};
    bool double_won{false};
};

struct NullDoubleSink {
    __device__ __forceinline__ void operator()(uint32_t /*iw*/,
                                               float /*snr*/) const {}
};

__device__ __forceinline__ uint32_t double_partner_stride_device(uint32_t nbins,
                                                                 uint32_t w) {
    if (nbins < 256U) {
        return 1U;
    }
    const uint32_t a = w / 4U;
    const uint32_t b = nbins / 64U;
    const uint32_t m = (a < b) ? a : b;
    return (m > 1U) ? m : 1U;
}

__device__ __forceinline__ uint32_t double_partner_count_device(uint32_t arc,
                                                                uint32_t sp) {
    return ((arc - 1U + sp - 1U) / sp) + 1U;
}

__device__ __forceinline__ uint32_t double_partner_offset_device(uint32_t t,
                                                                 uint32_t sp,
                                                                 uint32_t arc) {
    const uint32_t o = t * sp;
    return (o < arc - 1U) ? o : (arc - 1U);
}

__device__ __forceinline__ bool
double_argmax_better(float z_a, int i_a, float z_b, int i_b) {
    if (i_a < 0) {
        return false;
    }
    if (i_b < 0) {
        return true;
    }
    return (z_a > z_b) || (z_a == z_b && i_a < i_b);
}

template <bool kSerialFormula>
__device__ __forceinline__ void glrt_window_cd(const float* pc,
                                               const float* pd,
                                               float tot_c,
                                               float tot_d,
                                               int nb,
                                               int j,
                                               int w,
                                               float& c_w,
                                               float& d_w) {
    const float lo_c = (j > 0) ? pc[j - 1] : 0.0F;
    const float lo_d = (j > 0) ? pd[j - 1] : 0.0F;
    const int idx    = j + w - 1;
    if (idx < nb) {
        c_w = pc[idx] - lo_c;
        d_w = pd[idx] - lo_d;
    } else {
        const int hidx = idx - nb;
        if constexpr (kSerialFormula) {
            c_w = (tot_c - lo_c) + pc[hidx];
            d_w = (tot_d - lo_d) + pd[hidx];
        } else {
            c_w = (tot_c + pc[hidx]) - lo_c;
            d_w = (tot_d + pd[hidx]) - lo_d;
        }
    }
}

__device__ __forceinline__ uint32_t map_double_width_to_iw(
    const uint32_t* widths, uint32_t nwidths, uint32_t best_double_w) {
    for (uint32_t iw = 0; iw < nwidths; ++iw) {
        if (widths[iw] >= best_double_w) {
            return iw;
        }
    }
    return nwidths - 1U;
}

// Thread-per-profile double-boxcar GLRT scorer (nbins <= 64), reusing e_row
// and v_row in place for P_c and P_d (0 extra shared memory).
template <class WC, bool kEmitPerWidth = false, class Sink = NullDoubleSink>
__device__ __forceinline__ DoubleGlrtDeviceResult score_ev_double_glrt_serial(
    float* e_row,
    float* v_row,
    float fold_scale,
    int nb,
    const WC& s_wc,
    const uint32_t* widths,
    uint32_t nwidths,
    float double_c2,
    float eta_floor = loki::detection::detail::kGlrtDefaultEtaFloor,
    float threshold = 0.0F,
    Sink&& sink     = NullDoubleSink{}) {
    constexpr float kInvalidLo = cuda::std::numeric_limits<float>::lowest();
    constexpr float kInvalidHi = cuda::std::numeric_limits<float>::max();
    const uint32_t default_w   = widths[0];
    if constexpr (!kEmitPerWidth) {
        (void)threshold;
        (void)sink;
    }

    double e_tot = 0.0;
    double v_tot = 0.0;
#pragma unroll 8
    for (int i = 0; i < nb; ++i) {
        e_tot += static_cast<double>(e_row[i] * fold_scale);
        v_tot += static_cast<double>(v_row[i] * fold_scale);
    }
    if (!(v_tot >
          static_cast<double>(loki::detection::detail::kGlrtEpsAbs32))) {
        if constexpr (kEmitPerWidth) {
            if (0.0F >= threshold) {
                for (uint32_t iw = 0; iw < nwidths; ++iw) {
                    sink(iw, 0.0F);
                }
            }
        }
        return {0.0F, default_w, false};
    }

    const float mu_hat    = static_cast<float>(e_tot / v_tot);
    const float vtot_f    = static_cast<float>(v_tot);
    const float v_bar     = static_cast<float>(v_tot / static_cast<double>(nb));
    const float sqrt_vtot = static_cast<float>(sqrt(v_tot));
    const float nb_f      = static_cast<float>(nb);
    const float floor_base =
        fmaxf(loki::detection::detail::kGlrtEpsAbs32,
              loki::detection::detail::kGlrtEpsRel32 * vtot_f);
    const float eta_vbar = eta_floor * v_bar;

    float running_c = 0.0F;
    float running_d = 0.0F;
#pragma unroll 8
    for (int i = 0; i < nb; ++i) {
        const float e_val = e_row[i] * fold_scale;
        const float v_val = v_row[i] * fold_scale;
        running_c += fmaf(-mu_hat, v_val, e_val);
        running_d += v_val - v_bar;
        e_row[i] = running_c;
        v_row[i] = running_d;
    }
    const float tot_c     = running_c;
    const float tot_d     = running_d;
    const uint32_t ncanon = s_wc.get_ncanon();
    const int half        = nb / 2;

    float best_z1          = kInvalidLo;
    uint32_t w_best1       = default_w;
    int best_iw            = 0; // exact ties: first configured width
    bool has_z1            = false;
    float best_s2          = 0.0F;
    uint32_t best_double_w = default_w;

    [[maybe_unused]] uint64_t pass_mask = 0ULL;
    [[maybe_unused]] float single_snr[kEmitPerWidth ? kMaxWidths : 1];

    for (uint32_t ic = 0; ic < ncanon; ++ic) {
        const int k        = s_wc.w[ic];
        const int pos_iw   = s_wc.pos_iw[ic];
        const int neg_iw   = s_wc.neg_iw[ic];
        const float fk     = static_cast<float>(k);
        const float fnk    = nb_f - fk;
        const float fl_w   = fmaxf(floor_base, fk * eta_vbar);
        const float fl_off = fmaxf(floor_base, fnk * eta_vbar);

        float max_z    = kInvalidLo;
        float min_z    = kInvalidHi;
        int best_i     = -1;
        float c1       = 0.0F;
        float v1       = 0.0F;
        bool valid_any = false;

        for (int j = 0; j < nb; ++j) {
            float c_w;
            float d_w;
            glrt_window_cd<true>(e_row, v_row, tot_c, tot_d, nb, j, k, c_w,
                                 d_w);
            const float v_w   = fmaf(fk, v_bar, d_w);
            const float v_off = fmaf(fnk, v_bar, -d_w);
            if (v_w > fl_w && v_off > fl_off) {
                const float z = (c_w * sqrt_vtot) * rsqrtf(v_w * v_off);
                if (!valid_any || z > max_z) {
                    max_z  = z;
                    best_i = j;
                    c1     = c_w;
                    v1     = v_w;
                }
                if (neg_iw >= 0 && (!valid_any || z < min_z)) {
                    min_z = z;
                }
                valid_any = true;
            }
        }
        if (!valid_any) {
            if constexpr (kEmitPerWidth) {
                if (0.0F >= threshold) {
                    if (pos_iw >= 0) {
                        pass_mask |= (1ULL << static_cast<uint32_t>(pos_iw));
                        single_snr[pos_iw] = 0.0F;
                    }
                    if (neg_iw >= 0) {
                        pass_mask |= (1ULL << static_cast<uint32_t>(neg_iw));
                        single_snr[neg_iw] = 0.0F;
                    }
                }
            }
            continue;
        }
        if (pos_iw >= 0) {
            if constexpr (kEmitPerWidth) {
                if (max_z >= threshold) {
                    pass_mask |= (1ULL << static_cast<uint32_t>(pos_iw));
                    single_snr[pos_iw] = max_z;
                }
            }
            if (!has_z1 || max_z > best_z1 ||
                (max_z == best_z1 && pos_iw < best_iw)) {
                best_z1 = max_z;
                w_best1 = static_cast<uint32_t>(k);
                best_iw = pos_iw;
                has_z1  = true;
            }
            if ((2 * k) <= half && v1 > fl_w) {
                const uint32_t sp = double_partner_stride_device(
                    static_cast<uint32_t>(nb), static_cast<uint32_t>(k));
                const int arc = nb - (2 * k) + 1;
                const float fl_0 =
                    fmaxf(floor_base, (nb_f - (2.0F * fk)) * eta_vbar);
                const float c1_term = (c1 * c1) / v1;
                const uint32_t npart =
                    double_partner_count_device(static_cast<uint32_t>(arc), sp);
                for (uint32_t t = 0; t < npart; ++t) {
                    const int offs =
                        static_cast<int>(double_partner_offset_device(
                            t, sp, static_cast<uint32_t>(arc)));
                    int j = best_i + k + offs;
                    if (j >= nb) {
                        j -= nb;
                    }
                    if (j >= nb) {
                        j -= nb;
                    }
                    float c2_sum;
                    float d2;
                    glrt_window_cd<true>(e_row, v_row, tot_c, tot_d, nb, j, k,
                                         c2_sum, d2);
                    const float v2 = fmaf(fk, v_bar, d2);
                    const float v0 = (vtot_f - v1) - v2;
                    if (v2 > fl_w && v0 > fl_0) {
                        const float csum = c1 + c2_sum;
                        if (fmaf(c1, v0, csum * v1) > 0.0F &&
                            fmaf(c2_sum, v0, csum * v2) > 0.0F) {
                            const float s2 = c1_term +
                                             ((c2_sum * c2_sum) / v2) +
                                             ((csum * csum) / v0);
                            if (s2 > best_s2) {
                                best_s2       = s2;
                                best_double_w = static_cast<uint32_t>(2 * k);
                            }
                        }
                    }
                }
            }
        }
        if (neg_iw >= 0) {
            const float z_neg = -min_z;
            if constexpr (kEmitPerWidth) {
                if (z_neg >= threshold) {
                    pass_mask |= (1ULL << static_cast<uint32_t>(neg_iw));
                    single_snr[neg_iw] = z_neg;
                }
            }
            if (!has_z1 || z_neg > best_z1 ||
                (z_neg == best_z1 && neg_iw < best_iw)) {
                best_z1 = z_neg;
                w_best1 = static_cast<uint32_t>(nb - k);
                best_iw = neg_iw;
                has_z1  = true;
            }
        }
    }

    const float z1_pos = fmaxf(0.0F, has_z1 ? best_z1 : 0.0F);
    const float d2_pen = best_s2 - double_c2;
    DoubleGlrtDeviceResult res{};
    if (d2_pen > (z1_pos * z1_pos)) {
        res.combined      = sqrtf(d2_pen);
        res.winning_width = best_double_w;
        res.double_won    = true;
    } else {
        res.combined      = z1_pos;
        res.winning_width = w_best1;
        res.double_won    = false;
    }

    if constexpr (kEmitPerWidth) {
        if (res.double_won && res.combined >= threshold) {
            const uint32_t iw_map =
                map_double_width_to_iw(widths, nwidths, best_double_w);
            pass_mask &= ~(1ULL << iw_map);
            sink(iw_map, res.combined);
        }
        while (pass_mask != 0ULL) {
            const uint32_t iw = static_cast<uint32_t>(
                __ffsll(static_cast<long long>(pass_mask)) - 1);
            pass_mask &= (pass_mask - 1ULL);
            sink(iw, single_snr[iw]);
        }
    }
    return res;
}

// Warp-per-profile double-boxcar GLRT scorer, reusing e_ptr and v_ptr in place
// for P_c and P_d (0 extra shared memory) and 3 anchor registers (i*, c1, v1).
// Returns the valid DoubleGlrtDeviceResult on lane 0 (and emits per-width hits
// from lane 0 when kEmitPerWidth is true).
template <class WC, bool kEmitPerWidth = false, class Sink = NullDoubleSink>
__device__ __forceinline__ DoubleGlrtDeviceResult score_ev_double_glrt_warp(
    float* e_ptr,
    float* v_ptr,
    float fold_scale,
    int nb,
    const WC& s_wc,
    const uint32_t* widths,
    uint32_t nwidths,
    float double_c2,
    int lane_id,
    float eta_floor = loki::detection::detail::kGlrtDefaultEtaFloor,
    float threshold = 0.0F,
    Sink&& sink     = NullDoubleSink{}) {
    constexpr float kInvalidLo = cuda::std::numeric_limits<float>::lowest();
    constexpr float kInvalidHi = cuda::std::numeric_limits<float>::max();
    const uint32_t default_w   = widths[0];
    if constexpr (!kEmitPerWidth) {
        (void)threshold;
        (void)sink;
    }

    double e_tot_lane = 0.0;
    double v_tot_lane = 0.0;
    for (int idx = lane_id; idx < nb; idx += static_cast<int>(kWarpSize)) {
        e_tot_lane += static_cast<double>(e_ptr[idx] * fold_scale);
        v_tot_lane += static_cast<double>(v_ptr[idx] * fold_scale);
    }
    const double e_tot = warp_allreduce_sum_f64(e_tot_lane);
    const double v_tot = warp_allreduce_sum_f64(v_tot_lane);
    if (!(v_tot >
          static_cast<double>(loki::detection::detail::kGlrtEpsAbs32))) {
        if constexpr (kEmitPerWidth) {
            if (lane_id == 0 && 0.0F >= threshold) {
                for (uint32_t iw = 0; iw < nwidths; ++iw) {
                    sink(iw, 0.0F);
                }
            }
        }
        return {0.0F, default_w, false};
    }

    const float mu_hat    = static_cast<float>(e_tot / v_tot);
    const float vtot_f    = static_cast<float>(v_tot);
    const float v_bar     = static_cast<float>(v_tot / static_cast<double>(nb));
    const float sqrt_vtot = static_cast<float>(sqrt(v_tot));
    const float nb_f      = static_cast<float>(nb);
    const float floor_base =
        fmaxf(loki::detection::detail::kGlrtEpsAbs32,
              loki::detection::detail::kGlrtEpsRel32 * vtot_f);
    const float eta_vbar = eta_floor * v_bar;

    float* s_pc     = e_ptr;
    float* s_pd     = v_ptr;
    float running_c = 0.0F;
    float running_d = 0.0F;
    const int num_chunks =
        (nb + static_cast<int>(kWarpSize) - 1) / static_cast<int>(kWarpSize);
    for (int chunk = 0; chunk < num_chunks; ++chunk) {
        const int idx = (chunk * static_cast<int>(kWarpSize)) + lane_id;
        float c_val   = 0.0F;
        float d_val   = 0.0F;
        if (idx < nb) {
            const float e_val = e_ptr[idx] * fold_scale;
            const float v_val = v_ptr[idx] * fold_scale;
            c_val             = fmaf(-mu_hat, v_val, e_val);
            d_val             = v_val - v_bar;
        }
        c_val = warp_inclusive_scan(c_val, lane_id) + running_c;
        d_val = warp_inclusive_scan(d_val, lane_id) + running_d;
        if (idx < nb) {
            s_pc[idx] = c_val;
            s_pd[idx] = d_val;
        }
        running_c =
            __shfl_sync(0xFFFFFFFFU, c_val, static_cast<int>(kWarpSize) - 1);
        running_d =
            __shfl_sync(0xFFFFFFFFU, d_val, static_cast<int>(kWarpSize) - 1);
    }
    __syncwarp();

    const float tot_c     = running_c;
    const float tot_d     = running_d;
    const uint32_t ncanon = s_wc.get_ncanon();
    const int half        = nb / 2;

    float best_z1          = kInvalidLo;
    uint32_t w_best1       = default_w;
    int best_iw            = 0; // exact ties: first configured width
    bool has_z1            = false;
    float best_s2          = 0.0F;
    uint32_t best_double_w = default_w;

    [[maybe_unused]] uint64_t pass_mask = 0ULL;
    [[maybe_unused]] float single_snr[kEmitPerWidth ? kMaxWidths : 1];

    for (uint32_t ic = 0; ic < ncanon; ++ic) {
        const int k        = s_wc.w[ic];
        const int pos_iw   = s_wc.pos_iw[ic];
        const int neg_iw   = s_wc.neg_iw[ic];
        const float fk     = static_cast<float>(k);
        const float fnk    = nb_f - fk;
        const float fl_w   = fmaxf(floor_base, fk * eta_vbar);
        const float fl_off = fmaxf(floor_base, fnk * eta_vbar);

        float lane_max_z = kInvalidLo;
        float lane_min_z = kInvalidHi;
        int lane_best_i  = -1;
        float lane_c     = 0.0F;
        float lane_v     = 0.0F;

        for (int j = lane_id; j < nb; j += static_cast<int>(kWarpSize)) {
            float c_w;
            float d_w;
            glrt_window_cd<false>(s_pc, s_pd, tot_c, tot_d, nb, j, k, c_w, d_w);
            const float v_w   = fmaf(fk, v_bar, d_w);
            const float v_off = fmaf(fnk, v_bar, -d_w);
            if (v_w > fl_w && v_off > fl_off) {
                const float z = (c_w * sqrt_vtot) * rsqrtf(v_w * v_off);
                if (lane_best_i < 0 || z > lane_max_z) {
                    lane_max_z  = z;
                    lane_best_i = j;
                    lane_c      = c_w;
                    lane_v      = v_w;
                }
                if (neg_iw >= 0) {
                    lane_min_z = fminf(lane_min_z, z);
                }
            }
        }

        if (pos_iw >= 0) {
            float max_z = lane_max_z;
            int best_i  = lane_best_i;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                const float oz = __shfl_xor_sync(0xFFFFFFFFU, max_z, offset);
                const int oi   = __shfl_xor_sync(0xFFFFFFFFU, best_i, offset);
                if (double_argmax_better(oz, oi, max_z, best_i)) {
                    max_z  = oz;
                    best_i = oi;
                }
            }
            if (best_i < 0) {
                if constexpr (kEmitPerWidth) {
                    if (lane_id == 0 && 0.0F >= threshold) {
                        pass_mask |= (1ULL << static_cast<uint32_t>(pos_iw));
                        single_snr[pos_iw] = 0.0F;
                        if (neg_iw >= 0) {
                            pass_mask |=
                                (1ULL << static_cast<uint32_t>(neg_iw));
                            single_snr[neg_iw] = 0.0F;
                        }
                    }
                }
                continue;
            }
            const int win_lane = best_i & 31;
            const float c1     = __shfl_sync(0xFFFFFFFFU, lane_c, win_lane);
            const float v1     = __shfl_sync(0xFFFFFFFFU, lane_v, win_lane);

            if (lane_id == 0) {
                if constexpr (kEmitPerWidth) {
                    if (max_z >= threshold) {
                        pass_mask |= (1ULL << static_cast<uint32_t>(pos_iw));
                        single_snr[pos_iw] = max_z;
                    }
                }
                if (!has_z1 || max_z > best_z1 ||
                    (max_z == best_z1 && pos_iw < best_iw)) {
                    best_z1 = max_z;
                    w_best1 = static_cast<uint32_t>(k);
                    best_iw = pos_iw;
                    has_z1  = true;
                }
            }
            if ((2 * k) <= half && v1 > fl_w) {
                const uint32_t sp = double_partner_stride_device(
                    static_cast<uint32_t>(nb), static_cast<uint32_t>(k));
                const int arc = nb - (2 * k) + 1;
                const float fl_0 =
                    fmaxf(floor_base, (nb_f - (2.0F * fk)) * eta_vbar);
                const float c1_term = (c1 * c1) / v1;
                const uint32_t npart =
                    double_partner_count_device(static_cast<uint32_t>(arc), sp);
                float lane_best_s2 = 0.0F;
                for (uint32_t t = static_cast<uint32_t>(lane_id); t < npart;
                     t += kWarpSize) {
                    const int offs =
                        static_cast<int>(double_partner_offset_device(
                            t, sp, static_cast<uint32_t>(arc)));
                    int j = best_i + k + offs;
                    if (j >= nb) {
                        j -= nb;
                    }
                    if (j >= nb) {
                        j -= nb;
                    }
                    float c2_sum;
                    float d2;
                    glrt_window_cd<false>(s_pc, s_pd, tot_c, tot_d, nb, j, k,
                                          c2_sum, d2);
                    const float v2 = fmaf(fk, v_bar, d2);
                    const float v0 = (vtot_f - v1) - v2;
                    if (v2 > fl_w && v0 > fl_0) {
                        const float csum = c1 + c2_sum;
                        if (fmaf(c1, v0, csum * v1) > 0.0F &&
                            fmaf(c2_sum, v0, csum * v2) > 0.0F) {
                            const float s2 = c1_term +
                                             ((c2_sum * c2_sum) / v2) +
                                             ((csum * csum) / v0);
                            lane_best_s2   = fmaxf(lane_best_s2, s2);
                        }
                    }
                }
                const float w_s2 = warp_reduce_max(lane_best_s2);
                if (lane_id == 0 && w_s2 > best_s2) {
                    best_s2       = w_s2;
                    best_double_w = static_cast<uint32_t>(2 * k);
                }
            }
            if (neg_iw >= 0) {
                const float min_z = warp_reduce_min(lane_min_z);
                if (lane_id == 0) {
                    const float z_neg = -min_z;
                    if constexpr (kEmitPerWidth) {
                        if (z_neg >= threshold) {
                            pass_mask |=
                                (1ULL << static_cast<uint32_t>(neg_iw));
                            single_snr[neg_iw] = z_neg;
                        }
                    }
                    if (!has_z1 || z_neg > best_z1 ||
                        (z_neg == best_z1 && neg_iw < best_iw)) {
                        best_z1 = z_neg;
                        w_best1 = static_cast<uint32_t>(nb - k);
                        best_iw = neg_iw;
                        has_z1  = true;
                    }
                }
            }
        } else if (neg_iw >= 0) {
            const bool valid_any =
                (__any_sync(0xFFFFFFFFU, lane_best_i >= 0) != 0);
            if (!valid_any) {
                if constexpr (kEmitPerWidth) {
                    if (lane_id == 0 && 0.0F >= threshold) {
                        pass_mask |= (1ULL << static_cast<uint32_t>(neg_iw));
                        single_snr[neg_iw] = 0.0F;
                    }
                }
                continue;
            }
            const float min_z = warp_reduce_min(lane_min_z);
            if (lane_id == 0) {
                const float z_neg = -min_z;
                if constexpr (kEmitPerWidth) {
                    if (z_neg >= threshold) {
                        pass_mask |= (1ULL << static_cast<uint32_t>(neg_iw));
                        single_snr[neg_iw] = z_neg;
                    }
                }
                if (!has_z1 || z_neg > best_z1 ||
                    (z_neg == best_z1 && neg_iw < best_iw)) {
                    best_z1 = z_neg;
                    w_best1 = static_cast<uint32_t>(nb - k);
                    best_iw = neg_iw;
                    has_z1  = true;
                }
            }
        }
    }

    DoubleGlrtDeviceResult res{};
    if (lane_id == 0) {
        const float z1_pos = fmaxf(0.0F, has_z1 ? best_z1 : 0.0F);
        const float d2_pen = best_s2 - double_c2;
        if (d2_pen > (z1_pos * z1_pos)) {
            res.combined      = sqrtf(d2_pen);
            res.winning_width = best_double_w;
            res.double_won    = true;
        } else {
            res.combined      = z1_pos;
            res.winning_width = w_best1;
            res.double_won    = false;
        }
        if constexpr (kEmitPerWidth) {
            if (res.double_won && res.combined >= threshold) {
                const uint32_t iw_map =
                    map_double_width_to_iw(widths, nwidths, best_double_w);
                pass_mask &= ~(1ULL << iw_map);
                sink(iw_map, res.combined);
            }
            while (pass_mask != 0ULL) {
                const uint32_t iw = static_cast<uint32_t>(
                    __ffsll(static_cast<long long>(pass_mask)) - 1);
                pass_mask &= (pass_mask - 1ULL);
                sink(iw, single_snr[iw]);
            }
        }
    }
    return res;
}

__device__ __forceinline__ void score_ev_double_glrt_serial_ffa(
    float* e_row,
    float* v_row,
    float fold_scale,
    int nb,
    const WidthConsts& s_wc,
    uint32_t index_base,
    const FFAFinalScoreArgs& args,
    float eta_floor = loki::detection::detail::kGlrtDefaultEtaFloor) {
    (void)score_ev_double_glrt_serial<WidthConsts, /*kEmitPerWidth=*/true,
                                      EmitSink>(
        e_row, v_row, fold_scale, nb, s_wc, args.widths, args.nwidths,
        args.double_c2, eta_floor, args.threshold, EmitSink{args, index_base});
}

__device__ __forceinline__ void score_ev_double_glrt_warp_ffa(
    float* e_ptr,
    float* v_ptr,
    float fold_scale,
    int nb,
    const WidthConsts& s_wc,
    uint32_t index_base,
    const FFAFinalScoreArgs& args,
    int lane_id,
    float eta_floor = loki::detection::detail::kGlrtDefaultEtaFloor) {
    (void)score_ev_double_glrt_warp<WidthConsts, /*kEmitPerWidth=*/true,
                                    EmitSink>(
        e_ptr, v_ptr, fold_scale, nb, s_wc, args.widths, args.nwidths,
        args.double_c2, lane_id, eta_floor, args.threshold,
        EmitSink{args, index_base});
}

// --- Fourier-domain merges (frequency sweep path) ---------------------------

struct Phasor {
    float c;
    float s;
};

/**
 * exp(-2 pi i k shift / nbins) in FP32, accurate for any argument and any
 * nbins (<= 3.3e-7 measured, nbins 50..1024). k * shift is split exactly
 * into t_hi + t_lo (fmaf); t_hi is reduced by a whole number of cycles,
 * which is exact (the remainder is a multiple of ulp(t_hi) and at most about
 * nbins); the remaining fraction of a cycle goes to sincospif, which is
 * accurate for any argument. Reducing t_hi * inv_nbins instead is exact only
 * for a power-of-two nbins (2.4e-4 at nbins 1000); for a power of two both
 * give the same bits, since scaling by inv_nbins then commutes with rounding.
 * This needs no FP64 phase and avoids the large-argument error of __sincosf.
 * @p inv_nbins is 1 / nbins in float.
 */
__device__ __forceinline__ Phasor fourier_phasor(uint32_t k,
                                                 float shift,
                                                 float nbins,
                                                 float inv_nbins) {
    const auto kf    = static_cast<float>(k);
    const float t_hi = kf * shift;
    const float t_lo = fmaf(kf, shift, -t_hi);
    const float r    = fmaf(-nbins, rintf(t_hi * inv_nbins), t_hi);
    const float frac = (r + t_lo) * inv_nbins;
    Phasor ph;
    sincospif(-2.0F * frac, &ph.s, &ph.c);
    return ph;
}

__device__ __forceinline__ Phasor phasor_mul(const Phasor& a, const Phasor& b) {
    return {fmaf(a.c, b.c, -a.s * b.s), fmaf(a.c, b.s, a.s * b.c)};
}

struct TailHeadF {
    uint32_t i_tail;
    float shift_tail;
    uint32_t i_head;
    float shift_head;
};

// kernel_ffa_complex_iter: both halves are phase shifted.
struct AccelParentsC {
    static constexpr bool kTailShift = true;
    coord::FFACoordDPtrs c;
    __device__ __forceinline__ TailHeadF get(uint32_t icoord) const {
        return {.i_tail     = c.i_tail[icoord],
                .shift_tail = c.shift_tail[icoord],
                .i_head     = c.i_head[icoord],
                .shift_head = c.shift_head[icoord]};
    }
};

// Fourier counterpart of AccelParentsComputed.
struct AccelParentsCComputed {
    static constexpr bool kTailShift = true;
    FFAAccelResolveLevel lvl;
    __device__ __forceinline__ TailHeadF get(uint32_t icoord) const {
        const AccelCoord c = resolve_accel_coord(lvl, icoord);
        return {.i_tail     = c.i_tail,
                .shift_tail = c.shift_tail,
                .i_head     = c.i_head,
                .shift_head = c.shift_head};
    }
};

// kernel_ffa_complex_freq_iter: one parent, the tail unshifted.
struct FreqParentsC {
    static constexpr bool kTailShift = false;
    coord::FFACoordFreqDPtrs c;
    __device__ __forceinline__ TailHeadF get(uint32_t icoord) const {
        const uint32_t idx = c.idx[icoord];
        return {.i_tail     = idx,
                .shift_tail = 0.0F,
                .i_head     = idx,
                .shift_head = c.shift[icoord]};
    }
};

// tail * pt + head * ph (tail unrotated when !kTailShift), with the
// complex products formed as in kernel_ffa_complex_iter.
template <bool kTailShift>
__device__ __forceinline__ ComplexTypeCUDA merge_c(const ComplexTypeCUDA& tail,
                                                   const ComplexTypeCUDA& head,
                                                   const Phasor& pt,
                                                   const Phasor& ph) {
    const float real_head = fmaf(head.real(), ph.c, -head.imag() * ph.s);
    const float imag_head = fmaf(head.real(), ph.s, head.imag() * ph.c);
    if constexpr (kTailShift) {
        const float real_tail = fmaf(tail.real(), pt.c, -tail.imag() * pt.s);
        const float imag_tail = fmaf(tail.real(), pt.s, tail.imag() * pt.c);
        return {real_tail + real_head, imag_tail + imag_head};
    } else {
        return {tail.real() + real_head, tail.imag() + imag_head};
    }
}

/// First-pass constants for rows that the scorer multiplies by @p scale.
inline GateParams gate_params(const FFAFinalScoreArgs& args,
                              float scale,
                              uint32_t nbins,
                              float eta_floor) {
    // The bound needs a positive threshold; near zero it rejects nothing.
    return {
        .on = args.first_pass && args.threshold >= 1.0F && args.wmax < nbins,
        .threshold = static_cast<float>(static_cast<double>(args.threshold) /
                                        std::sqrt(static_cast<double>(scale))),
        .eta       = eta_floor,
        .wmax      = args.wmax > 0 ? args.wmax : nbins - 1U};
}

} // namespace loki::core::detail
