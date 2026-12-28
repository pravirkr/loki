#include "loki/io/preprocess.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda_runtime.h>
#include <fmt/format.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/reverse_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/reduce.h>
#include <thrust/reverse.h>
#include <thrust/scan.h>
#include <thrust/sort.h>

#include "loki/common/types.hpp"

#include "lib/cuda/cuda_utils.cuh"
#include "lib/cuda/fft_long_cuda.cuh"
#include "lib/cuda/search_series_cuda.cuh"
#include "lib/cuda/types_cuda.cuh"
#include "lib/detail/keyed_rng.hpp"
#include "lib/io/lowpass_scan.hpp"
#include "lib/io/preprocess_engine.hpp"
#include "lib/io/preprocess_robust.hpp"

namespace loki::io::detail {

namespace {

// One CUDA block per statistics block (or running-median window).
constexpr int kThreads  = 128;
constexpr double kSqrt2 = 1.4142135623730951;
// Values staged in shared memory per row; longer rows use global scratch.
constexpr SizeType kSmemCap = 4096;

/// Order-preserving key of a float; -0 and +0 map to the same key, so the
/// selected value of a zero is +0.
__device__ __forceinline__ uint32_t float_key(float v) {
    uint32_t u = __float_as_uint(v);
    u          = u == 0x80000000U ? 0U : u;
    return (u & 0x80000000U) != 0U ? ~u : (u | 0x80000000U);
}

__device__ __forceinline__ float key_float(uint32_t k) {
    const uint32_t u = (k & 0x80000000U) != 0U ? (k & 0x7FFFFFFFU) : ~k;
    return __uint_as_float(u);
}

struct GridDev {
    SizeType n;
    SizeType block;
    SizeType nblocks;

    __device__ SizeType begin(SizeType b) const { return b * block; }
    __device__ SizeType end(SizeType b) const {
        return b + 1 == nblocks ? n : (b + 1) * block;
    }
    __device__ double center(SizeType b) const {
        return static_cast<double>(begin(b)) +
               (0.5 * static_cast<double>(end(b) - begin(b) - 1));
    }
};

GridDev to_dev(const BlockGrid& g) {
    return {.n = g.n, .block = g.block, .nblocks = g.nblocks};
}

/**
 * @brief interpolate_block() value of sample @p j of block @p b.
 *
 * Same IEEE double operations as the host build: a reciprocal of the centre
 * distance, a slope, then one fused multiply-add.
 */
__device__ float
interp(const GridDev& g, const float* __restrict__ v, SizeType b, SizeType j) {
    const SizeType i0 = g.begin(b);
    const double cb   = g.center(b);
    const auto j_mid  = static_cast<SizeType>(ceil(cb)) - i0;
    const auto j_hi   = static_cast<SizeType>(floor(cb)) + 1 - i0;
    const auto lerp   = [&](SizeType lo, SizeType hi) {
        const double cl    = g.center(lo);
        const double dc    = __dsub_rn(g.center(hi), cl);
        const auto vl      = static_cast<double>(v[lo]);
        const double dv    = __dsub_rn(static_cast<double>(v[hi]), vl);
        const double slope = __dmul_rn(dv, __ddiv_rn(1.0, dc));
        const double t     = __dsub_rn(static_cast<double>(i0 + j), cl);
        return __double2float_rn(__fma_rn(t, slope, vl));
    };
    if (j < j_mid) {
        return b > 0 ? lerp(b - 1, b) : v[b];
    }
    if (j < j_hi) {
        return v[b];
    }
    return b + 1 < g.nblocks ? lerp(b, b + 1) : v[b];
}

struct SelectShared {
    uint32_t hist[256];
    uint32_t digit;
    uint32_t below;
    uint32_t lt;
    uint32_t max_lt;
};

/// Key of the rank-@p r value (0-based) of a[0, m): radix select, 8 bits
/// per pass, over the whole block.
__device__ uint32_t select_key(const float* a,
                               uint32_t m,
                               uint32_t r,
                               SelectShared& s) {
    const auto tid  = static_cast<uint32_t>(threadIdx.x);
    uint32_t prefix = 0;
    uint32_t pmask  = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (uint32_t i = tid; i < 256; i += kThreads) {
            s.hist[i] = 0;
        }
        __syncthreads();
        for (uint32_t i = tid; i < m; i += kThreads) {
            const uint32_t k = float_key(a[i]);
            if ((k & pmask) == prefix) {
                atomicAdd(&s.hist[(k >> shift) & 0xFFU], 1U);
            }
        }
        __syncthreads();
        if (tid < 32) {
            // Lane L owns digits 8L..8L+7.
            uint32_t c[8];
            uint32_t sum = 0;
            for (uint32_t q = 0; q < 8; ++q) {
                c[q] = s.hist[(8 * tid) + q];
                sum += c[q];
            }
            uint32_t incl = sum;
            for (uint32_t off = 1; off < 32; off <<= 1U) {
                const uint32_t t = __shfl_up_sync(0xFFFFFFFFU, incl, off);
                incl += tid >= off ? t : 0;
            }
            const uint32_t excl = incl - sum;
            if (excl <= r && r < incl) {
                uint32_t cum = excl;
                for (uint32_t q = 0; q < 8; ++q) {
                    if (cum + c[q] > r) {
                        s.digit = (8 * tid) + q;
                        s.below = cum;
                        break;
                    }
                    cum += c[q];
                }
            }
        }
        __syncthreads();
        prefix |= s.digit << static_cast<uint32_t>(shift);
        pmask |= 0xFFU << static_cast<uint32_t>(shift);
        r -= s.below;
        __syncthreads();
    }
    return prefix;
}

/// median_inplace() of a[0, m), m >= 1, as a double.
__device__ double block_median(const float* a, uint32_t m, SelectShared& s) {
    const uint32_t h   = m / 2;
    const uint32_t khi = select_key(a, m, h, s);
    const float hi     = key_float(khi);
    if (m % 2 == 1) {
        return static_cast<double>(hi);
    }
    // Rank h - 1 is h's value unless exactly h values are smaller.
    if (threadIdx.x == 0) {
        s.lt     = 0;
        s.max_lt = 0;
    }
    __syncthreads();
    uint32_t lt     = 0;
    uint32_t max_lt = 0;
    for (auto i = static_cast<uint32_t>(threadIdx.x); i < m; i += kThreads) {
        const uint32_t k = float_key(a[i]);
        if (k < khi) {
            ++lt;
            max_lt = max(max_lt, k);
        }
    }
    if (lt > 0) {
        atomicAdd(&s.lt, lt);
        atomicMax(&s.max_lt, max_lt);
    }
    __syncthreads();
    const float lo = s.lt < h ? hi : key_float(s.max_lt);
    __syncthreads();
    return 0.5 * (static_cast<double>(lo) + static_cast<double>(hi));
}

using BlockScan = cub::BlockScan<uint32_t, kThreads>;

/// Copies the valid values of a row into @p out in index order; returns
/// their count. @p load(j) gives (valid, value) for j in [0, len).
template <class Load>
__device__ uint32_t
compact(Load load, SizeType len, float* out, BlockScan::TempStorage& scan) {
    uint32_t base = 0;
    for (SizeType t0 = 0; t0 < len; t0 += kThreads) {
        const SizeType j = t0 + threadIdx.x;
        bool ok          = false;
        float v          = 0.0F;
        if (j < len) {
            load(j, ok, v);
        }
        uint32_t pos   = 0;
        uint32_t total = 0;
        BlockScan(scan).ExclusiveSum(ok ? 1U : 0U, pos, total);
        if (ok) {
            out[base + pos] = v;
        }
        base += total;
        __syncthreads();
    }
    return base;
}

/// min_valid() on a time-domain grid, whose blocks hold at least 16 samples:
/// the floor min(block, 3) is always 3.
__device__ SizeType min_valid_dev(double min_good, SizeType len) {
    const auto need =
        static_cast<SizeType>(ceil(min_good * static_cast<double>(len)));
    return max(need, SizeType{3});
}

/// Row buffers of one CUDA block: shared memory, or a slice of global
/// scratch when the row is longer than kSmemCap.
__device__ float*
row_buffer(float* smem, float* scratch, SizeType row_cap, int which) {
    if (scratch == nullptr) {
        return smem + (static_cast<SizeType>(which) * row_cap);
    }
    return scratch +
           ((static_cast<SizeType>(blockIdx.x) * 2 + which) * row_cap);
}

__global__ void kernel_add_dither(float* __restrict__ x,
                                  SizeType n,
                                  float sq,
                                  std::uint64_t key) {
    for (SizeType i = (blockIdx.x * SizeType{blockDim.x}) + threadIdx.x; i < n;
         i += SizeType{gridDim.x} * blockDim.x) {
        x[i] = math::fused_add(x[i], sq, math::keyed_dither(key, i));
    }
}

__global__ void kernel_check_finite(const float* __restrict__ x,
                                    SizeType n,
                                    unsigned int* bad) {
    unsigned int any = 0;
    for (SizeType i = (blockIdx.x * SizeType{blockDim.x}) + threadIdx.x; i < n;
         i += SizeType{gridDim.x} * blockDim.x) {
        any |= (__float_as_uint(x[i]) & 0x7F800000U) == 0x7F800000U ? 1U : 0U;
    }
    if (__syncthreads_or(static_cast<int>(any)) != 0 && threadIdx.x == 0) {
        atomicOr(bad, 1U);
    }
}

/// block_medians(): @p mask may be null (every value valid); @p floor is
/// min(block, 3), the grid's floor of min_valid().
__global__ void kernel_block_medians(const float* __restrict__ x,
                                     const uint8_t* __restrict__ mask,
                                     GridDev g,
                                     double min_good,
                                     SizeType floor,
                                     float* __restrict__ med,
                                     uint8_t* __restrict__ usable,
                                     float* __restrict__ good,
                                     float* scratch,
                                     SizeType row_cap) {
    extern __shared__ float smem[];
    __shared__ SelectShared sel;
    __shared__ BlockScan::TempStorage scan;
    float* a = row_buffer(smem, scratch, row_cap, 0);
    for (SizeType b = blockIdx.x; b < g.nblocks; b += gridDim.x) {
        const SizeType i0  = g.begin(b);
        const SizeType len = g.end(b) - i0;
        const uint32_t cnt = compact(
            [&](SizeType j, bool& ok, float& v) {
                ok = mask == nullptr || mask[i0 + j] != 0U;
                v  = x[i0 + j];
            },
            len, a, scan);
        const auto need =
            static_cast<SizeType>(ceil(min_good * static_cast<double>(len)));
        const bool ok = cnt >= max(need, floor) || (mask == nullptr && cnt > 0);
        const float m =
            ok ? static_cast<float>(block_median(a, cnt, sel)) : 0.0F;
        if (threadIdx.x == 0) {
            good[b] =
                __fdiv_rn(static_cast<float>(cnt), static_cast<float>(len));
            usable[b] = ok ? 1U : 0U;
            med[b]    = m;
        }
        __syncthreads();
    }
}

__global__ void kernel_block_variances(const float* __restrict__ x,
                                       const uint8_t* __restrict__ mask,
                                       GridDev g,
                                       const float* __restrict__ mu,
                                       double min_good,
                                       float* __restrict__ var,
                                       uint8_t* __restrict__ usable,
                                       float* scratch,
                                       SizeType row_cap) {
    extern __shared__ float smem[];
    __shared__ SelectShared sel;
    __shared__ BlockScan::TempStorage scan;
    float* a = row_buffer(smem, scratch, row_cap, 0);
    float* d = row_buffer(smem, scratch, row_cap, 1);
    for (SizeType b = blockIdx.x; b < g.nblocks; b += gridDim.x) {
        const SizeType i0  = g.begin(b);
        const SizeType len = g.end(b) - i0;
        const uint32_t cnt = compact(
            [&](SizeType j, bool& ok, float& v) {
                ok = mask[i0 + j] != 0U;
                v  = __fsub_rn(x[i0 + j], interp(g, mu, b, j));
            },
            len, a, scan);
        if (cnt < min_valid_dev(min_good, len)) {
            if (threadIdx.x == 0) {
                usable[b] = 0U;
                var[b]    = 0.0F;
            }
            __syncthreads();
            continue;
        }
        const double med = block_median(a, cnt, sel);
        for (auto i = static_cast<uint32_t>(threadIdx.x); i < cnt;
             i += kThreads) {
            d[i] = __double2float_rn(
                fabs(__dsub_rn(static_cast<double>(a[i]), med)));
        }
        __syncthreads();
        const double med_d = block_median(d, cnt, sel);
        if (threadIdx.x == 0) {
            const auto nd        = static_cast<double>(cnt);
            const double small_n = nd > 9.0 ? __ddiv_rn(nd, nd - 0.8) : 1.2;
            double sigma = __dmul_rn(__dmul_rn(kMadScale, small_n), med_d);
            if (sigma <= 0.0) {
                // Quantised data: mean absolute deviation / sqrt(2 / pi),
                // summed in index order as on the host.
                double abs_sum = 0.0;
                for (uint32_t i = 0; i < cnt; ++i) {
                    abs_sum = __dadd_rn(
                        abs_sum,
                        fabs(__dsub_rn(static_cast<double>(a[i]), med)));
                }
                constexpr double kSqrtHalfPi = 1.2533141373155001;
                sigma = __dmul_rn(__ddiv_rn(abs_sum, nd), kSqrtHalfPi);
            }
            usable[b] = sigma > 0.0 ? 1U : 0U;
            var[b]    = __double2float_rn(__dmul_rn(sigma, sigma));
        }
        __syncthreads();
    }
}

/// masked_running_median() without the hole filling: @p have marks outputs
/// whose window held a usable entry.
__global__ void kernel_running_median(const float* __restrict__ v,
                                      const uint8_t* __restrict__ usable,
                                      SizeType nb,
                                      SizeType half,
                                      SizeType first,
                                      SizeType last,
                                      float* __restrict__ out,
                                      uint8_t* __restrict__ have,
                                      float* scratch,
                                      SizeType row_cap) {
    extern __shared__ float smem[];
    __shared__ SelectShared sel;
    __shared__ BlockScan::TempStorage scan;
    float* a       = row_buffer(smem, scratch, row_cap, 0);
    const float a0 = v[first];
    const float a1 = v[last];
    const auto fi  = static_cast<std::int64_t>(first);
    const auto la  = static_cast<std::int64_t>(last);
    for (SizeType i = blockIdx.x; i < nb; i += gridDim.x) {
        const auto lo =
            static_cast<std::int64_t>(i) - static_cast<std::int64_t>(half);
        const uint32_t cnt = compact(
            [&](SizeType jj, bool& ok, float& val) {
                const std::int64_t j = lo + static_cast<std::int64_t>(jj);
                std::int64_t m       = j;
                val                  = 0.0F;
                if (j < fi) {
                    m   = (2 * fi) - j;
                    val = m <= la ? __fsub_rn(2.0F * a0, v[m]) : 0.0F;
                } else if (j > la) {
                    m   = (2 * la) - j;
                    val = m >= fi ? __fsub_rn(2.0F * a1, v[m]) : 0.0F;
                } else {
                    val = v[m];
                }
                ok = m >= fi && m <= la && usable[m] != 0U;
            },
            (2 * half) + 1, a, scan);
        const float m =
            cnt > 0 ? static_cast<float>(block_median(a, cnt, sel)) : 0.0F;
        if (threadIdx.x == 0) {
            have[i] = cnt > 0 ? 1U : 0U;
            out[i]  = m;
        }
        __syncthreads();
    }
}

__global__ void kernel_whiten(const float* __restrict__ x,
                              GridDev g,
                              const float* __restrict__ mu,
                              const float* __restrict__ var,
                              float* __restrict__ z,
                              bool exact) {
    for (SizeType b = blockIdx.x; b < g.nblocks; b += gridDim.x) {
        const SizeType i0  = g.begin(b);
        const SizeType len = g.end(b) - i0;
        for (SizeType j = threadIdx.x; j < len; j += kThreads) {
            const float r = __fsub_rn(x[i0 + j], interp(g, mu, b, j));
            const float v = interp(g, var, b, j);
            if (exact) {
                z[i0 + j] = __double2float_rn(
                    __ddiv_rn(static_cast<double>(r),
                              __dsqrt_rn(static_cast<double>(v))));
            } else {
                z[i0 + j] = __fdiv_rn(r, __fsqrt_rn(v));
            }
        }
    }
}

/// flag_sums(): one thread per block in [b_begin, b_end), summing in index
/// order.
__global__ void kernel_flag_sums(const float* __restrict__ z,
                                 const uint8_t* __restrict__ mask,
                                 GridDev g,
                                 SizeType b_begin,
                                 SizeType b_end,
                                 float cl,
                                 SizeType* __restrict__ cnt_out,
                                 double* __restrict__ s1_out,
                                 double* __restrict__ s2_out) {
    const SizeType count = b_end - b_begin;
    for (SizeType idx = (blockIdx.x * SizeType{blockDim.x}) + threadIdx.x;
         idx < count; idx += SizeType{gridDim.x} * blockDim.x) {
        const SizeType b = b_begin + idx;
        SizeType cnt     = 0;
        double s1        = 0.0;
        double s2        = 0.0;
        for (SizeType i = g.begin(b); i < g.end(b); ++i) {
            const float v = z[i];
            if (mask[i] != 0U && (cl == 0.0F || fabsf(v) <= cl)) {
                const auto dv = static_cast<double>(v);
                ++cnt;
                s1 = __dadd_rn(s1, dv);
                s2 = __fma_rn(dv, dv, s2);
            }
        }
        cnt_out[idx] = cnt;
        s1_out[idx]  = s1;
        s2_out[idx]  = s2;
    }
}

__global__ void kernel_mask_blocks(uint8_t* __restrict__ mask,
                                   SizeType n,
                                   SizeType block,
                                   const uint8_t* __restrict__ bad) {
    for (SizeType i = (blockIdx.x * SizeType{blockDim.x}) + threadIdx.x; i < n;
         i += SizeType{gridDim.x} * blockDim.x) {
        if (bad[i / block] != 0U) {
            mask[i] = 0U;
        }
    }
}

__global__ void kernel_output(float* __restrict__ x,
                              float* __restrict__ v_out,
                              const uint8_t* __restrict__ mask,
                              GridDev g,
                              const float* __restrict__ mu,
                              const float* __restrict__ var,
                              float cf,
                              float clip2,
                              bool mult,
                              SizeType* __restrict__ n_clip,
                              SizeType* __restrict__ n_mask) {
    __shared__ unsigned long long s_clip;
    __shared__ unsigned long long s_mask;
    for (SizeType b = blockIdx.x; b < g.nblocks; b += gridDim.x) {
        if (threadIdx.x == 0) {
            s_clip = 0;
            s_mask = 0;
        }
        __syncthreads();
        const SizeType i0     = g.begin(b);
        const SizeType len    = g.end(b) - i0;
        unsigned long long nc = 0;
        unsigned long long nm = 0;
        for (SizeType j = threadIdx.x; j < len; j += kThreads) {
            const SizeType i   = i0 + j;
            const float mub    = interp(g, mu, b, j);
            const float varb   = interp(g, var, b, j);
            const float r      = __fsub_rn(x[i], mub);
            const float gain   = mult ? mub : 1.0F;
            const float cg     = __fmul_rn(cf, gain);
            const float wgt    = __fdiv_rn(cg, varb);
            const bool masked  = mask[i] == 0U;
            const bool clipped = !masked && clip2 > 0.0F &&
                                 __fmul_rn(r, r) > __fmul_rn(clip2, varb);
            nm += masked ? 1 : 0;
            nc += clipped ? 1 : 0;
            const bool keep = !masked && !clipped;
            x[i]            = keep ? __fmul_rn(r, wgt) : 0.0F;
            v_out[i]        = keep ? __fmul_rn(cg, wgt) : 0.0F;
        }
        if (nc > 0) {
            atomicAdd(&s_clip, nc);
        }
        if (nm > 0) {
            atomicAdd(&s_mask, nm);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            n_clip[b] = s_clip;
            n_mask[b] = s_mask;
        }
        __syncthreads();
    }
}

// --- Spectral zap kernels (zap_cpu, zap_spectrum and zap_bands on the
// device). Float steps use explicit IEEE intrinsics (-use_fast_math).

/// Grid-stride index helpers.
__device__ __forceinline__ SizeType gtid() {
    return (static_cast<SizeType>(blockIdx.x) * blockDim.x) + threadIdx.x;
}
__device__ __forceinline__ SizeType gstride() {
    return static_cast<SizeType>(gridDim.x) * blockDim.x;
}

/// data_seed(): FNV-1a of each kZapSeedChunk-sample chunk, one thread per
/// chunk (integer arithmetic: the host's bits).
__global__ void kernel_chunk_hash(const float* __restrict__ x,
                                  SizeType n,
                                  SizeType nchunks,
                                  std::uint64_t* __restrict__ out) {
    for (SizeType c = gtid(); c < nchunks; c += gstride()) {
        std::uint64_t v    = 0xcbf29ce484222325ULL;
        const SizeType end = min(n, (c + 1) * kZapSeedChunk);
        for (SizeType i = c * kZapSeedChunk; i < end; ++i) {
            v = (v ^ __float_as_uint(x[i])) * 0x100000001b3ULL;
        }
        out[c] = v;
    }
}

/// Outliers (|z| > clip) are marked 2 (still valid); every z that is not
/// mask 1 is zeroed, so masked samples and outliers stay out of the
/// spectrum.
__global__ void kernel_zap_prepare(float* __restrict__ z,
                                   uint8_t* __restrict__ mask,
                                   SizeType n,
                                   float clip) {
    for (SizeType i = gtid(); i < n; i += gstride()) {
        const bool outlier = clip > 0.0F && fabsf(z[i]) > clip;
        const uint8_t m    = (mask[i] != 0U && outlier) ? 2U : mask[i];
        mask[i]            = m;
        z[i]               = m == 1U ? z[i] : 0.0F;
    }
}

/// |spec|^2, bin 0 set to zero.
__global__ void kernel_power(const ComplexTypeCUDA* __restrict__ spec,
                             SizeType nf,
                             float* __restrict__ power) {
    for (SizeType k = gtid(); k < nf; k += gstride()) {
        const float re = spec[k].real();
        const float im = spec[k].imag();
        power[k] =
            k == 0 ? 0.0F : __fadd_rn(__fmul_rn(re, re), __fmul_rn(im, im));
    }
}

/// Sets out[k] = 1 for every k in the inclusive ranges (lo, hi pairs).
__global__ void kernel_mark_ranges(const SizeType* __restrict__ ranges,
                                   SizeType nranges,
                                   uint8_t* __restrict__ out) {
    for (SizeType r = blockIdx.x; r < nranges; r += gridDim.x) {
        const SizeType lo = ranges[2 * r];
        const SizeType hi = ranges[(2 * r) + 1];
        for (SizeType k = lo + threadIdx.x; k <= hi; k += blockDim.x) {
            out[k] = 1U;
        }
    }
}

/// valid[k] = (flags[k] == 0), and 0 below @p k_min.
__global__ void kernel_valid_from(const uint8_t* __restrict__ flags,
                                  SizeType nf,
                                  SizeType k_min,
                                  uint8_t* __restrict__ valid) {
    for (SizeType k = gtid(); k < nf; k += gstride()) {
        valid[k] = (k >= k_min && flags[k] == 0U) ? 1U : 0U;
    }
}

/// Local mean power: the interpolated running median over ln 2.
__global__ void kernel_mean_interp(GridDev g,
                                   const float* __restrict__ fmean,
                                   float* __restrict__ mean) {
    constexpr float kLn2 = 0.693147180559945309F;
    for (SizeType b = blockIdx.x; b < g.nblocks; b += gridDim.x) {
        const SizeType i0  = g.begin(b);
        const SizeType len = g.end(b) - i0;
        for (SizeType j = threadIdx.x; j < len; j += blockDim.x) {
            mean[i0 + j] = __fdiv_rn(interp(g, fmean, b, j), kLn2);
        }
    }
}

/// Zap flags (zap_spectrum): bins above the threshold and the birdie
/// windows (phase_kept: only their bins above the local mean). @p flagged
/// gets zap or window.
__global__ void kernel_zap_flags(const float* __restrict__ power,
                                 const float* __restrict__ mean,
                                 const uint8_t* __restrict__ window,
                                 SizeType nf,
                                 bool use_threshold,
                                 double thr,
                                 bool hard,
                                 uint8_t* __restrict__ zap,
                                 uint8_t* __restrict__ flagged) {
    for (SizeType k = gtid(); k < nf; k += gstride()) {
        bool z = false;
        if (k > 0) {
            const float p  = power[k];
            const float mk = mean[k];
            if (use_threshold && mk > 0.0F &&
                static_cast<double>(p) > __dmul_rn(thr, mk)) {
                z = true;
            }
            if (window[k] != 0U && (hard || p > mk)) {
                z = true;
            }
        }
        zap[k]     = z ? 1U : 0U;
        flagged[k] = (z || window[k] != 0U) ? 1U : 0U;
    }
}

/// Counts the entries of @p v equal to @p value (integer atomics: exact).
__global__ void kernel_count_eq(const uint8_t* __restrict__ v,
                                SizeType n,
                                uint8_t value,
                                unsigned long long* __restrict__ count) {
    unsigned long long c = 0;
    for (SizeType i = gtid(); i < n; i += gstride()) {
        c += v[i] == value ? 1ULL : 0ULL;
    }
    for (int off = 16; off > 0; off /= 2) {
        c += __shfl_down_sync(0xffffffffU, c, off);
    }
    if ((threadIdx.x % 32) == 0 && c > 0) {
        atomicAdd(count, c);
    }
}

/// phase_kept: a flagged bin above the local mean keeps its phase and gets
/// the local mean power.
__global__ void kernel_phase_kept(ComplexTypeCUDA* __restrict__ spec,
                                  const float* __restrict__ mean,
                                  const uint8_t* __restrict__ zap,
                                  SizeType nf,
                                  unsigned long long* __restrict__ count) {
    unsigned long long c = 0;
    for (SizeType k = gtid(); k < nf; k += gstride()) {
        if (k == 0 || zap[k] == 0U) {
            continue;
        }
        const float re = spec[k].real();
        const float im = spec[k].imag();
        const auto p   = static_cast<double>(
            __fadd_rn(__fmul_rn(re, re), __fmul_rn(im, im)));
        if (p > mean[k]) {
            const auto f = __double2float_rn(
                __dsqrt_rn(__ddiv_rn(static_cast<double>(mean[k]), p)));
            spec[k] = ComplexTypeCUDA(__fmul_rn(re, f), __fmul_rn(im, f));
            ++c;
        }
    }
    for (int off = 16; off > 0; off /= 2) {
        c += __shfl_down_sync(0xffffffffU, c, off);
    }
    if ((threadIdx.x % 32) == 0 && c > 0) {
        atomicAdd(count, c);
    }
}

/// Zeroes the zapped bins (k >= 1).
__global__ void kernel_zero_zapped(ComplexTypeCUDA* __restrict__ spec,
                                   const uint8_t* __restrict__ zap,
                                   SizeType nf) {
    for (SizeType k = gtid(); k < nf; k += gstride()) {
        if (k > 0 && zap[k] != 0U) {
            spec[k] = ComplexTypeCUDA(0.0F, 0.0F);
        }
    }
}

/// Zeroes the gaps (mask != 1).
__global__ void kernel_zero_gaps(float* __restrict__ z,
                                 const uint8_t* __restrict__ mask,
                                 SizeType n) {
    for (SizeType i = gtid(); i < n; i += gstride()) {
        if (mask[i] != 1U) {
            z[i] = 0.0F;
        }
    }
}

/// Valid samples (mask 1) per gap-retention block of @p block samples.
__global__ void kernel_gap_counts(const uint8_t* __restrict__ mask,
                                  SizeType nd,
                                  SizeType block,
                                  SizeType* __restrict__ counts) {
    for (SizeType j = blockIdx.x; j < nd; j += gridDim.x) {
        unsigned long long c = 0;
        for (SizeType i = (j * block) + threadIdx.x; i < (j + 1) * block;
             i += blockDim.x) {
            c += mask[i] == 1U ? 1ULL : 0ULL;
        }
        for (int off = 16; off > 0; off /= 2) {
            c += __shfl_down_sync(0xffffffffU, c, off);
        }
        __shared__ unsigned long long warp_sums[32];
        if ((threadIdx.x % 32) == 0) {
            warp_sums[threadIdx.x / 32] = c;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned long long t = 0;
            for (unsigned int w = 0; w < (blockDim.x + 31) / 32; ++w) {
                t += warp_sums[w];
            }
            counts[j] = static_cast<SizeType>(t);
        }
        __syncthreads();
    }
}

/// Multiplies mean over each flagged run [lo, hi) by its gain.
__global__ void kernel_scale_runs(float* __restrict__ mean,
                                  const SizeType* __restrict__ runs,
                                  const float* __restrict__ gains,
                                  SizeType nruns) {
    for (SizeType r = blockIdx.x; r < nruns; r += gridDim.x) {
        const SizeType lo = runs[2 * r];
        const SizeType hi = runs[(2 * r) + 1];
        const float g     = gains[r];
        for (SizeType k = lo + threadIdx.x; k < hi; k += blockDim.x) {
            mean[k] = __fmul_rn(mean[k], g);
        }
    }
}

/// Hard fill of the zapped bins: zero, or complex Gaussian noise of the
/// local mean power from a stream keyed on (seed, bin) -- the host's draws.
__global__ void kernel_noise_fill(ComplexTypeCUDA* __restrict__ spec,
                                  const float* __restrict__ mean,
                                  const uint8_t* __restrict__ zap,
                                  SizeType nf,
                                  bool noise,
                                  bool even,
                                  std::uint64_t seed,
                                  const float* __restrict__ lut) {
    for (SizeType k = gtid(); k < nf; k += gstride()) {
        if (k == 0 || zap[k] == 0U) {
            continue;
        }
        const float mk = mean[k];
        if (!noise || mk <= 0.0F) {
            spec[k] = ComplexTypeCUDA(0.0F, 0.0F);
            continue;
        }
        auto rng = math::make_keyed_pcg32(
            seed, kZapNoisePurpose, 0U, static_cast<std::uint32_t>(k), 0U, 0U);
        const bool real_bin = even && k == nf - 1; // Nyquist is real
        const float sd      = __fsqrt_rn(real_bin ? mk : __fdiv_rn(mk, 2.0F));
        const float re      = math::normal_from_lut(rng(), lut, 0.0F, sd);
        const float im      = math::normal_from_lut(rng(), lut, 0.0F, sd);
        spec[k]             = ComplexTypeCUDA(re, real_bin ? 0.0F : im);
    }
}

/// After the zap: x = mu + z sigma for the valid samples (when @p update),
/// and mask 2 back to 1.
__global__ void kernel_zap_restore(float* __restrict__ x,
                                   const float* __restrict__ z,
                                   uint8_t* __restrict__ mask,
                                   GridDev g,
                                   const float* __restrict__ mu,
                                   const float* __restrict__ var,
                                   bool update) {
    for (SizeType b = blockIdx.x; b < g.nblocks; b += gridDim.x) {
        const SizeType i0  = g.begin(b);
        const SizeType len = g.end(b) - i0;
        for (SizeType j = threadIdx.x; j < len; j += kThreads) {
            const SizeType i = i0 + j;
            if (update && mask[i] == 1U) {
                x[i] = __fadd_rn(
                    interp(g, mu, b, j),
                    __fmul_rn(z[i], __fsqrt_rn(interp(g, var, b, j))));
            }
            mask[i] = mask[i] == 0U ? 0U : 1U;
        }
    }
}

/// Zero runs of each chunk of @p chunk samples of @p v: the leading and
/// trailing zeros and the longest run inside (one thread per chunk, in
/// index order; combined on the host).
__global__ void kernel_zero_runs(const float* __restrict__ v,
                                 SizeType n,
                                 SizeType chunk,
                                 SizeType nchunks,
                                 SizeType* __restrict__ lead,
                                 SizeType* __restrict__ trail,
                                 SizeType* __restrict__ best) {
    for (SizeType c = gtid(); c < nchunks; c += gstride()) {
        const SizeType i0  = c * chunk;
        const SizeType end = min(n, i0 + chunk);
        SizeType run       = 0;
        SizeType b         = 0;
        SizeType first     = end - i0; // all zeros unless a nonzero is seen
        for (SizeType i = i0; i < end; ++i) {
            if (v[i] == 0.0F) {
                ++run;
                b = max(b, run);
            } else {
                if (first == end - i0) {
                    first = i - i0;
                }
                run = 0;
            }
        }
        lead[c]  = first;
        trail[c] = run;
        best[c]  = b;
    }
}

/// zap_bands(): whitened power of every bin, -1 where the local mean is not
/// positive (left out).
__global__ void kernel_whiten_power(float* __restrict__ power,
                                    const float* __restrict__ mean,
                                    SizeType nf) {
    for (SizeType k = gtid(); k < nf; k += gstride()) {
        const float mk = mean[k];
        power[k] =
            mk > 0.0F
                ? __double2float_rn(__ddiv_rn(static_cast<double>(power[k]),
                                              static_cast<double>(mk)))
                : -1.0F;
    }
}

/// Per band (one CUDA block each, bins [lo[i], hi[i])): sums and counts of
/// the whitened power of the flagged and the other bins. Fixed reduction
/// order, so the result does not change from run to run.
__global__ void kernel_band_sums(const float* __restrict__ w,
                                 const uint8_t* __restrict__ flagged,
                                 const SizeType* __restrict__ lo,
                                 const SizeType* __restrict__ hi,
                                 double* __restrict__ sums,
                                 unsigned long long* __restrict__ counts) {
    using Reduce  = cub::BlockReduce<double, kThreads>;
    using ReduceU = cub::BlockReduce<unsigned long long, kThreads>;
    __shared__ typename Reduce::TempStorage rtmp;
    __shared__ typename ReduceU::TempStorage utmp;
    const SizeType band      = blockIdx.x;
    double s_in              = 0.0;
    double s_out             = 0.0;
    unsigned long long c_in  = 0;
    unsigned long long c_out = 0;
    for (SizeType k = lo[band] + threadIdx.x; k < hi[band]; k += kThreads) {
        const float v = w[k];
        if (v < 0.0F) {
            continue;
        }
        if (flagged[k] != 0U) {
            s_in = __dadd_rn(s_in, static_cast<double>(v));
            ++c_in;
        } else {
            s_out = __dadd_rn(s_out, static_cast<double>(v));
            ++c_out;
        }
    }
    const double t_in = Reduce(rtmp).Sum(s_in);
    __syncthreads();
    const double t_out = Reduce(rtmp).Sum(s_out);
    __syncthreads();
    const unsigned long long n_in = ReduceU(utmp).Sum(c_in);
    __syncthreads();
    const unsigned long long n_out = ReduceU(utmp).Sum(c_out);
    if (threadIdx.x == 0) {
        sums[2 * band]         = t_in;
        sums[(2 * band) + 1]   = t_out;
        counts[2 * band]       = n_in;
        counts[(2 * band) + 1] = n_out;
    }
}

// --- Red-noise per-sample kernels (diff_block_medians, local_clip,
// octave_variances streaming pyramid + radix-select, subtract_lowpass). ---

__global__ void kernel_diff_block_medians(const float* __restrict__ x,
                                          const uint8_t* __restrict__ mask,
                                          GridDev g,
                                          float* __restrict__ med,
                                          uint8_t* __restrict__ usable,
                                          float* scratch,
                                          SizeType row_cap) {
    constexpr uint32_t kMinPairs = 8U;
    extern __shared__ float smem[];
    __shared__ SelectShared sel;
    __shared__ BlockScan::TempStorage scan;
    float* a = row_buffer(smem, scratch, row_cap, 0);
    for (SizeType b = blockIdx.x; b < g.nblocks; b += gridDim.x) {
        const SizeType i0  = g.begin(b);
        const SizeType len = g.end(b) - i0;
        const uint32_t cnt = compact(
            [&](SizeType j, bool& ok, float& v) {
                const SizeType i = i0 + j;
                ok = (i + 1 < g.n) && (mask[i] != 0U) && (mask[i + 1] != 0U);
                v  = ok ? fabsf(__fsub_rn(x[i + 1], x[i])) : 0.0F;
            },
            len, a, scan);
        const bool ok = cnt > kMinPairs;
        const float m =
            ok ? static_cast<float>(block_median(a, cnt, sel)) : 0.0F;
        if (threadIdx.x == 0) {
            usable[b] = ok ? 1U : 0U;
            med[b]    = m;
        }
        __syncthreads();
    }
}

__global__ void kernel_local_clip(const float* __restrict__ z,
                                  uint8_t* __restrict__ mask,
                                  GridDev g,
                                  float clip,
                                  float* scratch,
                                  SizeType row_cap) {
    extern __shared__ float smem[];
    __shared__ SelectShared sel;
    float* a = row_buffer(smem, scratch, row_cap, 0);
    for (SizeType b = blockIdx.x; b < g.nblocks; b += gridDim.x) {
        const SizeType i0  = g.begin(b);
        const SizeType len = g.end(b) - i0;
        for (SizeType j = threadIdx.x; j < len; j += kThreads) {
            a[j] = z[i0 + j];
        }
        __syncthreads();
        const float m = static_cast<float>(
            block_median(a, static_cast<uint32_t>(len), sel));
        for (SizeType j = threadIdx.x; j < len; j += kThreads) {
            if (fabsf(__fsub_rn(a[j], m)) > clip) {
                mask[i0 + j] = 0U;
            }
        }
        __syncthreads();
    }
}

__global__ void kernel_subtract_lowpass(float* __restrict__ x,
                                        float* __restrict__ z,
                                        GridDev g,
                                        const float* __restrict__ var,
                                        SizeType block,
                                        const double* __restrict__ lb,
                                        SizeType nl,
                                        SizeType lb_offset,
                                        SizeType i_begin,
                                        SizeType i_end) {
    const bool apply_lb  = lb != nullptr;
    const auto bd        = static_cast<double>(block);
    const double c_first = __dsub_rn(__dmul_rn(0.5, bd), 0.5);
    const double c_last =
        __dsub_rn(__dmul_rn(__dsub_rn(static_cast<double>(nl), 0.5), bd), 0.5);
    for (SizeType i = i_begin + gtid(); i < i_end; i += gstride()) {
        float zw = z[i];
        if (apply_lb) {
            const auto t = static_cast<double>(i);
            double l     = 0.0;
            if (t <= c_first) {
                l = lb[0];
            } else if (t >= c_last) {
                l = lb[(nl - 1) - lb_offset];
            } else {
                const double u = __ddiv_rn(__dsub_rn(t, c_first), bd);
                const auto k   = static_cast<SizeType>(u);
                const double f = __dsub_rn(u, static_cast<double>(k));
                if (k + 1 >= nl) {
                    l = lb[(nl - 1) - lb_offset];
                } else {
                    const SizeType kl = k - lb_offset;
                    const double v0   = lb[kl];
                    const double v1   = lb[kl + 1];
                    l                 = __fma_rn(f, __dsub_rn(v1, v0), v0);
                }
            }
            zw   = __fsub_rn(zw, __double2float_rn(l));
            z[i] = zw;
        }
        const SizeType b = i / g.block;
        const SizeType j = i - (b * g.block);
        const float vb   = var != nullptr ? interp(g, var, b, j) : 1.0F;
        x[i] = __double2float_rn(__dmul_rn(__dsqrt_rn(static_cast<double>(vb)),
                                           static_cast<double>(zw)));
    }
}

constexpr int kOctThreads        = 128;
constexpr SizeType kOctMaxJ      = 8;
constexpr SizeType kOctTile      = SizeType{1} << (kOctMaxJ + 1U); // 512
constexpr SizeType kOctHalo      = SizeType{2} << (kOctMaxJ - 1U); // 256
constexpr SizeType kOctBuf       = kOctTile + kOctHalo;            // 768
constexpr SizeType kOctBufHalf   = kOctBuf / 2;                    // 384
constexpr SizeType kOctMinTriple = 24;

__device__ __forceinline__ void
hist_add(uint32_t* hist_row, uint32_t bin, int tid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const unsigned mask_same = __match_any_sync(__activemask(), bin);
    const int leader         = __ffs(static_cast<int>(mask_same)) - 1;
    if ((tid & 31) == leader) {
        atomicAdd(&hist_row[bin], static_cast<uint32_t>(__popc(mask_same)));
    }
#else
    (void)tid;
    atomicAdd(&hist_row[bin], 1U);
#endif
}

/// Validity-weighted pair mean, the same operations as the coarsening in
/// octave_variances_from_level() (no shortcuts, so the bits match).
__device__ __forceinline__ void coarsen_pair(
    double ca, double va, double cb, double vb, double& c_out, double& v_out) {
    const double vs = __dadd_rn(va, vb);
    c_out = vs > 0.0
                ? __ddiv_rn(__dadd_rn(__dmul_rn(ca, va), __dmul_rn(cb, vb)),
                            vs > 1e-12 ? vs : 1e-12)
                : 0.0;
    v_out = __dmul_rn(0.5, vs);
}

enum OctMode : uint8_t {
    kOctHist        = 0,
    kOctSplitMinMax = 1,
    kOctSameMinMax  = 2,
    kOctDone        = 3,
};

struct OctPassParams {
    unsigned long long prefix_lo[kOctMaxJ];
    unsigned long long prefix_hi[kOctMaxJ];
    unsigned long long pmask[kOctMaxJ];
    uint8_t mode[kOctMaxJ];
    int shift;
    int j_cut;
    int active_max_j;
    bool write_coarse;
};

/// One 8-bit global radix-select pass over the fine dyadic levels j < j_cut.
/// Each block streams tiles of kOctTile samples (plus kOctHalo right halo)
/// through a ping-pong double pyramid in shared memory so zero full-series
/// temporary buffers are materialized in VRAM. Pass 0 also writes level j_cut
/// into (coarse_cur, coarse_val).
__global__ void
kernel_octave_radix_pass(const float* __restrict__ z,
                         const uint8_t* __restrict__ mask,
                         SizeType n,
                         const OctPassParams* __restrict__ pp,
                         unsigned long long* __restrict__ d_hist,
                         unsigned long long* __restrict__ d_lo,
                         unsigned long long* __restrict__ d_hi,
                         double* __restrict__ coarse_cur,
                         double* __restrict__ coarse_val) {
    __shared__ double s_cur_a[kOctBuf];
    __shared__ double s_val_a[kOctBuf];
    __shared__ double s_cur_b[kOctBufHalf];
    __shared__ double s_val_b[kOctBufHalf];
    __shared__ uint32_t s_hist[kOctMaxJ][256];
    __shared__ unsigned long long s_lo[kOctMaxJ];
    __shared__ unsigned long long s_hi[kOctMaxJ];
    __shared__ OctPassParams params;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        params = *pp;
    }
    __syncthreads();
    if (!params.write_coarse && params.active_max_j < 0) {
        return; // every level is done
    }
    for (int j = 0; j < params.j_cut; ++j) {
        if (params.mode[j] == kOctHist) {
            for (int b = tid; b < 256; b += kOctThreads) {
                s_hist[j][b] = 0U;
            }
        }
    }
    if (tid < params.j_cut) {
        if (params.mode[tid] == kOctSplitMinMax) {
            s_lo[tid] = 0ULL;
            s_hi[tid] = ~0ULL;
        } else if (params.mode[tid] == kOctSameMinMax) {
            s_lo[tid] = ~0ULL;
            s_hi[tid] = 0ULL;
        }
    }
    __syncthreads();

    const SizeType n_tiles = (n + kOctTile - 1) / kOctTile;
    const int j_stop =
        params.write_coarse ? params.j_cut : (params.active_max_j + 1);
    const double sqrt6 = __dsqrt_rn(6.0);
    for (SizeType tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
        const SizeType base = tile * kOctTile;
        const SizeType load_len =
            base < n ? min(kOctBuf, n - base) : SizeType{0};
        for (SizeType i = static_cast<SizeType>(tid); i < load_len;
             i += kOctThreads) {
            const bool ok = mask[base + i] != 0U;
            s_cur_a[i]    = ok ? static_cast<double>(z[base + i]) : 0.0;
            s_val_a[i]    = ok ? 1.0 : 0.0;
        }
        __syncthreads();

        for (int j = 0; j < j_stop; ++j) {
            const double* cur_src = (j & 1) == 0 ? s_cur_a : s_cur_b;
            const double* val_src = (j & 1) == 0 ? s_val_a : s_val_b;
            double* cur_dst       = (j & 1) == 0 ? s_cur_b : s_cur_a;
            double* val_dst       = (j & 1) == 0 ? s_val_b : s_val_a;

            const auto ju         = static_cast<unsigned int>(j);
            const SizeType m_j    = n >> ju;
            const SizeType base_j = base >> ju;
            const SizeType own_j  = kOctTile >> ju;
            const uint8_t m       = params.mode[j];

            if (m != kOctDone && base_j + 2 < m_j) {
                const SizeType n_triples         = min(own_j, m_j - 2 - base_j);
                const unsigned long long pmask_j = params.pmask[j];
                const unsigned long long plo_j   = params.prefix_lo[j];
                const unsigned long long phi_j   = params.prefix_hi[j];
                for (SizeType l = static_cast<SizeType>(tid); l < n_triples;
                     l += kOctThreads) {
                    const double v0 = val_src[l];
                    const double v1 = val_src[l + 1];
                    const double v2 = val_src[l + 2];
                    if (v0 > 0.5 && v1 > 0.5 && v2 > 0.5) {
                        // The operation order of octave_variances_from_level()
                        // as compiled on the host (fast-math reassociation).
                        const double num =
                            __dsub_rn(__dadd_rn(cur_src[l + 2], cur_src[l]),
                                      __dmul_rn(2.0, cur_src[l + 1]));
                        // All-valid triples (weights exactly 1 at every
                        // level) give inv_v = 6 exactly: skip its divisions.
                        const double denom =
                            (v0 == 1.0 && v1 == 1.0 && v2 == 1.0)
                                ? sqrt6
                                : __dsqrt_rn(
                                      __dadd_rn(__dadd_rn(__ddiv_rn(4.0, v1),
                                                          __ddiv_rn(1.0, v2)),
                                                __ddiv_rn(1.0, v0)));
                        const double d  = __ddiv_rn(num, denom);
                        const double d2 = __dmul_rn(d, d);
                        auto key        = static_cast<unsigned long long>(
                            __double_as_longlong(d2));
                        if (key == 0x8000000000000000ULL) {
                            key = 0ULL;
                        }
                        if (m == kOctHist) {
                            if ((key & pmask_j) == plo_j) {
                                const auto bin = static_cast<uint32_t>(
                                    (key >>
                                     static_cast<unsigned int>(params.shift)) &
                                    0xFFULL);
                                hist_add(s_hist[j], bin, tid);
                            }
                        } else if (m == kOctSplitMinMax) {
                            if ((key & pmask_j) == plo_j) {
                                atomicMax(&s_lo[j], key);
                            } else if ((key & pmask_j) == phi_j) {
                                atomicMin(&s_hi[j], key);
                            }
                        } else if (m == kOctSameMinMax) {
                            if ((key & pmask_j) == plo_j) {
                                atomicMin(&s_lo[j], key);
                                atomicMax(&s_hi[j], key);
                            }
                        }
                    }
                }
            }

            if (j + 1 < j_stop) {
                const SizeType m_next    = m_j >> 1U;
                const SizeType base_next = base_j >> 1U;
                const SizeType buf_next  = kOctBuf >> (ju + 1U);
                const SizeType next_have =
                    base_next < m_next ? min(buf_next, m_next - base_next)
                                       : SizeType{0};
                for (SizeType l = static_cast<SizeType>(tid); l < next_have;
                     l += kOctThreads) {
                    coarsen_pair(cur_src[2 * l], val_src[2 * l],
                                 cur_src[(2 * l) + 1], val_src[(2 * l) + 1],
                                 cur_dst[l], val_dst[l]);
                }
                __syncthreads();
            } else if (j + 1 == params.j_cut && params.write_coarse) {
                const SizeType m_next    = m_j >> 1U;
                const SizeType base_next = base_j >> 1U;
                const SizeType own_next =
                    kOctTile >> static_cast<unsigned int>(params.j_cut);
                const SizeType out_have =
                    base_next < m_next ? min(own_next, m_next - base_next)
                                       : SizeType{0};
                for (SizeType l = static_cast<SizeType>(tid); l < out_have;
                     l += kOctThreads) {
                    coarsen_pair(cur_src[2 * l], val_src[2 * l],
                                 cur_src[(2 * l) + 1], val_src[(2 * l) + 1],
                                 coarse_cur[base_next + l],
                                 coarse_val[base_next + l]);
                }
            }
        }
        __syncthreads();
    }

    for (int j = 0; j < params.j_cut; ++j) {
        if (params.mode[j] == kOctHist) {
            for (int b = tid; b < 256; b += kOctThreads) {
                const uint32_t c = s_hist[j][b];
                if (c > 0U) {
                    atomicAdd(&d_hist[(j * 256) + b],
                              static_cast<unsigned long long>(c));
                }
            }
        } else if (tid == 0) {
            if (params.mode[j] == kOctSplitMinMax) {
                atomicMax(&d_lo[j], s_lo[j]);
                atomicMin(&d_hi[j], s_hi[j]);
            } else if (params.mode[j] == kOctSameMinMax) {
                atomicMin(&d_lo[j], s_lo[j]);
                atomicMax(&d_hi[j], s_hi[j]);
            }
        }
    }
}

/// Radix-select state of the fine octave levels between passes.
struct OctState {
    SizeType cnt[kOctMaxJ];
    SizeType r_lo[kOctMaxJ];
    SizeType r_hi[kOctMaxJ];
    unsigned long long lo_key[kOctMaxJ];
    unsigned long long hi_key[kOctMaxJ];
};

/// The bookkeeping after radix pass @p pass (one thread): reads the pass's
/// histograms and min/max keys, narrows each level's key prefix, and sets
/// up the next pass (its shift, active levels and min/max seeds).
__global__ void kernel_octave_step(int pass,
                                   const unsigned long long* __restrict__ hist,
                                   unsigned long long* __restrict__ d_lo,
                                   unsigned long long* __restrict__ d_hi,
                                   OctPassParams* __restrict__ pp,
                                   OctState* __restrict__ st) {
    if (gtid() != 0) {
        return;
    }
    OctPassParams& params = *pp;
    const int j_cut       = params.j_cut;
    const auto shift_u    = static_cast<unsigned int>(params.shift);
    for (int j = 0; j < j_cut; ++j) {
        if (params.mode[j] == kOctSplitMinMax ||
            params.mode[j] == kOctSameMinMax) {
            st->lo_key[j]  = d_lo[j];
            st->hi_key[j]  = d_hi[j];
            params.mode[j] = kOctDone;
            continue;
        }
        if (params.mode[j] != kOctHist) {
            continue;
        }
        const unsigned long long* hj = hist + (j * 256);
        if (pass == 0) {
            SizeType total = 0;
            for (int b = 0; b < 256; ++b) {
                total += static_cast<SizeType>(hj[b]);
            }
            st->cnt[j] = total;
            if (total < kOctMinTriple) {
                params.mode[j] = kOctDone;
                continue;
            }
            st->r_lo[j] = (total - 1) / 2;
            st->r_hi[j] = total / 2;
        }
        SizeType cum      = 0;
        SizeType d_lo_bin = 0;
        SizeType d_hi_bin = 0;
        SizeType below_lo = 0;
        SizeType below_hi = 0;
        bool found_lo     = false;
        for (SizeType b = 0; b < 256; ++b) {
            const auto c = static_cast<SizeType>(hj[b]);
            if (!found_lo && cum + c > st->r_lo[j]) {
                d_lo_bin = b;
                below_lo = cum;
                found_lo = true;
            }
            if (cum + c > st->r_hi[j]) {
                d_hi_bin = b;
                below_hi = cum;
                break;
            }
            cum += c;
        }
        if (pass == 7) {
            st->lo_key[j] =
                params.prefix_lo[j] | static_cast<unsigned long long>(d_lo_bin);
            st->hi_key[j] =
                params.prefix_lo[j] | static_cast<unsigned long long>(d_hi_bin);
            params.mode[j] = kOctDone;
        } else {
            const unsigned long long next_mask =
                params.pmask[j] | (0xFFULL << shift_u);
            if (d_lo_bin == d_hi_bin) {
                params.prefix_lo[j] |=
                    (static_cast<unsigned long long>(d_hi_bin) << shift_u);
                params.pmask[j] = next_mask;
                st->r_lo[j] -= below_lo;
                st->r_hi[j] -= below_hi;
                if (st->r_lo[j] == 0 &&
                    st->r_hi[j] + 1 == static_cast<SizeType>(hj[d_hi_bin])) {
                    params.mode[j] = kOctSameMinMax;
                }
            } else {
                params.prefix_hi[j] =
                    params.prefix_lo[j] |
                    (static_cast<unsigned long long>(d_hi_bin) << shift_u);
                params.prefix_lo[j] |=
                    (static_cast<unsigned long long>(d_lo_bin) << shift_u);
                params.pmask[j] = next_mask;
                params.mode[j]  = kOctSplitMinMax;
            }
        }
    }
    // Set up pass + 1.
    int max_j = -1;
    for (int j = 0; j < j_cut; ++j) {
        if (params.mode[j] != kOctDone) {
            max_j = j;
        }
        if (params.mode[j] == kOctSplitMinMax) {
            d_lo[j] = 0ULL;
            d_hi[j] = ~0ULL;
        } else if (params.mode[j] == kOctSameMinMax) {
            d_lo[j] = ~0ULL;
            d_hi[j] = 0ULL;
        } else {
            d_lo[j] = 0ULL;
            d_hi[j] = 0ULL;
        }
    }
    params.shift        = 56 - (8 * (pass + 1));
    params.active_max_j = max_j;
    params.write_coarse = false;
}

/// Squared normalised second differences of the valid triples of a coarse
/// octave level (flag 1), in the order of octave_triple_d2().
__global__ void kernel_octave_tail_d2(const double* __restrict__ cur,
                                      const double* __restrict__ val,
                                      SizeType m,
                                      double* __restrict__ d2,
                                      uint8_t* __restrict__ flag) {
    for (SizeType i = gtid(); i + 2 < m; i += gstride()) {
        const double v0 = val[i];
        const double v1 = val[i + 1];
        const double v2 = val[i + 2];
        const bool ok   = v0 > 0.5 && v1 > 0.5 && v2 > 0.5;
        flag[i]         = ok ? 1U : 0U;
        if (!ok) {
            d2[i] = 0.0;
            continue;
        }
        const double num   = __dsub_rn(__dadd_rn(cur[i + 2], cur[i]),
                                       __dmul_rn(2.0, cur[i + 1]));
        const double denom = __dsqrt_rn(
            __dadd_rn(__dadd_rn(__ddiv_rn(4.0, v1), __ddiv_rn(1.0, v2)),
                      __ddiv_rn(1.0, v0)));
        const double d = __ddiv_rn(num, denom);
        d2[i]          = __dmul_rn(d, d);
    }
}

/// The next coarse octave level: validity-weighted pair means.
__global__ void kernel_octave_tail_coarsen(const double* __restrict__ cur,
                                           const double* __restrict__ val,
                                           SizeType h,
                                           double* __restrict__ cur_out,
                                           double* __restrict__ val_out) {
    for (SizeType i = gtid(); i < h; i += gstride()) {
        coarsen_pair(cur[2 * i], val[2 * i], cur[(2 * i) + 1], val[(2 * i) + 1],
                     cur_out[i], val_out[i]);
    }
}

// --- Block-level steps (host reference: the functions of the same names in
// lib/io/preprocess_robust.cpp; every expression rounds as the host's does) --

__global__ void kernel_white_level(float* __restrict__ med,
                                   uint8_t* __restrict__ usable,
                                   SizeType n) {
    for (SizeType i = gtid(); i < n; i += gstride()) {
        // The host compiles med * kMadScale / sqrt(2) to one multiply.
        constexpr double kScale = kMadScale / kSqrt2;
        const float m =
            __double2float_rn(__dmul_rn(static_cast<double>(med[i]), kScale));
        med[i] = m;
        if (usable[i] == 0U || m <= 0.0F) {
            usable[i] = 0U;
        }
    }
}

__global__ void kernel_floor_values(float* __restrict__ v,
                                    SizeType n,
                                    float floor,
                                    bool square) {
    for (SizeType i = gtid(); i < n; i += gstride()) {
        float a = v[i] < floor ? floor : v[i];
        if (square) {
            a = __fmul_rn(a, a);
        }
        v[i] = a;
    }
}

__global__ void kernel_multiply(float* __restrict__ v,
                                const float* __restrict__ w,
                                SizeType n) {
    for (SizeType i = gtid(); i < n; i += gstride()) {
        v[i] = __fmul_rn(v[i], w[i]);
    }
}

__global__ void
kernel_undither_variance(float* __restrict__ var, SizeType n, double q2) {
    for (SizeType i = gtid(); i < n; i += gstride()) {
        const auto vd  = static_cast<double>(var[i]);
        const double a = __dsub_rn(vd, q2);
        const double b = __dmul_rn(0.25, vd);
        var[i]         = __double2float_rn(a < b ? b : a);
    }
}

/// Index scans for fill_holes(): prev1 = 1 + index of the entry itself
/// when it has a value (0 otherwise), next = its index (n otherwise).
__global__ void kernel_hole_index(const uint8_t* __restrict__ have,
                                  SizeType n,
                                  SizeType* __restrict__ prev1,
                                  SizeType* __restrict__ next) {
    for (SizeType i = gtid(); i < n; i += gstride()) {
        const bool h = have[i] != 0U;
        prev1[i]     = h ? i + 1 : 0;
        next[i]      = h ? i : n;
    }
}

__global__ void kernel_fill_holes(float* __restrict__ v,
                                  const uint8_t* __restrict__ have,
                                  const SizeType* __restrict__ prev1,
                                  const SizeType* __restrict__ next,
                                  SizeType n) {
    for (SizeType i = gtid(); i < n; i += gstride()) {
        if (have[i] != 0U) {
            continue;
        }
        const SizeType p1 = prev1[i];
        const SizeType q  = next[i];
        if (p1 == 0) {
            v[i] = v[q];
        } else if (q == n) {
            v[i] = v[p1 - 1];
        } else {
            const SizeType p = p1 - 1;
            const auto a     = static_cast<double>(v[p]);
            const double d   = __dsub_rn(static_cast<double>(v[q]), a);
            // The host's compiled form: a + (i - p) * (d * (1 / span)).
            const double inv = __ddiv_rn(1.0, static_cast<double>(q - p));
            v[i]             = __double2float_rn(
                __fma_rn(static_cast<double>(i - p), __dmul_rn(d, inv), a));
        }
    }
}

/// reflected_running_mean(): the prefix sums of the reflected series, in
/// the host's order (one thread).
__global__ void kernel_reflect_prefix(const float* __restrict__ v,
                                      std::int64_t n,
                                      std::int64_t half,
                                      double* __restrict__ prefix) {
    if (gtid() != 0) {
        return;
    }
    const auto v0 = static_cast<double>(v[0]);
    const auto vn = static_cast<double>(v[n - 1]);
    double acc    = 0.0;
    prefix[0]     = 0.0;
    for (std::int64_t j = -half; j < n + half; ++j) {
        double a = 0.0;
        if (j < 0) {
            const std::int64_t m = -j < n - 1 ? -j : n - 1;
            a = __dsub_rn(__dmul_rn(2.0, v0), static_cast<double>(v[m]));
        } else if (j >= n) {
            std::int64_t m = (2 * (n - 1)) - j;
            m              = m > 0 ? m : 0;
            a = __dsub_rn(__dmul_rn(2.0, vn), static_cast<double>(v[m]));
        } else {
            a = static_cast<double>(v[j]);
        }
        acc                  = __dadd_rn(acc, a);
        prefix[j + half + 1] = acc;
    }
}

__global__ void kernel_reflect_out(const double* __restrict__ prefix,
                                   SizeType n,
                                   SizeType half,
                                   double inv_k,
                                   float* __restrict__ out) {
    // The host multiplies by the reciprocal of the window length.
    for (SizeType i = gtid(); i < n; i += gstride()) {
        out[i] = __double2float_rn(
            __dmul_rn(__dsub_rn(prefix[i + (2 * half) + 1], prefix[i]), inv_k));
    }
}

/// masked_running_mean(): prefix sums and counts of the usable entries, in
/// the host's order (one thread).
__global__ void kernel_masked_prefix(const float* __restrict__ v,
                                     const uint8_t* __restrict__ usable,
                                     SizeType n,
                                     double* __restrict__ sum,
                                     SizeType* __restrict__ cnt) {
    if (gtid() != 0) {
        return;
    }
    double s   = 0.0;
    SizeType c = 0;
    sum[0]     = 0.0;
    cnt[0]     = 0;
    for (SizeType i = 0; i < n; ++i) {
        const bool ok = usable[i] != 0U;
        s             = __dadd_rn(s, ok ? static_cast<double>(v[i]) : 0.0);
        c += ok ? 1 : 0;
        sum[i + 1] = s;
        cnt[i + 1] = c;
    }
}

__global__ void kernel_masked_mean_out(const double* __restrict__ sum,
                                       const SizeType* __restrict__ cnt,
                                       SizeType n,
                                       SizeType half,
                                       float* __restrict__ out,
                                       uint8_t* __restrict__ have) {
    for (SizeType i = gtid(); i < n; i += gstride()) {
        const SizeType lo = i >= half ? i - half : 0;
        const SizeType hi = i + half + 1 < n ? i + half + 1 : n;
        const SizeType c  = cnt[hi] - cnt[lo];
        have[i]           = c > 0 ? 1U : 0U;
        out[i] = c > 0
                     ? __double2float_rn(__ddiv_rn(__dsub_rn(sum[hi], sum[lo]),
                                                   static_cast<double>(c)))
                     : 0.0F;
    }
}

/// norm_median() values: g^2 / var of the blocks with good > 0 (flag 1).
__global__ void kernel_norm_info(const float* __restrict__ mu,
                                 const float* __restrict__ var,
                                 const float* __restrict__ good,
                                 SizeType n,
                                 bool mult,
                                 double* __restrict__ info,
                                 uint8_t* __restrict__ flag) {
    for (SizeType i = gtid(); i < n; i += gstride()) {
        const double g = mult ? static_cast<double>(mu[i]) : 1.0;
        info[i] = __ddiv_rn(__dmul_rn(g, g), static_cast<double>(var[i]));
        flag[i] = good[i] > 0.0F ? 1U : 0U;
    }
}

/// 2 / 9 of the Wilson-Hilferty statistics, as the host folds it.
constexpr double kTwoNinths = 2.0 / 9.0;

/// flag_decisions() statistics; `ok` = 1 for blocks with enough samples.
__global__ void kernel_flag_stats(GridDev g,
                                  const SizeType* __restrict__ cnt,
                                  const double* __restrict__ s1,
                                  const double* __restrict__ s2,
                                  double min_good,
                                  double* __restrict__ stat_m,
                                  double* __restrict__ stat_v,
                                  uint8_t* __restrict__ ok,
                                  uint8_t* __restrict__ bad) {
    for (SizeType b = gtid(); b < g.nblocks; b += gstride()) {
        const SizeType len = g.end(b) - g.begin(b);
        if (cnt[b] == 0 || static_cast<double>(cnt[b]) <
                               __dmul_rn(min_good, static_cast<double>(len))) {
            bad[b]    = 1U;
            ok[b]     = 0U;
            stat_m[b] = 0.0;
            stat_v[b] = 0.0;
            continue;
        }
        bad[b] = 0U;
        ok[b]  = 1U;
        // The host's compiled form: one reciprocal of the count.
        const auto c    = static_cast<double>(cnt[b]);
        const double ic = __ddiv_rn(1.0, c);
        stat_m[b]       = __dmul_rn(__dmul_rn(s1[b], ic), __dsqrt_rn(c));
        const double wh = __dmul_rn(kTwoNinths, ic);
        const double q  = __dmul_rn(s2[b], ic);
        stat_v[b]       = __ddiv_rn(
            __dsub_rn(portable_cbrt(q < 0.0 ? 0.0 : q), __dsub_rn(1.0, wh)),
            __dsqrt_rn(wh));
    }
}

__global__ void kernel_flag_final(const double* __restrict__ stat_m,
                                  const double* __restrict__ stat_v,
                                  SizeType n,
                                  double cm,
                                  double cv,
                                  double lim_m,
                                  double lim_v,
                                  uint8_t* __restrict__ bad) {
    for (SizeType b = gtid(); b < n; b += gstride()) {
        if (bad[b] == 0U && (fabs(__dsub_rn(stat_m[b], cm)) > lim_m ||
                             fabs(__dsub_rn(stat_v[b], cv)) > lim_v)) {
            bad[b] = 1U;
        }
    }
}

/// central_decisions() statistics; `ok` = good.
__global__ void kernel_central_stats(GridDev g,
                                     const SizeType* __restrict__ cnt,
                                     const double* __restrict__ s1,
                                     const double* __restrict__ s2,
                                     double min_good,
                                     double* __restrict__ st,
                                     uint8_t* __restrict__ ok) {
    for (SizeType b = gtid(); b < g.nblocks; b += gstride()) {
        const auto len  = static_cast<double>(g.end(b) - g.begin(b));
        const auto c    = static_cast<double>(cnt[b]);
        ok[b]           = c >= __dmul_rn(min_good, len) && cnt[b] > 0 ? 1U : 0U;
        const double c1 = c < 2.0 ? 2.0 : c;
        double m2 = __dsub_rn(s2[b], __ddiv_rn(__dmul_rn(s1[b], s1[b]), c1));
        m2        = __ddiv_rn(m2 < 0.0 ? 0.0 : m2, __dsub_rn(c1, 1.0));
        const double wh = __ddiv_rn(kTwoNinths, c1); // host: (2 / 9) / c1
        st[b] = __ddiv_rn(__dsub_rn(portable_cbrt(m2), __dsub_rn(1.0, wh)),
                          __dsqrt_rn(wh));
    }
}

__global__ void kernel_central_final(const double* __restrict__ st,
                                     const uint8_t* __restrict__ ok,
                                     SizeType n,
                                     double med,
                                     double lim,
                                     uint8_t* __restrict__ bad) {
    for (SizeType b = gtid(); b < n; b += gstride()) {
        bad[b] = ok[b] == 0U || fabs(__dsub_rn(st[b], med)) > lim ? 1U : 0U;
    }
}

/// lowpass_remove() scan (lowpass_scan.hpp): the end-line values a, b.
__global__ void kernel_scan_pivots(LowpassScan sc,
                                   const double* __restrict__ zb,
                                   double* __restrict__ ab) {
    const SizeType t = gtid();
    if (t < 2) {
        ab[t] = scan_pivot(sc, zb, t == 1);
    }
}

/// The padded block series.
__global__ void kernel_scan_pad(LowpassScan sc,
                                const double* __restrict__ zb,
                                const double* __restrict__ ab,
                                double* __restrict__ y) {
    const double a   = ab[0];
    const double b   = ab[1];
    const SizeType m = sc.size();
    for (SizeType i = gtid(); i < m; i += gstride()) {
        y[i] = scan_padded(sc, zb, a, b, i);
    }
}

/// Step 1 of one section: end states of chunks [0, nc - 1).
__global__ void kernel_scan_ends(ScanSection s,
                                 const double* __restrict__ y,
                                 SizeType m,
                                 SizeType nc,
                                 double* __restrict__ ends) {
    const double a = y[0];
    for (SizeType c = gtid(); c + 1 < nc; c += gstride()) {
        scan_chunk_end(s, y, m, c, a, ends);
    }
}

/// Step 2 (one thread): start states, and the anchor y[0] kept in
/// ends[2 nc] before step 3 overwrites it.
__global__ void kernel_scan_carry(ScanSection s,
                                  const double* __restrict__ y,
                                  double* __restrict__ ends,
                                  SizeType nc) {
    if (gtid() != 0) {
        return;
    }
    ends[2 * nc] = y[0];
    scan_carry(s, ends, nc);
}

/// Step 3: every chunk in place from its start state.
__global__ void kernel_scan_apply(ScanSection s,
                                  double* __restrict__ y,
                                  SizeType m,
                                  SizeType nc,
                                  const double* __restrict__ ends) {
    const double a = ends[2 * nc];
    for (SizeType c = gtid(); c < nc; c += gstride()) {
        scan_chunk_apply(s, y, m, c, a, ends);
    }
}

/// lb = zb - (filtered series at the blocks).
__global__ void kernel_scan_out(const double* __restrict__ zb,
                                const double* __restrict__ y,
                                SizeType n,
                                SizeType npad,
                                double* __restrict__ lb) {
    for (SizeType i = gtid(); i < n; i += gstride()) {
        lb[i] = scan_sub(zb[i], y[npad + i]);
    }
}

/// lowpass_input(): block means of the valid z and whether a block has
/// enough samples (>= need).
__global__ void kernel_lowpass_means(const SizeType* __restrict__ cnt,
                                     const double* __restrict__ s1,
                                     SizeType nbk,
                                     SizeType need,
                                     double* __restrict__ zb,
                                     uint8_t* __restrict__ have) {
    for (SizeType b = gtid(); b < nbk; b += gstride()) {
        const SizeType c = cnt[b] > 1 ? cnt[b] : 1;
        zb[b]            = __ddiv_rn(s1[b], static_cast<double>(c));
        have[b]          = cnt[b] >= need ? 1U : 0U;
    }
}

/// anchored_fill() (rednoise.hpp): every entry of a run without a value
/// gets the line through the means of up to 8 valid neighbours within 32
/// entries on each side, accumulated in the host's order.
__global__ void kernel_anchored_fill(double* __restrict__ v,
                                     const uint8_t* __restrict__ have,
                                     const SizeType* __restrict__ prev1,
                                     const SizeType* __restrict__ next,
                                     SizeType n) {
    constexpr SizeType kAnchors = 8;
    constexpr SizeType kReach   = 4 * kAnchors;
    for (SizeType j = gtid(); j < n; j += gstride()) {
        if (have[j] != 0U) {
            continue;
        }
        const SizeType a = prev1[j]; // first entry of the run
        const SizeType b = next[j] - 1;
        double lsum = 0.0, lpos = 0.0, rsum = 0.0, rpos = 0.0;
        SizeType nl = 0, nr = 0;
        for (SizeType k = a; k-- > 0 && a - k <= kReach && nl < kAnchors;) {
            if (have[k] != 0U) {
                lsum = __dadd_rn(lsum, v[k]);
                lpos = __dadd_rn(lpos, static_cast<double>(k));
                ++nl;
            }
        }
        for (SizeType k = b + 1; k < n && k - b <= kReach && nr < kAnchors;
             ++k) {
            if (have[k] != 0U) {
                rsum = __dadd_rn(rsum, v[k]);
                rpos = __dadd_rn(rpos, static_cast<double>(k));
                ++nr;
            }
        }
        if (nl == 0 && nr == 0) {
            continue;
        }
        if (nl == 0) {
            v[j] = __ddiv_rn(rsum, static_cast<double>(nr));
        } else if (nr == 0) {
            v[j] = __ddiv_rn(lsum, static_cast<double>(nl));
        } else {
            const double x0    = __ddiv_rn(lpos, static_cast<double>(nl));
            const double x1    = __ddiv_rn(rpos, static_cast<double>(nr));
            const double y0    = __ddiv_rn(lsum, static_cast<double>(nl));
            const double y1    = __ddiv_rn(rsum, static_cast<double>(nr));
            const double inv   = __ddiv_rn(1.0, __dsub_rn(x1, x0));
            const double slope = __dmul_rn(__dsub_rn(y1, y0), inv);
            v[j] = __fma_rn(__dsub_rn(static_cast<double>(j), x0), slope, y0);
        }
    }
}

/// First and last entries with usable != 0 (out = {n, 0} on entry).
__global__ void kernel_first_last(const uint8_t* __restrict__ usable,
                                  SizeType n,
                                  unsigned long long* __restrict__ out) {
    for (SizeType i = gtid(); i < n; i += gstride()) {
        if (usable[i] != 0U) {
            atomicMin(&out[0], static_cast<unsigned long long>(i));
            atomicMax(&out[1], static_cast<unsigned long long>(i));
        }
    }
}

/// Longest zero run from the per-chunk leading, trailing and inner runs of
/// kernel_zero_runs(), combined in order (one thread).
__global__ void kernel_combine_zero_runs(const SizeType* __restrict__ h,
                                         SizeType n,
                                         SizeType chunk,
                                         SizeType nchunks,
                                         SizeType* __restrict__ out) {
    if (gtid() != 0) {
        return;
    }
    SizeType best = 0;
    SizeType run  = 0;
    for (SizeType c = 0; c < nchunks; ++c) {
        const SizeType len  = chunk < n - (c * chunk) ? chunk : n - (c * chunk);
        const SizeType lead = h[c];
        if (lead == len) {
            run += len;
            continue;
        }
        const SizeType inner = h[(2 * nchunks) + c];
        best                 = best > run + lead ? best : run + lead;
        best                 = best > inner ? best : inner;
        run                  = h[nchunks + c];
    }
    out[0] = best > run ? best : run;
}

/// |v - med| of n values.
__global__ void kernel_abs_dev(const double* __restrict__ v,
                               SizeType n,
                               double med,
                               double* __restrict__ out) {
    for (SizeType i = gtid(); i < n; i += gstride()) {
        out[i] = fabs(__dsub_rn(v[i], med));
    }
}

template <typename T> using DVec = cuda_utils::DeviceVectorNoInit<T>;

template <typename T> T* ptr(DVec<T>& v) {
    return thrust::raw_pointer_cast(v.data());
}

/// Thrust scratch from the stream-ordered pool of one stream: no
/// device-wide synchronisation per algorithm call (cudaMalloc/cudaFree).
struct StreamScratch {
    using value_type = char;
    cudaStream_t stream{nullptr};
    char* allocate(std::ptrdiff_t n) {
        void* p = nullptr;
        cuda_utils::check_cuda_call(
            cudaMallocAsync(&p, static_cast<std::size_t>(n), stream),
            "preprocess: scratch allocation failed");
        return static_cast<char*>(p);
    }
    void deallocate(char* p, std::size_t /*n*/) noexcept {
        (void)cudaFreeAsync(p, stream);
    }
};

/// Thrust policy on @p stream with scratch from @p alloc.
inline auto on_stream(StreamScratch& alloc, cudaStream_t stream) {
    return thrust::cuda::par(alloc).on(stream);
}

struct NonZero {
    __host__ __device__ bool operator()(std::uint8_t f) const {
        return f != 0U;
    }
};

/// Bin k >= 1 starts a run of flagged bins.
struct RunStart {
    const std::uint8_t* flags;
    __host__ __device__ bool operator()(SizeType k) const {
        return flags[k] != 0U && (k == 1 || flags[k - 1] == 0U);
    }
};

/// Bin k >= 2 (k = nf past the end) ends a run of flagged bins.
struct RunEnd {
    const std::uint8_t* flags;
    SizeType nf;
    __host__ __device__ bool operator()(SizeType k) const {
        return flags[k - 1] != 0U && (k == nf || flags[k] == 0U);
    }
};

struct ToDouble {
    __host__ __device__ double operator()(float v) const {
        return static_cast<double>(v);
    }
};

/// A BlockArray in device memory, allocated and freed in the order of the
/// stages' stream (so a kernel that still reads it never sees it freed).
template <typename T> class DevBlocks final : public BlockArray<T> {
public:
    DevBlocks(SizeType n, cudaStream_t stream) : m_n(n), m_stream(stream) {
        if (n > 0) {
            cuda_utils::check_cuda_call(
                cudaMallocAsync(&m_p, n * sizeof(T), stream),
                "preprocess: block array allocation failed");
            const cudaError_t err =
                cudaMemsetAsync(m_p, 0, n * sizeof(T), stream);
            if (err != cudaSuccess) {
                (void)cudaFreeAsync(m_p, stream);
                m_p = nullptr;
                cuda_utils::check_cuda_call(
                    err, "preprocess: block array clear failed");
            }
        }
    }
    ~DevBlocks() override {
        if (m_p != nullptr) {
            cudaFreeAsync(m_p, m_stream);
        }
    }
    DevBlocks(const DevBlocks&)            = delete;
    DevBlocks& operator=(const DevBlocks&) = delete;
    DevBlocks(DevBlocks&&)                 = delete;
    DevBlocks& operator=(DevBlocks&&)      = delete;

    [[nodiscard]] SizeType size() const noexcept override { return m_n; }
    [[nodiscard]] T* data() const noexcept { return m_p; }

private:
    SizeType m_n;
    T* m_p{nullptr};
    cudaStream_t m_stream;
};

/// The device pointer of a DevBlocks made by the GPU stages.
template <typename T> T* dptr(const BlockArray<T>& a) {
    return static_cast<const DevBlocks<T>&>(a).data();
}

/// The robust passes on one device. The series stays on the device from
/// the upload of the input to the download of ts_e and ts_v; block-level
/// arrays are DevBlocks.
class GpuRobustStages final : public RobustStages {
public:
    GpuRobustStages(std::span<const float> raw,
                    std::span<float> ts_e,
                    std::span<float> ts_v,
                    bool exact_whiten)
        : m_n(raw.size()),
          m_raw(raw),
          m_device(current_device()),
          m_resident(ts_e.empty()),
          m_exact_whiten(exact_whiten),
          m_ts_e(ts_e),
          m_ts_v(ts_v),
          m_x(raw.size()),
          m_z(raw.size()),
          m_mask(raw.size()),
          m_owned_stream(cuda_utils::ScopedStream::create(
              m_device,
              cudaStreamNonBlocking,
              "preprocess: cudaStreamCreate failed")),
          m_stream(m_owned_stream.get()) {
        m_scratch_alloc.stream = m_stream;
        int sms                = 1;
        int dev                = 0;
        cuda_utils::check_cuda_call(cudaGetDevice(&dev));
        cuda_utils::check_cuda_call(
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
        m_sms = static_cast<SizeType>(sms);
        copy_up(raw.data(), ptr(m_x), m_n);
    }

    ~GpuRobustStages() override {
        cuda_utils::free_on_device(m_device, [this] {
            (void)cudaStreamSynchronize(m_stream);
            release_zap();
        });
        m_owned_stream.reset();
        cuda_utils::release_on_device(m_device, m_x, m_z, m_mask, m_scratch,
                                      m_count);
    }

    GpuRobustStages(const GpuRobustStages&)            = delete;
    GpuRobustStages& operator=(const GpuRobustStages&) = delete;
    GpuRobustStages(GpuRobustStages&&)                 = delete;
    GpuRobustStages& operator=(GpuRobustStages&&)      = delete;

    void check_finite() override {
        DVec<unsigned int> bad(1);
        cuda_utils::check_cuda_call(
            cudaMemsetAsync(ptr(bad), 0, sizeof(unsigned int), m_stream));
        kernel_check_finite<<<grid_for(m_n), 256, 0, m_stream>>>(ptr(m_x), m_n,
                                                                 ptr(bad));
        cuda_utils::check_last_cuda_error("preprocess: check_finite");
        unsigned int h = 0;
        copy_down(ptr(bad), &h, 1);
        if (h != 0U) {
            throw std::invalid_argument(
                "preprocess: input has non-finite values");
        }
    }

    void reset_mask() override {
        cuda_utils::check_cuda_call(
            cudaMemsetAsync(ptr(m_mask), 1, m_n, m_stream));
    }

    // --- Block arrays ---
    BlockPtr<float> blocks_f(SizeType n) override {
        return std::make_unique<DevBlocks<float>>(n, m_stream);
    }
    BlockPtr<std::uint8_t> blocks_u8(SizeType n) override {
        return std::make_unique<DevBlocks<std::uint8_t>>(n, m_stream);
    }
    BlockPtr<double> blocks_d(SizeType n) override {
        return std::make_unique<DevBlocks<double>>(n, m_stream);
    }
    BlockPtr<SizeType> blocks_n(SizeType n) override {
        return std::make_unique<DevBlocks<SizeType>>(n, m_stream);
    }
    std::vector<float> to_host(const BlocksF& a) override { return down(a); }
    std::vector<std::uint8_t> to_host(const BlocksU8& a) override {
        return down(a);
    }
    std::vector<double> to_host(const BlocksD& a) override { return down(a); }
    std::vector<SizeType> to_host(const BlocksN& a) override { return down(a); }
    void from_host(std::span<const float> h, BlocksF& a) override { up(h, a); }
    void from_host(std::span<const std::uint8_t> h, BlocksU8& a) override {
        up(h, a);
    }
    void from_host(std::span<const double> h, BlocksD& a) override { up(h, a); }
    void from_host(std::span<const SizeType> h, BlocksN& a) override {
        up(h, a);
    }

    void block_medians(const BlockGrid& grid,
                       double min_good,
                       BlocksF& med,
                       BlocksU8& usable,
                       BlocksF& good) override {
        const SizeType nb = grid.nblocks;
        const Rows rows   = rows_for(grid.block, nb, 1);
        kernel_block_medians<<<rows.grid, kThreads, rows.smem, m_stream>>>(
            ptr(m_x), ptr(m_mask), to_dev(grid), min_good,
            std::min<SizeType>(grid.block, 3), dptr(med), dptr(usable),
            dptr(good), rows.scratch, rows.cap);
        cuda_utils::check_last_cuda_error("preprocess: block_medians");
    }

    void running_median(const BlocksF& v,
                        const BlocksU8& usable,
                        SizeType k,
                        BlocksF& out) override {
        const SizeType nb = v.size();
        std::array<unsigned long long, 2> fl{nb, 0};
        DVec<unsigned long long> d_fl(2);
        copy_up(fl.data(), ptr(d_fl), 2);
        kernel_first_last<<<grid_for(nb), 256, 0, m_stream>>>(dptr(usable), nb,
                                                              ptr(d_fl));
        cuda_utils::check_last_cuda_error("preprocess: first/last");
        copy_down(ptr(d_fl), fl.data(), 2);
        if (fl[0] == nb) {
            throw std::invalid_argument(
                "preprocess: no usable block statistics");
        }
        const SizeType first = fl[0];
        const SizeType last  = fl[1];
        auto have            = blocks_u8(nb);
        const SizeType half  = k / 2;
        const Rows rows      = rows_for((2 * half) + 1, nb, 1);
        kernel_running_median<<<rows.grid, kThreads, rows.smem, m_stream>>>(
            dptr(v), dptr(usable), nb, half, first, last, dptr(out),
            dptr(*have), rows.scratch, rows.cap);
        cuda_utils::check_last_cuda_error("preprocess: running_median");
        fill_holes(out, *have);
    }

    void block_variances(const BlockGrid& grid,
                         const BlocksF& mu,
                         double min_good,
                         BlocksF& var,
                         BlocksU8& usable) override {
        const SizeType nb = grid.nblocks;
        const Rows rows   = rows_for(grid.block, nb, 2);
        kernel_block_variances<<<rows.grid, kThreads, rows.smem, m_stream>>>(
            ptr(m_x), ptr(m_mask), to_dev(grid), dptr(mu), min_good, dptr(var),
            dptr(usable), rows.scratch, rows.cap);
        cuda_utils::check_last_cuda_error("preprocess: block_variances");
    }

    void whiten(const BlockGrid& grid,
                const BlocksF& mu,
                const BlocksF& var) override {
        const SizeType nb = grid.nblocks;
        kernel_whiten<<<grid_blocks(nb), kThreads, 0, m_stream>>>(
            ptr(m_x), to_dev(grid), dptr(mu), dptr(var), ptr(m_z),
            m_exact_whiten);
        cuda_utils::check_last_cuda_error("preprocess: whiten");
    }

    void flag_sums(const BlockGrid& g,
                   float clip,
                   BlocksN& cnt,
                   BlocksD& s1,
                   BlocksD& s2) override {
        const SizeType nb = g.nblocks;
        kernel_flag_sums<<<grid_for(nb), kThreads, 0, m_stream>>>(
            ptr(m_z), ptr(m_mask), to_dev(g), 0, nb, clip, dptr(cnt), dptr(s1),
            dptr(s2));
        cuda_utils::check_last_cuda_error("preprocess: flag_sums");
    }

    SizeType count_valid() override { return count_eq(ptr(m_mask), m_n, 1U); }

    void mask_blocks(const BlockGrid& g, const BlocksU8& bad) override {
        kernel_mask_blocks<<<grid_for(m_n), 256, 0, m_stream>>>(
            ptr(m_mask), m_n, g.block, dptr(bad));
        cuda_utils::check_last_cuda_error("preprocess: mask_blocks");
    }

    SizeType zap(const BlockGrid& grid,
                 const BlocksF& mu,
                 const BlocksF& var,
                 double tsamp,
                 const PreprocessOptions& o) override {
        const SizeType n     = m_n;
        const SizeType n_fft = zap_fft_length(n);
        const SizeType nf    = (n_fft / 2) + 1;
        allocate_zap(n_fft, nf, o.zap_whiten_bins);
        // The noise seed follows the input (x is still the raw series), so
        // a rerun on the same data reproduces the output bit for bit.
        const std::uint64_t seed =
            o.zap_seed ? *o.zap_seed
                       : (o.zap_mode == ZapMode::kNoise ? data_seed()
                                                        : std::uint64_t{0});
        whiten(grid, mu, var);
        const float clip =
            o.clip_sigma > 0.0 ? static_cast<float>(o.clip_sigma) : 0.0F;
        kernel_zap_prepare<<<grid_for(n), 256, 0, m_stream>>>(
            ptr(m_z), ptr(m_mask), n, clip);
        cuda_utils::check_last_cuda_error("preprocess: zap_prepare");
        if (n_fft > n) {
            cuda_utils::check_cuda_call(
                cudaMemcpyAsync(ptr(m_fft_z), ptr(m_z), n * sizeof(float),
                                cudaMemcpyDeviceToDevice, m_stream),
                "preprocess: zap pad copy");
            cuda_utils::check_cuda_call(
                cudaMemsetAsync(ptr(m_fft_z) + n, 0,
                                (n_fft - n) * sizeof(float), m_stream),
                "preprocess: zap pad zero");
            cuda_utils::check_cuda_call(
                cudaMemcpyAsync(ptr(m_fft_mask), ptr(m_mask), n,
                                cudaMemcpyDeviceToDevice, m_stream),
                "preprocess: zap pad mask copy");
            cuda_utils::check_cuda_call(
                cudaMemsetAsync(ptr(m_fft_mask) + n, 0, n_fft - n, m_stream),
                "preprocess: zap pad mask zero");
        }
        const SizeType n_zapped = zap_spectrum(tsamp, o, seed);
        if (n_fft > n && n_zapped > 0) {
            cuda_utils::check_cuda_call(
                cudaMemcpyAsync(ptr(m_z), ptr(m_fft_z), n * sizeof(float),
                                cudaMemcpyDeviceToDevice, m_stream),
                "preprocess: zap unpad copy");
        }
        const SizeType nb = grid.nblocks;
        kernel_zap_restore<<<grid_blocks(nb), kThreads, 0, m_stream>>>(
            ptr(m_x), ptr(m_z), ptr(m_mask), to_dev(grid), dptr(mu), dptr(var),
            n_zapped > 0);
        cuda_utils::check_last_cuda_error("preprocess: zap_restore");
        return n_zapped;
    }

    std::vector<PreprocessReport::ZapBand>
    zap_check(double tsamp, const PreprocessOptions& o) override {
        const SizeType n  = m_n_fft;
        const SizeType nf = (n / 2) + 1;
        // x holds ts_e after output().
        const float* x_ptr = ptr(m_x);
        if (m_n_fft > m_n) {
            cuda_utils::check_cuda_call(
                cudaMemcpyAsync(ptr(m_fft_z), ptr(m_x), m_n * sizeof(float),
                                cudaMemcpyDeviceToDevice, m_stream),
                "preprocess: zap_check pad copy");
            cuda_utils::check_cuda_call(
                cudaMemsetAsync(ptr(m_fft_z) + m_n, 0,
                                (m_n_fft - m_n) * sizeof(float), m_stream),
                "preprocess: zap_check pad zero");
            x_ptr = ptr(m_fft_z);
        }
        m_fft->rfft(x_ptr, ptr(m_spec));
        kernel_power<<<grid_for(nf), 256, 0, m_stream>>>(ptr(m_spec), nf,
                                                         ptr(m_power));
        kernel_valid_from<<<grid_for(nf), 256, 0, m_stream>>>(
            ptr(m_flagged), nf, 1, ptr(m_valid));
        cuda_utils::check_last_cuda_error("preprocess: zap_check power");
        local_mean_power(nf, o.zap_whiten_bins, ptr(m_valid));
        kernel_whiten_power<<<grid_for(nf), 256, 0, m_stream>>>(
            ptr(m_power), ptr(m_mean), nf);
        cuda_utils::check_last_cuda_error("preprocess: zap_check whiten");

        // Bins of each band, as the host's walk over k assigns them.
        const double t_obs   = static_cast<double>(n) * tsamp;
        const auto edges     = zap_band_edges(0.5 / tsamp);
        const SizeType nband = edges.size() - 1;
        const auto first_bin = [&](double edge) {
            auto k =
                static_cast<SizeType>(std::max(std::ceil(edge * t_obs), 1.0));
            while (k > 1 && static_cast<double>(k - 1) / t_obs >= edge) {
                --k;
            }
            while (k < nf && static_cast<double>(k) / t_obs < edge) {
                ++k;
            }
            return std::min(k, nf);
        };
        std::vector<SizeType> lo(nband);
        std::vector<SizeType> hi(nband);
        lo[0] = 1;
        for (SizeType i = 1; i < nband; ++i) {
            lo[i]     = std::max(first_bin(edges[i]), lo[i - 1]);
            hi[i - 1] = lo[i];
        }
        hi[nband - 1] = nf;
        DVec<SizeType> d_lo(nband);
        DVec<SizeType> d_hi(nband);
        DVec<double> d_sums(2 * nband);
        DVec<unsigned long long> d_counts(2 * nband);
        copy_up(lo.data(), ptr(d_lo), nband);
        copy_up(hi.data(), ptr(d_hi), nband);
        kernel_band_sums<<<static_cast<unsigned int>(nband), kThreads, 0,
                           m_stream>>>(ptr(m_power), ptr(m_flagged), ptr(d_lo),
                                       ptr(d_hi), ptr(d_sums), ptr(d_counts));
        cuda_utils::check_last_cuda_error("preprocess: zap_check bands");
        std::vector<double> sums(2 * nband);
        std::vector<unsigned long long> counts(2 * nband);
        copy_down(ptr(d_sums), sums.data(), 2 * nband);
        copy_down(ptr(d_counts), counts.data(), 2 * nband);
        release_zap();
        std::vector<PreprocessReport::ZapBand> out;
        for (SizeType i = 0; i < nband; ++i) {
            const double s_in  = sums[2 * i];
            const double s_out = sums[(2 * i) + 1];
            const auto c_in    = static_cast<SizeType>(counts[2 * i]);
            const auto c_out   = static_cast<SizeType>(counts[(2 * i) + 1]);
            if (c_in == 0 || c_out == 0 || !(s_out > 0.0)) {
                continue;
            }
            out.push_back(
                {.f_lo        = edges[i],
                 .f_hi        = edges[i + 1],
                 .n_zapped    = c_in,
                 .power_ratio = (s_in / static_cast<double>(c_in)) /
                                (s_out / static_cast<double>(c_out))});
        }
        return out;
    }

    std::pair<SizeType, SizeType> output(const BlockGrid& grid,
                                         const BlocksF& mu,
                                         const BlocksF& var,
                                         float cf,
                                         float clip2,
                                         bool mult) override {
        const SizeType nb = grid.nblocks;
        auto counts       = blocks_n(2 * nb);
        kernel_output<<<grid_blocks(nb), kThreads, 0, m_stream>>>(
            ptr(m_x), ptr(m_z), ptr(m_mask), to_dev(grid), dptr(mu), dptr(var),
            cf, clip2, mult, dptr(*counts), dptr(*counts) + nb);
        cuda_utils::check_last_cuda_error("preprocess: output");
        const auto sums = sum_pairs(dptr(*counts), nb);
        if (!m_resident) {
            copy_down(ptr(m_x), m_ts_e.data(), m_n);
            copy_down(ptr(m_z), m_ts_v.data(), m_n);
        }
        return sums;
    }

    /// The output (ts_e, ts_v) of a resident engine, moved out after
    /// run_robust().
    std::pair<DVec<float>, DVec<float>> take_output() {
        return {std::move(m_x), std::move(m_z)};
    }

    void diff_block_medians(const BlockGrid& grid,
                            BlocksF& med,
                            BlocksU8& usable) override {
        const SizeType nb = grid.nblocks;
        const Rows rows   = rows_for(grid.block, nb, 1);
        kernel_diff_block_medians<<<rows.grid, kThreads, rows.smem, m_stream>>>(
            ptr(m_x), ptr(m_mask), to_dev(grid), dptr(med), dptr(usable),
            rows.scratch, rows.cap);
        cuda_utils::check_last_cuda_error("preprocess: diff_block_medians");
    }

    void local_clip(const BlockGrid& g, float clip) override {
        const Rows rows = rows_for(g.block, g.nblocks, 1);
        kernel_local_clip<<<rows.grid, kThreads, rows.smem, m_stream>>>(
            ptr(m_z), ptr(m_mask), to_dev(g), clip, rows.scratch, rows.cap);
        cuda_utils::check_last_cuda_error("preprocess: local_clip");
    }

    OctaveStats octaves(double max_scale) override {
        const SizeType k_total = octave_count(m_n, max_scale);
        if (k_total == 0) {
            return {};
        }
        const SizeType j_cut    = std::min<SizeType>(kOctMaxJ, k_total);
        const bool need_coarse  = k_total > j_cut;
        const SizeType m_coarse = need_coarse ? (m_n >> j_cut) : SizeType{0};

        auto coarse_cur = blocks_d(m_coarse);
        auto coarse_val = blocks_d(m_coarse);
        auto d_hist     = blocks_n(j_cut * 256);
        auto d_lo       = blocks_n(j_cut);
        auto d_hi       = blocks_n(j_cut);
        DVec<OctPassParams> d_params(1);
        DVec<OctState> d_state(1);

        OctPassParams params{};
        params.j_cut        = static_cast<int>(j_cut);
        params.active_max_j = static_cast<int>(j_cut) - 1;
        params.shift        = 56;
        params.write_coarse = need_coarse;
        for (SizeType j = 0; j < kOctMaxJ; ++j) {
            params.mode[j] = j < j_cut ? kOctHist : kOctDone;
        }
        copy_up(&params, ptr(d_params), 1);
        cuda_utils::check_cuda_call(
            cudaMemsetAsync(ptr(d_state), 0, sizeof(OctState), m_stream));

        static_assert(sizeof(SizeType) == sizeof(unsigned long long));
        auto* hist = reinterpret_cast<unsigned long long*>(dptr(*d_hist));
        auto* lo   = reinterpret_cast<unsigned long long*>(dptr(*d_lo));
        auto* hi   = reinterpret_cast<unsigned long long*>(dptr(*d_hi));
        const SizeType n_tiles = (m_n + kOctTile - 1) / kOctTile;
        const auto grid =
            static_cast<unsigned int>(std::min<SizeType>(n_tiles, 4 * m_sms));
        // Eight 8-bit passes; the bookkeeping between them runs on the
        // device, so the passes queue without a round trip.
        for (int pass = 0; pass < 8; ++pass) {
            cuda_utils::check_cuda_call(cudaMemsetAsync(
                hist, 0, j_cut * 256 * sizeof(unsigned long long), m_stream));
            kernel_octave_radix_pass<<<grid, kOctThreads, 0, m_stream>>>(
                ptr(m_z), ptr(m_mask), m_n, ptr(d_params), hist, lo, hi,
                need_coarse ? dptr(*coarse_cur) : nullptr,
                need_coarse ? dptr(*coarse_val) : nullptr);
            kernel_octave_step<<<1, 1, 0, m_stream>>>(
                pass, hist, lo, hi, ptr(d_params), ptr(d_state));
            cuda_utils::check_last_cuda_error("preprocess: octave_variances");
        }
        OctState state{};
        copy_down(ptr(d_state), &state, 1);

        OctaveStats out;
        for (SizeType j = 0; j < j_cut; ++j) {
            if (state.cnt[j] < kOctMinTriple) {
                continue;
            }
            const double lo_v = std::bit_cast<double>(
                static_cast<std::uint64_t>(state.lo_key[j]));
            const double hi_v = std::bit_cast<double>(
                static_cast<std::uint64_t>(state.hi_key[j]));
            const double med =
                (state.cnt[j] % 2 == 1) ? hi_v : (0.5 * (lo_v + hi_v));
            const auto b = static_cast<double>(SizeType{1}
                                               << static_cast<unsigned int>(j));
            out.scale.push_back(b);
            out.var.push_back(octave_var_from_median(b, med));
            out.count.push_back(static_cast<double>(state.cnt[j]));
        }
        if (need_coarse) {
            octave_tail(*coarse_cur, *coarse_val,
                        static_cast<double>(SizeType{1} << j_cut), max_scale,
                        out);
        }
        return out;
    }

    /// octave_variances_from_level() on the device: the levels from
    /// (@p cur, @p val) at @p start_scale samples; only each level's
    /// median and count come to the host.
    void octave_tail(BlocksD& cur,
                     BlocksD& val,
                     double start_scale,
                     double max_scale,
                     OctaveStats& out) {
        SizeType m = cur.size();
        auto cur2  = blocks_d(m / 2);
        auto val2  = blocks_d(m / 2);
        auto d2    = blocks_d(m);
        auto flag  = blocks_u8(m);
        auto keep  = blocks_d(m);
        double* pc = dptr(cur);
        double* pv = dptr(val);
        double* qc = dptr(*cur2);
        double* qv = dptr(*val2);
        double b   = start_scale;
        while (m >= kOctaveMinLevel && b <= max_scale) {
            if (m > 2) {
                kernel_octave_tail_d2<<<grid_for(m), 256, 0, m_stream>>>(
                    pc, pv, m, dptr(*d2), dptr(*flag));
                cuda_utils::check_last_cuda_error("preprocess: octave tail");
                const SizeType cnt =
                    select(dptr(*d2), dptr(*flag), m - 2, dptr(*keep));
                if (cnt >= kOctaveMinTriples) {
                    out.scale.push_back(b);
                    out.var.push_back(octave_var_from_median(
                        b, median_dev(dptr(*keep), cnt)));
                    out.count.push_back(static_cast<double>(cnt));
                }
            }
            const SizeType h = m / 2;
            kernel_octave_tail_coarsen<<<grid_for(h), 256, 0, m_stream>>>(
                pc, pv, h, qc, qv);
            cuda_utils::check_last_cuda_error("preprocess: octave coarsen");
            std::swap(pc, qc);
            std::swap(pv, qv);
            m = h;
            b *= 2.0;
        }
    }

    void lowpass_input(SizeType block, BlocksD& zb) override {
        const BlockGrid gb(m_n, block);
        const SizeType nbk = zb.size();
        auto cnt           = blocks_n(gb.nblocks);
        auto s1            = blocks_d(gb.nblocks);
        auto s2            = blocks_d(gb.nblocks);
        flag_sums(gb, 0.0F, *cnt, *s1, *s2);
        auto have = blocks_u8(nbk);
        kernel_lowpass_means<<<grid_for(nbk), 256, 0, m_stream>>>(
            dptr(*cnt), dptr(*s1), nbk, std::max<SizeType>(block / 2, 1),
            dptr(zb), dptr(*have));
        cuda_utils::check_last_cuda_error("preprocess: lowpass means");
        auto prev1 = blocks_n(nbk);
        auto next  = blocks_n(nbk);
        hole_scans(*have, *prev1, *next);
        kernel_anchored_fill<<<grid_for(nbk), 256, 0, m_stream>>>(
            dptr(zb), dptr(*have), dptr(*prev1), dptr(*next), nbk);
        cuda_utils::check_last_cuda_error("preprocess: anchored fill");
    }

    void lowpass_remove(const LowpassScan& sc,
                        const BlocksD& zb,
                        BlocksD& lb) override {
        const SizeType m  = sc.size();
        const SizeType nc = sc.chunks();
        if (m == 0 || sc.n == 0) {
            return;
        }
        auto ab   = blocks_d(2);
        auto y    = blocks_d(m);
        auto ends = blocks_d((2 * nc) + 1);
        kernel_scan_pivots<<<1, 32, 0, m_stream>>>(sc, dptr(zb), dptr(*ab));
        cuda_utils::check_last_cuda_error("preprocess: scan pivots");
        kernel_scan_pad<<<grid_for(m), 256, 0, m_stream>>>(sc, dptr(zb),
                                                           dptr(*ab), dptr(*y));
        cuda_utils::check_last_cuda_error("preprocess: scan pad");
        const auto gc = static_cast<unsigned int>((nc + 63) / 64);
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& s : sc.sec) {
                kernel_scan_ends<<<gc, 64, 0, m_stream>>>(s, dptr(*y), m, nc,
                                                          dptr(*ends));
                kernel_scan_carry<<<1, 32, 0, m_stream>>>(s, dptr(*y),
                                                          dptr(*ends), nc);
                kernel_scan_apply<<<gc, 64, 0, m_stream>>>(s, dptr(*y), m, nc,
                                                           dptr(*ends));
                cuda_utils::check_last_cuda_error("preprocess: scan section");
            }
            const auto pol = on_stream(m_scratch_alloc, m_stream);
            thrust::reverse(pol, dptr(*y), dptr(*y) + m);
        }
        kernel_scan_out<<<grid_for(sc.n), 256, 0, m_stream>>>(
            dptr(zb), dptr(*y), sc.n, sc.npad, dptr(lb));
        cuda_utils::check_last_cuda_error("preprocess: scan out");
    }

    void subtract_lowpass(const BlockGrid& grid,
                          const BlocksF* var,
                          SizeType block,
                          const BlocksD* lb) override {
        if (var == nullptr && lb == nullptr) {
            cuda_utils::check_cuda_call(
                cudaMemcpyAsync(ptr(m_x), ptr(m_z), m_n * sizeof(float),
                                cudaMemcpyDeviceToDevice, m_stream),
                "preprocess: subtract_lowpass copy");
            return;
        }
        kernel_subtract_lowpass<<<grid_for(m_n), 256, 0, m_stream>>>(
            ptr(m_x), ptr(m_z), to_dev(grid),
            var != nullptr ? dptr(*var) : nullptr, block,
            lb != nullptr ? dptr(*lb) : nullptr, lb != nullptr ? lb->size() : 0,
            0, 0, m_n);
        cuda_utils::check_last_cuda_error("preprocess: subtract_lowpass");
    }

    // --- Block-level steps ---

    void fill_holes(BlocksF& v, const BlocksU8& have) override {
        const SizeType n = v.size();
        if (n == 0) {
            return;
        }
        auto prev1 = blocks_n(n);
        auto next  = blocks_n(n);
        hole_scans(have, *prev1, *next);
        SizeType last = 0;
        copy_down(dptr(*prev1) + (n - 1), &last, 1);
        if (last == 0) {
            throw std::invalid_argument(
                "preprocess: no usable block statistics");
        }
        kernel_fill_holes<<<grid_for(n), 256, 0, m_stream>>>(
            dptr(v), dptr(have), dptr(*prev1), dptr(*next), n);
        cuda_utils::check_last_cuda_error("preprocess: fill_holes");
    }
    void set_all(BlocksU8& u, std::uint8_t value) override {
        cuda_utils::check_cuda_call(
            cudaMemsetAsync(dptr(u), value, u.size(), m_stream),
            "preprocess: set_all");
    }
    void reflected_running_mean(const BlocksF& v,
                                SizeType k,
                                BlocksF& out) override {
        const SizeType n    = v.size();
        const SizeType half = k / 2;
        if (half == 0 || n < 2) {
            cuda_utils::check_cuda_call(
                cudaMemcpyAsync(dptr(out), dptr(v), n * sizeof(float),
                                cudaMemcpyDeviceToDevice, m_stream),
                "preprocess: running mean copy");
            return;
        }
        auto prefix = blocks_d(n + (2 * half) + 1);
        kernel_reflect_prefix<<<1, 1, 0, m_stream>>>(
            dptr(v), static_cast<std::int64_t>(n),
            static_cast<std::int64_t>(half), dptr(*prefix));
        kernel_reflect_out<<<grid_for(n), 256, 0, m_stream>>>(
            dptr(*prefix), n, half, 1.0 / static_cast<double>((2 * half) + 1),
            dptr(out));
        cuda_utils::check_last_cuda_error("preprocess: reflected mean");
    }
    void masked_running_mean(const BlocksF& v,
                             const BlocksU8& usable,
                             SizeType k,
                             BlocksF& out) override {
        const SizeType n = v.size();
        auto sum         = blocks_d(n + 1);
        auto cnt         = blocks_n(n + 1);
        auto have        = blocks_u8(n);
        kernel_masked_prefix<<<1, 1, 0, m_stream>>>(dptr(v), dptr(usable), n,
                                                    dptr(*sum), dptr(*cnt));
        kernel_masked_mean_out<<<grid_for(n), 256, 0, m_stream>>>(
            dptr(*sum), dptr(*cnt), n, k / 2, dptr(out), dptr(*have));
        cuda_utils::check_last_cuda_error("preprocess: masked mean");
        fill_holes(out, *have);
    }
    std::optional<double> median_where(const BlocksF& v,
                                       const BlocksU8* usable) override {
        const SizeType n = v.size();
        auto buf         = blocks_d(n);
        const auto conv  = thrust::make_transform_iterator(dptr(v), ToDouble{});
        SizeType m       = n;
        const auto pol   = on_stream(m_scratch_alloc, m_stream);
        if (usable != nullptr) {
            m = static_cast<SizeType>(thrust::copy_if(pol, conv, conv + n,
                                                      dptr(*usable), dptr(*buf),
                                                      NonZero{}) -
                                      dptr(*buf));
        } else {
            thrust::copy(pol, conv, conv + n, dptr(*buf));
        }
        if (m == 0) {
            return std::nullopt;
        }
        return median_dev(dptr(*buf), m);
    }
    void white_level(BlocksF& med, BlocksU8& usable) override {
        kernel_white_level<<<grid_for(med.size()), 256, 0, m_stream>>>(
            dptr(med), dptr(usable), med.size());
        cuda_utils::check_last_cuda_error("preprocess: white_level");
    }
    void floor_values(BlocksF& v, float floor, bool square) override {
        kernel_floor_values<<<grid_for(v.size()), 256, 0, m_stream>>>(
            dptr(v), v.size(), floor, square);
        cuda_utils::check_last_cuda_error("preprocess: floor_values");
    }
    void multiply(BlocksF& v, const BlocksF& w) override {
        kernel_multiply<<<grid_for(v.size()), 256, 0, m_stream>>>(
            dptr(v), dptr(w), v.size());
        cuda_utils::check_last_cuda_error("preprocess: multiply");
    }
    void undither_variance(BlocksF& var, double q2) override {
        kernel_undither_variance<<<grid_for(var.size()), 256, 0, m_stream>>>(
            dptr(var), var.size(), q2);
        cuda_utils::check_last_cuda_error("preprocess: undither_variance");
    }
    std::optional<double> norm_median(const BlocksF& mu,
                                      const BlocksF& var,
                                      const BlocksF& good,
                                      bool mult) override {
        const SizeType n = var.size();
        auto info        = blocks_d(n);
        auto flag        = blocks_u8(n);
        auto buf         = blocks_d(n);
        kernel_norm_info<<<grid_for(n), 256, 0, m_stream>>>(
            dptr(mu), dptr(var), dptr(good), n, mult, dptr(*info), dptr(*flag));
        cuda_utils::check_last_cuda_error("preprocess: norm info");
        const SizeType m = select(dptr(*info), dptr(*flag), n, dptr(*buf));
        if (m == 0) {
            return std::nullopt;
        }
        return median_dev(dptr(*buf), m);
    }
    float min_value(const BlocksF& v) override {
        const auto pol = on_stream(m_scratch_alloc, m_stream);
        return thrust::reduce(pol, dptr(v), dptr(v) + v.size(),
                              std::numeric_limits<float>::max(),
                              thrust::minimum<float>());
    }
    void flag_decisions(const BlockGrid& g,
                        const BlocksN& cnt,
                        const BlocksD& s1,
                        const BlocksD& s2,
                        double nsigma,
                        double min_good,
                        BlocksU8& bad) override {
        const SizeType nb = g.nblocks;
        auto sm           = blocks_d(nb);
        auto sv           = blocks_d(nb);
        auto ok           = blocks_u8(nb);
        kernel_flag_stats<<<grid_for(nb), 256, 0, m_stream>>>(
            to_dev(g), dptr(cnt), dptr(s1), dptr(s2), min_good, dptr(*sm),
            dptr(*sv), dptr(*ok), dptr(bad));
        cuda_utils::check_last_cuda_error("preprocess: flag stats");
        auto vm          = blocks_d(nb);
        auto vv          = blocks_d(nb);
        const SizeType m = select(dptr(*sm), dptr(*ok), nb, dptr(*vm));
        if (m == 0) {
            return;
        }
        select(dptr(*sv), dptr(*ok), nb, dptr(*vv));
        auto scratch    = blocks_d(m);
        const double cm = median_copy(dptr(*vm), m, dptr(*scratch));
        const double cv = median_copy(dptr(*vv), m, dptr(*scratch));
        const double spm =
            std::max(spread(dptr(*vm), m, cm, dptr(*scratch)), 1.0);
        const double spv =
            std::max(spread(dptr(*vv), m, cv, dptr(*scratch)), 1.0);
        kernel_flag_final<<<grid_for(nb), 256, 0, m_stream>>>(
            dptr(*sm), dptr(*sv), nb, cm, cv, nsigma * spm, nsigma * spv,
            dptr(bad));
        cuda_utils::check_last_cuda_error("preprocess: flag final");
    }
    void central_decisions(const BlockGrid& g,
                           const BlocksN& cnt,
                           const BlocksD& s1,
                           const BlocksD& s2,
                           double nsigma,
                           double min_good,
                           BlocksU8& bad) override {
        const SizeType nb = g.nblocks;
        auto st           = blocks_d(nb);
        auto ok           = blocks_u8(nb);
        kernel_central_stats<<<grid_for(nb), 256, 0, m_stream>>>(
            to_dev(g), dptr(cnt), dptr(s1), dptr(s2), min_good, dptr(*st),
            dptr(*ok));
        cuda_utils::check_last_cuda_error("preprocess: central stats");
        auto v           = blocks_d(nb);
        const SizeType m = select(dptr(*st), dptr(*ok), nb, dptr(*v));
        if (m == 0) {
            set_all(bad, 1U);
            return;
        }
        auto scratch     = blocks_d(m);
        const double med = median_copy(dptr(*v), m, dptr(*scratch));
        const double sprd =
            std::max(spread(dptr(*v), m, med, dptr(*scratch)), 1.0);
        kernel_central_final<<<grid_for(nb), 256, 0, m_stream>>>(
            dptr(*st), dptr(*ok), nb, med, nsigma * sprd, dptr(bad));
        cuda_utils::check_last_cuda_error("preprocess: central final");
    }

    void apply_dither(float q, std::uint64_t key) override {
        kernel_add_dither<<<grid_for(m_n), 256, 0, m_stream>>>(ptr(m_x), m_n, q,
                                                               key);
        cuda_utils::check_last_cuda_error("preprocess: dither");
    }

    void restore_raw(bool /*release_backup*/) override {
        copy_up(m_raw.data(), ptr(m_x), m_n);
    }

    std::span<const float> host_input() const override { return m_raw; }

    SizeType nsamps() const override { return m_n; }

    SizeType longest_zero_run() override {
        // On the device (ts_v may stay there): per-chunk runs, combined in
        // order by one thread.
        constexpr SizeType kChunk = 4096;
        const SizeType nchunks    = (m_n + kChunk - 1) / kChunk;
        DVec<SizeType> d(3 * nchunks);
        kernel_zero_runs<<<grid_for(nchunks), 256, 0, m_stream>>>(
            ptr(m_z), m_n, kChunk, nchunks, ptr(d), ptr(d) + nchunks,
            ptr(d) + (2 * nchunks));
        cuda_utils::check_last_cuda_error("preprocess: zero runs");
        DVec<SizeType> d_best(1);
        kernel_combine_zero_runs<<<1, 1, 0, m_stream>>>(ptr(d), m_n, kChunk,
                                                        nchunks, ptr(d_best));
        cuda_utils::check_last_cuda_error("preprocess: combine zero runs");
        SizeType best = 0;
        copy_down(ptr(d_best), &best, 1);
        return best;
    }

private:
    /// Launch shape of a per-row kernel.
    struct Rows {
        unsigned int grid;
        SizeType smem;
        float* scratch;
        SizeType cap;
    };

    SizeType m_n;
    std::span<const float> m_raw; ///< host input, read by host_input()
    int m_device;
    bool m_resident;     ///< output stays on the device (take_output())
    bool m_exact_whiten; ///< double sqrt/div in whiten (red-noise path)
    std::span<float> m_ts_e;
    std::span<float> m_ts_v;
    DVec<float> m_x;
    DVec<float> m_z;
    DVec<std::uint8_t> m_mask;
    DVec<float> m_scratch;
    cuda_utils::ScopedStream m_owned_stream;
    cudaStream_t m_stream; ///< m_owned_stream's
    StreamScratch m_scratch_alloc;
    SizeType m_sms{1};

    // --- Spectral zap state: allocated by zap(), released by zap_check()
    // (or the destructor). flagged survives for the self-check.
    SizeType m_n_fft{0};
    std::optional<math::LongRealFFT> m_fft;
    DVec<float> m_fft_z;
    DVec<std::uint8_t> m_fft_mask;
    DVec<ComplexTypeCUDA> m_spec;
    DVec<float> m_power;
    DVec<float> m_mean;
    DVec<std::uint8_t> m_zapf;
    DVec<std::uint8_t> m_window;
    DVec<std::uint8_t> m_valid;
    DVec<std::uint8_t> m_flagged;
    DVec<float> m_lut;
    DVec<unsigned long long> m_count;

    /// Device bytes the zap needs on top of the series (docs/memory.md):
    /// per bin the spectrum, power, mean and four flag bytes; the block
    /// arrays of the local mean power (10 bytes per block, plus long-row
    /// scratch); the cuFFT work area, optional 7-smooth padding buffers and
    /// the noise table; 256 MB of slack for cuFFT's plan tables, temporaries
    /// and allocation granularity (measured: about 50 MB above the counted
    /// bytes at 2^26 and 2^27).
    [[nodiscard]] SizeType zap_bytes(SizeType n_fft,
                                     SizeType whiten_bins) const {
        const SizeType nf  = (n_fft / 2) + 1;
        const PowerGrid pg = power_grid(whiten_bins, nf);
        const SizeType nb  = (nf + pg.block - 1) / pg.block;
        const SizeType scratch =
            pg.block > kSmemCap ? 4 * m_sms * 2 * pg.block * sizeof(float) : 0;
        const SizeType pad =
            n_fft > m_n ? n_fft * (sizeof(float) + sizeof(std::uint8_t)) : 0;
        return (nf * (sizeof(ComplexTypeCUDA) + (2 * sizeof(float)) + 4)) +
               (nb * 10) + scratch + pad +
               math::LongRealFFT::workspace_bytes(n_fft) + kNormalLutBytes +
               (SizeType{1} << 28U);
    }
    static constexpr SizeType kNormalLutBytes =
        math::kNormalLutSize * sizeof(float);

    void allocate_zap(SizeType n_fft, SizeType nf, SizeType whiten_bins) {
        const SizeType need = zap_bytes(n_fft, whiten_bins);
        std::size_t free_b  = 0;
        std::size_t total_b = 0;
        cuda_utils::check_cuda_call(cudaMemGetInfo(&free_b, &total_b),
                                    "preprocess: cudaMemGetInfo failed");
        if (need > free_b) {
            throw std::runtime_error(fmt::format(
                "preprocess: the spectral zap of {} samples needs {:.2f} GB "
                "of device memory, but the device has {:.2f} GB free (CUDA "
                "searches zap on the GPU only)",
                m_n, static_cast<double>(need) / utils::kBytesPerGB,
                static_cast<double>(free_b) / utils::kBytesPerGB));
        }
        m_n_fft = n_fft;
        m_fft.emplace(n_fft, m_device, m_stream);
        if (n_fft > m_n) {
            m_fft_z.resize(n_fft);
            m_fft_mask.resize(n_fft);
        }
        m_spec.resize(nf);
        m_power.resize(nf);
        m_mean.resize(nf);
        m_zapf.resize(nf);
        m_window.resize(nf);
        m_valid.resize(nf);
        m_flagged.resize(nf);
        m_count.resize(1);
        const auto lut = zap_noise_lut();
        m_lut.resize(lut.size());
        copy_up(lut.data(), ptr(m_lut), lut.size());
    }

    void release_zap() {
        m_fft.reset();
        m_n_fft = 0;
        free_dvec(m_fft_z);
        free_dvec(m_fft_mask);
        free_dvec(m_spec);
        free_dvec(m_power);
        free_dvec(m_mean);
        free_dvec(m_zapf);
        free_dvec(m_window);
        free_dvec(m_valid);
        free_dvec(m_flagged);
        free_dvec(m_lut);
    }

    template <typename T> static void free_dvec(DVec<T>& v) {
        v.clear();
        v.shrink_to_fit();
    }

    /// data_seed() of x on the device: the chunk hashes, combined on the
    /// host.
    std::uint64_t data_seed() {
        const SizeType nchunks = (m_n + kZapSeedChunk - 1) / kZapSeedChunk;
        DVec<std::uint64_t> d_h(nchunks);
        kernel_chunk_hash<<<static_cast<unsigned int>((nchunks + 63) / 64), 64,
                            0, m_stream>>>(ptr(m_x), m_n, nchunks, ptr(d_h));
        cuda_utils::check_last_cuda_error("preprocess: chunk_hash");
        std::vector<std::uint64_t> h(nchunks);
        copy_down(ptr(d_h), h.data(), nchunks);
        return combine_chunk_hashes(m_n, h);
    }

    SizeType
    count_eq(const std::uint8_t* v, SizeType count, std::uint8_t value) {
        if (m_count.empty()) {
            m_count.resize(1);
        }
        cuda_utils::check_cuda_call(cudaMemsetAsync(
            ptr(m_count), 0, sizeof(unsigned long long), m_stream));
        kernel_count_eq<<<grid_for(count), 256, 0, m_stream>>>(v, count, value,
                                                               ptr(m_count));
        cuda_utils::check_last_cuda_error("preprocess: count");
        unsigned long long h = 0;
        copy_down(ptr(m_count), &h, 1);
        return static_cast<SizeType>(h);
    }

    /// local_mean_power() of m_power into m_mean: block medians of the
    /// bins with @p valid != 0 (all when null), their running median on the
    /// device with the host's hole filling, then interpolation / ln 2.
    void local_mean_power(SizeType nf,
                          SizeType whiten_bins,
                          const std::uint8_t* valid) {
        const PowerGrid pg = power_grid(whiten_bins, nf);
        const BlockGrid fgrid(nf, pg.block);
        const SizeType nb = fgrid.nblocks;
        auto med          = blocks_f(nb);
        auto good         = blocks_f(nb);
        auto usable       = blocks_u8(nb);
        const Rows rows   = rows_for(fgrid.block, nb, 1);
        kernel_block_medians<<<rows.grid, kThreads, rows.smem, m_stream>>>(
            ptr(m_power), valid, to_dev(fgrid), 0.0,
            std::min<SizeType>(fgrid.block, 3), dptr(*med), dptr(*usable),
            dptr(*good), rows.scratch, rows.cap);
        cuda_utils::check_last_cuda_error("preprocess: power medians");
        auto fmean = blocks_f(nb);
        running_median(*med, *usable, pg.k, *fmean);
        kernel_mean_interp<<<grid_blocks(nb), kThreads, 0, m_stream>>>(
            to_dev(fgrid), dptr(*fmean), ptr(m_mean));
        cuda_utils::check_last_cuda_error("preprocess: mean_interp");
    }

    /// zap_spectrum() on the device, on z_ptr (length m_n_fft) with sample
    /// mask mask_ptr (1 = valid; others are gaps or padding, zero in z).
    /// Fills m_flagged.
    SizeType
    zap_spectrum(double tsamp, const PreprocessOptions& o, std::uint64_t seed) {
        const SizeType n      = m_n_fft;
        const SizeType nf     = (n / 2) + 1;
        const unsigned int gf = grid_for(nf);
        float* z_ptr          = m_n_fft > m_n ? ptr(m_fft_z) : ptr(m_z);
        const std::uint8_t* mask_ptr =
            m_n_fft > m_n ? ptr(m_fft_mask) : ptr(m_mask);
        m_fft->rfft(z_ptr, ptr(m_spec));
        kernel_power<<<gf, 256, 0, m_stream>>>(ptr(m_spec), nf, ptr(m_power));
        const double t_obs = static_cast<double>(n) * tsamp;
        cuda_utils::check_cuda_call(
            cudaMemsetAsync(ptr(m_window), 0, nf, m_stream));
        const auto ranges = birdie_ranges(o.birdies, t_obs, nf);
        if (!ranges.empty()) {
            std::vector<SizeType> flat;
            flat.reserve(2 * ranges.size());
            for (const auto& r : ranges) {
                flat.push_back(r.lo);
                flat.push_back(r.hi);
            }
            DVec<SizeType> d_r(flat.size());
            copy_up(flat.data(), ptr(d_r), flat.size());
            kernel_mark_ranges<<<grid_blocks(ranges.size()), 256, 0,
                                 m_stream>>>(ptr(d_r), ranges.size(),
                                             ptr(m_window));
            // d_r is freed at scope end: finish the launch first.
            cuda_utils::check_cuda_call(cudaStreamSynchronize(m_stream));
        }
        cuda_utils::check_last_cuda_error("preprocess: zap power/windows");
        const bool hard = o.zap_mode != ZapMode::kPhaseKept;
        // The hard modes leave the birdie windows out of the medians.
        if (hard) {
            kernel_valid_from<<<gf, 256, 0, m_stream>>>(ptr(m_window), nf, 0,
                                                        ptr(m_valid));
        }
        local_mean_power(nf, o.zap_whiten_bins, hard ? ptr(m_valid) : nullptr);
        kernel_zap_flags<<<gf, 256, 0, m_stream>>>(
            ptr(m_power), ptr(m_mean), ptr(m_window), nf, o.zap_periodic,
            exp_power_threshold(o.zap_sigma), hard, ptr(m_zapf),
            ptr(m_flagged));
        cuda_utils::check_last_cuda_error("preprocess: zap flags");

        if (!hard) {
            cuda_utils::check_cuda_call(cudaMemsetAsync(
                ptr(m_count), 0, sizeof(unsigned long long), m_stream));
            kernel_phase_kept<<<gf, 256, 0, m_stream>>>(
                ptr(m_spec), ptr(m_mean), ptr(m_zapf), nf, ptr(m_count));
            cuda_utils::check_last_cuda_error("preprocess: phase_kept");
            unsigned long long nz = 0;
            copy_down(ptr(m_count), &nz, 1);
            if (nz > 0) {
                m_fft->irfft(ptr(m_spec), z_ptr);
            }
            return static_cast<SizeType>(nz);
        }

        const SizeType nzap = count_eq(ptr(m_zapf), nf, 1U);
        if (nzap == 0) {
            return 0;
        }
        // Gaps put a fraction of a removed line back; repeat the removal
        // (see zap_spectrum() on the host).
        const SizeType n_gap  = n - count_eq(mask_ptr, n, 1U);
        const bool gaps       = static_cast<double>(n_gap) >=
                                kZapMinGapFraction * static_cast<double>(n);
        const SizeType passes = gaps ? std::max<SizeType>(kZapGapPasses, 1) : 1;
        for (SizeType pass = 0; pass + 1 < passes; ++pass) {
            kernel_zero_zapped<<<gf, 256, 0, m_stream>>>(ptr(m_spec),
                                                         ptr(m_zapf), nf);
            m_fft->irfft(ptr(m_spec), z_ptr);
            kernel_zero_gaps<<<grid_for(n), 256, 0, m_stream>>>(z_ptr, mask_ptr,
                                                                n);
            m_fft->rfft(z_ptr, ptr(m_spec));
        }
        cuda_utils::check_last_cuda_error("preprocess: zap gap passes");
        if (passes > 1) {
            kernel_power<<<gf, 256, 0, m_stream>>>(ptr(m_spec), nf,
                                                   ptr(m_power));
            kernel_valid_from<<<gf, 256, 0, m_stream>>>(ptr(m_zapf), nf, 0,
                                                        ptr(m_valid));
            local_mean_power(nf, o.zap_whiten_bins, ptr(m_valid));
        }
        if (gaps) {
            raise_fill_for_gaps(nf, mask_ptr);
        }
        kernel_noise_fill<<<gf, 256, 0, m_stream>>>(
            ptr(m_spec), ptr(m_mean), ptr(m_zapf), nf,
            o.zap_mode == ZapMode::kNoise, n % 2 == 0, seed, ptr(m_lut));
        m_fft->irfft(ptr(m_spec), z_ptr);
        if (n_gap > 0) {
            kernel_zero_gaps<<<grid_for(n), 256, 0, m_stream>>>(z_ptr, mask_ptr,
                                                                n);
        }
        cuda_utils::check_last_cuda_error("preprocess: zap fill");
        return nzap;
    }

    /// Zeroing the gaps after the fill keeps only part of its in-window
    /// power (GapRetention); draws each flagged run that much stronger.
    void raise_fill_for_gaps(SizeType nf, const std::uint8_t* mask_ptr) {
        const SizeType block = gap_retention_block(m_n_fft);
        const SizeType nd    = m_n_fft / block;
        DVec<SizeType> d_cnt(nd);
        kernel_gap_counts<<<grid_blocks(nd), 256, 0, m_stream>>>(
            mask_ptr, nd, block, ptr(d_cnt));
        cuda_utils::check_last_cuda_error("preprocess: gap counts");
        std::vector<SizeType> cnt(nd);
        copy_down(ptr(d_cnt), cnt.data(), nd);
        std::vector<float> md(nd);
        for (SizeType j = 0; j < nd; ++j) {
            md[j] = static_cast<float>(cnt[j]) / static_cast<float>(block);
        }
        const GapRetention retention(md);
        // The runs of flagged bins [start, end), found on the device; only
        // their edges come to the host.
        const auto [starts, ends] = flagged_runs(ptr(m_zapf), nf);
        std::vector<SizeType> runs;
        std::vector<float> gains;
        runs.reserve(2 * starts.size());
        gains.reserve(starts.size());
        for (SizeType r = 0; r < starts.size(); ++r) {
            const double ret = retention(ends[r] - starts[r]);
            runs.push_back(starts[r]);
            runs.push_back(ends[r]);
            gains.push_back(ret > 0.0 ? static_cast<float>(1.0 / ret) : 1.0F);
        }
        if (gains.empty()) {
            return;
        }
        DVec<SizeType> d_runs(runs.size());
        DVec<float> d_gains(gains.size());
        copy_up(runs.data(), ptr(d_runs), runs.size());
        copy_up(gains.data(), ptr(d_gains), gains.size());
        kernel_scale_runs<<<grid_blocks(gains.size()), 256, 0, m_stream>>>(
            ptr(m_mean), ptr(d_runs), ptr(d_gains), gains.size());
        cuda_utils::check_last_cuda_error("preprocess: scale runs");
        cuda_utils::check_cuda_call(cudaStreamSynchronize(m_stream));
    }

    /// Rows of up to @p len values, @p arrays buffers each, for @p nrows
    /// rows: shared memory up to kSmemCap values, global scratch beyond.
    Rows rows_for(SizeType len, SizeType nrows, int arrays) {
        if (len <= kSmemCap) {
            return {.grid = grid_blocks(nrows),
                    .smem = static_cast<SizeType>(arrays) * len * sizeof(float),
                    .scratch = nullptr,
                    .cap     = len};
        }
        // Long rows: a few blocks per SM, each with its own scratch rows.
        const SizeType g = std::min<SizeType>(nrows, 4 * m_sms);
        if (m_scratch.size() < g * 2 * len) {
            sync("preprocess: scratch sync");
            m_scratch.resize(g * 2 * len);
        }
        return {.grid    = static_cast<unsigned int>(g),
                .smem    = 0,
                .scratch = ptr(m_scratch),
                .cap     = len};
    }

    static int current_device() {
        int dev = 0;
        cuda_utils::check_cuda_call(cudaGetDevice(&dev));
        return dev;
    }

    [[nodiscard]] static unsigned int grid_blocks(SizeType nrows) {
        return static_cast<unsigned int>(
            std::min<SizeType>(nrows, SizeType{1} << 30U));
    }

    [[nodiscard]] unsigned int grid_for(SizeType nthreads_total) const {
        const SizeType blocks = (nthreads_total + 255) / 256;
        return static_cast<unsigned int>(
            std::clamp<SizeType>(blocks, 1, 32 * m_sms));
    }

    template <typename T> std::vector<T> down(const BlockArray<T>& a) {
        std::vector<T> h(a.size());
        if (!h.empty()) {
            copy_down(dptr(a), h.data(), h.size());
        }
        return h;
    }

    template <typename T> void up(std::span<const T> h, BlockArray<T>& a) {
        if (h.size() != a.size()) {
            throw std::logic_error("preprocess: block array size mismatch");
        }
        if (!h.empty()) {
            copy_up(h.data(), dptr(a), h.size());
            sync("preprocess: block upload failed");
        }
    }

    /// For each entry: 1 + the index of the last entry at or before it with
    /// `have` (0 if none), and the index of the first at or after it (n if
    /// none).
    void hole_scans(const BlocksU8& have, BlocksN& prev1, BlocksN& next) {
        const SizeType n = have.size();
        const auto pol   = on_stream(m_scratch_alloc, m_stream);
        kernel_hole_index<<<grid_for(n), 256, 0, m_stream>>>(
            dptr(have), n, dptr(prev1), dptr(next));
        cuda_utils::check_last_cuda_error("preprocess: hole index");
        thrust::inclusive_scan(pol, dptr(prev1), dptr(prev1) + n, dptr(prev1),
                               thrust::maximum<SizeType>());
        const auto rb = thrust::make_reverse_iterator(dptr(next) + n);
        const auto re = thrust::make_reverse_iterator(dptr(next));
        thrust::inclusive_scan(pol, rb, re, rb, thrust::minimum<SizeType>());
    }

    /// Edges of the runs of nonzero flags over bins [1, nf): run starts and
    /// (exclusive) ends, in order.
    std::pair<std::vector<SizeType>, std::vector<SizeType>>
    flagged_runs(const std::uint8_t* flags, SizeType nf) {
        if (nf < 2) {
            return {};
        }
        const auto pol   = on_stream(m_scratch_alloc, m_stream);
        const auto first = thrust::make_counting_iterator<SizeType>(1);
        const auto ns    = static_cast<SizeType>(
            thrust::count_if(pol, first, first + (nf - 1), RunStart{flags}));
        if (ns == 0) {
            return {};
        }
        auto d_start     = blocks_n(ns);
        auto d_end       = blocks_n(ns);
        const auto s_end = thrust::copy_if(pol, first, first + (nf - 1),
                                           dptr(*d_start), RunStart{flags});
        const auto e_end =
            thrust::copy_if(pol, thrust::make_counting_iterator<SizeType>(2),
                            thrust::make_counting_iterator<SizeType>(nf + 1),
                            dptr(*d_end), RunEnd{flags, nf});
        const auto ns_copied = static_cast<SizeType>(s_end - dptr(*d_start));
        const auto ne        = static_cast<SizeType>(e_end - dptr(*d_end));
        if (ns_copied != ns || ne != ns) {
            throw std::logic_error("preprocess: zap run edges do not pair");
        }
        std::vector<SizeType> starts(ns);
        std::vector<SizeType> ends(ns);
        copy_down(dptr(*d_start), starts.data(), ns);
        copy_down(dptr(*d_end), ends.data(), ns);
        return {std::move(starts), std::move(ends)};
    }

    /// Median of v[0, n) on the device (reorders v): the middle pair of the
    /// sorted values, combined on the host as median_inplace() does.
    double median_dev(double* v, SizeType n) {
        thrust::sort(on_stream(m_scratch_alloc, m_stream), v, v + n);
        const SizeType h = n / 2;
        if (n % 2 == 1) {
            double hi = 0.0;
            copy_down(v + h, &hi, 1);
            return hi;
        }
        std::array<double, 2> mid{0.0, 0.0};
        copy_down(v + (h - 1), mid.data(), 2);
        return 0.5 * (mid[0] + mid[1]);
    }

    /// median_dev() of a copy of v[0, n) in @p scratch.
    double median_copy(const double* v, SizeType n, double* scratch) {
        cuda_utils::check_cuda_call(
            cudaMemcpyAsync(scratch, v, n * sizeof(double),
                            cudaMemcpyDeviceToDevice, m_stream),
            "preprocess: median copy");
        return median_dev(scratch, n);
    }

    /// robust_spread() of v[0, n) about @p med (scratch: n doubles).
    double spread(const double* v, SizeType n, double med, double* scratch) {
        kernel_abs_dev<<<grid_for(n), 256, 0, m_stream>>>(v, n, med, scratch);
        cuda_utils::check_last_cuda_error("preprocess: abs dev");
        return kMadScale * median_dev(scratch, n);
    }

    /// The entries of v[0, n) with flag != 0, in order, into @p out.
    SizeType
    select(const double* v, const std::uint8_t* flag, SizeType n, double* out) {
        const auto end = thrust::copy_if(on_stream(m_scratch_alloc, m_stream),
                                         v, v + n, flag, out, NonZero{});
        return static_cast<SizeType>(end - out);
    }

    /// Sums of v[0, nb) and of v[nb, 2 nb) on the device.
    std::pair<SizeType, SizeType> sum_pairs(const SizeType* v, SizeType nb) {
        const auto pol   = on_stream(m_scratch_alloc, m_stream);
        const SizeType a = thrust::reduce(pol, v, v + nb, SizeType{0});
        const SizeType b =
            thrust::reduce(pol, v + nb, v + (2 * nb), SizeType{0});
        return {a, b};
    }

    template <typename T> void copy_up(const T* h, T* d, SizeType count) {
        cuda_utils::check_cuda_call(cudaMemcpyAsync(d, h, count * sizeof(T),
                                                    cudaMemcpyHostToDevice,
                                                    m_stream),
                                    "preprocess: upload failed");
    }

    template <typename T> void copy_down(const T* d, T* h, SizeType count) {
        cuda_utils::check_cuda_call(cudaMemcpyAsync(h, d, count * sizeof(T),
                                                    cudaMemcpyDeviceToHost,
                                                    m_stream),
                                    "preprocess: download failed");
        sync("preprocess: synchronize failed");
    }

    /// Waits for m_stream. The driver stages a pageable copy_up() source
    /// before the call returns; syncing before the source dies does not
    /// rely on that.
    void sync(const char* what) const {
        cuda_utils::check_cuda_call(cudaStreamSynchronize(m_stream), what);
    }
};

} // namespace

PreprocessReport preprocess_gpu(std::span<const float> raw,
                                double tsamp,
                                std::span<float> ts_e,
                                std::span<float> ts_v,
                                const PreprocessOptions& options,
                                int device_id) {
    cuda_utils::CudaSetDeviceGuard device_guard(device_id);
    GpuRobustStages stages(raw, ts_e, ts_v,
                           options.red_noise != RedNoiseMode::kOff);
    return run_robust(stages, tsamp, options);
}

std::unique_ptr<RobustStages> make_robust_stages_gpu(std::span<const float> raw,
                                                     bool exact_whiten) {
    return std::make_unique<GpuRobustStages>(raw, std::span<float>{},
                                             std::span<float>{}, exact_whiten);
}

std::pair<std::unique_ptr<SeriesDeviceStorage>, PreprocessReport>
preprocess_gpu_resident(std::span<const float> raw,
                        double tsamp,
                        const PreprocessOptions& options,
                        int device_id) {
    cuda_utils::CudaSetDeviceGuard device_guard(device_id);
    GpuRobustStages stages(raw, {}, {},
                           options.red_noise != RedNoiseMode::kOff);
    auto rep    = run_robust(stages, tsamp, options);
    auto [e, v] = stages.take_output();
    return {std::make_unique<CudaSeriesStorage>(std::move(e), std::move(v),
                                                device_id),
            std::move(rep)};
}

} // namespace loki::io::detail
