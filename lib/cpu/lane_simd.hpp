#pragma once

/**
 * @file lane_simd.hpp
 * @brief SIMD operations of the kernels on profiles in lane layout: arrays
 * [nbins][16], one profile per lane. Internal.
 */

#include "loki/common/types.hpp"

#include "lib/cpu/xsimd.hpp"

namespace loki::detection::detail {

/// Profiles per group.
inline constexpr SizeType kLaneGroup = 16;

/// SIMD operations of the lane kernels, for every instruction set.
struct LaneSimd {
    using F                     = xsimd::batch<float>;
    using M                     = xsimd::batch_bool<float>;
    static constexpr SizeType W = F::size;
    static F load(const float* p) { return F::load_unaligned(p); }
    static void store(float* p, F a) { a.store_unaligned(p); }
    static F set(float x) { return F(x); }
    static F add(F a, F b) { return a + b; }
    static F sub(F a, F b) { return a - b; }
    static F mul(F a, F b) { return a * b; }
    static F fma(F a, F b, F c) { return xsimd::fma(a, b, c); }
    static F fms(F a, F b, F c) { return xsimd::fms(a, b, c); }
    static F fnma(F a, F b, F c) { return xsimd::fnma(a, b, c); }
    /// Keeps a as one operand: -ffast-math must not regroup the expression
    /// around it.
    static F fixed(F a) {
#if defined(__x86_64__)
        __asm__("" : "+x"(a.data));
#elif defined(__aarch64__)
        __asm__("" : "+w"(a.data));
#endif
        return a;
    }
    static F max(F a, F b) { return xsimd::max(a, b); }
    static F min(F a, F b) { return xsimd::min(a, b); }
    static F imax(F a, F b) { return xsimd::max(a, b); }
    static F abs(F a) { return xsimd::abs(a); }
    static M gt(F a, F b) { return a > b; }
    static M ge(F a, F b) { return a >= b; }
    static M mand(M a, M b) { return a & b; }
    static F sel(M m, F a, F b) { return xsimd::select(m, a, b); }
    /// (m ? a : 0) + b, one masked instruction where there is one.
    static F addif(M m, F a, F b) {
#ifdef __AVX512F__
        if constexpr (W == 16) {
            return _mm512_mask_add_ps(b, m, a, b);
        }
#endif
        return xsimd::select(m, a, F(0.0F)) + b;
    }
    static unsigned bits(M m) { return static_cast<unsigned>(m.mask()); }
    static F sqrt(F a) { return xsimd::sqrt(a); }
    static F div(F a, F b) { return a / b; }
    static constexpr float kRsqErr = 1.0e-6F;
    static F rsq(F a) { return F(1.0F) / xsimd::sqrt(a); }
};

} // namespace loki::detection::detail
