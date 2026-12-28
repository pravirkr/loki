#pragma once

/**
 * @file keyed_rng.hpp
 * @brief Keyed PCG32 streams and the inverse-CDF normal draw, for host and
 * device code. Internal.
 *
 * Plain integer and float arithmetic with LOKI_HD qualifiers, so an
 * nvcc-compiled kernel draws exactly the numbers the host draws for the
 * same key (the spectral zap's noise fill runs on either backend). The
 * float steps of the normal draw use explicit IEEE intrinsics on the
 * device, because the CUDA Release flags include -use_fast_math.
 */

#include <cmath>
#include <cstdint>
#include <limits>

#include "loki/common/types.hpp"

namespace loki::math {

// A minimal PCG32 random number generator.
class PCG32 {
public:
    using ResultType = uint32_t;
    using StateType  = uint64_t;

    static constexpr StateType kDefaultState  = 0x853c49e6748fea9bULL;
    static constexpr StateType kDefaultStream = 0xda3e39cb94b95bdbULL;
    static constexpr StateType kMult          = 0x5851f42d4c957f2dULL;

    LOKI_HD PCG32() { seed_seq(kDefaultState, kDefaultStream); }
    LOKI_HD explicit PCG32(StateType seed, StateType stream = kDefaultStream) {
        seed_seq(seed, stream);
    }

    LOKI_HD void seed_seq(StateType seed, StateType stream) {
        m_state = 0U;
        m_inc   = (stream << 1U) | 1U;
        operator()();
        m_state += seed;
        operator()();
    }

    // Generates the next random number
    LOKI_HD ResultType operator()() {
        const StateType oldstate = m_state;
        m_state                  = (oldstate * kMult) + m_inc;
        const auto xorshifted =
            static_cast<ResultType>(((oldstate >> 18U) ^ oldstate) >> 27U);
        const auto rot = static_cast<ResultType>(oldstate >> 59U);
        return (xorshifted >> rot) | (xorshifted << ((~rot + 1U) & 31U));
    }

    /// The LCG behind the outputs, state -> kMult * state + increment, for
    /// code that steps several outputs at a time.
    LOKI_HD StateType state() const { return m_state; }
    LOKI_HD StateType increment() const { return m_inc; }
    LOKI_HD void set_state(StateType state) { m_state = state; }

    LOKI_HD static constexpr ResultType min() {
        return std::numeric_limits<ResultType>::min();
    }
    LOKI_HD static constexpr ResultType max() {
        return std::numeric_limits<ResultType>::max();
    }

private:
    StateType m_state{};
    StateType m_inc{};
};

/// SplitMix64 finaliser: a strong 64-bit mix for deriving seeds.
[[nodiscard]] LOKI_HD constexpr uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31U);
}

/// Uniform dither in [-1/2, 1/2) for sample @p i under @p key: 24 hashed
/// bits, exact in float, so every backend draws the same value.
[[nodiscard]] LOKI_HD inline float keyed_dither(uint64_t key,
                                                uint64_t i) noexcept {
    const auto r = static_cast<uint32_t>(
        splitmix64(key ^ (i * 0x9e3779b97f4a7c15ULL)) >> 40U);
    return (static_cast<float>(r) * 0x1p-24F) - 0.5F;
}

/// `x + q * u` with one rounding (a fused multiply-add) on every backend.
[[nodiscard]] LOKI_HD inline float fused_add(float x, float q, float u) {
#if defined(__CUDA_ARCH__)
    return __fmaf_rn(q, u, x);
#else
    return std::fma(q, u, x);
#endif
}

/**
 * @brief Independent PCG32 stream for one keyed work item.
 *
 * Hashes the seed and the key fields (a purpose tag plus up to four item
 * coordinates) into both the PCG state and the stream selector, so distinct
 * keys give statistically independent streams, and the same key always
 * gives the same stream. Use it instead of per-thread generators: the draws
 * then depend only on (seed, key), never on threads or scheduling.
 *
 * Ranges: `purpose` < 2^16 (it is shifted by 48 bits, the rest is lost) and
 * `branch` < 2^24 (shifted by 40); `stage`, `parent` and `trial` may use all
 * 32 bits. The seed is combined with the purpose by a plain XOR, before any
 * hashing, so seeds that differ only in their top 16 bits can give the same
 * stream for two different purposes: derive related seeds with splitmix64,
 * not by setting high bits.
 */
[[nodiscard]] LOKI_HD inline PCG32 make_keyed_pcg32(uint64_t seed,
                                                    uint32_t purpose,
                                                    uint32_t stage,
                                                    uint32_t parent,
                                                    uint32_t branch,
                                                    uint32_t trial) {
    uint64_t mixed = splitmix64(seed ^ (static_cast<uint64_t>(purpose) << 48U));
    mixed          = splitmix64(mixed ^ (static_cast<uint64_t>(stage) << 32U));
    mixed          = splitmix64(mixed ^ parent);
    mixed =
        splitmix64(mixed ^ ((static_cast<uint64_t>(branch) << 40U) ^ trial));
    return PCG32(mixed, splitmix64(mixed ^ 0xda3e39cb94b95bdbULL));
}

/// Probability cells of NormalSampler's lookup table over the upper half of
/// N(0, 1), and the bits of a uniform word that interpolate inside a cell.
inline constexpr uint32_t kNormalCellBits = 17U;
inline constexpr uint32_t kNormalFracBits = 31U - kNormalCellBits;
/// Entries of the table: entry i is the z with P(X > z) = i 2^-18.
inline constexpr SizeType kNormalLutSize = (SizeType{1} << kNormalCellBits) + 1;
/// Outermost cells (P(X > |z|) < 2^-16, |z| > 4.17) that are evaluated
/// instead of interpolated: the quantile is too curved there.
inline constexpr uint32_t kNormalTailCells = 4U;

/// `(a * b) + c` in double with one rounding on every backend.
[[nodiscard]] LOKI_HD inline double
fused_mul_add(double a, double b, double c) noexcept {
#if defined(__CUDA_ARCH__)
    return __fma_rn(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

/// `a / b` in double with one rounding on every backend.
[[nodiscard]] LOKI_HD inline double rounded_div(double a, double b) noexcept {
#if defined(__CUDA_ARCH__)
    return __ddiv_rn(a, b);
#else
    return a / b;
#endif
}

/// `sqrt(a)` in double with one rounding on every backend.
[[nodiscard]] LOKI_HD inline double rounded_sqrt(double a) noexcept {
#if defined(__CUDA_ARCH__)
    return __dsqrt_rn(a);
#else
    return std::sqrt(a);
#endif
}

/**
 * @brief The z with P(X > z) = (2 q + 1) 2^-33 for X ~ N(0, 1), for the
 * outermost cells of the table (z in 4.17..6.34).
 *
 * The far-tail rational approximation of algorithm AS 241 (PPND7, Wichura
 * 1988), relative error below 2e-7. The logarithm is written out, and every
 * step is one IEEE rounding or one explicit fused multiply-add, so the CPU
 * and the GPU give the same bits; std::log and CUDA's log do not.
 */
[[nodiscard]] LOKI_HD inline float normal_tail_quantile(uint32_t q) noexcept {
    constexpr double kLn2 = 0.693147180559945309417;
    // 2 q + 1 = f 2^e with f in [1/sqrt(2), sqrt(2)).
    auto f = static_cast<double>((2U * q) + 1U);
    int e  = 0;
    while (f >= 1.4142135623730951) {
        f *= 0.5;
        ++e;
    }
    // log(f) = 2 atanh(t)
    const double t  = rounded_div(f - 1.0, f + 1.0);
    const double t2 = fused_mul_add(t, t, 0.0);
    double series   = 1.0 / 13.0;
    series          = fused_mul_add(series, t2, 1.0 / 11.0);
    series          = fused_mul_add(series, t2, 1.0 / 9.0);
    series          = fused_mul_add(series, t2, 1.0 / 7.0);
    series          = fused_mul_add(series, t2, 1.0 / 5.0);
    series          = fused_mul_add(series, t2, 1.0 / 3.0);
    series          = fused_mul_add(series, t2, 1.0);
    // r = sqrt(-log P) - 1.6
    const double e_ln2 = fused_mul_add(static_cast<double>(33 - e), kLn2, 0.0);
    const double r = rounded_sqrt(fused_mul_add(-2.0 * t, series, e_ln2)) - 1.6;
    double num     = 1.7023821103e-1;
    num            = fused_mul_add(num, r, 1.3067284816);
    num            = fused_mul_add(num, r, 2.7568153900);
    num            = fused_mul_add(num, r, 1.4234372777);
    double den     = 1.2021132975e-1;
    den            = fused_mul_add(den, r, 7.3700164250e-1);
    den            = fused_mul_add(den, r, 1.0);
    return static_cast<float>(rounded_div(num, den));
}

/**
 * @brief One N(mean, stddev^2) draw from the uniform word @p r and the
 * half-normal table @p lut (kNormalLutSize entries).
 *
 * The inverse CDF at (r + 1/2) 2^-32: the top bit is the sign, the other 31
 * bits (complemented for a positive draw) give the tail probability, which is
 * interpolated linearly in the table or, in the outermost cells, evaluated by
 * normal_tail_quantile(). So r and ~r give exactly opposite deviates and the
 * tails follow N(0, 1) out to 6.3 sigma. NormalSampler::generate on the host;
 * the same operations on the device.
 */
[[nodiscard]] LOKI_HD inline float normal_from_lut(uint32_t r,
                                                   const float* lut,
                                                   float mean,
                                                   float stddev) noexcept {
    constexpr uint32_t kSignBit  = 1U << 31U;
    constexpr uint32_t kFracMask = (1U << kNormalFracBits) - 1U;
    constexpr float kFracScale =
        1.0F / static_cast<float>(2U << kNormalFracBits);
    const bool positive = (r & kSignBit) != 0U;
    const uint32_t q    = positive ? ~r : r;
    const uint32_t cell = q >> kNormalFracBits;
    float z             = 0.0F;
    if (cell < kNormalTailCells) {
        z = normal_tail_quantile(q);
    } else {
        // Centre of the word's interval; exact in float.
        const float frac =
            static_cast<float>((2U * (q & kFracMask)) + 1U) * kFracScale;
#if defined(__CUDA_ARCH__)
        z = __fmaf_rn(frac, __fsub_rn(lut[cell + 1], lut[cell]), lut[cell]);
#else
        z = std::fma(frac, lut[cell + 1] - lut[cell], lut[cell]);
#endif
    }
    z = positive ? z : -z;
#if defined(__CUDA_ARCH__)
    return __fmaf_rn(z, stddev, mean);
#else
    return std::fma(z, stddev, mean);
#endif
}

} // namespace loki::math
