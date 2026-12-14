#pragma once

/**
 * @file lowpass_scan.hpp
 * @brief The red-noise low-pass as a chunked affine scan, shared by the CPU
 * and the GPU.
 *
 * lowpass_remove() runs twelve biquads one after the other over the padded
 * block series, each from steady state. Here each biquad is a two-state
 * transposed direct form II recursion s' = A s + B u, run over chunks of
 * kScanChunk blocks in three steps:
 *   1. every chunk from the zero state, keeping its end state e_c;
 *   2. one sequential pass over the chunks: S_0 = 0, S_{c+1} = P S_c + e_c,
 *      with P = A^kScanChunk;
 *   3. every chunk again from its true start state S_c, writing the output.
 * The chunks depend on the series length only, never on threads or on the
 * GPU, and every operation below is one IEEE rounding or one explicit fused
 * multiply-add, so the CPU (any thread count) and the GPU give the same
 * bits. Exact in exact arithmetic; it rounds differently from the
 * sequential lowpass_remove(), which stays the reference in tests.
 */

#include <array>
#include <cmath>

#include "loki/common/types.hpp"

#include "lib/io/rednoise.hpp"

namespace loki::io::detail {

/// Blocks per chunk of the low-pass scan (the last chunk may be shorter).
inline constexpr SizeType kScanChunk = 1024;

/// One biquad of the scan: b0 + b1 z^-1 + b2 z^-2 over 1 + a1 z^-1 + a2 z^-2
/// with na = -a, its DC gain and P = A^kScanChunk (row-major).
struct ScanSection {
    double b0{0}, b1{0}, b2{0}, na1{0}, na2{0};
    double gain{0};
    std::array<double, 4> p{};
};

/// The low-pass of lowpass_remove() as a scan over `n` blocks.
struct LowpassScan {
    /// Forward and backward passes run the same six sections.
    std::array<ScanSection, 6> sec{};
    SizeType n{0};    ///< blocks
    SizeType npad{0}; ///< odd-pad length at each end
    SizeType k{0};    ///< blocks of the end line fits
    double inv_k{0};  ///< 1 / k
    double w_end{0};  ///< ((k - 1) / 2) / sum_j t_j^2 (0 for k < 2)
    double c_mid{0};  ///< (k - 1) / 2

    [[nodiscard]] LOKI_HD SizeType size() const noexcept {
        return n + (2 * npad);
    }
    [[nodiscard]] LOKI_HD SizeType chunks() const noexcept {
        return (size() + kScanChunk - 1) / kScanChunk;
    }
};

/**
 * @brief The scan of lowpass_remove(@p n blocks, @p dtd, @p f_hp, @p d):
 * the same pad and end fits, and P for each section (host only).
 */
[[nodiscard]] LowpassScan
make_lowpass_scan(SizeType n, double dtd, double f_hp, const LowpassDesign& d);

// --- Operations with one rounding each, the same on host and device -------

LOKI_HD inline double scan_fma(double a, double b, double c) noexcept {
#ifdef __CUDA_ARCH__
    return __fma_rn(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

LOKI_HD inline double scan_mul(double a, double b) noexcept {
#ifdef __CUDA_ARCH__
    return __dmul_rn(a, b);
#else
    return a * b;
#endif
}

LOKI_HD inline double scan_sub(double a, double b) noexcept {
#ifdef __CUDA_ARCH__
    return __dsub_rn(a, b);
#else
    return a - b;
#endif
}

/**
 * @brief The end-line value of blocks [i0, i0 + k) of @p zb: the least
 * squares line evaluated at the first block (@p right false) or the last.
 * One sequential sum of explicit fused multiply-adds.
 */
LOKI_HD inline double
scan_pivot(const LowpassScan& sc, const double* zb, bool right) noexcept {
    const SizeType i0 = right ? sc.n - sc.k : 0;
    const double w    = right ? sc.w_end : -sc.w_end;
    double acc        = 0.0;
    for (SizeType j = 0; j < sc.k; ++j) {
        const double t  = scan_sub(static_cast<double>(j), sc.c_mid);
        const double wj = scan_fma(t, w, sc.inv_k);
        acc             = scan_fma(wj, zb[i0 + j], acc);
    }
    return acc;
}

/// Entry @p i of the padded series: 2 a - zb[npad - i] on the left,
/// zb[i - npad], then 2 b - zb[...] on the right.
LOKI_HD inline double scan_padded(const LowpassScan& sc,
                                  const double* zb,
                                  double a,
                                  double b,
                                  SizeType i) noexcept {
    if (i < sc.npad) {
        return scan_fma(2.0, a, -zb[sc.npad - i]);
    }
    const SizeType j = i - sc.npad;
    if (j < sc.n) {
        return zb[j];
    }
    return scan_fma(2.0, b, -zb[sc.n - 2 - (j - sc.n)]);
}

/// One step of section @p s with input @p u: returns y, updates (s1, s2).
LOKI_HD inline double
scan_step(const ScanSection& s, double u, double& s1, double& s2) noexcept {
    const double y  = scan_fma(s.b0, u, s1);
    const double t1 = scan_fma(s.na1, y, scan_fma(s.b1, u, s2));
    s2              = scan_fma(s.na2, y, scan_mul(s.b2, u));
    s1              = t1;
    return y;
}

/// Step 1: the end state of chunk @p c of @p y from the zero state.
LOKI_HD inline void scan_chunk_end(const ScanSection& s,
                                   const double* y,
                                   SizeType m,
                                   SizeType c,
                                   double anchor,
                                   double* ends) noexcept {
    const SizeType lo = c * kScanChunk;
    const SizeType hi = lo + kScanChunk < m ? lo + kScanChunk : m;
    double s1         = 0.0;
    double s2         = 0.0;
    for (SizeType i = lo; i < hi; ++i) {
        (void)scan_step(s, scan_sub(y[i], anchor), s1, s2);
    }
    ends[2 * c]       = s1;
    ends[(2 * c) + 1] = s2;
}

/// Step 2: start states of all @p nc chunks from the end states of chunks
/// [0, nc - 1), in place: ends[2c], ends[2c + 1] become the start state of
/// chunk c.
LOKI_HD inline void
scan_carry(const ScanSection& s, double* ends, SizeType nc) noexcept {
    double s1 = 0.0;
    double s2 = 0.0;
    for (SizeType c = 0; c < nc; ++c) {
        const bool more   = c + 1 < nc;
        const double e1   = more ? ends[2 * c] : 0.0;
        const double e2   = more ? ends[(2 * c) + 1] : 0.0;
        ends[2 * c]       = s1;
        ends[(2 * c) + 1] = s2;
        if (more) {
            const double t1 = scan_fma(s.p[0], s1, scan_fma(s.p[1], s2, e1));
            s2              = scan_fma(s.p[2], s1, scan_fma(s.p[3], s2, e2));
            s1              = t1;
        }
    }
}

/// Step 3: chunk @p c of @p y filtered in place from its start state.
LOKI_HD inline void scan_chunk_apply(const ScanSection& s,
                                     double* y,
                                     SizeType m,
                                     SizeType c,
                                     double anchor,
                                     const double* starts) noexcept {
    const SizeType lo = c * kScanChunk;
    const SizeType hi = lo + kScanChunk < m ? lo + kScanChunk : m;
    double s1         = starts[2 * c];
    double s2         = starts[(2 * c) + 1];
    for (SizeType i = lo; i < hi; ++i) {
        const double out = scan_step(s, scan_sub(y[i], anchor), s1, s2);
        y[i]             = scan_fma(anchor, s.gain, out);
    }
}

} // namespace loki::io::detail
