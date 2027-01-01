#pragma once

/**
 * @file ep_fourier_device.cuh
 * @brief Fourier-domain shift-add of the EP pruning (one harmonic), shared
 * by kernel_shift_add_linear_complex (kernels_cuda.cu) and the fused
 * shift-add + score kernel (ep_score_fourier_cuda.cu), so both store the
 * same folds bit for bit, and the block layout of the latter. CUDA only.
 */

#include <algorithm>
#include <cstdint>

#include <cuda_runtime.h>

#include "lib/cuda/ffa_portable_fft.cuh"
#include "lib/cuda/ffa_score_device.cuh"
#include "lib/cuda/types_cuda.cuh"

namespace loki::core::detail {

// exp(-2 pi i k shift / nbins), accurate for any argument and any nbins
// (fourier_phasor, shared with the FFA merges).
__device__ __forceinline__ void
ep_phasor(uint32_t k, float shift, uint32_t nbins, float& cosv, float& sinv) {
    const auto nf   = static_cast<float>(nbins);
    const Phasor ph = fourier_phasor(k, shift, nf, __frcp_rn(nf));
    cosv            = ph.c;
    sinv            = ph.s;
}

// Harmonic k of a pruning leaf: the parent (unshifted) plus the FFA segment
// rotated by exp(-2 pi i k shift / nbins), for the e and v components.
__device__ __forceinline__ void
ep_shift_add_harmonic(const ComplexTypeCUDA& tree_e,
                      const ComplexTypeCUDA& tree_v,
                      const ComplexTypeCUDA& ffa_e,
                      const ComplexTypeCUDA& ffa_v,
                      uint32_t k,
                      float shift,
                      uint32_t nbins,
                      ComplexTypeCUDA& out_e,
                      ComplexTypeCUDA& out_v) {
    float cosv;
    float sinv;
    ep_phasor(k, shift, nbins, cosv, sinv);
    const float re_ffa_e = fmaf(ffa_e.real(), cosv, -ffa_e.imag() * sinv);
    const float im_ffa_e = fmaf(ffa_e.real(), sinv, ffa_e.imag() * cosv);
    const float re_ffa_v = fmaf(ffa_v.real(), cosv, -ffa_v.imag() * sinv);
    const float im_ffa_v = fmaf(ffa_v.real(), sinv, ffa_v.imag() * cosv);
    out_e = ComplexTypeCUDA(tree_e.real() + re_ffa_e, tree_e.imag() + im_ffa_e);
    out_v = ComplexTypeCUDA(tree_v.real() + re_ffa_v, tree_v.imag() + im_ffa_v);
}

// --- Block layout and transform of the fused shift-add + score kernel -------
//
// e and v are real, so one complex inverse DFT of X_e + i X_v gives both:
// e = Re z, v = Im z. The Hermitian halves are extended with the imaginary
// parts of the DC and Nyquist harmonics dropped, which is what C2R does.
// The inverse DFT is conj(FFT(conj(.))) with the forward block FFT.
//
// Direct (kChirp = false): M = N, a power of two.
//
// Bluestein (kChirp = true): any N. x[n] = sum_k X[k] exp(2 pi i k n / N)
// with k n = (k^2 + n^2 - (n - k)^2) / 2 is c[n] sum_k (X[k] c[k])
// conj(c[n - k]), c[j] = exp(i pi j^2 / N): a circular convolution of
// length M >= 2N - 1 (two M-point FFTs), with the table of
// ffa_fourier_bluestein_table (c, then the FFT of the wrapped conj(c) / M).

constexpr uint32_t align_up(uint32_t x, uint32_t a) {
    return ((x + a - 1) / a) * a;
}

// Profiles per block and the shared-memory row layout of a configuration.
// kPairs profiles are transformed per round, so kProfiles is a multiple.
// The rows are kept small (kMaxRowBytes) so that several blocks share an
// SM: the transforms are latency bound.
template <uint32_t N, bool kSerial, uint32_t kPairs> struct RowLayout {
    // Two rows (e and v). An odd pitch keeps the rows written by one warp on
    // distinct banks.
    static constexpr uint32_t kPitch          = N + 1;
    static constexpr uint32_t kRowsPerProfile = 2;
    static constexpr uint32_t kMaxRowBytes    = 12U * 1024U;
    static constexpr uint32_t kFit =
        kMaxRowBytes / (kRowsPerProfile * (N + 1) * 4U);
    static constexpr uint32_t kMaxWant = 16U;
    static constexpr uint32_t kWant =
        kSerial ? 32U : (kFit < 1U ? 1U : (kFit > kMaxWant ? kMaxWant : kFit));
    static constexpr uint32_t kProfiles =
        kWant < kPairs ? kPairs : (kWant / kPairs) * kPairs;
    static constexpr uint32_t kRowBytes =
        kProfiles * kRowsPerProfile * kPitch * 4U;
};

// Harmonic j of the full spectrum from its stored half (j < N).
__device__ __forceinline__ ComplexTypeCUDA
hermitian_at(const ComplexTypeCUDA* half, uint32_t j, uint32_t n) {
    const uint32_t nf = (n / 2) + 1;
    if (j < nf) {
        const ComplexTypeCUDA v = half[j];
        const bool real_bin     = j == 0 || 2 * j == n;
        return {v.real(), real_bin ? 0.0F : v.imag()};
    }
    const ComplexTypeCUDA v = half[n - j];
    return {v.real(), -v.imag()};
}

__device__ __forceinline__ ComplexTypeCUDA cmul(const ComplexTypeCUDA& a,
                                                const ComplexTypeCUDA& b) {
    return {fmaf(a.real(), b.real(), -a.imag() * b.imag()),
            fmaf(a.real(), b.imag(), a.imag() * b.real())};
}

// Portable M-point transforms: 128 threads per block, few elements per
// thread (the merge and the scorers want threads; shared memory per thread
// bounds the occupancy).
constexpr uint32_t portable_ept(uint32_t m) {
    return m <= 128 ? 4 : (m <= 1024 ? 8 : 16);
}
template <uint32_t M>
using PortableC2C =
    PortableFFT<M, portable_ept(M), std::max(1U, 128U / (M / portable_ept(M)))>;

} // namespace loki::core::detail
