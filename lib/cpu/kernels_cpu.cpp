#include "lib/core/kernels.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numbers>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "loki/common/coord.hpp"
#include "loki/common/types.hpp"

#include "lib/algorithms/planner_memory.hpp"
#include "lib/cpu/lane_fft.hpp"
#include "lib/cpu/xsimd.hpp"
#include "lib/detail/error_check.hpp"
#include "lib/detail/psr_utils.hpp"
#include "lib/detail/utils.hpp"
#include "lib/detection/glrt_constants.hpp"

namespace loki::core {

namespace {

// Defined here so it does not interfer with nvcc
using AlignedFloatVec = std::vector<float, xsimd::aligned_allocator<float>>;

/// out[j] = tail[j] + head[j] for j in [0, len).
inline void add_run(const float* __restrict__ tail,
                    const float* __restrict__ head,
                    float* __restrict__ out,
                    SizeType len) noexcept {
#pragma omp simd
    for (SizeType j = 0; j < len; ++j) {
        out[j] = tail[j] + head[j];
    }
}

/**
 * @brief Rotate `tail` right by `shift_tail` and `head` right by
 * `shift_head`, and add them, for one channel.
 *
 * out[j] = tail[(j - shift_tail) mod nbins] + head[(j - shift_head) mod
 * nbins]. The two shifts split [0, nbins) into at most three runs in which
 * both sources are contiguous, so each run is one vectorised add with no
 * temporary buffer.
 */
inline void shift_add_binary_channel(const float* __restrict__ tail,
                                     SizeType shift_tail,
                                     const float* __restrict__ head,
                                     SizeType shift_head,
                                     float* __restrict__ out,
                                     SizeType nbins) noexcept {
    const SizeType lo = std::min(shift_tail, shift_head);
    const SizeType hi = std::max(shift_tail, shift_head);
    // [0, lo): both sources wrapped.
    add_run(tail + (nbins - shift_tail), head + (nbins - shift_head), out, lo);
    // [lo, hi): the smaller shift is in order, the larger one still wraps.
    if (shift_tail <= shift_head) {
        add_run(tail + (lo - shift_tail), head + (lo + nbins - shift_head),
                out + lo, hi - lo);
    } else {
        add_run(tail + (lo + nbins - shift_tail), head + (lo - shift_head),
                out + lo, hi - lo);
    }
    // [hi, nbins): both sources in order.
    add_run(tail + (hi - shift_tail), head + (hi - shift_head), out + hi,
            nbins - hi);
}

/**
 * @brief Rotate and add two (e, v) profiles: out = rot(tail) + rot(head).
 *
 * Same sums as rotating each profile into a buffer and adding (float addition
 * is commutative), in a single pass.
 */
void shift_add_binary_direct(const float* __restrict__ data_tail,
                             float phase_shift_tail,
                             const float* __restrict__ data_head,
                             float phase_shift_head,
                             float* __restrict__ out,
                             SizeType nbins) noexcept {
    auto shift_tail = static_cast<SizeType>(phase_shift_tail + 0.5F);
    if (shift_tail == nbins) {
        shift_tail = 0;
    }
    auto shift_head = static_cast<SizeType>(phase_shift_head + 0.5F);
    if (shift_head == nbins) {
        shift_head = 0;
    }
    shift_add_binary_channel(data_tail, shift_tail, data_head, shift_head, out,
                             nbins);
    shift_add_binary_channel(data_tail + nbins, shift_tail, data_head + nbins,
                             shift_head, out + nbins, nbins);
}

/**
 * @brief Right-rotate `head` by `shift` bins and add it to `tail`.
 *
 * out[j] = tail[j] + head[(j - shift) mod nbins], for one channel. Two
 * contiguous loops (the wrapped prefix, then the in-order suffix) so the
 * add stream-vectorizes without a temporary buffer.
 */
inline void shift_add_channel(const float* __restrict__ tail,
                              const float* __restrict__ head,
                              float* __restrict__ out,
                              SizeType shift,
                              SizeType nbins) noexcept {
    const SizeType wrapped = nbins - shift;
#pragma omp simd
    for (SizeType j = 0; j < shift; ++j) {
        out[j] = tail[j] + head[wrapped + j];
    }
#pragma omp simd
    for (SizeType j = shift; j < nbins; ++j) {
        out[j] = tail[j] + head[j - shift];
    }
}

inline void shift_add_channel_inplace(const float* __restrict__ head,
                                      float* __restrict__ out,
                                      SizeType shift,
                                      SizeType nbins) noexcept {
    const SizeType wrapped = nbins - shift;
#pragma omp simd
    for (SizeType j = 0; j < shift; ++j) {
        out[j] += head[wrapped + j];
    }
#pragma omp simd
    for (SizeType j = shift; j < nbins; ++j) {
        out[j] += head[j - shift];
    }
}

[[nodiscard]] inline SizeType phase_shift_bins(float phase_shift,
                                               SizeType nbins) noexcept {
    auto shift = static_cast<SizeType>(phase_shift + 0.5F);
    if (shift == nbins) {
        shift = 0;
    }
    return shift;
}

/**
 * @brief Add a rotated head profile (energy and variance) onto the tail.
 *
 * Equivalent to the previous rotate-into-temp-buffer implementation. Both
 * channels are independent contiguous adds.
 */
void shift_add_linear_with_buffer(const float* __restrict__ data_tail,
                                  const float* __restrict__ data_head,
                                  float phase_shift,
                                  float* __restrict__ out,
                                  SizeType nbins) noexcept {
    const SizeType shift = phase_shift_bins(phase_shift, nbins);
    shift_add_channel(data_tail, data_head, out, shift, nbins);
    shift_add_channel(data_tail + nbins, data_head + nbins, out + nbins, shift,
                      nbins);
}

void shift_add_linear_with_buffer_inplace(const float* __restrict__ data_head,
                                          float phase_shift,
                                          float* __restrict__ out,
                                          SizeType nbins) noexcept {
    const SizeType shift = phase_shift_bins(phase_shift, nbins);
    shift_add_channel_inplace(data_head, out, shift, nbins);
    shift_add_channel_inplace(data_head + nbins, out + nbins, shift, nbins);
}

using MergeBatch = xsimd::batch<ComplexType>;
/// Harmonics per SIMD block of the complex merges.
constexpr SizeType kMergeWidth = MergeBatch::size;

/**
 * @brief Phase table of one complex merge, for the phase step
 * d = exp(-2 pi i shift / nbins) between harmonics.
 *
 * The merges build the phase of harmonic k as (d^W)^b d^j, k = W b + j, W the
 * SIMD width: the in-block phases d^0 .. d^(W-1) (split re / im, one SIMD
 * load each) and the block step d^W are computed in double from d and rounded
 * to float once; the blocks then advance by one float product each. Built
 * from a float d by float products, d^W carried about W roundings into every
 * block: the phase drifted to ~2e-5 at k = 512, ~1e-6 now. The tables
 * are filled for a block of coordinates before their merges, so this work
 * stays off the merges' dependency chains.
 */
struct alignas(64) PhaseStep {
    std::array<float, kMergeWidth> re;
    std::array<float, kMergeWidth> im;
    ComplexType block; // d^W
    ComplexType step;  // d, for the scalar remainder
};

static_assert(sizeof(PhaseStep) <= algorithms::detail::kMaxPhaseStepBytes,
              "the memory model's phase-step size is too small");

/// Sets `out` for the phase step d = (d_re, d_im).
[[gnu::always_inline]] inline void
set_phase_step(PhaseStep& out, double d_re, double d_im) noexcept {
    static_assert(std::has_single_bit(kMergeWidth),
                  "kMergeWidth must be a power of two");
    // (re, im) *= (b_re, b_im), explicit FMA order.
    const auto cmul = [](double& re, double& im, double b_re, double b_im) {
        const double r = std::fma(re, b_re, -(im * b_im));
        im             = std::fma(re, b_im, im * b_re);
        re             = r;
    };
    out.step = ComplexType(static_cast<float>(d_re), static_cast<float>(d_im));
#if defined(__AVX512F__)
    static_assert(kMergeWidth == 16, "AVX-512 merges use 16 complex lanes");
    // d^(2^i) for i < 5.
    std::array<double, 5> p_re{d_re};
    std::array<double, 5> p_im{d_im};
    for (SizeType i = 1; i < 5; ++i) {
        p_re[i] = p_re[i - 1];
        p_im[i] = p_im[i - 1];
        cmul(p_re[i], p_im[i], p_re[i - 1], p_im[i - 1]);
    }
    const auto vmul = [](__m512d& re, __m512d& im, __m512d b_re, __m512d b_im) {
        const __m512d r = _mm512_fmsub_pd(re, b_re, _mm512_mul_pd(im, b_im));
        im              = _mm512_fmadd_pd(re, b_im, _mm512_mul_pd(im, b_re));
        re              = r;
    };
    // Lane j < 8: the product of d^(2^i) over the set bits i of j.
    const __m512d one  = _mm512_set1_pd(1.0);
    const __m512d zero = _mm512_setzero_pd();
    __m512d re = _mm512_mask_blend_pd(0xAA, one, _mm512_set1_pd(p_re[0]));
    __m512d im = _mm512_mask_blend_pd(0xAA, zero, _mm512_set1_pd(p_im[0]));
    vmul(re, im, _mm512_mask_blend_pd(0xCC, one, _mm512_set1_pd(p_re[1])),
         _mm512_mask_blend_pd(0xCC, zero, _mm512_set1_pd(p_im[1])));
    vmul(re, im, _mm512_mask_blend_pd(0xF0, one, _mm512_set1_pd(p_re[2])),
         _mm512_mask_blend_pd(0xF0, zero, _mm512_set1_pd(p_im[2])));
    // Lanes 8 .. 15: times d^8.
    __m512d hre = re;
    __m512d him = im;
    vmul(hre, him, _mm512_set1_pd(p_re[3]), _mm512_set1_pd(p_im[3]));
    _mm512_store_ps(out.re.data(), _mm512_insertf32x8(_mm512_castps256_ps512(
                                                          _mm512_cvtpd_ps(re)),
                                                      _mm512_cvtpd_ps(hre), 1));
    _mm512_store_ps(out.im.data(), _mm512_insertf32x8(_mm512_castps256_ps512(
                                                          _mm512_cvtpd_ps(im)),
                                                      _mm512_cvtpd_ps(him), 1));
    out.block =
        ComplexType(static_cast<float>(p_re[4]), static_cast<float>(p_im[4]));
#else
    // d^(i + h) = d^i d^h for h = 1, 2, 4, ...: a chain of log2(W) products.
    std::array<double, kMergeWidth> re{};
    std::array<double, kMergeWidth> im{};
    re[0]       = 1.0;
    double h_re = d_re;
    double h_im = d_im;
    for (SizeType h = 1; h < kMergeWidth; h *= 2) {
        for (SizeType i = 0; i < h; ++i) {
            re[i + h] = re[i];
            im[i + h] = im[i];
            cmul(re[i + h], im[i + h], h_re, h_im);
        }
        const double sq_re = h_re;
        const double sq_im = h_im;
        cmul(h_re, h_im, sq_re, sq_im);
    }
    for (SizeType i = 0; i < kMergeWidth; ++i) {
        out.re[i] = static_cast<float>(re[i]);
        out.im[i] = static_cast<float>(im[i]);
    }
    out.block = ComplexType(static_cast<float>(h_re), static_cast<float>(h_im));
#endif
}

/// The in-block phases of a phase table, as a SIMD batch.
[[gnu::always_inline]] inline MergeBatch
in_block_phases(const PhaseStep& p) noexcept {
    return {xsimd::batch<float>::load_aligned(p.re.data()),
            xsimd::batch<float>::load_aligned(p.im.data())};
}

/**
 * @brief Phase steps exp(-2 pi i shift_of(i) / nbins), i in [0, n).
 *
 * Scalar double cos/sin per merge call dominated the complex merges (about
 * 500 ns of a 590 ns merge at nbins 64). A separate loop over a block of
 * shifts vectorises the trigonometry, and the steps are reused across
 * segments.
 */
// Coordinates per phase-step block in the complex merges. The fused final
// level uses the same blocks, so the vectorised trigonometry sees the same
// inputs in the same lanes.
constexpr SizeType kMergeStepBlock = 32;

template <typename ShiftOf>
void fill_merge_phase_steps(ShiftOf shift_of,
                            SizeType n,
                            SizeType nbins,
                            PhaseStep* __restrict__ steps) noexcept {
    constexpr SizeType kChunk = 64;
    std::array<double, kChunk> angle{};
    std::array<double, kChunk> re{};
    std::array<double, kChunk> im{};
    for (SizeType i0 = 0; i0 < n; i0 += kChunk) {
        const SizeType m = std::min(kChunk, n - i0);
        for (SizeType i = 0; i < m; ++i) {
            angle[i] = -2.0 * std::numbers::pi * shift_of(i0 + i) /
                       static_cast<float>(nbins);
        }
#pragma omp simd
        for (SizeType i = 0; i < m; ++i) {
            re[i] = std::cos(angle[i]);
            im[i] = std::sin(angle[i]);
        }
        for (SizeType i = 0; i < m; ++i) {
            set_phase_step(steps[i0 + i], re[i], im[i]);
        }
    }
}

/// The caller's phase-step table (FFAWorkspaceCPU::phase_steps) as steps.
/// Called before a parallel region (it checks).
[[nodiscard]] std::span<PhaseStep> as_phase_steps(std::span<std::byte> table,
                                                  SizeType min_steps) {
    error_check::check(reinterpret_cast<std::uintptr_t>(table.data()) %
                               alignof(PhaseStep) ==
                           0,
                       "phase-step table must be 64-byte aligned");
    const SizeType n = table.size() / sizeof(PhaseStep);
    error_check::check_greater_equal(
        n, min_steps, "phase-step table too small for one step block");
    return {reinterpret_cast<PhaseStep*>(table.data()), n};
}

/// Leaves per phase-step block of the EP shift-adds (one fused scoring tile).
constexpr SizeType kEPStepBlock = 16;

/**
 * @brief Phase steps of shifts[i] for i in [0, m), m <= kEPStepBlock.
 *
 * The trigonometry always runs over the full block (unused lanes padded with
 * zero shifts), so it vectorises and each step is independent of m and of
 * the leaf's position in the block: the fused and unfused EP paths, which
 * cut the leaves differently, produce identical steps.
 */
void ep_phase_steps(const float* __restrict__ shifts,
                    SizeType m,
                    SizeType nbins,
                    PhaseStep* __restrict__ steps) noexcept {
    std::array<double, kEPStepBlock> angle{};
    std::array<double, kEPStepBlock> re{};
    std::array<double, kEPStepBlock> im{};
    for (SizeType i = 0; i < m; ++i) {
        angle[i] =
            -2.0 * std::numbers::pi * shifts[i] / static_cast<float>(nbins);
    }
#pragma omp simd
    for (SizeType i = 0; i < kEPStepBlock; ++i) {
        re[i] = std::cos(angle[i]);
        im[i] = std::sin(angle[i]);
    }
    for (SizeType i = 0; i < m; ++i) {
        set_phase_step(steps[i], re[i], im[i]);
    }
}

/**
 * @brief Optimized version of shift_add_complex using a recurrence relation for
 * the phase. Idea here is to replace the two expensive sin/cos calls with one
 * cheaper complex multiply. Processing in blocks to remove the loop-carried
 * dependency. It uses xsimd types to guarantee vectorization and operates on
 * SIMD-sized chunks of data at a time.
 *
 * @note This is the only version that vectorizes efficiently across
 * architectures. The other versions are not vectorized.
 */
void shift_add_complex_recurrence_binary_steps(
    const ComplexType* __restrict__ data_tail,
    const PhaseStep& delta_tail,
    const ComplexType* __restrict__ data_head,
    const PhaseStep& delta_head,
    ComplexType* __restrict__ out,
    SizeType nbins_f) noexcept {
    using BatchType                  = xsimd::batch<ComplexType>;
    static constexpr auto kBatchSize = BatchType::size;

    // Phase steps within a SIMD block, [d^0, ..., d^(W-1)], and between
    // blocks, d^W.
    const BatchType delta_vec_tail     = in_block_phases(delta_tail);
    const BatchType delta_vec_head     = in_block_phases(delta_head);
    const ComplexType delta_block_tail = delta_tail.block;
    const ComplexType delta_block_head = delta_head.block;
    const ComplexType delta_phase_tail = delta_tail.step;
    const ComplexType delta_phase_head = delta_head.step;

    // Initial phase for k=0 is exp(i*0) = 1 + 0i
    ComplexType current_block_start_phase_tail = {1.0F, 0.0F};
    ComplexType current_block_start_phase_head = {1.0F, 0.0F};

    const ComplexType* __restrict__ data_tail_e = data_tail;
    const ComplexType* __restrict__ data_tail_v = data_tail + nbins_f;
    const ComplexType* __restrict__ data_head_e = data_head;
    const ComplexType* __restrict__ data_head_v = data_head + nbins_f;
    ComplexType* __restrict__ out_e             = out;
    ComplexType* __restrict__ out_v             = out + nbins_f;

    auto const compute_fused_op = [&](SizeType k, const BatchType& phase_tail,
                                      const BatchType& phase_head) {
        const auto tail_e_data = xsimd::load_unaligned(&data_tail_e[k]);
        const auto head_e_data = xsimd::load_unaligned(&data_head_e[k]);
        xsimd::fma(head_e_data, phase_head, tail_e_data * phase_tail)
            .store_unaligned(&out_e[k]);
        const auto tail_v_data = xsimd::load_unaligned(&data_tail_v[k]);
        const auto head_v_data = xsimd::load_unaligned(&data_head_v[k]);
        xsimd::fma(head_v_data, phase_head, tail_v_data * phase_tail)
            .store_unaligned(&out_v[k]);
    };

    // First process two batches at a time to maximize throughput
    SizeType k = 0;
    for (; k + (2 * kBatchSize) <= nbins_f; k += 2 * kBatchSize) {
        const BatchType phase0_tail =
            xsimd::broadcast(current_block_start_phase_tail) * delta_vec_tail;
        const BatchType phase0_head =
            xsimd::broadcast(current_block_start_phase_head) * delta_vec_head;
        compute_fused_op(k, phase0_tail, phase0_head);
        current_block_start_phase_tail *= delta_block_tail;
        current_block_start_phase_head *= delta_block_head;
        const BatchType phase1_tail =
            xsimd::broadcast(current_block_start_phase_tail) * delta_vec_tail;
        const BatchType phase1_head =
            xsimd::broadcast(current_block_start_phase_head) * delta_vec_head;
        compute_fused_op(k + kBatchSize, phase1_tail, phase1_head);
        current_block_start_phase_tail *= delta_block_tail;
        current_block_start_phase_head *= delta_block_head;
    }

    // Process the remaining batches
    if (k + kBatchSize <= nbins_f) {
        const BatchType phase_tail =
            xsimd::broadcast(current_block_start_phase_tail) * delta_vec_tail;
        const BatchType phase_head =
            xsimd::broadcast(current_block_start_phase_head) * delta_vec_head;
        compute_fused_op(k, phase_tail, phase_head);
        k += kBatchSize;
        current_block_start_phase_tail *= delta_block_tail;
        current_block_start_phase_head *= delta_block_head;
    }

    // Scalar remainder part
    if (k < nbins_f) {
        ComplexType current_phase_tail = current_block_start_phase_tail;
        ComplexType current_phase_head = current_block_start_phase_head;
        for (; k < nbins_f; ++k) {
            out_e[k] = data_head_e[k] * current_phase_head +
                       data_tail_e[k] * current_phase_tail;
            out_v[k] = data_head_v[k] * current_phase_head +
                       data_tail_v[k] * current_phase_tail;
            current_phase_tail *= delta_phase_tail;
            current_phase_head *= delta_phase_head;
        }
    }
}

/**
 * @brief Shift a complex array and add it to another complex array.
 *
 *
 * @param data_tail  The tail of the data to add (size: 2 * nbins_f)
 * @param data_head  The head of the data toshift to add (size: 2 * nbins_f)
 * @param phase_shift  The phase shift to apply to the head.
 * @param out  The output array (size: 2 * nbins_f)
 * @param nbins_f  The number of bins in the input/output arrays (FFT size)
 * @param nbins  The number of original bins in the input/output arrays
 * (time-domain)
 */
void shift_add_complex_recurrence_linear_steps(
    const ComplexType* __restrict__ data_tail,
    const ComplexType* __restrict__ data_head,
    const PhaseStep& delta,
    ComplexType* __restrict__ out,
    SizeType nbins_f) noexcept {
    using BatchType                  = xsimd::batch<ComplexType>;
    static constexpr auto kBatchSize = BatchType::size;

    const ComplexType* __restrict__ data_tail_e = data_tail;
    const ComplexType* __restrict__ data_tail_v = data_tail + nbins_f;
    const ComplexType* __restrict__ data_head_e = data_head;
    const ComplexType* __restrict__ data_head_v = data_head + nbins_f;
    ComplexType* __restrict__ out_e             = out;
    ComplexType* __restrict__ out_v             = out + nbins_f;

    // Phase steps within a SIMD block, [d^0, ..., d^(W-1)], and between
    // blocks, d^W.
    const BatchType delta_vec     = in_block_phases(delta);
    const ComplexType delta_block = delta.block;
    const ComplexType delta_phase = delta.step;

    // Initial phase for k=0 is exp(i*0) = 1 + 0i
    ComplexType current_block_start_phase = {1.0F, 0.0F};

    auto const compute_and_store = [&](SizeType k, const BatchType& phase) {
        const auto tail_e_data = xsimd::load_unaligned(&data_tail_e[k]);
        const auto head_e_data = xsimd::load_unaligned(&data_head_e[k]);
        (tail_e_data + head_e_data * phase).store_unaligned(&out_e[k]);
        const auto tail_v_data = xsimd::load_unaligned(&data_tail_v[k]);
        const auto head_v_data = xsimd::load_unaligned(&data_head_v[k]);
        (tail_v_data + head_v_data * phase).store_unaligned(&out_v[k]);
    };

    // First process two batches at a time to maximize throughput
    SizeType k = 0;
    for (; k + (2 * kBatchSize) <= nbins_f; k += 2 * kBatchSize) {
        const BatchType phase0 =
            xsimd::broadcast(current_block_start_phase) * delta_vec;
        compute_and_store(k, phase0);
        current_block_start_phase *= delta_block;
        const BatchType phase1 =
            xsimd::broadcast(current_block_start_phase) * delta_vec;
        compute_and_store(k + kBatchSize, phase1);
        current_block_start_phase *= delta_block;
    }

    // Process the remaining batches
    if (k + kBatchSize <= nbins_f) {
        const BatchType phase =
            xsimd::broadcast(current_block_start_phase) * delta_vec;
        compute_and_store(k, phase);
        k += kBatchSize;
        current_block_start_phase *= delta_block;
    }

    // Scalar remainder part
    if (k < nbins_f) {
        ComplexType current_phase = current_block_start_phase;
        for (; k < nbins_f; ++k) {
            out_e[k] = data_tail_e[k] + data_head_e[k] * current_phase;
            out_v[k] = data_tail_v[k] + data_head_v[k] * current_phase;
            current_phase *= delta_phase;
        }
    }
}

/// shift_add_complex_recurrence_linear_steps accumulating into `out`:
/// out += head * d^k.
void shift_add_complex_recurrence_linear_inplace_steps(
    const ComplexType* __restrict__ data_head,
    const PhaseStep& delta,
    ComplexType* __restrict__ out,
    SizeType nbins_f) noexcept {
    using BatchType                  = xsimd::batch<ComplexType>;
    static constexpr auto kBatchSize = BatchType::size;

    const ComplexType* __restrict__ data_head_e = data_head;
    const ComplexType* __restrict__ data_head_v = data_head + nbins_f;
    ComplexType* __restrict__ out_e             = out;
    ComplexType* __restrict__ out_v             = out + nbins_f;

    // Phase steps within a SIMD block, [d^0, ..., d^(W-1)], and between
    // blocks, d^W.
    const BatchType delta_vec     = in_block_phases(delta);
    const ComplexType delta_block = delta.block;
    const ComplexType delta_phase = delta.step;

    // Initial phase for k=0 is exp(i*0) = 1 + 0i
    ComplexType current_block_start_phase = {1.0F, 0.0F};

    auto const accumulate_inplace = [&](SizeType k, const BatchType& phase) {
        const auto out_e_data  = xsimd::load_unaligned(&out_e[k]);
        const auto head_e_data = xsimd::load_unaligned(&data_head_e[k]);
        (out_e_data + head_e_data * phase).store_unaligned(&out_e[k]);
        const auto out_v_data  = xsimd::load_unaligned(&out_v[k]);
        const auto head_v_data = xsimd::load_unaligned(&data_head_v[k]);
        (out_v_data + head_v_data * phase).store_unaligned(&out_v[k]);
    };

    // First process two batches at a time to maximize throughput
    SizeType k = 0;
    for (; k + (2 * kBatchSize) <= nbins_f; k += 2 * kBatchSize) {
        const BatchType phase0 =
            xsimd::broadcast(current_block_start_phase) * delta_vec;
        accumulate_inplace(k, phase0);
        current_block_start_phase *= delta_block;
        const BatchType phase1 =
            xsimd::broadcast(current_block_start_phase) * delta_vec;
        accumulate_inplace(k + kBatchSize, phase1);
        current_block_start_phase *= delta_block;
    }

    // Process the remaining batches
    if (k + kBatchSize <= nbins_f) {
        const BatchType phase =
            xsimd::broadcast(current_block_start_phase) * delta_vec;
        accumulate_inplace(k, phase);
        k += kBatchSize;
        current_block_start_phase *= delta_block;
    }

    // Scalar remainder part
    if (k < nbins_f) {
        ComplexType current_phase = current_block_start_phase;
        for (; k < nbins_f; ++k) {
            out_e[k] += data_head_e[k] * current_phase;
            out_v[k] += data_head_v[k] * current_phase;
            current_phase *= delta_phase;
        }
    }
}

/**
 * @brief Merge one pair of adjacent segments of a frequency-only FFA level.
 *
 * @param fold_tail_seg  Level-(l-1) segment 2*s (ncoords_prev profiles).
 * @param fold_head_seg  Level-(l-1) segment 2*s+1 (ncoords_prev profiles).
 * @param fold_out_seg   Level-l segment s (ncoords_cur profiles).
 */
inline void
ffa_merge_segment_freq(const float* __restrict__ fold_tail_seg,
                       const float* __restrict__ fold_head_seg,
                       float* __restrict__ fold_out_seg,
                       const coord::FFACoordFreq* __restrict__ coords,
                       SizeType ncoords_cur,
                       SizeType nbins) noexcept {
    constexpr SizeType kBlockSize = 32;
    const SizeType fold_stride    = 2 * nbins;
    for (SizeType icoord_block = 0; icoord_block < ncoords_cur;
         icoord_block += kBlockSize) {
        const auto block_end = std::min(icoord_block + kBlockSize, ncoords_cur);
        for (SizeType icoord = icoord_block; icoord < block_end; ++icoord) {
            const auto* __restrict__ coord_cur = &coords[icoord];
            const auto prev_offset =
                static_cast<SizeType>(coord_cur->idx) * fold_stride;
            shift_add_linear_with_buffer(
                fold_tail_seg + prev_offset, fold_head_seg + prev_offset,
                coord_cur->shift, fold_out_seg + (icoord * fold_stride), nbins);
        }
    }
}

void ffa_iter_segment_freq(const float* __restrict__ fold_in,
                           float* __restrict__ fold_out,
                           const coord::FFACoordFreq* __restrict__ coords,
                           SizeType ncoords_cur,
                           SizeType ncoords_prev,
                           SizeType nsegments,
                           SizeType nbins,
                           int nthreads) {
    nthreads = std::max(nthreads, 1);
    // Process one segment at a time to keep data in cache
    const SizeType fold_stride     = 2 * nbins;
    const SizeType seg_prev_stride = ncoords_prev * fold_stride;
    const SizeType seg_out_stride  = ncoords_cur * fold_stride;

#pragma omp parallel num_threads(nthreads) default(none)                       \
    shared(fold_in, fold_out, coords, ncoords_cur, nsegments, nbins,           \
               seg_prev_stride, seg_out_stride)
    {
#pragma omp for schedule(static)
        for (SizeType iseg = 0; iseg < nsegments; ++iseg) {
            ffa_merge_segment_freq(
                fold_in + ((iseg * 2) * seg_prev_stride),
                fold_in + (((iseg * 2) + 1) * seg_prev_stride),
                fold_out + (iseg * seg_out_stride), coords, ncoords_cur, nbins);
        }
    }
}

void ffa_iter_standard_freq(const float* __restrict__ fold_in,
                            float* __restrict__ fold_out,
                            const coord::FFACoordFreq* __restrict__ coords,
                            SizeType ncoords_cur,
                            SizeType ncoords_prev,
                            SizeType nsegments,
                            SizeType nbins,
                            int nthreads) {
    nthreads                       = std::max(nthreads, 1);
    constexpr SizeType kBlockSize  = 32;
    const SizeType fold_stride     = 2 * nbins;
    const SizeType seg_prev_stride = ncoords_prev * fold_stride;
    const SizeType seg_out_stride  = ncoords_cur * fold_stride;

#pragma omp parallel num_threads(nthreads) default(none)                       \
    shared(fold_in, fold_out, coords, ncoords_cur, nsegments, nbins,           \
               fold_stride, seg_prev_stride, seg_out_stride)
    {
#pragma omp for schedule(static)
        for (SizeType icoord_block = 0; icoord_block < ncoords_cur;
             icoord_block += kBlockSize) {
            const auto block_end =
                std::min(icoord_block + kBlockSize, ncoords_cur);
            for (SizeType iseg = 0; iseg < nsegments; ++iseg) {
                for (SizeType icoord = icoord_block; icoord < block_end;
                     ++icoord) {
                    const auto* __restrict__ coord_cur = &coords[icoord];
                    const auto tail_offset =
                        ((iseg * 2) * seg_prev_stride) +
                        (static_cast<SizeType>(coord_cur->idx) * fold_stride);
                    const auto head_offset =
                        (((iseg * 2) + 1) * seg_prev_stride) +
                        (static_cast<SizeType>(coord_cur->idx) * fold_stride);
                    const auto out_offset =
                        (iseg * seg_out_stride) + (icoord * fold_stride);

                    const auto* __restrict__ fold_tail = &fold_in[tail_offset];
                    const auto* __restrict__ fold_head = &fold_in[head_offset];
                    auto* __restrict__ fold_sum        = &fold_out[out_offset];

                    shift_add_linear_with_buffer(fold_tail, fold_head,
                                                 coord_cur->shift, fold_sum,
                                                 nbins);
                }
            }
        }
    }
}

void ffa_iter_segment(const float* __restrict__ fold_in,
                      float* __restrict__ fold_out,
                      const coord::FFACoord* __restrict__ coords,
                      SizeType ncoords_cur,
                      SizeType ncoords_prev,
                      SizeType nsegments,
                      SizeType nbins,
                      int nthreads) {
    nthreads = std::max(nthreads, 1);
    // Process one segment at a time to keep data in cache
    constexpr SizeType kBlockSize  = 32;
    const SizeType fold_stride     = 2 * nbins;
    const SizeType seg_prev_stride = ncoords_prev * fold_stride;
    const SizeType seg_out_stride  = ncoords_cur * fold_stride;

#pragma omp parallel num_threads(nthreads) default(none)                       \
    shared(fold_in, fold_out, coords, ncoords_cur, ncoords_prev, nsegments,    \
               nbins, fold_stride, seg_prev_stride, seg_out_stride)
    {
#pragma omp for
        for (SizeType iseg = 0; iseg < nsegments; ++iseg) {
            // Process coordinates in blocks within each segment
            for (SizeType icoord_block = 0; icoord_block < ncoords_cur;
                 icoord_block += kBlockSize) {
                const auto block_end =
                    std::min(icoord_block + kBlockSize, ncoords_cur);
                for (SizeType icoord = icoord_block; icoord < block_end;
                     ++icoord) {
                    const auto* __restrict__ coord_cur = &coords[icoord];
                    const auto tail_offset =
                        ((iseg * 2) * seg_prev_stride) +
                        (static_cast<SizeType>(coord_cur->i_tail) *
                         fold_stride);
                    const auto head_offset =
                        (((iseg * 2) + 1) * seg_prev_stride) +
                        (static_cast<SizeType>(coord_cur->i_head) *
                         fold_stride);
                    const auto out_offset =
                        (iseg * seg_out_stride) + (icoord * fold_stride);

                    const auto* __restrict__ fold_tail = &fold_in[tail_offset];
                    const auto* __restrict__ fold_head = &fold_in[head_offset];
                    auto* __restrict__ fold_sum        = &fold_out[out_offset];

                    shift_add_binary_direct(fold_tail, coord_cur->shift_tail,
                                            fold_head, coord_cur->shift_head,
                                            fold_sum, nbins);
                }
            }
        }
    }
}

void ffa_iter_standard(const float* __restrict__ fold_in,
                       float* __restrict__ fold_out,
                       const coord::FFACoord* __restrict__ coords,
                       SizeType ncoords_cur,
                       SizeType ncoords_prev,
                       SizeType nsegments,
                       SizeType nbins,
                       int nthreads) {
    nthreads                       = std::max(nthreads, 1);
    constexpr SizeType kBlockSize  = 32;
    const SizeType fold_stride     = 2 * nbins;
    const SizeType seg_prev_stride = ncoords_prev * fold_stride;
    const SizeType seg_out_stride  = ncoords_cur * fold_stride;

#pragma omp parallel num_threads(nthreads) default(none)                       \
    shared(fold_in, fold_out, coords, ncoords_cur, ncoords_prev, nsegments,    \
               nbins, fold_stride, seg_prev_stride, seg_out_stride)
    {
#pragma omp for
        for (SizeType icoord_block = 0; icoord_block < ncoords_cur;
             icoord_block += kBlockSize) {
            const auto block_end =
                std::min(icoord_block + kBlockSize, ncoords_cur);
            for (SizeType iseg = 0; iseg < nsegments; ++iseg) {
                for (SizeType icoord = icoord_block; icoord < block_end;
                     ++icoord) {
                    const auto* __restrict__ coord_cur = &coords[icoord];
                    const auto tail_offset =
                        ((iseg * 2) * seg_prev_stride) +
                        (static_cast<SizeType>(coord_cur->i_tail) *
                         fold_stride);
                    const auto head_offset =
                        (((iseg * 2) + 1) * seg_prev_stride) +
                        (static_cast<SizeType>(coord_cur->i_head) *
                         fold_stride);
                    const auto out_offset =
                        (iseg * seg_out_stride) + (icoord * fold_stride);

                    const auto* __restrict__ fold_tail = &fold_in[tail_offset];
                    const auto* __restrict__ fold_head = &fold_in[head_offset];
                    auto* __restrict__ fold_sum        = &fold_out[out_offset];

                    shift_add_binary_direct(fold_tail, coord_cur->shift_tail,
                                            fold_head, coord_cur->shift_head,
                                            fold_sum, nbins);
                }
            }
        }
    }
}

void ffa_complex_iter_segment(const ComplexType* __restrict__ fold_in,
                              ComplexType* __restrict__ fold_out,
                              const coord::FFACoord* __restrict__ coords,
                              SizeType ncoords_cur,
                              SizeType ncoords_prev,
                              SizeType nsegments,
                              SizeType nbins_f,
                              SizeType nbins,
                              std::span<PhaseStep> table,
                              int nthreads) {
    nthreads = std::max(nthreads, 1);
    // Process one segment at a time to keep data in cache
    constexpr SizeType kBlockSize  = 32;
    const SizeType fold_stride     = 2 * nbins_f;
    const SizeType seg_prev_stride = ncoords_prev * fold_stride;
    const SizeType seg_out_stride  = ncoords_cur * fold_stride;
    // Few coordinates and many segments: the phase steps of a batch of
    // coordinates (whole step blocks, tail and head halves of the table),
    // reused by every segment.
    const SizeType batch = (table.size() / 2 / kBlockSize) * kBlockSize;
    PhaseStep* __restrict__ steps_tail = table.data();
    PhaseStep* __restrict__ steps_head = table.data() + batch;

#pragma omp parallel num_threads(nthreads) default(none)                       \
    shared(fold_in, fold_out, coords, ncoords_cur, ncoords_prev, nsegments,    \
               nbins_f, nbins, fold_stride, seg_prev_stride, seg_out_stride,   \
               steps_tail, steps_head, batch)
    for (SizeType c0 = 0; c0 < ncoords_cur; c0 += batch) {
        const SizeType c1 = std::min(c0 + batch, ncoords_cur);
#pragma omp for schedule(static)
        for (SizeType icoord_block = c0; icoord_block < c1;
             icoord_block += kBlockSize) {
            const SizeType nblock =
                std::min(icoord_block + kBlockSize, c1) - icoord_block;
            const auto* block = coords + icoord_block;
            fill_merge_phase_steps(
                [block](SizeType i) { return block[i].shift_tail; }, nblock,
                nbins, steps_tail + (icoord_block - c0));
            fill_merge_phase_steps(
                [block](SizeType i) { return block[i].shift_head; }, nblock,
                nbins, steps_head + (icoord_block - c0));
        }
#pragma omp for schedule(static)
        for (SizeType iseg = 0; iseg < nsegments; ++iseg) {
            for (SizeType icoord = c0; icoord < c1; ++icoord) {
                const auto* __restrict__ coord_cur = &coords[icoord];
                const auto tail_offset =
                    ((iseg * 2) * seg_prev_stride) +
                    (static_cast<SizeType>(coord_cur->i_tail) * fold_stride);
                const auto head_offset =
                    (((iseg * 2) + 1) * seg_prev_stride) +
                    (static_cast<SizeType>(coord_cur->i_head) * fold_stride);
                const auto out_offset =
                    (iseg * seg_out_stride) + (icoord * fold_stride);
                shift_add_complex_recurrence_binary_steps(
                    &fold_in[tail_offset], steps_tail[icoord - c0],
                    &fold_in[head_offset], steps_head[icoord - c0],
                    &fold_out[out_offset], nbins_f);
            }
        }
    }
}

void ffa_complex_iter_standard(const ComplexType* __restrict__ fold_in,
                               ComplexType* __restrict__ fold_out,
                               const coord::FFACoord* __restrict__ coords,
                               SizeType ncoords_cur,
                               SizeType ncoords_prev,
                               SizeType nsegments,
                               SizeType nbins_f,
                               SizeType nbins,
                               int nthreads) {
    nthreads                       = std::max(nthreads, 1);
    constexpr SizeType kBlockSize  = kMergeStepBlock;
    const SizeType fold_stride     = 2 * nbins_f;
    const SizeType seg_prev_stride = ncoords_prev * fold_stride;
    const SizeType seg_out_stride  = ncoords_cur * fold_stride;

#pragma omp parallel for num_threads(nthreads) default(none)                   \
    shared(fold_in, fold_out, coords, ncoords_cur, ncoords_prev, nsegments,    \
               nbins_f, nbins, fold_stride, seg_prev_stride, seg_out_stride)
    for (SizeType icoord_block = 0; icoord_block < ncoords_cur;
         icoord_block += kBlockSize) {
        const SizeType nblock =
            std::min(icoord_block + kBlockSize, ncoords_cur) - icoord_block;
        const auto* block = coords + icoord_block;
        // Phase steps of this block, reused by every segment.
        std::array<PhaseStep, kBlockSize> steps_tail;
        std::array<PhaseStep, kBlockSize> steps_head;
        fill_merge_phase_steps(
            [block](SizeType i) { return block[i].shift_tail; }, nblock, nbins,
            steps_tail.data());
        fill_merge_phase_steps(
            [block](SizeType i) { return block[i].shift_head; }, nblock, nbins,
            steps_head.data());
        for (SizeType iseg = 0; iseg < nsegments; ++iseg) {
            for (SizeType ib = 0; ib < nblock; ++ib) {
                const auto* __restrict__ coord_cur = &block[ib];
                const auto tail_offset =
                    ((iseg * 2) * seg_prev_stride) +
                    (static_cast<SizeType>(coord_cur->i_tail) * fold_stride);
                const auto head_offset =
                    (((iseg * 2) + 1) * seg_prev_stride) +
                    (static_cast<SizeType>(coord_cur->i_head) * fold_stride);
                const auto out_offset = (iseg * seg_out_stride) +
                                        ((icoord_block + ib) * fold_stride);
                shift_add_complex_recurrence_binary_steps(
                    &fold_in[tail_offset], steps_tail[ib],
                    &fold_in[head_offset], steps_head[ib],
                    &fold_out[out_offset], nbins_f);
            }
        }
    }
}

/// out[k] = sum over q of data[q][k] * d_q^k, for E and V.
template <SizeType kWays>
void shift_add_complex_ways(const std::array<const ComplexType*, kWays>& data,
                            const std::array<const PhaseStep*, kWays>& steps,
                            ComplexType* __restrict__ out,
                            SizeType nbins_f) noexcept {
    using BatchType                  = xsimd::batch<ComplexType>;
    static constexpr auto kBatchSize = BatchType::size;
    std::array<BatchType, kWays> in_block;
    std::array<ComplexType, kWays> start;
    for (SizeType q = 0; q < kWays; ++q) {
        in_block[q] = in_block_phases(*steps[q]);
        start[q]    = {1.0F, 0.0F};
    }
    SizeType k = 0;
    for (; k + kBatchSize <= nbins_f; k += kBatchSize) {
        BatchType phase = xsimd::broadcast(start[0]) * in_block[0];
        BatchType e     = xsimd::load_unaligned(data[0] + k) * phase;
        BatchType v     = xsimd::load_unaligned(data[0] + nbins_f + k) * phase;
        start[0] *= steps[0]->block;
        for (SizeType q = 1; q < kWays; ++q) {
            phase = xsimd::broadcast(start[q]) * in_block[q];
            e     = xsimd::fma(xsimd::load_unaligned(data[q] + k), phase, e);
            v = xsimd::fma(xsimd::load_unaligned(data[q] + nbins_f + k), phase,
                           v);
            start[q] *= steps[q]->block;
        }
        e.store_unaligned(out + k);
        v.store_unaligned(out + nbins_f + k);
    }
    for (; k < nbins_f; ++k) {
        ComplexType e{};
        ComplexType v{};
        for (SizeType q = 0; q < kWays; ++q) {
            e += data[q][k] * start[q];
            v += data[q][nbins_f + k] * start[q];
            start[q] *= steps[q]->step;
        }
        out[k]           = e;
        out[nbins_f + k] = v;
    }
}

/// FFAStoredLevel::offset of the parents of a row in each part of a segment.
template <SizeType kWays>
std::array<SizeType, kWays> merge_sources(const FFAMergeLevel& level,
                                          SizeType segment,
                                          const FFAMergeRow& row) noexcept {
    std::array<SizeType, kWays> from;
    for (SizeType q = 0; q < kWays; ++q) {
        from[q] = level.in.offset((segment * kWays) + q, row.parent);
    }
    return from;
}

template <SizeType kWays>
void ffa_complex_merge_ways(const ComplexType* __restrict__ fold_in,
                            ComplexType* __restrict__ fold_out,
                            const FFAMergeLevel& level,
                            SizeType nbins_f,
                            SizeType nbins,
                            int nthreads) {
    nthreads                  = std::max(nthreads, 1);
    constexpr SizeType kBlock = kMergeStepBlock;
    const SizeType stride     = 2 * nbins_f;
    const SizeType nrows      = level.rows.size();
    const SizeType nblocks    = (level.out.cols + kBlock - 1) / kBlock;
    const auto nb             = static_cast<double>(nbins);

#pragma omp parallel for collapse(2) num_threads(nthreads)                     \
    schedule(dynamic) default(none)                                            \
    shared(fold_in, fold_out, level, nbins_f, nbins, stride, nrows, nblocks,   \
               nb)
    for (SizeType row = 0; row < nrows; ++row) {
        for (SizeType block = 0; block < nblocks; ++block) {
            const SizeType c0     = block * kBlock;
            const SizeType c1     = std::min(c0 + kBlock, level.out.cols);
            const FFAMergeRow& at = level.rows[row];
            // Parents and phase steps of the block, for every segment; made
            // at the first segment that wants one of its columns.
            std::array<std::array<SizeType, kBlock>, kWays> parent;
            std::array<std::array<PhaseStep, kBlock>, kWays> steps;
            bool ready = false;
            for (SizeType i = 0; i < level.nsegments; ++i) {
                const SizeType iseg = level.first_segment + i;
                SizeType lo         = c0;
                SizeType hi         = c1;
                if (!level.wanted.empty()) {
                    const auto& span = level.wanted[(iseg * nrows) + row];
                    lo               = std::max<SizeType>(lo, span.lo);
                    hi = std::min<SizeType>(hi, SizeType{span.hi} + 1);
                }
                if (lo >= hi) {
                    continue;
                }
                for (SizeType q = 0; q < kWays && !ready; ++q) {
                    std::array<double, kBlock> shift{};
                    for (SizeType c = c0; c < c1; ++c) {
                        const double f = psr_utils::get_param_val_at_idx(
                            level.freq, level.out.cols, c);
                        parent[q][c - c0] =
                            (at.parent * level.in.cols) +
                            psr_utils::get_nearest_idx_analytical(
                                f * at.w[q], level.freq, level.in.cols);
                        const double turns = f * at.u[q];
                        shift[c - c0]      = (turns - std::floor(turns)) * nb;
                    }
                    fill_merge_phase_steps(
                        [&shift](SizeType i) { return shift[i]; }, c1 - c0,
                        nbins, steps[q].data());
                }
                ready           = true;
                const auto from = merge_sources<kWays>(level, iseg, at);
                const SizeType into =
                    level.out.offset(iseg, row) + (row * level.out.cols);
                for (SizeType c = lo; c < hi; ++c) {
                    std::array<const ComplexType*, kWays> data;
                    std::array<const PhaseStep*, kWays> step;
                    for (SizeType q = 0; q < kWays; ++q) {
                        data[q] =
                            fold_in + ((from[q] + parent[q][c - c0]) * stride);
                        step[q] = &steps[q][c - c0];
                    }
                    shift_add_complex_ways<kWays>(
                        data, step, fold_out + ((into + c) * stride), nbins_f);
                }
            }
        }
    }
}

/// Rotate kWays (e, v) profiles by whole bins and add them. The shifts split
/// the bins into runs in which every source is contiguous.
template <SizeType kWays>
void shift_add_ways(const std::array<const float*, kWays>& data,
                    const std::array<SizeType, kWays>& shift,
                    float* __restrict__ out,
                    SizeType nbins) noexcept {
    std::array<SizeType, kWays> ends = shift;
    std::ranges::sort(ends);
    const auto add = [&](SizeType begin, SizeType end) {
        std::array<const float*, kWays> from;
        for (SizeType q = 0; q < kWays; ++q) {
            from[q] = data[q] + begin + (begin < shift[q] ? nbins : 0);
            from[q] -= shift[q];
        }
        for (const SizeType channel : {SizeType{0}, nbins}) {
            const float* __restrict__ a = from[0] + channel;
            const float* __restrict__ b = from[1] + channel;
            float* __restrict__ to      = out + begin + channel;
            if constexpr (kWays == 2) {
#pragma omp simd
                for (SizeType j = 0; j < end - begin; ++j) {
                    to[j] = a[j] + b[j];
                }
            } else {
                const float* __restrict__ c = from[2] + channel;
                const float* __restrict__ d = from[3] + channel;
#pragma omp simd
                for (SizeType j = 0; j < end - begin; ++j) {
                    to[j] = (a[j] + b[j]) + (c[j] + d[j]);
                }
            }
        }
    };
    SizeType begin = 0;
    for (const SizeType end : ends) {
        if (end > begin) {
            add(begin, end);
            begin = end;
        }
    }
    add(begin, nbins);
}

template <SizeType kWays>
void ffa_merge_ways(const float* __restrict__ fold_in,
                    float* __restrict__ fold_out,
                    const FFAMergeLevel& level,
                    SizeType nbins,
                    int nthreads) {
    nthreads                  = std::max(nthreads, 1);
    constexpr SizeType kBlock = kMergeStepBlock;
    const SizeType stride     = 2 * nbins;
    const SizeType nrows      = level.rows.size();
    const SizeType nblocks    = (level.out.cols + kBlock - 1) / kBlock;

#pragma omp parallel for collapse(2) num_threads(nthreads)                     \
    schedule(dynamic) default(none)                                            \
    shared(fold_in, fold_out, level, nbins, stride, nrows, nblocks)
    for (SizeType row = 0; row < nrows; ++row) {
        for (SizeType block = 0; block < nblocks; ++block) {
            const SizeType c0     = block * kBlock;
            const SizeType c1     = std::min(c0 + kBlock, level.out.cols);
            const FFAMergeRow& at = level.rows[row];
            // Parents and shifts of the block, for every segment.
            std::array<std::array<SizeType, kWays>, kBlock> parent;
            std::array<std::array<SizeType, kWays>, kBlock> shift;
            for (SizeType c = c0; c < c1; ++c) {
                const double f = psr_utils::get_param_val_at_idx(
                    level.freq, level.out.cols, c);
                for (SizeType q = 0; q < kWays; ++q) {
                    parent[c - c0][q] =
                        (at.parent * level.in.cols) +
                        psr_utils::get_nearest_idx_analytical(
                            f * at.w[q], level.freq, level.in.cols);
                    const double turns = at.u[q] * f;
                    shift[c - c0][q]   = turn_bins(
                        static_cast<std::uint32_t>(static_cast<std::uint64_t>(
                            (turns - std::floor(turns)) * 0x1p32)),
                        static_cast<std::uint32_t>(nbins));
                }
            }
            for (SizeType i = 0; i < level.nsegments; ++i) {
                const SizeType iseg = level.first_segment + i;
                SizeType lo         = c0;
                SizeType hi         = c1;
                if (!level.wanted.empty()) {
                    const auto& span = level.wanted[(iseg * nrows) + row];
                    lo               = std::max<SizeType>(lo, span.lo);
                    hi = std::min<SizeType>(hi, SizeType{span.hi} + 1);
                }
                if (lo >= hi) {
                    continue;
                }
                const auto from = merge_sources<kWays>(level, iseg, at);
                const SizeType into =
                    level.out.offset(iseg, row) + (row * level.out.cols);
                for (SizeType c = lo; c < hi; ++c) {
                    std::array<const float*, kWays> data;
                    for (SizeType q = 0; q < kWays; ++q) {
                        data[q] =
                            fold_in + ((from[q] + parent[c - c0][q]) * stride);
                    }
                    shift_add_ways<kWays>(data, shift[c - c0],
                                          fold_out + ((into + c) * stride),
                                          nbins);
                }
            }
        }
    }
}

/**
 * @brief Run `merge(fold_in, fold_out, level, nthreads)` on a level. A low
 * level has many segments, but too few blocks to keep the threads busy: there
 * each thread merges all blocks of its share of the segments.
 */
template <class T, class Merge>
void share_merge(const T* __restrict__ fold_in,
                 T* __restrict__ fold_out,
                 const FFAMergeLevel& level,
                 int nthreads,
                 const Merge& merge) {
    const SizeType nrows = level.rows.size();
    const SizeType nblocks =
        (level.out.cols + kMergeStepBlock - 1) / kMergeStepBlock;
    const SizeType nworkers = static_cast<SizeType>(std::max(nthreads, 1));
    constexpr SizeType kMinSegments = 64; // per thread: the block setup pays
    if (nworkers == 1 || nrows * nblocks >= 4 * nworkers ||
        level.nsegments < kMinSegments * nworkers) {
        merge(fold_in, fold_out, level, nthreads);
        return;
    }
#pragma omp parallel for num_threads(nthreads) schedule(static) default(none)  \
    shared(merge, fold_in, fold_out, level, nworkers)
    for (SizeType i = 0; i < nworkers; ++i) {
        FFAMergeLevel share = level;
        const SizeType lo   = i * level.nsegments / nworkers;
        const SizeType hi   = (i + 1) * level.nsegments / nworkers;
        share.first_segment = level.first_segment + lo;
        share.nsegments     = hi - lo;
        merge(fold_in, fold_out, share, 1);
    }
}

void ffa_complex_iter_segment_freq(
    const ComplexType* __restrict__ fold_in,
    ComplexType* __restrict__ fold_out,
    const coord::FFACoordFreq* __restrict__ coords,
    SizeType ncoords_cur,
    SizeType ncoords_prev,
    SizeType nsegments,
    SizeType nbins_f,
    SizeType nbins,
    std::span<PhaseStep> table,
    int nthreads) {
    nthreads = std::max(nthreads, 1);
    // Process one segment at a time to keep data in cache
    constexpr SizeType kBlockSize  = 32;
    const SizeType fold_stride     = 2 * nbins_f;
    const SizeType seg_prev_stride = ncoords_prev * fold_stride;
    const SizeType seg_out_stride  = ncoords_cur * fold_stride;
    // Few coordinates and many segments: the phase steps of a batch of
    // coordinates (whole step blocks), reused by every segment.
    const SizeType batch          = (table.size() / kBlockSize) * kBlockSize;
    PhaseStep* __restrict__ steps = table.data();

#pragma omp parallel num_threads(nthreads) default(none)                       \
    shared(fold_in, fold_out, coords, ncoords_cur, ncoords_prev, nsegments,    \
               nbins_f, nbins, fold_stride, seg_prev_stride, seg_out_stride,   \
               steps, batch)
    for (SizeType c0 = 0; c0 < ncoords_cur; c0 += batch) {
        const SizeType c1 = std::min(c0 + batch, ncoords_cur);
#pragma omp for schedule(static)
        for (SizeType icoord_block = c0; icoord_block < c1;
             icoord_block += kBlockSize) {
            const SizeType nblock =
                std::min(icoord_block + kBlockSize, c1) - icoord_block;
            const auto* block = coords + icoord_block;
            fill_merge_phase_steps(
                [block](SizeType i) { return block[i].shift; }, nblock, nbins,
                steps + (icoord_block - c0));
        }
#pragma omp for schedule(static)
        for (SizeType iseg = 0; iseg < nsegments; ++iseg) {
            for (SizeType icoord = c0; icoord < c1; ++icoord) {
                const auto idx = static_cast<SizeType>(coords[icoord].idx);
                const auto tail_offset =
                    ((iseg * 2) * seg_prev_stride) + (idx * fold_stride);
                const auto head_offset =
                    (((iseg * 2) + 1) * seg_prev_stride) + (idx * fold_stride);
                const auto out_offset =
                    (iseg * seg_out_stride) + (icoord * fold_stride);
                shift_add_complex_recurrence_linear_steps(
                    &fold_in[tail_offset], &fold_in[head_offset],
                    steps[icoord - c0], &fold_out[out_offset], nbins_f);
            }
        }
    }
}

void ffa_complex_iter_standard_freq(
    const ComplexType* __restrict__ fold_in,
    ComplexType* __restrict__ fold_out,
    const coord::FFACoordFreq* __restrict__ coords,
    SizeType ncoords_cur,
    SizeType ncoords_prev,
    SizeType nsegments,
    SizeType nbins_f,
    SizeType nbins,
    int nthreads) {
    nthreads                       = std::max(nthreads, 1);
    constexpr SizeType kBlockSize  = kMergeStepBlock;
    const SizeType fold_stride     = 2 * nbins_f;
    const SizeType seg_prev_stride = ncoords_prev * fold_stride;
    const SizeType seg_out_stride  = ncoords_cur * fold_stride;

#pragma omp parallel for num_threads(nthreads) default(none)                   \
    shared(fold_in, fold_out, coords, ncoords_cur, ncoords_prev, nsegments,    \
               nbins_f, nbins, fold_stride, seg_prev_stride, seg_out_stride)
    for (SizeType icoord_block = 0; icoord_block < ncoords_cur;
         icoord_block += kBlockSize) {
        const SizeType nblock =
            std::min(icoord_block + kBlockSize, ncoords_cur) - icoord_block;
        const auto* block = coords + icoord_block;
        // Phase steps of this block, reused by every segment.
        std::array<PhaseStep, kBlockSize> steps;
        fill_merge_phase_steps([block](SizeType i) { return block[i].shift; },
                               nblock, nbins, steps.data());
        for (SizeType iseg = 0; iseg < nsegments; ++iseg) {
            for (SizeType ib = 0; ib < nblock; ++ib) {
                const auto idx = static_cast<SizeType>(block[ib].idx);
                const auto tail_offset =
                    ((iseg * 2) * seg_prev_stride) + (idx * fold_stride);
                const auto head_offset =
                    (((iseg * 2) + 1) * seg_prev_stride) + (idx * fold_stride);
                const auto out_offset = (iseg * seg_out_stride) +
                                        ((icoord_block + ib) * fold_stride);
                shift_add_complex_recurrence_linear_steps(
                    &fold_in[tail_offset], &fold_in[head_offset], steps[ib],
                    &fold_out[out_offset], nbins_f);
            }
        }
    }
}

[[nodiscard]] inline SizeType segment_valid_samps(SizeType start_idx,
                                                  SizeType max_len,
                                                  SizeType nsamps) noexcept {
    if (start_idx >= nsamps) {
        return 0;
    }
    return std::min(max_len, nsamps - start_idx);
}

void fill_segment_prefix(const float* __restrict__ src,
                         double* __restrict__ dst,
                         SizeType segment_len,
                         SizeType valid_len) noexcept {
    double acc       = 0.0;
    dst[0]           = 0.0;
    const SizeType n = std::min(segment_len, valid_len);
    for (SizeType i = 0; i < n; ++i) {
        acc += static_cast<double>(src[i]);
        dst[i + 1] = acc;
    }
    for (SizeType i = n; i < segment_len; ++i) {
        dst[i + 1] = acc;
    }
}

/// Fold coordinates `[coord_begin, coord_end)` from prefix sums into a packed
/// `[ncoords, 2, nbins]` buffer. Each bin is the float-rounded double sum of
/// its runs, accumulated when a bin is visited more than once.
void brute_fold_runs_range(const double* __restrict__ prefix_e,
                           const double* __restrict__ prefix_v,
                           float* __restrict__ fold_packed,
                           const PhaseRun* __restrict__ runs,
                           const SizeType* __restrict__ run_offsets,
                           SizeType coord_begin,
                           SizeType coord_end,
                           SizeType nbins) noexcept {
    const SizeType ncoords     = coord_end - coord_begin;
    const SizeType fold_stride = 2 * nbins;
    std::fill(fold_packed, fold_packed + (ncoords * fold_stride), 0.0F);
    for (SizeType local = 0; local < ncoords; ++local) {
        const SizeType ifreq       = coord_begin + local;
        float* __restrict__ fold_e = fold_packed + (local * fold_stride);
        float* __restrict__ fold_v = fold_e + nbins;
        const PhaseRun* run        = runs + run_offsets[ifreq];
        const PhaseRun* run_end    = runs + run_offsets[ifreq + 1];
        uint32_t start             = 0;
        for (; run != run_end; ++run) {
            const auto end = run->end;
            fold_e[run->bin] +=
                static_cast<float>(prefix_e[end] - prefix_e[start]);
            fold_v[run->bin] +=
                static_cast<float>(prefix_v[end] - prefix_v[start]);
            start = end;
        }
    }
}

#if defined(__AVX2__)
/// 4-segment batched brute fold using AVX2 SIMD on pre-interleaved prefixes.
/// Folds 4 segments simultaneously into fold_buf, then applies an SSE 4x4
/// matrix transpose into standard [iseg, ncoords, 2, nbins] layout.
void brute_fold_runs_range_4seg(const double* __restrict__ p4_e,
                                const double* __restrict__ p4_v,
                                float* __restrict__ cur_base,
                                float* __restrict__ fold_buf,
                                SizeType seg_stride,
                                const PhaseRun* __restrict__ runs,
                                const SizeType* __restrict__ run_offsets,
                                SizeType coord_begin,
                                SizeType coord_end,
                                SizeType nbins) noexcept {
    const SizeType ncoords       = coord_end - coord_begin;
    const SizeType total_bins    = 2 * nbins;
    const SizeType fold_stride_4 = total_bins * 4;

    float* dst0 = cur_base;
    float* dst1 = cur_base + seg_stride;
    float* dst2 = cur_base + 2 * seg_stride;
    float* dst3 = cur_base + 3 * seg_stride;

    for (SizeType local = 0; local < ncoords; ++local) {
        std::fill(fold_buf, fold_buf + fold_stride_4, 0.0F);

        float* __restrict__ fe = fold_buf;
        float* __restrict__ fv = fe + (nbins * 4);

        const SizeType ifreq    = coord_begin + local;
        const PhaseRun* run     = runs + run_offsets[ifreq];
        const PhaseRun* run_end = runs + run_offsets[ifreq + 1];

        __m256d prev_e = _mm256_loadu_pd(p4_e);
        __m256d prev_v = _mm256_loadu_pd(p4_v);

        for (; run + 2 <= run_end; run += 2) {
            const auto end0 = run[0].end;
            const auto bin0 = run[0].bin;
            const auto end1 = run[1].end;
            const auto bin1 = run[1].bin;

            __m256d cur_e0 = _mm256_loadu_pd(p4_e + end0 * 4);
            __m256d cur_v0 = _mm256_loadu_pd(p4_v + end0 * 4);
            __m256d cur_e1 = _mm256_loadu_pd(p4_e + end1 * 4);
            __m256d cur_v1 = _mm256_loadu_pd(p4_v + end1 * 4);

            __m256d diff_e0 = _mm256_sub_pd(cur_e0, prev_e);
            __m256d diff_v0 = _mm256_sub_pd(cur_v0, prev_v);
            __m256d diff_e1 = _mm256_sub_pd(cur_e1, cur_e0);
            __m256d diff_v1 = _mm256_sub_pd(cur_v1, cur_v0);

            prev_e = cur_e1;
            prev_v = cur_v1;

            __m128 de0 = _mm256_cvtpd_ps(diff_e0);
            __m128 dv0 = _mm256_cvtpd_ps(diff_v0);
            __m128 de1 = _mm256_cvtpd_ps(diff_e1);
            __m128 dv1 = _mm256_cvtpd_ps(diff_v1);

            __m128 old_e0 = _mm_loadu_ps(fe + bin0 * 4);
            __m128 old_v0 = _mm_loadu_ps(fv + bin0 * 4);
            __m128 old_e1 = _mm_loadu_ps(fe + bin1 * 4);
            __m128 old_v1 = _mm_loadu_ps(fv + bin1 * 4);

            _mm_storeu_ps(fe + bin0 * 4, _mm_add_ps(old_e0, de0));
            _mm_storeu_ps(fv + bin0 * 4, _mm_add_ps(old_v0, dv0));
            _mm_storeu_ps(fe + bin1 * 4, _mm_add_ps(old_e1, de1));
            _mm_storeu_ps(fv + bin1 * 4, _mm_add_ps(old_v1, dv1));
        }

        for (; run != run_end; ++run) {
            const auto end = run->end;
            const auto bin = run->bin;

            __m256d cur_e = _mm256_loadu_pd(p4_e + end * 4);
            __m256d cur_v = _mm256_loadu_pd(p4_v + end * 4);

            __m256d diff_e_d = _mm256_sub_pd(cur_e, prev_e);
            __m256d diff_v_d = _mm256_sub_pd(cur_v, prev_v);

            prev_e = cur_e;
            prev_v = cur_v;

            __m128 diff_e = _mm256_cvtpd_ps(diff_e_d);
            __m128 diff_v = _mm256_cvtpd_ps(diff_v_d);

            __m128 old_e = _mm_loadu_ps(fe + bin * 4);
            __m128 old_v = _mm_loadu_ps(fv + bin * 4);

            _mm_storeu_ps(fe + bin * 4, _mm_add_ps(old_e, diff_e));
            _mm_storeu_ps(fv + bin * 4, _mm_add_ps(old_v, diff_v));
        }

        const SizeType off = local * total_bins;
        float* d0          = dst0 + off;
        float* d1          = dst1 + off;
        float* d2          = dst2 + off;
        float* d3          = dst3 + off;

        SizeType b = 0;
        for (; b + 4 <= total_bins; b += 4) {
            __m128 r0 = _mm_loadu_ps(fold_buf + (b + 0) * 4);
            __m128 r1 = _mm_loadu_ps(fold_buf + (b + 1) * 4);
            __m128 r2 = _mm_loadu_ps(fold_buf + (b + 2) * 4);
            __m128 r3 = _mm_loadu_ps(fold_buf + (b + 3) * 4);

            _MM_TRANSPOSE4_PS(r0, r1, r2, r3);

            _mm_storeu_ps(d0 + b, r0);
            _mm_storeu_ps(d1 + b, r1);
            _mm_storeu_ps(d2 + b, r2);
            _mm_storeu_ps(d3 + b, r3);
        }
        for (; b < total_bins; ++b) {
            d0[b] = fold_buf[b * 4 + 0];
            d1[b] = fold_buf[b * 4 + 1];
            d2[b] = fold_buf[b * 4 + 2];
            d3[b] = fold_buf[b * 4 + 3];
        }
    }
}
#endif

[[nodiscard]] bool coords_idx_monotone(const coord::FFACoordFreq* coords,
                                       SizeType n) noexcept {
    for (SizeType i = 1; i < n; ++i) {
        if (coords[i].idx < coords[i - 1].idx) {
            return false;
        }
    }
    return true;
}

/// Widest `idx` span of any `window` consecutive coordinates. Monotone idx.
[[nodiscard]] SizeType max_idx_span(const coord::FFACoordFreq* coords,
                                    SizeType n,
                                    SizeType window) noexcept {
    if (n == 0 || window == 0) {
        return 0;
    }
    window        = std::min(window, n);
    SizeType best = 0;
    for (SizeType i = 0; i + window <= n; ++i) {
        const SizeType span =
            static_cast<SizeType>(coords[i + window - 1].idx) -
            static_cast<SizeType>(coords[i].idx) + 1;
        best = std::max(best, span);
    }
    return best;
}

struct CoordRange {
    SizeType lo{0};
    SizeType hi{0};
};

void tile_input_ranges(const coord::FFACoordFreq* const* coords_levels,
                       SizeType k_levels,
                       SizeType coord_begin,
                       SizeType coord_end,
                       CoordRange* ranges) noexcept {
    ranges[k_levels] = {.lo = coord_begin, .hi = coord_end};
    for (SizeType level = k_levels; level >= 1; --level) {
        const auto* coords   = coords_levels[level];
        const SizeType lo    = ranges[level].lo;
        const SizeType hi    = ranges[level].hi;
        ranges[level - 1].lo = static_cast<SizeType>(coords[lo].idx);
        ranges[level - 1].hi = static_cast<SizeType>(coords[hi - 1].idx) + 1;
    }
}

} // namespace

#if defined(__AVX2__)
/// Prefix sums of 4 consecutive segments, interleaved: dst[4 i + s] is the
/// sum of the first i samples of segment s (the same sequential double sums
/// as fill_segment_prefix).
void fill_segment_prefix_4seg(const float* __restrict__ src,
                              SizeType segment_len,
                              double* __restrict__ dst,
                              SizeType valid_samps) noexcept {
    std::array<double, 4> acc{};
    for (SizeType s = 0; s < 4; ++s) {
        dst[s] = 0.0;
    }
    if (valid_samps >= 4 * segment_len) {
        for (SizeType i = 0; i < segment_len; ++i) {
            for (SizeType s = 0; s < 4; ++s) {
                acc[s] += static_cast<double>(src[(s * segment_len) + i]);
                dst[((i + 1) * 4) + s] = acc[s];
            }
        }
        return;
    }
    for (SizeType i = 0; i < segment_len; ++i) {
        for (SizeType s = 0; s < 4; ++s) {
            const SizeType idx = (s * segment_len) + i;
            if (idx < valid_samps) {
                acc[s] += static_cast<double>(src[idx]);
            }
            dst[((i + 1) * 4) + s] = acc[s];
        }
    }
}
#endif

namespace {

/// Segments per prefix array of a brute fold of @p nseg segments: 4
/// interleaved (fill_segment_prefix_4seg, read by the 4-segment kernel) or 1.
[[nodiscard]] constexpr SizeType
prefix_unit([[maybe_unused]] SizeType nseg) noexcept {
#if defined(__AVX2__)
    return nseg >= 4 && nseg % 4 == 0 ? 4 : 1;
#else
    return 1;
#endif
}

/// Prefix sums of segments [seg0, seg0 + nseg), @p unit segments per array;
/// segment i starts at i * (segment_len + 1) in either layout.
void fill_segments_prefix(const float* __restrict__ ts,
                          SizeType seg0,
                          SizeType nseg,
                          SizeType unit,
                          SizeType segment_len,
                          SizeType total_samps,
                          double* __restrict__ dst) noexcept {
    for (SizeType iseg = 0; iseg < nseg; iseg += unit) {
        const SizeType start = (seg0 + iseg) * segment_len;
        const SizeType valid =
            segment_valid_samps(start, unit * segment_len, total_samps);
        double* out = dst + (iseg * (segment_len + 1));
#if defined(__AVX2__)
        if (unit == 4) {
            fill_segment_prefix_4seg(ts + start, segment_len, out, valid);
            continue;
        }
#endif
        fill_segment_prefix(ts + start, out, segment_len, valid);
    }
}

/// Folds @p unit segments from the arrays of fill_segments_prefix, the
/// profiles of a segment @p seg_stride floats after those of the one before.
/// @p scratch holds 8 * nbins floats (unit 4).
void brute_fold_runs_unit([[maybe_unused]] SizeType unit,
                          const double* prefix_e,
                          const double* prefix_v,
                          float* fold,
                          [[maybe_unused]] float* scratch,
                          [[maybe_unused]] SizeType seg_stride,
                          const PhaseRun* runs,
                          const SizeType* run_offsets,
                          SizeType coord_begin,
                          SizeType coord_end,
                          SizeType nbins) noexcept {
#if defined(__AVX2__)
    if (unit == 4) {
        brute_fold_runs_range_4seg(prefix_e, prefix_v, fold, scratch,
                                   seg_stride, runs, run_offsets, coord_begin,
                                   coord_end, nbins);
        return;
    }
#endif
    brute_fold_runs_range(prefix_e, prefix_v, fold, runs, run_offsets,
                          coord_begin, coord_end, nbins);
}

/// Prefix sums of every segment, for threads that share them.
void fill_shared_prefix(const float* ts_e,
                        const float* ts_v,
                        SizeType nsegments,
                        SizeType unit,
                        SizeType segment_len,
                        SizeType total_samps,
                        int nthreads,
                        utils::UninitVector<double>& prefix_e,
                        utils::UninitVector<double>& prefix_v) {
    prefix_e.resize(nsegments * (segment_len + 1));
    prefix_v.resize(nsegments * (segment_len + 1));
#pragma omp parallel for schedule(static) num_threads(nthreads) default(none)  \
    shared(ts_e, ts_v, nsegments, unit, segment_len, total_samps, prefix_e,    \
               prefix_v)
    for (SizeType iseg = 0; iseg < nsegments; iseg += unit) {
        const SizeType off = iseg * (segment_len + 1);
        fill_segments_prefix(ts_e, iseg, unit, unit, segment_len, total_samps,
                             prefix_e.data() + off);
        fill_segments_prefix(ts_v, iseg, unit, unit, segment_len, total_samps,
                             prefix_v.data() + off);
    }
}

} // namespace

void brute_fold_ts(const float* __restrict__ ts_e,
                   const float* __restrict__ ts_v,
                   float* __restrict__ fold,
                   const PhaseRun* __restrict__ runs,
                   const SizeType* __restrict__ run_offsets,
                   SizeType nsegments,
                   SizeType nfreqs,
                   SizeType segment_len,
                   SizeType nbins,
                   int nthreads,
                   SizeType nsamps) {
    nthreads = std::max(nthreads, 1);
    const SizeType total_samps =
        (nsamps == 0) ? (nsegments * segment_len) : nsamps;
    const SizeType seg_stride = nfreqs * 2 * nbins;
    // Groups of 4 segments go through the SIMD kernel (bit-exact with the
    // scalar one); the rest one by one.
#if defined(__AVX2__)
    const SizeType ngroups = nsegments / 4;
#else
    const SizeType ngroups = 0;
#endif
#pragma omp parallel num_threads(nthreads) default(none)                       \
    shared(ts_e, ts_v, fold, runs, run_offsets, nsegments, nfreqs,             \
               segment_len, nbins, seg_stride, ngroups, total_samps)
    {
#if defined(__AVX2__)
        std::vector<double> p4_e(4 * (segment_len + 1));
        std::vector<double> p4_v(4 * (segment_len + 1));
        std::vector<float> fold_buf(4 * 2 * nbins);
#pragma omp for schedule(static)
        for (SizeType igroup = 0; igroup < ngroups; ++igroup) {
            const SizeType iseg      = igroup * 4;
            const SizeType start_idx = iseg * segment_len;
            const SizeType valid_len =
                segment_valid_samps(start_idx, 4 * segment_len, total_samps);
            fill_segment_prefix_4seg(ts_e + start_idx, segment_len, p4_e.data(),
                                     valid_len);
            fill_segment_prefix_4seg(ts_v + start_idx, segment_len, p4_v.data(),
                                     valid_len);
            brute_fold_runs_range_4seg(p4_e.data(), p4_v.data(),
                                       fold + (iseg * seg_stride),
                                       fold_buf.data(), seg_stride, runs,
                                       run_offsets, 0, nfreqs, nbins);
        }
#endif
        std::vector<double> prefix_e(segment_len + 1);
        std::vector<double> prefix_v(segment_len + 1);
#pragma omp for schedule(static)
        for (SizeType iseg = ngroups * 4; iseg < nsegments; ++iseg) {
            const auto start_idx = iseg * segment_len;
            const auto valid_len =
                segment_valid_samps(start_idx, segment_len, total_samps);
            const auto* __restrict__ ts_e_seg = ts_e + start_idx;
            const auto* __restrict__ ts_v_seg = ts_v + start_idx;
            fill_segment_prefix(ts_e_seg, prefix_e.data(), segment_len,
                                valid_len);
            fill_segment_prefix(ts_v_seg, prefix_v.data(), segment_len,
                                valid_len);
            auto* __restrict__ fold_seg = fold + (iseg * seg_stride);
            brute_fold_runs_range(prefix_e.data(), prefix_v.data(), fold_seg,
                                  runs, run_offsets, 0, nfreqs, nbins);
        }
    }
}

void brute_fold_ffa_fused_freq(const float* __restrict__ ts_e,
                               const float* __restrict__ ts_v,
                               float* __restrict__ fold_out,
                               const PhaseRun* __restrict__ runs,
                               const SizeType* __restrict__ run_offsets,
                               const coord::FFACoordFreq* const* coords_levels,
                               const SizeType* ncoords,
                               SizeType nsegments,
                               SizeType nfreqs,
                               SizeType segment_len,
                               SizeType nbins,
                               SizeType nlevels,
                               int nthreads,
                               SizeType nsamps) {
    nthreads = std::max(nthreads, 1);
    const SizeType total_samps =
        (nsamps == 0) ? (nsegments * segment_len) : nsamps;
    const SizeType tile_segments = SizeType{1} << nlevels;
    const SizeType ntiles        = nsegments >> nlevels;
    const SizeType fold_stride   = 2 * nbins;
    // Largest per-level working set of one tile (floats). Profiles at level j
    // number (tile_segments >> j) * ncoords[j].
    SizeType tile_floats = 0;
    for (SizeType j = 0; j <= nlevels; ++j) {
        tile_floats = std::max(tile_floats,
                               (tile_segments >> j) * ncoords[j] * fold_stride);
    }
    const SizeType out_tile_stride = ncoords[nlevels] * fold_stride;
    const SizeType prefix_stride   = segment_len + 1;
    const SizeType unit            = prefix_unit(tile_segments);

#pragma omp parallel num_threads(nthreads) default(none)                       \
    shared(ts_e, ts_v, fold_out, runs, run_offsets, coords_levels, ncoords,    \
               nfreqs, segment_len, nbins, nlevels, tile_segments, ntiles,     \
               fold_stride, tile_floats, out_tile_stride, prefix_stride, unit, \
               total_samps)
    {
        std::vector<float> scratch_a(tile_floats);
        std::vector<float> scratch_b(tile_floats);
        // One unit of segments at a time: each prefix array is read once.
        utils::UninitVector<double> prefix_e(unit * prefix_stride);
        utils::UninitVector<double> prefix_v(unit * prefix_stride);

#pragma omp for schedule(static)
        for (SizeType itile = 0; itile < ntiles; ++itile) {
            float* cur  = scratch_a.data();
            float* next = scratch_b.data();
            for (SizeType iseg = 0; iseg < tile_segments; iseg += unit) {
                const SizeType seg = (itile * tile_segments) + iseg;
                fill_segments_prefix(ts_e, seg, unit, unit, segment_len,
                                     total_samps, prefix_e.data());
                fill_segments_prefix(ts_v, seg, unit, unit, segment_len,
                                     total_samps, prefix_v.data());
                brute_fold_runs_unit(unit, prefix_e.data(), prefix_v.data(),
                                     cur + (iseg * nfreqs * fold_stride), next,
                                     nfreqs * fold_stride, runs, run_offsets, 0,
                                     nfreqs, nbins);
            }
            for (SizeType j = 1; j <= nlevels; ++j) {
                const SizeType nseg_out      = tile_segments >> j;
                const SizeType seg_prev_strd = ncoords[j - 1] * fold_stride;
                const SizeType seg_out_strd  = ncoords[j] * fold_stride;
                float* out_base = (j == nlevels)
                                      ? fold_out + (itile * out_tile_stride)
                                      : next;
                for (SizeType iseg = 0; iseg < nseg_out; ++iseg) {
                    ffa_merge_segment_freq(
                        cur + ((iseg * 2) * seg_prev_strd),
                        cur + (((iseg * 2) + 1) * seg_prev_strd),
                        out_base + (iseg * seg_out_strd), coords_levels[j],
                        ncoords[j], nbins);
                }
                std::swap(cur, next);
            }
        }
    }
}

namespace {

/// Phasor table of one frequency: row j < nrows holds exp(i m phase_j),
/// m < nbins_f, as (re, im) pairs padded with zeros to row_len floats;
/// phase_j = -2 pi f (j tsamp - t_ref). Double, rounded once.
void fill_brute_phasors(double freq,
                        SizeType nrows,
                        SizeType nbins_f,
                        double tsamp,
                        double t_ref,
                        SizeType row_len,
                        float* __restrict__ table) noexcept {
    const double phase_factor = -2.0 * std::numbers::pi * freq;
    for (SizeType j = 0; j < nrows; ++j) {
        const double phase =
            phase_factor * ((static_cast<double>(j) * tsamp) - t_ref);
        float* row = table + (j * row_len);
        // exp(i m phase) by a double recurrence over m: its error (~m 1e-16)
        // stays far below the float rounding.
        const double w_re = std::cos(phase);
        const double w_im = std::sin(phase);
        double p_re       = 1.0;
        double p_im       = 0.0;
        for (SizeType m = 0; m < nbins_f; ++m) {
            row[2 * m]       = static_cast<float>(p_re);
            row[(2 * m) + 1] = static_cast<float>(p_im);
            const double r   = std::fma(p_re, w_re, -(p_im * w_im));
            p_im             = std::fma(p_re, w_im, p_im * w_re);
            p_re             = r;
        }
        for (SizeType c = 2 * nbins_f; c < row_len; ++c)
            row[c] = 0.0F;
    }
}

/// out[s][c0 + c] (+)= sum_j x[s][j] table[j][c0 + c], j < len, c < NV W,
/// for NS rows; `accumulate` adds to out instead of overwriting it.
template <SizeType NS, SizeType NV>
[[gnu::always_inline]] inline void
brute_gemm_block(const std::array<const float*, NS>& x,
                 const float* __restrict__ table,
                 SizeType segment_len,
                 SizeType row_len,
                 SizeType c0,
                 const std::array<float*, NS>& out,
                 bool accumulate) noexcept {
    using B               = xsimd::batch<float>;
    constexpr SizeType kW = B::size;
    // Two accumulators (even and odd samples): shorter float sums.
    std::array<std::array<B, NV>, NS> acc0;
    std::array<std::array<B, NV>, NS> acc1;
    for (SizeType s = 0; s < NS; ++s) {
        for (SizeType v = 0; v < NV; ++v) {
            acc0[s][v] =
                accumulate ? B::load_aligned(out[s] + c0 + (v * kW)) : B(0.0F);
            acc1[s][v] = B(0.0F);
        }
    }
    SizeType j = 0;
    for (; j + 2 <= segment_len; j += 2) {
        const float* t0 = table + (j * row_len) + c0;
        const float* t1 = t0 + row_len;
        std::array<B, NS> x0;
        std::array<B, NS> x1;
        for (SizeType s = 0; s < NS; ++s) {
            x0[s] = B(x[s][j]);
            x1[s] = B(x[s][j + 1]);
        }
        for (SizeType v = 0; v < NV; ++v) {
            const B a = B::load_aligned(t0 + (v * kW));
            const B b = B::load_aligned(t1 + (v * kW));
            for (SizeType s = 0; s < NS; ++s) {
                acc0[s][v] = xsimd::fma(x0[s], a, acc0[s][v]);
                acc1[s][v] = xsimd::fma(x1[s], b, acc1[s][v]);
            }
        }
    }
    for (; j < segment_len; ++j) {
        const float* t0 = table + (j * row_len) + c0;
        for (SizeType v = 0; v < NV; ++v) {
            const B a = B::load_aligned(t0 + (v * kW));
            for (SizeType s = 0; s < NS; ++s)
                acc0[s][v] = xsimd::fma(B(x[s][j]), a, acc0[s][v]);
        }
    }
    for (SizeType s = 0; s < NS; ++s)
        for (SizeType v = 0; v < NV; ++v)
            (acc0[s][v] + acc1[s][v]).store_aligned(out[s] + c0 + (v * kW));
}

/// Samples per sub-block of the direct Fourier brute fold (one table).
constexpr SizeType kBruteSub = 64;

template <SizeType NS>
void brute_gemm_rows(const std::array<const float*, NS>& x,
                     const float* table,
                     SizeType segment_len,
                     SizeType row_len,
                     const std::array<float*, NS>& out,
                     bool accumulate) noexcept {
    using B               = xsimd::batch<float>;
    constexpr SizeType kW = B::size;
#if defined(__AVX512F__)
    constexpr SizeType kMaxNV = NS >= 4 ? 3 : 5;
#else
    constexpr SizeType kMaxNV = NS >= 4 ? 1 : 2;
#endif
    SizeType c0 = 0;
    for (; c0 + (kMaxNV * kW) <= row_len; c0 += kMaxNV * kW)
        brute_gemm_block<NS, kMaxNV>(x, table, segment_len, row_len, c0, out,
                                     accumulate);
    switch ((row_len - c0) / kW) {
    case 1:
        brute_gemm_block<NS, 1>(x, table, segment_len, row_len, c0, out,
                                accumulate);
        break;
    case 2:
        brute_gemm_block<NS, 2>(x, table, segment_len, row_len, c0, out,
                                accumulate);
        break;
    case 3:
        brute_gemm_block<NS, 3>(x, table, segment_len, row_len, c0, out,
                                accumulate);
        break;
    case 4:
        brute_gemm_block<NS, 4>(x, table, segment_len, row_len, c0, out,
                                accumulate);
        break;
    default: // none left: the loop above leaves fewer than kMaxNV <= 5
        break;
    }
}

} // namespace

void brute_fold_ts_complex(const float* __restrict__ ts_e,
                           const float* __restrict__ ts_v,
                           ComplexType* __restrict__ fold,
                           const double* __restrict__ freqs,
                           SizeType nfreqs,
                           SizeType nsegments,
                           SizeType segment_len,
                           SizeType nbins,
                           double tsamp,
                           double t_ref,
                           int nthreads,
                           SizeType nsamps) {
    // fold[s][m] = sum_j x_s[j] exp(i m phase_j) as GEMMs against phasor
    // tables shared by every segment (each is folded from its own start).
    // The phase is linear in j, so j = B q + r splits it: sub-block q of B
    // samples is a GEMM against one B-row table T[r] = exp(i m phase'_r)
    // (phase' without t_ref: small, in L1), rotated by G[q] = exp(i m
    // phase_(B q)) and summed. A segment of at most B samples is one
    // sub-block with the full phase in T. Pairs of segments (e and v rows)
    // share the table loads.
    nthreads = std::max(nthreads, 1);
    const SizeType total_samps =
        (nsamps == 0) ? (nsegments * segment_len) : nsamps;
    constexpr SizeType kW   = xsimd::batch<float>::size;
    const SizeType nbins_f  = (nbins / 2) + 1;
    const SizeType row_len  = (((2 * nbins_f) + kW - 1) / kW) * kW;
    const SizeType sub      = std::min(segment_len, kBruteSub);
    const SizeType nsub     = (segment_len + sub - 1) / sub;
    const bool split        = nsub > 1;
    const SizeType t_stride = sub * row_len;
    const SizeType g_stride = nsub * 2 * nbins_f;
    AlignedFloatVec t_tables(nfreqs * t_stride);
    AlignedFloatVec g_tables(split ? nfreqs * g_stride : 0);
    for (SizeType f = 0; f < nfreqs; ++f) {
        fill_brute_phasors(freqs[f], sub, nbins_f, tsamp, split ? 0.0 : t_ref,
                           row_len, t_tables.data() + (f * t_stride));
        if (split) {
            fill_brute_phasors(freqs[f], nsub, nbins_f,
                               tsamp * static_cast<double>(sub), t_ref,
                               2 * nbins_f, g_tables.data() + (f * g_stride));
        }
    }
    const float* t_tab         = t_tables.data();
    const float* g_tab         = g_tables.data();
    const SizeType fold_stride = nfreqs * 2 * nbins_f; // per segment
    const SizeType npairs      = (nsegments + 1) / 2;
#pragma omp parallel num_threads(nthreads) default(none)                       \
    shared(ts_e, ts_v, fold, nfreqs, nsegments, segment_len, nbins_f, row_len, \
               sub, nsub, split, t_tab, g_tab, t_stride, g_stride,             \
               fold_stride, npairs, total_samps)
    {
        // Sub-block results, and their rotated sums (split only).
        AlignedFloatVec y_rows(4 * row_len);
        std::vector<float> acc(split ? 4 * 2 * nbins_f : 0);
        std::vector<float> tail_pad;
        const std::array<float*, 4> y{y_rows.data(), y_rows.data() + row_len,
                                      y_rows.data() + (2 * row_len),
                                      y_rows.data() + (3 * row_len)};
#pragma omp for schedule(static)
        for (SizeType ip = 0; ip < npairs; ++ip) {
            const SizeType s0   = 2 * ip;
            const SizeType nseg = std::min<SizeType>(2, nsegments - s0);
            const SizeType valid0 =
                segment_valid_samps(s0 * segment_len, segment_len, total_samps);
            const SizeType valid1 =
                (nseg == 2) ? segment_valid_samps((s0 + 1) * segment_len,
                                                  segment_len, total_samps)
                            : segment_len;
            const float* e0 = ts_e + (s0 * segment_len);
            const float* v0 = ts_v + (s0 * segment_len);
            if (valid0 < segment_len || valid1 < segment_len) {
                tail_pad.assign(4 * segment_len, 0.0F);
                std::copy_n(ts_e + (s0 * segment_len), valid0, tail_pad.data());
                std::copy_n(ts_v + (s0 * segment_len), valid0,
                            tail_pad.data() + (2 * segment_len));
                if (nseg == 2 && valid1 > 0) {
                    std::copy_n(ts_e + ((s0 + 1) * segment_len), valid1,
                                tail_pad.data() + segment_len);
                    std::copy_n(ts_v + ((s0 + 1) * segment_len), valid1,
                                tail_pad.data() + (3 * segment_len));
                }
                e0 = tail_pad.data();
                v0 = tail_pad.data() + (2 * segment_len);
            }
            for (SizeType f = 0; f < nfreqs; ++f) {
                const float* table = t_tab + (f * t_stride);
                std::fill(acc.begin(), acc.end(), 0.0F);
                for (SizeType q = 0; q < nsub; ++q) {
                    const SizeType j0  = q * sub;
                    const SizeType len = std::min(sub, segment_len - j0);
                    if (nseg == 2) {
                        brute_gemm_rows<4>({e0 + j0, v0 + j0,
                                            e0 + segment_len + j0,
                                            v0 + segment_len + j0},
                                           table, len, row_len, y, false);
                    } else {
                        brute_gemm_rows<2>({e0 + j0, v0 + j0}, table, len,
                                           row_len, {y[0], y[1]}, false);
                    }
                    if (!split) {
                        break;
                    }
                    // acc += G[q] * y, complex, per row.
                    const float* g = g_tab + (f * g_stride) + (q * 2 * nbins_f);
                    for (SizeType r = 0; r < 2 * nseg; ++r) {
                        float* a       = acc.data() + (r * 2 * nbins_f);
                        const float* v = y[r];
                        for (SizeType m = 0; m < nbins_f; ++m) {
                            const float gr = g[2 * m];
                            const float gi = g[(2 * m) + 1];
                            const float vr = v[2 * m];
                            const float vi = v[(2 * m) + 1];
                            a[2 * m] += (gr * vr) - (gi * vi);
                            a[(2 * m) + 1] += (gr * vi) + (gi * vr);
                        }
                    }
                }
                for (SizeType s = 0; s < nseg; ++s) {
                    auto* dst = reinterpret_cast<float*>(
                        fold + ((s0 + s) * fold_stride) + (f * 2 * nbins_f));
                    for (SizeType r = 0; r < 2; ++r) {
                        const float* src =
                            split ? acc.data() + (((2 * s) + r) * 2 * nbins_f)
                                  : y[(2 * s) + r];
                        std::copy_n(src, 2 * nbins_f, dst + (r * 2 * nbins_f));
                    }
                }
            }
        }
    }
}

namespace {
// A tile of final coordinates: `nrows` rows of the coordinate grid (all
// parameters but frequency) times `ncols` frequencies from `col_begin`.
struct FinalTile {
    SizeType row_begin;
    SizeType nrows;
    SizeType col_begin;
    SizeType ncols;
};

// Tiles of the final level ordered for parent reuse. Neighbouring accel
// (jerk) rows read the same parent rows of the level before (its grid is
// coarser), and a parent row of a wide chunk is far larger than L2. Rows with
// the same parent rows form a group, and a group's tiles walk the frequency
// axis, so a tile's parents stay in cache across its rows.
template <typename Coord>
std::vector<FinalTile> plan_final_tiles(const Coord* coords,
                                        SizeType ncoords_cur,
                                        SizeType row_len,
                                        SizeType row_len_prev,
                                        SizeType tile_cols) {
    std::vector<FinalTile> tiles;
    if (ncoords_cur == 0) {
        return tiles;
    }
    if (row_len == 0 || row_len_prev == 0 || ncoords_cur % row_len != 0) {
        row_len      = ncoords_cur;
        row_len_prev = 0;
    }
    const SizeType nrows   = ncoords_cur / row_len;
    const auto parent_rows = [&](SizeType row) {
        if constexpr (std::is_same_v<Coord, coord::FFACoord>) {
            const auto& c = coords[row * row_len];
            return std::pair<SizeType, SizeType>{c.i_tail / row_len_prev,
                                                 c.i_head / row_len_prev};
        } else {
            return std::pair<SizeType, SizeType>{row, row};
        }
    };
    for (SizeType row = 0; row < nrows;) {
        SizeType end = row + 1;
        if (row_len_prev != 0) {
            const auto key = parent_rows(row);
            while (end < nrows && parent_rows(end) == key) {
                ++end;
            }
        }
        for (SizeType col = 0; col < row_len; col += tile_cols) {
            tiles.push_back({.row_begin = row,
                             .nrows     = end - row,
                             .col_begin = col,
                             .ncols     = std::min(tile_cols, row_len - col)});
        }
        row = end;
    }
    return tiles;
}
} // namespace

void ffa_final_scored(const float* __restrict__ fold_in,
                      const coord::FFACoord* __restrict__ coords,
                      SizeType ncoords_cur,
                      SizeType ncoords_prev,
                      SizeType nbins,
                      SizeType row_len,
                      SizeType row_len_prev,
                      SizeType tile_coords,
                      ConeScoreFn score_fn,
                      void* score_ctx,
                      int nthreads,
                      float threshold,
                      std::span<const SizeType> widths) {
    (void)threshold;
    (void)widths;
    nthreads                           = std::max(nthreads, 1);
    tile_coords                        = std::max<SizeType>(tile_coords, 1);
    const SizeType fold_stride         = 2 * nbins;
    const float* __restrict__ seg_tail = fold_in;
    const float* __restrict__ seg_head = fold_in + (ncoords_prev * fold_stride);
    const std::vector<FinalTile> tiles = plan_final_tiles(
        coords, ncoords_cur, row_len, row_len_prev, tile_coords);
    const SizeType ntiles = tiles.size();
    if (row_len == 0 || ncoords_cur % row_len != 0) {
        row_len = ncoords_cur;
    }

#pragma omp parallel num_threads(nthreads) default(none)                       \
    shared(seg_tail, seg_head, coords, nbins, tile_coords, score_fn,           \
               score_ctx, fold_stride, ntiles, tiles, row_len)
    {
        utils::UninitVector<float> scratch(tile_coords * fold_stride);
#pragma omp for schedule(static)
        for (SizeType itile = 0; itile < ntiles; ++itile) {
            const FinalTile& tile = tiles[itile];
            for (SizeType row = tile.row_begin;
                 row < tile.row_begin + tile.nrows; ++row) {
                const SizeType begin = (row * row_len) + tile.col_begin;
                for (SizeType i = 0; i < tile.ncols; ++i) {
                    const auto& coord = coords[begin + i];
                    shift_add_binary_direct(
                        seg_tail +
                            (static_cast<SizeType>(coord.i_tail) * fold_stride),
                        coord.shift_tail,
                        seg_head +
                            (static_cast<SizeType>(coord.i_head) * fold_stride),
                        coord.shift_head, scratch.data() + (i * fold_stride),
                        nbins);
                }
                score_fn(scratch.data(), begin, tile.ncols, nbins, score_ctx);
            }
        }
    }
}

namespace {
template <typename Coord, typename MergeOne>
void complex_final_tiles(const Coord* __restrict__ coords,
                         SizeType ncoords_cur,
                         SizeType nbins_f,
                         SizeType row_len,
                         SizeType row_len_prev,
                         SizeType tile_coords,
                         ComplexTileFn tile_fn,
                         void* tile_ctx,
                         int nthreads,
                         MergeOne merge_one) {
    nthreads                           = std::max(nthreads, 1);
    const SizeType fold_stride         = 2 * nbins_f;
    const std::vector<FinalTile> tiles = plan_final_tiles(
        coords, ncoords_cur, row_len, row_len_prev, tile_coords);
    const SizeType ntiles = tiles.size();
    if (row_len == 0 || ncoords_cur % row_len != 0) {
        row_len = ncoords_cur;
    }

#pragma omp parallel num_threads(nthreads) default(none)                       \
    shared(coords, nbins_f, tile_coords, tile_fn, tile_ctx, fold_stride,       \
               ntiles, tiles, row_len, merge_one)
    {
        utils::UninitVector<ComplexType> scratch(tile_coords * fold_stride);
#pragma omp for schedule(static)
        for (SizeType itile = 0; itile < ntiles; ++itile) {
            const FinalTile& tile = tiles[itile];
            for (SizeType row = tile.row_begin;
                 row < tile.row_begin + tile.nrows; ++row) {
                const SizeType begin = (row * row_len) + tile.col_begin;
                for (SizeType b0 = 0; b0 < tile.ncols; b0 += kMergeStepBlock) {
                    const SizeType nblock =
                        std::min(SizeType{kMergeStepBlock}, tile.ncols - b0);
                    merge_one(coords + begin + b0, nblock,
                              scratch.data() + (b0 * fold_stride));
                }
                tile_fn(scratch.data(), begin, tile.ncols, tile_ctx);
            }
        }
    }
}
} // namespace

void ffa_complex_final_tiles(const ComplexType* __restrict__ fold_in,
                             const coord::FFACoord* __restrict__ coords,
                             SizeType ncoords_cur,
                             SizeType ncoords_prev,
                             SizeType nbins_f,
                             SizeType nbins,
                             SizeType row_len,
                             SizeType row_len_prev,
                             SizeType tile_coords,
                             ComplexTileFn tile_fn,
                             void* tile_ctx,
                             int nthreads,
                             float threshold,
                             std::span<const SizeType> widths) {
    (void)threshold;
    (void)widths;
    const SizeType fold_stride  = 2 * nbins_f;
    const ComplexType* seg_tail = fold_in;
    const ComplexType* seg_head = fold_in + (ncoords_prev * fold_stride);
    complex_final_tiles(
        coords, ncoords_cur, nbins_f, row_len, row_len_prev, tile_coords,
        tile_fn, tile_ctx, nthreads,
        [=](const coord::FFACoord* block, SizeType nblock, ComplexType* out) {
            std::array<PhaseStep, kMergeStepBlock> steps_tail;
            std::array<PhaseStep, kMergeStepBlock> steps_head;
            fill_merge_phase_steps(
                [block](SizeType i) { return block[i].shift_tail; }, nblock,
                nbins, steps_tail.data());
            fill_merge_phase_steps(
                [block](SizeType i) { return block[i].shift_head; }, nblock,
                nbins, steps_head.data());
            for (SizeType i = 0; i < nblock; ++i) {
                shift_add_complex_recurrence_binary_steps(
                    seg_tail +
                        (static_cast<SizeType>(block[i].i_tail) * fold_stride),
                    steps_tail[i],
                    seg_head +
                        (static_cast<SizeType>(block[i].i_head) * fold_stride),
                    steps_head[i], out + (i * fold_stride), nbins_f);
            }
        });
}

namespace {
// Parent rows of a set of final coordinates: [lo, hi) of i_tail and i_head.
struct ParentSpan {
    SizeType tail_lo;
    SizeType tail_hi;
    SizeType head_lo;
    SizeType head_hi;
};

ParentSpan parent_span(const coord::FFACoord* coords,
                       SizeType row_len,
                       SizeType row_begin,
                       SizeType nrows,
                       SizeType col_begin,
                       SizeType ncols) {
    ParentSpan span{.tail_lo = std::numeric_limits<SizeType>::max(),
                    .tail_hi = 0,
                    .head_lo = std::numeric_limits<SizeType>::max(),
                    .head_hi = 0};
    for (SizeType row = row_begin; row < row_begin + nrows; ++row) {
        const coord::FFACoord* c = coords + (row * row_len) + col_begin;
        for (SizeType i = 0; i < ncols; ++i) {
            span.tail_lo = std::min<SizeType>(span.tail_lo, c[i].i_tail);
            span.tail_hi = std::max<SizeType>(span.tail_hi, c[i].i_tail + 1);
            span.head_lo = std::min<SizeType>(span.head_lo, c[i].i_head);
            span.head_hi = std::max<SizeType>(span.head_hi, c[i].i_head + 1);
        }
    }
    return span;
}

// Visit the sub-tiles of `tile` whose parents fit `cap` rows per segment:
// the whole tile, else row by row, else halves of a row's columns.
template <typename Visit>
void for_each_parent_fit(const coord::FFACoord* coords,
                         SizeType row_len,
                         const FinalTile& tile,
                         SizeType cap,
                         SizeType align,
                         Visit visit) {
    const auto fits = [&](const ParentSpan& sp) {
        const auto rows = [align](SizeType lo, SizeType hi) {
            return (((hi + align - 1) / align) * align) -
                   ((lo / align) * align);
        };
        return rows(sp.tail_lo, sp.tail_hi) <= cap &&
               rows(sp.head_lo, sp.head_hi) <= cap;
    };
    const ParentSpan whole =
        parent_span(coords, row_len, tile.row_begin, tile.nrows, tile.col_begin,
                    tile.ncols);
    if (fits(whole)) {
        visit(tile, whole);
        return;
    }
    for (SizeType row = tile.row_begin; row < tile.row_begin + tile.nrows;
         ++row) {
        // Split the row's columns until each part fits (one column always
        // does: it reads one parent per segment).
        std::vector<FinalTile> parts = {{.row_begin = row,
                                         .nrows     = 1,
                                         .col_begin = tile.col_begin,
                                         .ncols     = tile.ncols}};
        while (!parts.empty()) {
            const FinalTile part = parts.back();
            parts.pop_back();
            const ParentSpan sp = parent_span(coords, row_len, part.row_begin,
                                              1, part.col_begin, part.ncols);
            if (fits(sp) || part.ncols == 1) {
                visit(part, sp);
                continue;
            }
            const SizeType half = ((part.ncols / 2) / align) * align;
            const SizeType left = half == 0 ? part.ncols / 2 : half;
            // Right half first: the stack visits the left half first.
            parts.push_back({.row_begin = row,
                             .nrows     = 1,
                             .col_begin = part.col_begin + left,
                             .ncols     = part.ncols - left});
            parts.push_back({.row_begin = row,
                             .nrows     = 1,
                             .col_begin = part.col_begin,
                             .ncols     = left});
        }
    }
}
} // namespace

bool can_bound_scores(float threshold,
                      std::span<const SizeType> widths,
                      SizeType nbins) {
    return threshold >= 4.0F && !widths.empty() &&
           std::ranges::all_of(
               widths, [nbins](SizeType w) { return w >= 1 && w < nbins; });
}

namespace {

/**
 * Upper bound on the scores of the final profiles of a tile, from sums of
 * their two level-(L-1) parents. A tile whose bound is below the threshold is
 * neither merged nor scored.
 *
 * The score of a window W of w bins is Z = a E_W - b E_off, with
 *   a = sqrt(V_off / (V_W V_tot)),  b = sqrt(V_W / (V_off V_tot)),
 * where E_W, V_W are the sums in the window and E_off, V_off those outside. A
 * parent adds at most D(w), its largest window sum, to E_W, and at least
 * (its sum - D(w)) to E_off. Over the tile, V_W and V_off lie in a box given
 * by the range of the parents' V and by the variance floor of the scorer; `a`
 * and `b` are monotonic in both, so each term takes the corner that makes it
 * largest for its sign.
 */
struct ParentSums {
    ParentSums(SizeType cap, SizeType nwidths)
        : d_max(cap * nwidths),
          e_sum(cap),
          v_sum(cap),
          v_min(cap),
          v_max(cap),
          bound(cap) {}

    std::vector<float> d_max; ///< [cap, nwidths], raised by its rounding error
    std::vector<float> e_sum;
    std::vector<float> v_sum;
    std::vector<float> v_min; ///< at most the smallest V of a bin
    std::vector<float> v_max; ///< at least the largest V of a bin
    std::vector<float> bound;
};

/// Rounding error of a difference of two FP32 prefix sums (accumulated in
/// FP64), relative to the largest prefix sum.
constexpr float kPrefixSumError = 0x1p-22F;
/// The threshold less the rounding of the scorer.
float guarded(float threshold) noexcept {
    return threshold - std::max(1.0e-3F, 1.0e-4F * threshold);
}

/// Factors of the window and off-window sums at the corners of the box.
struct BoxCorners {
    float a_hi;
    float a_lo;
    float b_hi;
    float b_lo;
};

/// Corners for each width over the first @p nt tail and @p nh head parents.
/// False when the variances allow no bound.
bool box_corners(const ParentSums& tail,
                 SizeType nt,
                 const ParentSums& head,
                 SizeType nh,
                 std::span<const SizeType> widths,
                 SizeType nbins,
                 std::span<BoxCorners> corners) {
    const auto lowest = [](const std::vector<float>& x, SizeType n) {
        return static_cast<double>(*std::min_element(
            x.begin(), x.begin() + static_cast<std::ptrdiff_t>(n)));
    };
    const auto highest = [](const std::vector<float>& x, SizeType n) {
        return static_cast<double>(*std::max_element(
            x.begin(), x.begin() + static_cast<std::ptrdiff_t>(n)));
    };
    const double vmin = lowest(tail.v_min, nt) + lowest(head.v_min, nh);
    const double vmax = highest(tail.v_max, nt) + highest(head.v_max, nh);
    const double t_lo = lowest(tail.v_sum, nt) + lowest(head.v_sum, nh);
    const double t_hi = highest(tail.v_sum, nt) + highest(head.v_sum, nh);
    if (!(t_lo > 0.0)) {
        return false;
    }
    // The scorer drops windows with less than this variance per bin; it tests
    // FP32 sums, hence the margin.
    constexpr double kFloorMargin = 1.0 - 1.0e-3;
    const double v_floor =
        kFloorMargin *
        static_cast<double>(detection::detail::kGlrtDefaultEtaFloor) * t_lo /
        static_cast<double>(nbins);
    const double v_lo = std::max(vmin, v_floor);
    for (SizeType iw = 0; iw < widths.size(); ++iw) {
        const auto w      = static_cast<double>(widths[iw]);
        const auto n_off  = static_cast<double>(nbins - widths[iw]);
        const double w_lo = w * v_lo;
        const double w_hi = std::max(w * vmax, w_lo);
        const double o_lo = n_off * v_lo;
        const double o_hi = std::max(std::min(n_off * vmax, t_hi - w_lo), o_lo);
        corners[iw]       = {
            .a_hi =
                static_cast<float>(std::sqrt(o_hi / (w_lo * (w_lo + o_hi)))),
            .a_lo =
                static_cast<float>(std::sqrt(o_lo / (w_hi * (w_hi + o_lo)))),
            .b_hi =
                static_cast<float>(std::sqrt(w_hi / (o_lo * (o_lo + w_hi)))),
            .b_lo =
                static_cast<float>(std::sqrt(w_lo / (o_hi * (o_hi + w_lo)))),
        };
    }
    return true;
}

/// Sets the bounds of the first @p n parents and returns the largest.
float set_parent_bounds(ParentSums& sums,
                        SizeType n,
                        std::span<const BoxCorners> corners) {
    const SizeType nwidths = corners.size();
    float highest          = std::numeric_limits<float>::lowest();
    for (SizeType p = 0; p < n; ++p) {
        const float* d_max = sums.d_max.data() + (p * nwidths);
        float bound        = std::numeric_limits<float>::lowest();
        for (SizeType iw = 0; iw < nwidths; ++iw) {
            const BoxCorners& c = corners[iw];
            const float d       = d_max[iw];
            const float off     = sums.e_sum[p] - d;
            const float b       = (d > 0.0F ? c.a_hi * d : c.a_lo * d) -
                                  (off > 0.0F ? c.b_lo * off : c.b_hi * off);
            bound               = std::max(bound, b);
        }
        sums.bound[p] = bound;
        highest       = std::max(highest, bound);
    }
    return highest;
}

/// Sums of profile @p p in the time domain: @p e twice in a row, @p v once.
/// @p psum: nbins + the largest width.
void sum_profile(const float* __restrict__ e,
                 const float* __restrict__ v,
                 SizeType nbins,
                 std::span<const SizeType> widths,
                 std::span<float> psum,
                 ParentSums& sums,
                 SizeType p) {
    float vmin  = v[0];
    float vmax  = v[0];
    double vsum = 0.0;
#pragma omp simd reduction(+ : vsum) reduction(min : vmin) reduction(max : vmax)
    for (SizeType j = 0; j < nbins; ++j) {
        vmin = std::min(vmin, v[j]);
        vmax = std::max(vmax, v[j]);
        vsum += static_cast<double>(v[j]);
    }
    double run    = 0.0;
    float ps_max  = 0.0F;
    float* ps_ptr = psum.data();
    for (SizeType j = 0; j < psum.size(); ++j) {
        run += static_cast<double>(e[j]);
        ps_ptr[j] = static_cast<float>(run);
        ps_max    = std::max(ps_max, std::abs(ps_ptr[j]));
    }
    const float d_error = kPrefixSumError * ps_max;
    for (SizeType iw = 0; iw < widths.size(); ++iw) {
        float dmax                     = std::numeric_limits<float>::lowest();
        const float* __restrict__ p_hi = ps_ptr + widths[iw];
        const float* __restrict__ p_lo = ps_ptr;
#pragma omp simd reduction(max : dmax)
        for (SizeType j = 0; j < nbins; ++j) {
            dmax = std::max(dmax, p_hi[j] - p_lo[j]);
        }
        sums.d_max[(p * widths.size()) + iw] = dmax + d_error;
    }
    sums.e_sum[p] = ps_ptr[nbins - 1];
    sums.v_sum[p] = static_cast<float>(vsum);
    sums.v_min[p] = vmin;
    sums.v_max[p] = vmax;
}

/// Runs of at most kSourceRun stored rows of level L-2, over the threads:
/// make_visit() gives a thread its visit(segment, first, count). The other
/// rows get sums that rule nothing out.
constexpr SizeType kSourceRun = 64;
template <class MakeVisit>
void for_each_source_run(const FFASourceSums& sums,
                         std::span<const FFAColumnSpan> wanted,
                         int nthreads,
                         const MakeVisit& make_visit) {
    const auto& level    = sums.level;
    const SizeType nruns = (level.width + kSourceRun - 1) / kSourceRun;
#pragma omp parallel num_threads(std::max(nthreads, 1)) default(none)          \
    shared(sums, level, wanted, nruns, make_visit)
    {
        auto visit = make_visit();
#pragma omp for collapse(3) schedule(dynamic, 4)
        for (SizeType seg = 0; seg < 4; ++seg) {
            for (SizeType row = 0; row < level.rows; ++row) {
                for (SizeType i = 0; i < nruns; ++i) {
                    const SizeType r    = (seg * level.rows) + row;
                    const SizeType from = i * kSourceRun;
                    const SizeType to =
                        std::min(from + kSourceRun, level.width);
                    for (SizeType p = from; p < to; ++p) {
                        float* out = sums.rows.data() +
                                     (((r * level.width) + p) * sums.stride);
                        std::fill_n(out, sums.stride, 0.0F);
                        out[0] = std::numeric_limits<float>::max();
                    }
                    const SizeType first =
                        level.first.empty() ? 0 : level.first[r];
                    SizeType lo = first + from;
                    SizeType hi = first + to;
                    if (!wanted.empty()) {
                        lo = std::max<SizeType>(lo, wanted[r].lo);
                        hi = std::min<SizeType>(hi, SizeType{wanted[r].hi} + 1);
                    }
                    if (lo < hi) {
                        visit(seg, (row * level.cols) + lo, hi - lo);
                    }
                }
            }
        }
    }
}

/// FFAStoredLevel::offset of the row of coordinate @p idx.
SizeType source_offset(const FFAStoredLevel& level,
                       SizeType seg,
                       SizeType idx) noexcept {
    return level.offset(seg, idx / level.cols);
}

/// Store the first @p n sums of @p from as source rows from @p first on.
void store_source_sums(const FFASourceSums& sums,
                       SizeType seg,
                       SizeType first,
                       SizeType n,
                       const ParentSums& from) {
    const SizeType nwidths = sums.stride - FFASourceSums::kExtra;
    const SizeType at      = first + source_offset(sums.level, seg, first);
    for (SizeType p = 0; p < n; ++p) {
        float* out = sums.rows.data() + ((at + p) * sums.stride);
        std::copy_n(from.d_max.data() + (p * nwidths), nwidths, out);
        out[nwidths]     = from.e_sum[p];
        out[nwidths + 1] = from.v_sum[p];
        out[nwidths + 2] = from.v_min[p];
        out[nwidths + 3] = from.v_max[p];
    }
}

/// Sums of the level-(L-1) rows [lo, hi) of segment @p seg: those of their
/// two source rows, added. At least the sums of the merged rows, whatever the
/// shifts.
void add_source_sums(const FFASourceSums& sums,
                     const coord::FFACoord* __restrict__ coords_prev,
                     SizeType seg,
                     SizeType lo,
                     SizeType hi,
                     ParentSums& out) {
    const SizeType nwidths = sums.stride - FFASourceSums::kExtra;
    if (lo >= hi) {
        return;
    }
    // The parents lie in one row, and so do their sources.
    const float* base = sums.rows.data();
    const SizeType at_tail =
        source_offset(sums.level, 2 * seg, coords_prev[lo].i_tail);
    const SizeType at_head =
        source_offset(sums.level, (2 * seg) + 1, coords_prev[lo].i_head);
    for (SizeType idx = lo; idx < hi; ++idx) {
        const auto& c = coords_prev[idx];
        const float* __restrict__ t =
            base + ((at_tail + c.i_tail) * sums.stride);
        const float* __restrict__ h =
            base + ((at_head + c.i_head) * sums.stride);
        const SizeType p          = idx - lo;
        float* __restrict__ d_max = out.d_max.data() + (p * nwidths);
#pragma omp simd
        for (SizeType iw = 0; iw < nwidths; ++iw) {
            d_max[iw] = t[iw] + h[iw];
        }
        out.e_sum[p] = t[nwidths] + h[nwidths];
        out.v_sum[p] = t[nwidths + 1] + h[nwidths + 1];
        out.v_min[p] = t[nwidths + 2] + h[nwidths + 2];
        out.v_max[p] = t[nwidths + 3] + h[nwidths + 3];
    }
}

/// Cut from @p tile, and from its parents @p sp, the columns at both ends whose
/// profiles the sums of level L-2 rule out in every row, in steps of @p align.
/// False if nothing is left.
bool narrow_tile(const FFASourceSums& sources,
                 const coord::FFACoord* __restrict__ coords_prev,
                 const coord::FFACoord* __restrict__ coords,
                 SizeType row_len,
                 SizeType align,
                 std::span<const SizeType> widths,
                 SizeType nbins,
                 float threshold,
                 ParentSums& tail,
                 ParentSums& head,
                 std::span<BoxCorners> corners,
                 FinalTile& tile,
                 ParentSpan& sp) {
    const SizeType nt = sp.tail_hi - sp.tail_lo;
    const SizeType nh = sp.head_hi - sp.head_lo;
    add_source_sums(sources, coords_prev, 0, sp.tail_lo, sp.tail_hi, tail);
    add_source_sums(sources, coords_prev, 1, sp.head_lo, sp.head_hi, head);
    if (!box_corners(tail, nt, head, nh, widths, nbins, corners)) {
        return true;
    }
    if (set_parent_bounds(tail, nt, corners) +
            set_parent_bounds(head, nh, corners) <
        threshold) {
        return false;
    }
    SizeType first = tile.ncols;
    SizeType end   = 0;
    for (SizeType row = tile.row_begin; row < tile.row_begin + tile.nrows;
         ++row) {
        const auto* c    = coords + (row * row_len) + tile.col_begin;
        const auto stays = [&](SizeType i) {
            return tail.bound[c[i].i_tail - sp.tail_lo] +
                       head.bound[c[i].i_head - sp.head_lo] >=
                   threshold;
        };
        SizeType i = 0;
        while (i < first && !stays(i)) {
            ++i;
        }
        first = std::min(first, i);
        i     = tile.ncols;
        while (i > end && !stays(i - 1)) {
            --i;
        }
        end = std::max(end, i);
    }
    if (first >= end) {
        return false;
    }
    first = (first / align) * align;
    end   = std::min(((end + align - 1) / align) * align, tile.ncols);
    if (end - first < tile.ncols) {
        tile.col_begin += first;
        tile.ncols = end - first;
        sp         = parent_span(coords, row_len, tile.row_begin, tile.nrows,
                                 tile.col_begin, tile.ncols);
    }
    return true;
}

/// Whether the bounds of the parents rule out every profile they can make.
/// Sets the bounds unless @p bounded is false.
bool rules_out(ParentSums& tail,
               SizeType nt,
               ParentSums& head,
               SizeType nh,
               std::span<const SizeType> widths,
               SizeType nbins,
               float threshold,
               std::span<BoxCorners> corners,
               bool& bounded) {
    bounded = box_corners(tail, nt, head, nh, widths, nbins, corners);
    return bounded && set_parent_bounds(tail, nt, corners) +
                              set_parent_bounds(head, nh, corners) <
                          threshold;
}
} // namespace

void ffa_final2_scored(const float* __restrict__ fold_in,
                       const coord::FFACoord* __restrict__ coords_prev,
                       const coord::FFACoord* __restrict__ coords,
                       SizeType ncoords_cur,
                       const FFAStoredLevel& source,
                       SizeType nbins,
                       SizeType row_len,
                       SizeType row_len_prev,
                       SizeType tile_coords,
                       ConeScoreFn score_fn,
                       void* score_ctx,
                       int nthreads,
                       float threshold,
                       std::span<const SizeType> widths,
                       const FFASourceSums& sources) {
    nthreads                   = std::max(nthreads, 1);
    tile_coords                = std::max<SizeType>(tile_coords, 1);
    const SizeType fold_stride = 2 * nbins;
    // A level-(L-1) parent in scratch: each channel stored twice ([e, e, v,
    // v]), so a rotation of it is one contiguous run.
    const SizeType par_stride          = 4 * nbins;
    const std::vector<FinalTile> tiles = plan_final_tiles(
        coords, ncoords_cur, row_len, row_len_prev, tile_coords);
    const SizeType ntiles = tiles.size();
    if (row_len == 0 || ncoords_cur % row_len != 0) {
        row_len = ncoords_cur;
    }
    // Parents per segment held in scratch; a tile of a row group reads about
    // half its columns plus the head drift.
    const SizeType cap = tile_coords + 64;

    const bool prune         = can_bound_scores(threshold, widths, nbins);
    const float thresh_guard = guarded(threshold);
    const SizeType nwidths   = prune ? widths.size() : 0;
    const SizeType wmax      = prune ? *std::ranges::max_element(widths) : 0;

#pragma omp parallel num_threads(nthreads) default(none) shared(               \
        fold_in, coords_prev, coords, nbins, tile_coords, score_fn, score_ctx, \
            fold_stride, par_stride, source, ntiles, tiles, row_len, cap,      \
            prune, thresh_guard, widths, nwidths, wmax, sources)
    {
        utils::UninitVector<float> scratch(tile_coords * fold_stride);
        utils::UninitVector<float> par_tail(cap * par_stride);
        utils::UninitVector<float> par_head(cap * par_stride);
        utils::UninitVector<float> psum(prune ? (nbins + wmax) : 0);
        ParentSums sums_tail(prune ? cap : 0, nwidths);
        ParentSums sums_head(prune ? cap : 0, nwidths);
        std::vector<BoxCorners> corners(nwidths);
        // Level L-1 segment `seg` (0 tail, 1 head) rows [lo, hi) from level
        // L-2 (segments 2 seg, 2 seg + 1), the arithmetic of ffa_iter.
        const auto fill = [&](SizeType seg, SizeType lo, SizeType hi,
                              float* par, ParentSums& sums) {
            const SizeType at_tail =
                source_offset(source, 2 * seg, coords_prev[lo].i_tail);
            const SizeType at_head =
                source_offset(source, (2 * seg) + 1, coords_prev[lo].i_head);
            for (SizeType idx = lo; idx < hi; ++idx) {
                const auto& c     = coords_prev[idx];
                const SizeType st = phase_shift_bins(c.shift_tail, nbins);
                const SizeType sh = phase_shift_bins(c.shift_head, nbins);
                const float* t = fold_in + ((at_tail + c.i_tail) * fold_stride);
                const float* h = fold_in + ((at_head + c.i_head) * fold_stride);
                const SizeType p = idx - lo;
                float* out       = par + (p * par_stride);
                shift_add_binary_channel(t, st, h, sh, out, nbins);
                shift_add_binary_channel(t + nbins, st, h + nbins, sh,
                                         out + (2 * nbins), nbins);
                std::memcpy(out + nbins, out, nbins * sizeof(float));
                std::memcpy(out + (3 * nbins), out + (2 * nbins),
                            nbins * sizeof(float));
                if (prune) {
                    sum_profile(out, out + (2 * nbins), nbins, widths, psum,
                                sums, p);
                }
            }
        };
#pragma omp for schedule(static)
        for (SizeType itile = 0; itile < ntiles; ++itile) {
            for_each_parent_fit(
                coords, row_len, tiles[itile], cap, 1,
                [&](FinalTile tile, ParentSpan sp) {
                    if (prune && !sources.rows.empty() &&
                        !narrow_tile(sources, coords_prev, coords, row_len, 1,
                                     widths, nbins, thresh_guard, sums_tail,
                                     sums_head, corners, tile, sp)) {
                        return;
                    }
                    const SizeType nt = sp.tail_hi - sp.tail_lo;
                    const SizeType nh = sp.head_hi - sp.head_lo;
                    bool tile_prune   = false;
                    fill(0, sp.tail_lo, sp.tail_hi, par_tail.data(), sums_tail);
                    fill(1, sp.head_lo, sp.head_hi, par_head.data(), sums_head);
                    if (prune &&
                        rules_out(sums_tail, nt, sums_head, nh, widths, nbins,
                                  thresh_guard, corners, tile_prune)) {
                        return;
                    }
                    for (SizeType row = tile.row_begin;
                         row < tile.row_begin + tile.nrows; ++row) {
                        const SizeType begin = (row * row_len) + tile.col_begin;
                        if (!tile_prune) {
                            for (SizeType i = 0; i < tile.ncols; ++i) {
                                const auto& c = coords[begin + i];
                                const SizeType st =
                                    phase_shift_bins(c.shift_tail, nbins);
                                const SizeType sh =
                                    phase_shift_bins(c.shift_head, nbins);
                                const float* __restrict__ t =
                                    par_tail.data() +
                                    ((c.i_tail - sp.tail_lo) * par_stride) +
                                    (nbins - st);
                                const float* __restrict__ h =
                                    par_head.data() +
                                    ((c.i_head - sp.head_lo) * par_stride) +
                                    (nbins - sh);
                                float* __restrict__ out =
                                    scratch.data() + (i * fold_stride);
#pragma omp simd
                                for (SizeType j = 0; j < nbins; ++j) {
                                    out[j] = t[j] + h[j];
                                }
#pragma omp simd
                                for (SizeType j = 0; j < nbins; ++j) {
                                    out[nbins + j] =
                                        t[(2 * nbins) + j] + h[(2 * nbins) + j];
                                }
                            }
                            score_fn(scratch.data(), begin, tile.ncols, nbins,
                                     score_ctx);
                            continue;
                        }
                        SizeType i = 0;
                        while (i < tile.ncols) {
                            while (i < tile.ncols) {
                                const auto& c = coords[begin + i];
                                if (sums_tail.bound[c.i_tail - sp.tail_lo] +
                                        sums_head
                                            .bound[c.i_head - sp.head_lo] >=
                                    thresh_guard) {
                                    break;
                                }
                                ++i;
                            }
                            if (i >= tile.ncols) {
                                break;
                            }
                            const SizeType run_start = i;
                            SizeType run_end         = i + 1;
                            SizeType gap             = 0;
                            for (++i; i < tile.ncols; ++i) {
                                const auto& c = coords[begin + i];
                                if (sums_tail.bound[c.i_tail - sp.tail_lo] +
                                        sums_head
                                            .bound[c.i_head - sp.head_lo] >=
                                    thresh_guard) {
                                    run_end = i + 1;
                                    gap     = 0;
                                } else {
                                    ++gap;
                                    if (gap >= 16) {
                                        break;
                                    }
                                }
                            }
                            const SizeType run_len = run_end - run_start;
                            for (SizeType r = 0; r < run_len; ++r) {
                                const auto& c = coords[begin + run_start + r];
                                const SizeType st =
                                    phase_shift_bins(c.shift_tail, nbins);
                                const SizeType sh =
                                    phase_shift_bins(c.shift_head, nbins);
                                const float* __restrict__ t =
                                    par_tail.data() +
                                    ((c.i_tail - sp.tail_lo) * par_stride) +
                                    (nbins - st);
                                const float* __restrict__ h =
                                    par_head.data() +
                                    ((c.i_head - sp.head_lo) * par_stride) +
                                    (nbins - sh);
                                float* __restrict__ out =
                                    scratch.data() + (r * fold_stride);
#pragma omp simd
                                for (SizeType j = 0; j < nbins; ++j) {
                                    out[j] = t[j] + h[j];
                                }
#pragma omp simd
                                for (SizeType j = 0; j < nbins; ++j) {
                                    out[nbins + j] =
                                        t[(2 * nbins) + j] + h[(2 * nbins) + j];
                                }
                            }
                            score_fn(scratch.data(), begin + run_start, run_len,
                                     nbins, score_ctx);
                        }
                    }
                });
        }
    }
}

namespace {

struct FourierPrunePlan {
    bool enabled{false};
    float thresh_guard{0.0F};
    SizeType nbins{0};
    SizeType nbins_f{0};
    SizeType nwidths{0};
    SizeType wmax{0};
    std::vector<SizeType> widths;
    std::vector<float> spread; ///< sqrt(w (nbins - w) / nbins) of each width
    /// Shifts by 0, 1/2, 1/4 and 3/4 bin, [4][nbins_f].
    std::vector<ComplexType> shifts;
    /// Per harmonic: the most a window sum between two shifts of the grid
    /// exceeds the larger of the two, over the spread of its width. Grids of
    /// 1/2 and of 1/4 bin.
    std::array<std::vector<float>, 2> w_secant_e;
    std::vector<float> w_v;
};

FourierPrunePlan make_fourier_prune_plan(SizeType nbins,
                                         SizeType nbins_f,
                                         float threshold,
                                         std::span<const SizeType> widths) {
    FourierPrunePlan plan;
    plan.nbins   = nbins;
    plan.nbins_f = nbins_f;
    if (!can_bound_scores(threshold, widths, nbins) ||
        !lane_fft::EVTransform::supports(nbins)) {
        return plan;
    }
    lane_fft::EVTransform::prepare(nbins);
    plan.enabled      = true;
    plan.thresh_guard = guarded(threshold);
    plan.nwidths      = widths.size();
    plan.wmax         = *std::ranges::max_element(widths);
    plan.widths.assign(widths.begin(), widths.end());
    plan.spread.resize(plan.nwidths);
    for (SizeType iw = 0; iw < plan.nwidths; ++iw) {
        const auto w    = static_cast<double>(widths[iw]);
        const auto n    = static_cast<double>(nbins);
        plan.spread[iw] = static_cast<float>(std::sqrt(w * (n - w) / n));
    }
    plan.shifts.resize(4 * nbins_f, ComplexType{1.0F, 0.0F});
    plan.w_secant_e.fill(std::vector<float>(nbins_f, 0.0F));
    plan.w_v.resize(nbins_f, 0.0F);
    const float inv_nbins = 1.0F / static_cast<float>(nbins);
    for (SizeType k = 1; k < nbins_f; ++k) {
        const double alpha = (std::numbers::pi * static_cast<double>(k)) /
                             static_cast<double>(nbins);
        for (SizeType q = 0; q < 4; ++q) {
            const double turn = alpha * std::array{0.0, 1.0, 0.5, 1.5}[q];
            plan.shifts[(q * nbins_f) + k] =
                ComplexType{static_cast<float>(std::cos(turn)),
                            static_cast<float>(std::sin(turn))};
        }
        const float w_k = (2 * k == nbins) ? inv_nbins : (2.0F * inv_nbins);
        const double sin_den = std::sin(alpha);
        float g_max          = 0.0F;
        for (SizeType iw = 0; iw < plan.nwidths; ++iw) {
            const auto w = widths[iw];
            const float ratio =
                (w == 1)
                    ? 1.0F
                    : static_cast<float>(std::abs(
                          std::sin(alpha * static_cast<double>(w)) / sin_den));
            g_max = std::max(g_max, ratio / plan.spread[iw]);
        }
        for (SizeType g = 0; g < 2; ++g) {
            const double near = alpha / static_cast<double>(2U << g);
            plan.w_secant_e[g][k] =
                w_k * 1.001F * static_cast<float>(1.0 - std::cos(near)) * g_max;
        }
        plan.w_v[k] = w_k;
    }
    return plan;
}

/// The sums of rows in the Fourier domain, one per thread: windows at the
/// shifts of a grid of 1/2 or (@p fine) 1/4 bin, plus the most that a shift in
/// between can add.
class FourierSummarizer {
public:
    FourierSummarizer(const FourierPrunePlan& plan, bool fine)
        : m_plan(plan),
          m_fine(fine),
          m_fft(plan.nbins),
          m_spec(2 * kL * plan.nbins_f),
          m_psum0((plan.nbins + plan.wmax) * kL),
          m_psum1((plan.nbins + plan.wmax) * kL) {}

    void operator()(const ComplexType* rows, SizeType n, ParentSums& sums) {
        const SizeType nwidths = m_plan.nwidths;
        for (SizeType p0 = 0; p0 < n; p0 += kL) {
            const SizeType nb = std::min(kL, n - p0);
            const auto secant = bound_shifts(rows, p0, nb, sums);
            for (SizeType iw = 0; iw < nwidths; ++iw) {
                for (SizeType p = p0; p < p0 + nb; ++p) {
                    sums.d_max[(p * nwidths) + iw] =
                        std::numeric_limits<float>::lowest();
                }
            }
            for (SizeType pass = 0; pass < (m_fine ? 2U : 1U); ++pass) {
                add_windows(rows, p0, nb, pass, secant, sums);
            }
        }
    }

private:
    static constexpr SizeType kL = lane_fft::kLanes;
    const FourierPrunePlan& m_plan;
    bool m_fine;
    lane_fft::EVTransform m_fft;
    utils::UninitVector<ComplexType> m_spec;
    utils::UninitVector<float> m_psum0;
    utils::UninitVector<float> m_psum1;

    /// The totals and the range of V; returns what shifts between those of the
    /// grid can add.
    std::array<float, kL> bound_shifts(const ComplexType* rows,
                                       SizeType p0,
                                       SizeType nb,
                                       ParentSums& sums) const {
        constexpr float kOctBeta = 0.41421356F; // sqrt(2) - 1
        const SizeType nbins_f   = m_plan.nbins_f;
        const float* __restrict__ w_se =
            m_plan.w_secant_e[m_fine ? 1 : 0].data();
        const float* __restrict__ w_v = m_plan.w_v.data();
        std::array<float, kL> secant{};
        for (SizeType lane = 0; lane < nb; ++lane) {
            const SizeType p      = p0 + lane;
            const ComplexType* ep = rows + (p * 2 * nbins_f);
            const ComplexType* vp = ep + nbins_f;
            float r_e             = 0.0F;
            float dv              = 0.0F;
#pragma omp simd reduction(+ : r_e, dv)
            for (SizeType k = 1; k < nbins_f; ++k) {
                const float aer = std::abs(ep[k].real());
                const float aei = std::abs(ep[k].imag());
                const float avr = std::abs(vp[k].real());
                const float avi = std::abs(vp[k].imag());
                r_e += w_se[k] *
                       (std::max(aer, aei) + (kOctBeta * std::min(aer, aei)));
                dv += w_v[k] *
                      (std::max(avr, avi) + (kOctBeta * std::min(avr, avi)));
            }
            const float v_mean =
                vp[0].real() * (1.0F / static_cast<float>(m_plan.nbins));
            secant[lane]  = r_e;
            sums.e_sum[p] = ep[0].real();
            sums.v_sum[p] = vp[0].real();
            sums.v_min[p] = v_mean - dv;
            sums.v_max[p] = v_mean + dv;
        }
        return secant;
    }

    /// Largest window sums at shifts 0 and 1/2 (@p pass 0) or 1/4 and 3/4.
    void add_windows(const ComplexType* rows,
                     SizeType p0,
                     SizeType nb,
                     SizeType pass,
                     const std::array<float, kL>& secant,
                     ParentSums& sums) {
        const SizeType nbins   = m_plan.nbins;
        const SizeType nbins_f = m_plan.nbins_f;
        for (SizeType lane = 0; lane < nb; ++lane) {
            const ComplexType* ep = rows + ((p0 + lane) * 2 * nbins_f);
            for (SizeType q = 0; q < 2; ++q) {
                ComplexType* __restrict__ to =
                    m_spec.data() + (((2 * lane) + q) * nbins_f);
                const ComplexType* __restrict__ by =
                    m_plan.shifts.data() + (((2 * pass) + q) * nbins_f);
#pragma omp simd
                for (SizeType k = 0; k < nbins_f; ++k) {
                    const float er = ep[k].real();
                    const float ei = ep[k].imag();
                    const float pr = by[k].real();
                    const float pi = by[k].imag();
                    to[k]          = ComplexType{(er * pr) - (ei * pi),
                                                 (er * pi) + (ei * pr)};
                }
            }
        }
        m_fft.inverse(m_spec.data(), nb);
        const float* __restrict__ e0_lanes = m_fft.e_lanes();
        const float* __restrict__ e1_lanes = m_fft.v_lanes();
        float* __restrict__ ps0            = m_psum0.data();
        float* __restrict__ ps1            = m_psum1.data();
        alignas(64) std::array<double, kL> run0{};
        alignas(64) std::array<double, kL> run1{};
        alignas(64) std::array<float, kL> abs_e{};
        alignas(64) std::array<float, kL> ps_max{};
        for (SizeType j = 0; j < nbins + m_plan.wmax; ++j) {
            const SizeType bin           = j < nbins ? j : j - nbins;
            const float* __restrict__ r0 = e0_lanes + (bin * kL);
            const float* __restrict__ r1 = e1_lanes + (bin * kL);
            float* __restrict__ p0_row   = ps0 + (j * kL);
            float* __restrict__ p1_row   = ps1 + (j * kL);
#pragma omp simd
            for (SizeType l = 0; l < kL; ++l) {
                run0[l] += static_cast<double>(r0[l]);
                run1[l] += static_cast<double>(r1[l]);
                p0_row[l] = static_cast<float>(run0[l]);
                p1_row[l] = static_cast<float>(run1[l]);
                abs_e[l] += std::max(std::abs(r0[l]), std::abs(r1[l]));
                const float ps =
                    std::max(std::abs(p0_row[l]), std::abs(p1_row[l]));
                ps_max[l] = std::max(ps_max[l], ps);
            }
        }
        // Rounding of the transforms and of the prefix sums.
        constexpr float kTransformError = 0x1p-21F;
        alignas(64) std::array<float, kL> d_error{};
        for (SizeType l = 0; l < kL; ++l) {
            d_error[l] =
                (kPrefixSumError * ps_max[l]) + (kTransformError * abs_e[l]);
        }
        for (SizeType iw = 0; iw < m_plan.nwidths; ++iw) {
            const SizeType w = m_plan.widths[iw];
            alignas(64) std::array<float, kL> d_max{};
            d_max.fill(std::numeric_limits<float>::lowest());
            for (SizeType j = 0; j < nbins; ++j) {
                const float* __restrict__ p0_hi = ps0 + ((j + w) * kL);
                const float* __restrict__ p0_lo = ps0 + (j * kL);
                const float* __restrict__ p1_hi = ps1 + ((j + w) * kL);
                const float* __restrict__ p1_lo = ps1 + (j * kL);
#pragma omp simd
                for (SizeType l = 0; l < kL; ++l) {
                    // Pairwise: std::max({...}) is much slower here.
                    const float d0 = p0_hi[l] - p0_lo[l];
                    const float d1 = p1_hi[l] - p1_lo[l];
                    const float d  = std::max(d0, d1);
                    d_max[l]       = std::max(d_max[l], d);
                }
            }
            for (SizeType lane = 0; lane < nb; ++lane) {
                float& most = sums.d_max[((p0 + lane) * m_plan.nwidths) + iw];
                most = std::max(most, d_max[lane] +
                                          (m_plan.spread[iw] * secant[lane]) +
                                          d_error[lane]);
            }
        }
    }
};

/// Sums of stored rows of level L-2 in the time domain, one per thread.
class SourceSummarizer {
public:
    SourceSummarizer(const float* fold_in,
                     const FFASourceSums& sums,
                     SizeType nbins,
                     std::span<const SizeType> widths)
        : m_fold_in(fold_in),
          m_sums(sums),
          m_nbins(nbins),
          m_widths(widths),
          m_part(kSourceRun, widths.size()),
          m_twice(2 * nbins),
          m_psum(nbins + *std::ranges::max_element(widths)) {}

    void operator()(SizeType seg, SizeType first, SizeType n) {
        const SizeType at = first + source_offset(m_sums.level, seg, first);
        for (SizeType p = 0; p < n; ++p) {
            const float* e = m_fold_in + ((at + p) * 2 * m_nbins);
            std::copy_n(e, m_nbins, m_twice.data());
            std::copy_n(e, m_nbins, m_twice.data() + m_nbins);
            sum_profile(m_twice.data(), e + m_nbins, m_nbins, m_widths, m_psum,
                        m_part, p);
        }
        store_source_sums(m_sums, seg, first, n, m_part);
    }

private:
    const float* m_fold_in;
    const FFASourceSums& m_sums;
    SizeType m_nbins;
    std::span<const SizeType> m_widths;
    ParentSums m_part;
    std::vector<float> m_twice;
    std::vector<float> m_psum;
};

/// Fourier counterpart of SourceSummarizer.
class ComplexSourceSummarizer {
public:
    ComplexSourceSummarizer(const ComplexType* fold_in,
                            const FFASourceSums& sums,
                            const FourierPrunePlan& plan)
        : m_fold_in(fold_in),
          m_sums(sums),
          m_stride(2 * plan.nbins_f),
          m_part(kSourceRun, plan.nwidths),
          m_summarize(plan, /*fine=*/true) {}

    void operator()(SizeType seg, SizeType first, SizeType n) {
        m_summarize(
            m_fold_in +
                ((first + source_offset(m_sums.level, seg, first)) * m_stride),
            n, m_part);
        store_source_sums(m_sums, seg, first, n, m_part);
    }

private:
    const ComplexType* m_fold_in;
    const FFASourceSums& m_sums;
    SizeType m_stride;
    ParentSums m_part;
    FourierSummarizer m_summarize;
};

/// See ffa_source_share. @p visit: a summarizer.
template <class Visit>
double source_share(const FFASourceSums& sums,
                    const FFAFinalGrid& grid,
                    SizeType nbins,
                    float threshold,
                    std::span<const SizeType> widths,
                    Visit visit) {
    constexpr SizeType kTiles = 8;
    const std::vector<FinalTile> tiles =
        plan_final_tiles(grid.coords, grid.ncoords, grid.row_len,
                         grid.row_len_prev, grid.tile_coords);
    const SizeType cap = grid.tile_coords + 64;
    ParentSums tail(cap, widths.size());
    ParentSums head(cap, widths.size());
    std::vector<BoxCorners> corners(widths.size());
    const auto parents = [](const ParentSpan& sp) {
        return (sp.tail_hi - sp.tail_lo) + (sp.head_hi - sp.head_lo);
    };
    // The source rows of the parents [lo, hi) of a segment.
    const auto sum_sources = [&](SizeType seg, SizeType lo, SizeType hi) {
        const auto* c = grid.coords_prev + lo;
        for (const SizeType part : {SizeType{0}, SizeType{1}}) {
            SizeType first = std::numeric_limits<SizeType>::max();
            SizeType end   = 0;
            for (SizeType p = 0; p < hi - lo; ++p) {
                const SizeType row = part == 0 ? c[p].i_tail : c[p].i_head;
                first              = std::min(first, row);
                end                = std::max(end, row + 1);
            }
            for (; first < end; first += kSourceRun) {
                visit((2 * seg) + part, first,
                      std::min(kSourceRun, end - first));
            }
        }
    };
    SizeType all  = 0;
    SizeType left = 0;
    for (SizeType i = 0; i < kTiles; ++i) {
        for_each_parent_fit(
            grid.coords, grid.row_len, tiles[i * tiles.size() / kTiles], cap, 1,
            [&](FinalTile tile, ParentSpan sp) {
                sum_sources(0, sp.tail_lo, sp.tail_hi);
                sum_sources(1, sp.head_lo, sp.head_hi);
                all += parents(sp);
                if (narrow_tile(sums, grid.coords_prev, grid.coords,
                                grid.row_len, 1, widths, nbins,
                                guarded(threshold), tail, head, corners, tile,
                                sp)) {
                    left += parents(sp);
                }
            });
    }
    return 1.0 - (static_cast<double>(left) / static_cast<double>(all));
}

} // namespace

double ffa_source_share(const float* __restrict__ fold_in,
                        const FFASourceSums& sums,
                        const FFAFinalGrid& grid,
                        SizeType nbins,
                        float threshold,
                        std::span<const SizeType> widths) {
    return source_share(sums, grid, nbins, threshold, widths,
                        SourceSummarizer(fold_in, sums, nbins, widths));
}

double ffa_complex_source_share(const ComplexType* __restrict__ fold_in,
                                const FFASourceSums& sums,
                                const FFAFinalGrid& grid,
                                SizeType nbins,
                                float threshold,
                                std::span<const SizeType> widths) {
    const FourierPrunePlan plan =
        make_fourier_prune_plan(nbins, (nbins / 2) + 1, threshold, widths);
    if (!plan.enabled) {
        return 0.0;
    }
    return source_share(sums, grid, nbins, threshold, widths,
                        ComplexSourceSummarizer(fold_in, sums, plan));
}

void ffa_source_sums(const float* __restrict__ fold_in,
                     const FFASourceSums& sums,
                     std::span<const FFAColumnSpan> wanted,
                     SizeType nbins,
                     std::span<const SizeType> widths,
                     int nthreads) {
    for_each_source_run(sums, wanted, nthreads, [&] {
        return SourceSummarizer(fold_in, sums, nbins, widths);
    });
}

void ffa_complex_source_sums(const ComplexType* __restrict__ fold_in,
                             const FFASourceSums& sums,
                             std::span<const FFAColumnSpan> wanted,
                             SizeType nbins,
                             std::span<const SizeType> widths,
                             int nthreads) {
    // The sums do not depend on the threshold: any that allows a bound.
    const FourierPrunePlan plan =
        make_fourier_prune_plan(nbins, (nbins / 2) + 1, 1.0e6F, widths);
    for_each_source_run(sums, wanted, nthreads, [&] {
        return ComplexSourceSummarizer(fold_in, sums, plan);
    });
}

void ffa_complex_final2_tiles(const ComplexType* __restrict__ fold_in,
                              const coord::FFACoord* __restrict__ coords_prev,
                              const coord::FFACoord* __restrict__ coords,
                              SizeType ncoords_cur,
                              SizeType ncoords_prev,
                              const FFAStoredLevel& source,
                              SizeType nbins_f,
                              SizeType nbins,
                              SizeType row_len,
                              SizeType row_len_prev,
                              SizeType tile_coords,
                              ComplexTileFn tile_fn,
                              void* tile_ctx,
                              int nthreads,
                              float threshold,
                              std::span<const SizeType> widths,
                              const FFASourceSums& sources) {
    nthreads                           = std::max(nthreads, 1);
    const SizeType fold_stride         = 2 * nbins_f;
    const std::vector<FinalTile> tiles = plan_final_tiles(
        coords, ncoords_cur, row_len, row_len_prev, tile_coords);
    const SizeType ntiles = tiles.size();
    if (row_len == 0 || ncoords_cur % row_len != 0) {
        row_len = ncoords_cur;
    }
    // Level-(L-1) rows are merged in the phase-step blocks of the stored
    // level (multiples of kMergeStepBlock), so the steps are identical.
    const SizeType cap = tile_coords + (2 * kMergeStepBlock) + 64;
    const FourierPrunePlan pplan =
        make_fourier_prune_plan(nbins, nbins_f, threshold, widths);

#pragma omp parallel num_threads(nthreads) default(none)                       \
    shared(fold_in, coords_prev, coords, ncoords_prev, nbins_f, nbins,         \
               tile_coords, tile_fn, tile_ctx, fold_stride, source, ntiles,    \
               tiles, row_len, cap, pplan, sources)
    {
        utils::UninitVector<ComplexType> scratch(tile_coords * fold_stride);
        utils::UninitVector<ComplexType> par_tail(cap * fold_stride);
        utils::UninitVector<ComplexType> par_head(cap * fold_stride);
        std::array<PhaseStep, kMergeStepBlock> steps_tail;
        std::array<PhaseStep, kMergeStepBlock> steps_head;
        std::optional<FourierSummarizer> summarize_parents;
        if (pplan.enabled) {
            summarize_parents.emplace(pplan, /*fine=*/false);
        }
        ParentSums sums_tail(pplan.enabled ? cap : 0, pplan.nwidths);
        ParentSums sums_head(pplan.enabled ? cap : 0, pplan.nwidths);
        std::vector<BoxCorners> corners(pplan.nwidths);

        // Level L-1 segment `seg` rows [lo, hi) (lo a multiple of
        // kMergeStepBlock); only rows in [span_lo, span_hi) are merged.
        const auto fill = [&](SizeType seg, SizeType lo, SizeType hi,
                              SizeType span_lo, SizeType span_hi,
                              ComplexType* par) {
            const SizeType at_tail =
                source_offset(source, 2 * seg, coords_prev[span_lo].i_tail);
            const SizeType at_head = source_offset(source, (2 * seg) + 1,
                                                   coords_prev[span_lo].i_head);
            for (SizeType b0 = lo; b0 < hi; b0 += kMergeStepBlock) {
                const SizeType nblock =
                    std::min<SizeType>(kMergeStepBlock, ncoords_prev - b0);
                const coord::FFACoord* block = coords_prev + b0;
                fill_merge_phase_steps(
                    [block](SizeType i) { return block[i].shift_tail; }, nblock,
                    nbins, steps_tail.data());
                fill_merge_phase_steps(
                    [block](SizeType i) { return block[i].shift_head; }, nblock,
                    nbins, steps_head.data());
                const SizeType i0 = (b0 < span_lo) ? (span_lo - b0) : 0;
                const SizeType i1 =
                    (span_hi > b0) ? std::min(nblock, span_hi - b0) : 0;
                for (SizeType i = i0; i < i1; ++i) {
                    shift_add_complex_recurrence_binary_steps(
                        fold_in + ((at_tail + block[i].i_tail) * fold_stride),
                        steps_tail[i],
                        fold_in + ((at_head + block[i].i_head) * fold_stride),
                        steps_head[i], par + ((b0 + i - lo) * fold_stride),
                        nbins_f);
                }
            }
        };
#pragma omp for schedule(static)
        for (SizeType itile = 0; itile < ntiles; ++itile) {
            for_each_parent_fit(
                coords, row_len, tiles[itile], cap, kMergeStepBlock,
                [&](FinalTile tile, ParentSpan sp) {
                    if (pplan.enabled && !sources.rows.empty() &&
                        !narrow_tile(sources, coords_prev, coords, row_len,
                                     kMergeStepBlock, pplan.widths, nbins,
                                     pplan.thresh_guard, sums_tail, sums_head,
                                     corners, tile, sp)) {
                        return;
                    }
                    const SizeType nt = sp.tail_hi - sp.tail_lo;
                    const SizeType nh = sp.head_hi - sp.head_lo;
                    bool tile_prune   = false;
                    const SizeType tail_lo =
                        (sp.tail_lo / kMergeStepBlock) * kMergeStepBlock;
                    const SizeType head_lo =
                        (sp.head_lo / kMergeStepBlock) * kMergeStepBlock;
                    fill(0, tail_lo,
                         std::min(((sp.tail_hi + kMergeStepBlock - 1) /
                                   kMergeStepBlock) *
                                      kMergeStepBlock,
                                  ncoords_prev),
                         sp.tail_lo, sp.tail_hi, par_tail.data());
                    fill(1, head_lo,
                         std::min(((sp.head_hi + kMergeStepBlock - 1) /
                                   kMergeStepBlock) *
                                      kMergeStepBlock,
                                  ncoords_prev),
                         sp.head_lo, sp.head_hi, par_head.data());
                    if (pplan.enabled &&
                        ((nt + nh) * 2 <= tile.nrows * tile.ncols)) {
                        (*summarize_parents)(
                            par_tail.data() +
                                ((sp.tail_lo - tail_lo) * fold_stride),
                            nt, sums_tail);
                        (*summarize_parents)(
                            par_head.data() +
                                ((sp.head_lo - head_lo) * fold_stride),
                            nh, sums_head);
                        if (rules_out(sums_tail, nt, sums_head, nh,
                                      pplan.widths, nbins, pplan.thresh_guard,
                                      corners, tile_prune)) {
                            return;
                        }
                    }
                    for (SizeType row = tile.row_begin;
                         row < tile.row_begin + tile.nrows; ++row) {
                        const SizeType begin = (row * row_len) + tile.col_begin;
                        if (!tile_prune) {
                            for (SizeType b0 = 0; b0 < tile.ncols;
                                 b0 += kMergeStepBlock) {
                                const SizeType nblock = std::min(
                                    SizeType{kMergeStepBlock}, tile.ncols - b0);
                                const coord::FFACoord* block =
                                    coords + begin + b0;
                                fill_merge_phase_steps(
                                    [block](SizeType i) {
                                        return block[i].shift_tail;
                                    },
                                    nblock, nbins, steps_tail.data());
                                fill_merge_phase_steps(
                                    [block](SizeType i) {
                                        return block[i].shift_head;
                                    },
                                    nblock, nbins, steps_head.data());
                                for (SizeType i = 0; i < nblock; ++i) {
                                    shift_add_complex_recurrence_binary_steps(
                                        par_tail.data() +
                                            ((block[i].i_tail - tail_lo) *
                                             fold_stride),
                                        steps_tail[i],
                                        par_head.data() +
                                            ((block[i].i_head - head_lo) *
                                             fold_stride),
                                        steps_head[i],
                                        scratch.data() +
                                            ((b0 + i) * fold_stride),
                                        nbins_f);
                                }
                            }
                            tile_fn(scratch.data(), begin, tile.ncols,
                                    tile_ctx);
                            continue;
                        }
                        SizeType i = 0;
                        SizeType cached_b0 =
                            std::numeric_limits<SizeType>::max();
                        while (i < tile.ncols) {
                            while (i < tile.ncols) {
                                const auto& c = coords[begin + i];
                                if (sums_tail.bound[c.i_tail - sp.tail_lo] +
                                        sums_head
                                            .bound[c.i_head - sp.head_lo] >=
                                    pplan.thresh_guard) {
                                    break;
                                }
                                ++i;
                            }
                            if (i >= tile.ncols) {
                                break;
                            }
                            const SizeType run_start = i;
                            SizeType run_end         = i + 1;
                            SizeType gap             = 0;
                            for (++i; i < tile.ncols; ++i) {
                                const auto& c = coords[begin + i];
                                if (sums_tail.bound[c.i_tail - sp.tail_lo] +
                                        sums_head
                                            .bound[c.i_head - sp.head_lo] >=
                                    pplan.thresh_guard) {
                                    run_end = i + 1;
                                    gap     = 0;
                                } else {
                                    ++gap;
                                    if (gap >= lane_fft::kLanes) {
                                        break;
                                    }
                                }
                            }
                            const SizeType run_len = run_end - run_start;
                            for (SizeType r = 0; r < run_len; ++r) {
                                const SizeType col = run_start + r;
                                const SizeType b0 =
                                    (col / kMergeStepBlock) * kMergeStepBlock;
                                if (b0 != cached_b0) {
                                    cached_b0 = b0;
                                    const SizeType nblock =
                                        std::min(SizeType{kMergeStepBlock},
                                                 tile.ncols - b0);
                                    const coord::FFACoord* block =
                                        coords + begin + b0;
                                    fill_merge_phase_steps(
                                        [block](SizeType k) {
                                            return block[k].shift_tail;
                                        },
                                        nblock, nbins, steps_tail.data());
                                    fill_merge_phase_steps(
                                        [block](SizeType k) {
                                            return block[k].shift_head;
                                        },
                                        nblock, nbins, steps_head.data());
                                }
                                const SizeType in_block = col - b0;
                                const auto& c           = coords[begin + col];
                                shift_add_complex_recurrence_binary_steps(
                                    par_tail.data() +
                                        ((c.i_tail - tail_lo) * fold_stride),
                                    steps_tail[in_block],
                                    par_head.data() +
                                        ((c.i_head - head_lo) * fold_stride),
                                    steps_head[in_block],
                                    scratch.data() + (r * fold_stride),
                                    nbins_f);
                            }
                            tile_fn(scratch.data(), begin + run_start, run_len,
                                    tile_ctx);
                        }
                    }
                });
        }
    }
}

void ffa_complex_final_tiles_freq(
    const ComplexType* __restrict__ fold_in,
    const coord::FFACoordFreq* __restrict__ coords,
    SizeType ncoords_cur,
    SizeType ncoords_prev,
    SizeType nbins_f,
    SizeType nbins,
    SizeType tile_coords,
    ComplexTileFn tile_fn,
    void* tile_ctx,
    int nthreads) {
    const SizeType fold_stride  = 2 * nbins_f;
    const ComplexType* seg_tail = fold_in;
    const ComplexType* seg_head = fold_in + (ncoords_prev * fold_stride);
    complex_final_tiles(
        coords, ncoords_cur, nbins_f, /*row_len=*/ncoords_cur,
        /*row_len_prev=*/0, tile_coords, tile_fn, tile_ctx, nthreads,
        [=](const coord::FFACoordFreq* block, SizeType nblock,
            ComplexType* out) {
            std::array<PhaseStep, kMergeStepBlock> steps;
            fill_merge_phase_steps(
                [block](SizeType i) { return block[i].shift; }, nblock, nbins,
                steps.data());
            for (SizeType i = 0; i < nblock; ++i) {
                const auto row =
                    static_cast<SizeType>(block[i].idx) * fold_stride;
                shift_add_complex_recurrence_linear_steps(
                    seg_tail + row, seg_head + row, steps[i],
                    out + (i * fold_stride), nbins_f);
            }
        });
}

void ffa_iter(const float* __restrict__ fold_in,
              float* __restrict__ fold_out,
              const coord::FFACoord* __restrict__ coords,
              SizeType ncoords_cur,
              SizeType ncoords_prev,
              SizeType nsegments,
              SizeType nbins,
              int nthreads) {
    // Heuristic: prefer segment-major when segments dominate work
    const bool segment_major =
        (nsegments >= 128) && (nsegments > ncoords_cur / 64);
    if (segment_major) {
        ffa_iter_segment(fold_in, fold_out, coords, ncoords_cur, ncoords_prev,
                         nsegments, nbins, nthreads);
    } else {
        ffa_iter_standard(fold_in, fold_out, coords, ncoords_cur, ncoords_prev,
                          nsegments, nbins, nthreads);
    }
}

void ffa_iter_freq(const float* __restrict__ fold_in,
                   float* __restrict__ fold_out,
                   const coord::FFACoordFreq* __restrict__ coords,
                   SizeType ncoords_cur,
                   SizeType ncoords_prev,
                   SizeType nsegments,
                   SizeType nbins,
                   int nthreads) {
    const bool segment_major =
        (nsegments >= 128) && (nsegments > ncoords_cur / 64);
    if (segment_major) {
        ffa_iter_segment_freq(fold_in, fold_out, coords, ncoords_cur,
                              ncoords_prev, nsegments, nbins, nthreads);
    } else {
        ffa_iter_standard_freq(fold_in, fold_out, coords, ncoords_cur,
                               ncoords_prev, nsegments, nbins, nthreads);
    }
}

void ffa_complex_iter(const ComplexType* __restrict__ fold_in,
                      ComplexType* __restrict__ fold_out,
                      const coord::FFACoord* __restrict__ coords,
                      SizeType ncoords_cur,
                      SizeType ncoords_prev,
                      SizeType nsegments,
                      SizeType nbins_f,
                      SizeType nbins,
                      std::span<std::byte> step_table,
                      int nthreads) {

    const bool segment_major =
        (nsegments >= 128) && (nsegments > ncoords_cur / 64);
    if (segment_major) {
        ffa_complex_iter_segment(
            fold_in, fold_out, coords, ncoords_cur, ncoords_prev, nsegments,
            nbins_f, nbins, as_phase_steps(step_table, 2 * kMergeStepBlock),
            nthreads);
    } else {
        ffa_complex_iter_standard(fold_in, fold_out, coords, ncoords_cur,
                                  ncoords_prev, nsegments, nbins_f, nbins,
                                  nthreads);
    }
}

void ffa_merge(const float* __restrict__ fold_in,
               float* __restrict__ fold_out,
               const FFAMergeLevel& level,
               SizeType nbins,
               int nthreads) {
    const auto merge = level.ways == 4 ? ffa_merge_ways<4> : ffa_merge_ways<2>;
    share_merge(fold_in, fold_out, level, nthreads,
                [&](const float* in, float* out, const FFAMergeLevel& part,
                    int threads) { merge(in, out, part, nbins, threads); });
}

void ffa_complex_merge(const ComplexType* __restrict__ fold_in,
                       ComplexType* __restrict__ fold_out,
                       const FFAMergeLevel& level,
                       SizeType nbins_f,
                       SizeType nbins,
                       int nthreads) {
    const auto merge =
        level.ways == 4 ? ffa_complex_merge_ways<4> : ffa_complex_merge_ways<2>;
    share_merge(
        fold_in, fold_out, level, nthreads,
        [&](const ComplexType* in, ComplexType* out, const FFAMergeLevel& part,
            int threads) { merge(in, out, part, nbins_f, nbins, threads); });
}

void ffa_complex_iter_freq(const ComplexType* __restrict__ fold_in,
                           ComplexType* __restrict__ fold_out,
                           const coord::FFACoordFreq* __restrict__ coords,
                           SizeType ncoords_cur,
                           SizeType ncoords_prev,
                           SizeType nsegments,
                           SizeType nbins_f,
                           SizeType nbins,
                           std::span<std::byte> step_table,
                           int nthreads) {
    const bool segment_major =
        (nsegments >= 128) && (nsegments > ncoords_cur / 64);
    if (segment_major) {
        ffa_complex_iter_segment_freq(
            fold_in, fold_out, coords, ncoords_cur, ncoords_prev, nsegments,
            nbins_f, nbins, as_phase_steps(step_table, kMergeStepBlock),
            nthreads);
    } else {
        ffa_complex_iter_standard_freq(fold_in, fold_out, coords, ncoords_cur,
                                       ncoords_prev, nsegments, nbins_f, nbins,
                                       nthreads);
    }
}

void shift_add_linear_batch(const float* __restrict__ folds_tree,
                            const SizeType* __restrict__ indices_tree,
                            const float* __restrict__ folds_ffa,
                            const SizeType* __restrict__ indices_ffa,
                            const float* __restrict__ phase_shift,
                            float* __restrict__ folds_out,
                            SizeType nbins,
                            SizeType n_leaves,
                            SizeType physical_start_idx,
                            SizeType capacity) noexcept {
    const auto total_size = 2 * nbins;
    for (SizeType ileaf = 0; ileaf < n_leaves; ++ileaf) {
        const SizeType tree_idx_logical =
            indices_tree[ileaf] + physical_start_idx;
        const SizeType tree_idx_physical = tree_idx_logical < capacity
                                               ? tree_idx_logical
                                               : tree_idx_logical - capacity;
        // Get restrict pointers for current batch item
        const float* __restrict__ data_tree =
            folds_tree + (tree_idx_physical * total_size);
        const float* __restrict__ data_ffa =
            folds_ffa + (indices_ffa[ileaf] * total_size);
        float* __restrict__ data_out = folds_out + (ileaf * total_size);
        shift_add_linear_with_buffer(data_tree, data_ffa, phase_shift[ileaf],
                                     data_out, nbins);
    }
}

void shift_add_linear_complex_batch(const ComplexType* __restrict__ folds_tree,
                                    const SizeType* __restrict__ indices_tree,
                                    const ComplexType* __restrict__ folds_ffa,
                                    const SizeType* __restrict__ indices_ffa,
                                    const float* __restrict__ phase_shift,
                                    ComplexType* __restrict__ folds_out,
                                    SizeType nbins_f,
                                    SizeType nbins,
                                    SizeType n_leaves,
                                    SizeType physical_start_idx,
                                    SizeType capacity) noexcept {
    const auto total_size = 2 * nbins_f;
    std::array<PhaseStep, kEPStepBlock> steps{};
    for (SizeType l0 = 0; l0 < n_leaves; l0 += kEPStepBlock) {
        const SizeType m = std::min(kEPStepBlock, n_leaves - l0);
        ep_phase_steps(phase_shift + l0, m, nbins, steps.data());
        for (SizeType i = 0; i < m; ++i) {
            const SizeType ileaf = l0 + i;
            const SizeType tree_idx_logical =
                indices_tree[ileaf] + physical_start_idx;
            const SizeType tree_idx_physical =
                tree_idx_logical < capacity ? tree_idx_logical
                                            : tree_idx_logical - capacity;
            const ComplexType* __restrict__ data_tree =
                folds_tree + (tree_idx_physical * total_size);
            const ComplexType* __restrict__ data_ffa =
                folds_ffa + (indices_ffa[ileaf] * total_size);
            ComplexType* __restrict__ data_out =
                folds_out + (ileaf * total_size);
            shift_add_complex_recurrence_linear_steps(
                data_tree, data_ffa, steps[i], data_out, nbins_f);
        }
    }
}

// Overwrite folds_tree
// indices_ffa and phase_shift are stored with n_segments as first dimension
// Second dimension is n_leaves, but batched, so call to this function
// should be in the same loop as the one that computes the phase shifts
void shift_add_ascend_linear_batch(const float* __restrict__ folds_ffa,
                                   const uint32_t* __restrict__ indices_segment,
                                   const SizeType* __restrict__ indices_ffa,
                                   const float* __restrict__ phase_shift,
                                   float* __restrict__ folds_tree,
                                   SizeType nbins,
                                   SizeType n_coords_init,
                                   SizeType n_leaves,
                                   SizeType n_segments) noexcept {
    const auto total_size = 2 * nbins;
    for (SizeType ileaf = 0; ileaf < n_leaves; ++ileaf) {
        float* __restrict__ data_tree = folds_tree + (ileaf * total_size);
        // Fill it with zero to avoid accumulation of garbage values
        std::fill(data_tree, data_tree + total_size, 0.0F);
        for (SizeType iseg = 0; iseg < n_segments; ++iseg) {
            const SizeType segment_idx = indices_segment[iseg];
            const auto phase_shift_seg = phase_shift[(iseg * n_leaves) + ileaf];
            const auto ffa_idx_seg     = indices_ffa[(iseg * n_leaves) + ileaf];
            const float* __restrict__ data_ffa =
                folds_ffa + (segment_idx * n_coords_init * total_size) +
                (ffa_idx_seg * total_size);
            shift_add_linear_with_buffer_inplace(data_ffa, phase_shift_seg,
                                                 data_tree, nbins);
        }
    }
}

void shift_add_ascend_linear_complex_batch(
    const ComplexType* __restrict__ folds_ffa,
    const uint32_t* __restrict__ indices_segment,
    const SizeType* __restrict__ indices_ffa,
    const float* __restrict__ phase_shift,
    ComplexType* __restrict__ folds_tree,
    SizeType nbins_f,
    SizeType nbins,
    SizeType n_coords_init,
    SizeType n_leaves,
    SizeType n_segments) noexcept {
    const auto total_size = 2 * nbins_f;
    std::array<PhaseStep, kEPStepBlock> steps{};
    // Blocks of leaves, segments in order within a block: each leaf still
    // accumulates its segments in segment order.
    for (SizeType l0 = 0; l0 < n_leaves; l0 += kEPStepBlock) {
        const SizeType m = std::min(kEPStepBlock, n_leaves - l0);
        // Fill with zero to avoid accumulation of garbage values
        std::fill(folds_tree + (l0 * total_size),
                  folds_tree + ((l0 + m) * total_size),
                  ComplexType{0.0F, 0.0F});
        for (SizeType iseg = 0; iseg < n_segments; ++iseg) {
            const SizeType segment_idx = indices_segment[iseg];
            const SizeType row         = (iseg * n_leaves) + l0;
            ep_phase_steps(phase_shift + row, m, nbins, steps.data());
            for (SizeType i = 0; i < m; ++i) {
                const ComplexType* __restrict__ data_ffa =
                    folds_ffa + (segment_idx * n_coords_init * total_size) +
                    (indices_ffa[row + i] * total_size);
                shift_add_complex_recurrence_linear_inplace_steps(
                    data_ffa, steps[i], folds_tree + ((l0 + i) * total_size),
                    nbins_f);
            }
        }
    }
}

namespace {

using ConeClock = std::chrono::steady_clock;

[[nodiscard]] double cone_seconds(ConeClock::time_point start) noexcept {
    return std::chrono::duration<double>(ConeClock::now() - start).count();
}

void cone_execute_tile(float* scratch_a,
                       float* scratch_b,
                       const float* level_in,
                       const double* prefix_e,
                       const double* prefix_v,
                       const PhaseRun* runs,
                       const SizeType* run_offsets,
                       SizeType prefix_stride,
                       float* level_out,
                       const coord::FFACoordFreq* const* coords_levels,
                       const SizeType* ncoords,
                       SizeType group,
                       SizeType coord_begin,
                       SizeType coord_end,
                       SizeType nbins,
                       SizeType k_levels,
                       ConeScoreFn score_fn,
                       void* score_ctx,
                       bool time_it,
                       double* brute_s,
                       double* merge_s,
                       double* score_s) {
    const SizeType fold_stride = 2 * nbins;
    std::array<CoordRange, 17> ranges{};
    tile_input_ranges(coords_levels, k_levels, coord_begin, coord_end,
                      ranges.data());

    float* cur            = scratch_a;
    float* next           = scratch_b;
    const SizeType nseg0  = SizeType{1} << k_levels;
    const SizeType width0 = ranges[0].hi - ranges[0].lo;
    const auto level_start =
        time_it ? ConeClock::now() : ConeClock::time_point{};

    if (level_in == nullptr) {
        const SizeType unit = prefix_unit(nseg0);
        for (SizeType iseg = 0; iseg < nseg0; iseg += unit) {
            brute_fold_runs_unit(unit, prefix_e + (iseg * prefix_stride),
                                 prefix_v + (iseg * prefix_stride),
                                 cur + (iseg * width0 * fold_stride), scratch_b,
                                 width0 * fold_stride, runs, run_offsets,
                                 ranges[0].lo, ranges[0].hi, nbins);
        }
        if (time_it) {
            *brute_s += cone_seconds(level_start);
        }
    } else {
        const SizeType in_seg_stride = ncoords[0] * fold_stride;
        const SizeType nbytes        = width0 * fold_stride * sizeof(float);
        for (SizeType iseg = 0; iseg < nseg0; ++iseg) {
            const SizeType global_seg = (group * nseg0) + iseg;
            const float* src = level_in + (global_seg * in_seg_stride) +
                               (ranges[0].lo * fold_stride);
            std::memcpy(cur + (iseg * width0 * fold_stride), src, nbytes);
        }
        if (time_it) {
            *merge_s += cone_seconds(level_start);
        }
    }

    auto const merge_start =
        time_it ? ConeClock::now() : ConeClock::time_point{};
    for (SizeType level = 1; level <= k_levels; ++level) {
        const SizeType nseg_in    = SizeType{1} << (k_levels - (level - 1));
        const SizeType nseg_out   = nseg_in / 2;
        const SizeType width_prev = ranges[level - 1].hi - ranges[level - 1].lo;
        const SizeType width_cur  = ranges[level].hi - ranges[level].lo;
        const SizeType seg_prev   = width_prev * fold_stride;
        const SizeType seg_out    = width_cur * fold_stride;
        const auto* coords        = coords_levels[level];
        const SizeType base       = ranges[level].lo;
        const SizeType prev_base  = ranges[level - 1].lo;
        for (SizeType iseg = 0; iseg < nseg_out; ++iseg) {
            const float* tail = cur + ((iseg * 2) * seg_prev);
            const float* head = cur + (((iseg * 2) + 1) * seg_prev);
            float* out        = next + (iseg * seg_out);
            for (SizeType local = 0; local < width_cur; ++local) {
                const SizeType global = base + local;
                const SizeType prev =
                    static_cast<SizeType>(coords[global].idx) - prev_base;
                shift_add_linear_with_buffer(
                    tail + (prev * fold_stride), head + (prev * fold_stride),
                    coords[global].shift, out + (local * fold_stride), nbins);
            }
        }
        std::swap(cur, next);
    }
    if (time_it) {
        *merge_s += cone_seconds(merge_start);
    }

    const SizeType width_k = ranges[k_levels].hi - ranges[k_levels].lo;
    if (level_out != nullptr) {
        const SizeType out_seg_stride = ncoords[k_levels] * fold_stride;
        float* dst                    = level_out + (group * out_seg_stride) +
                                        (ranges[k_levels].lo * fold_stride);
        std::memcpy(dst, cur, width_k * fold_stride * sizeof(float));
    }
    if (score_fn != nullptr) {
        const auto score_start =
            time_it ? ConeClock::now() : ConeClock::time_point{};
        score_fn(cur, ranges[k_levels].lo, width_k, nbins, score_ctx);
        if (time_it) {
            *score_s += cone_seconds(score_start);
        }
    }
}

} // namespace

namespace {

/// Profiles per band level that one tile of `tile_coords` top coordinates
/// reads at most (widths[k] is the tile). False when a level is not
/// monotone in idx (the band must not run).
[[nodiscard]] bool
cone_band_widths(const coord::FFACoordFreq* const* coords_levels,
                 const SizeType* ncoords,
                 SizeType k_levels,
                 SizeType tile_coords,
                 std::array<SizeType, 17>& widths) noexcept {
    if (k_levels == 0 || k_levels > 16 || tile_coords == 0 ||
        ncoords == nullptr || coords_levels == nullptr) {
        return false;
    }
    const SizeType top = std::min(tile_coords, ncoords[k_levels]);
    if (top == 0) {
        return false;
    }
    widths           = {};
    widths[k_levels] = top;
    for (SizeType level = k_levels; level >= 1; --level) {
        const auto* coords = coords_levels[level];
        const SizeType n   = ncoords[level];
        if (coords == nullptr || n == 0 || !coords_idx_monotone(coords, n)) {
            return false;
        }
        widths[level - 1] = max_idx_span(coords, n, widths[level]);
        if (widths[level - 1] == 0) {
            return false;
        }
    }
    return true;
}

/**
 * @brief A batch of whole tiles of a cone band, top coordinates [c0, c1):
 * the block-aligned coordinate range [lo, hi) of every band level whose
 * phase steps the batch uses, and where each starts in the step table.
 */
struct ConeBatch {
    SizeType c0{0};
    SizeType c1{0};
    std::array<SizeType, 17> lo{};
    std::array<SizeType, 17> hi{};
    std::array<SizeType, 17> off{};
    SizeType nsteps{0};
};

ConeBatch cone_batch_steps(const coord::FFACoordFreq* const* coords_levels,
                           const SizeType* ncoords,
                           SizeType k_levels,
                           SizeType c0,
                           SizeType c1) noexcept {
    ConeBatch b{.c0 = c0, .c1 = c1};
    std::array<CoordRange, 17> ranges{};
    tile_input_ranges(coords_levels, k_levels, c0, c1, ranges.data());
    for (SizeType level = 1; level <= k_levels; ++level) {
        b.lo[level] = (ranges[level].lo / kMergeStepBlock) * kMergeStepBlock;
        b.hi[level] = std::min(
            ((ranges[level].hi + kMergeStepBlock - 1) / kMergeStepBlock) *
                kMergeStepBlock,
            ncoords[level]);
        b.off[level] = b.nsteps;
        b.nsteps += b.hi[level] - b.lo[level];
    }
    return b;
}

/**
 * @brief Split the top coordinates of a cone band into batches of whole
 * tiles: at most `max_tiles` tiles each, and (when `table_steps` is not 0)
 * no more phase steps than the table holds. Batch edges are multiples of
 * tile_coords, which is a multiple of kMergeStepBlock for complex bands,
 * so the step blocks are those of the unbatched merge.
 */
std::vector<ConeBatch>
plan_cone_batches(const coord::FFACoordFreq* const* coords_levels,
                  const SizeType* ncoords,
                  SizeType k_levels,
                  SizeType tile_coords,
                  SizeType max_tiles,
                  SizeType table_steps) {
    const SizeType ncoords_top = ncoords[k_levels];
    std::vector<ConeBatch> batches;
    for (SizeType c0 = 0; c0 < ncoords_top;) {
        const SizeType tiles_left =
            (ncoords_top - c0 + tile_coords - 1) / tile_coords;
        const auto batch_of = [&](SizeType ntiles) {
            return cone_batch_steps(
                coords_levels, ncoords, k_levels, c0,
                std::min(c0 + (ntiles * tile_coords), ncoords_top));
        };
        SizeType ntiles = std::min(tiles_left, max_tiles);
        if (table_steps != 0 && batch_of(ntiles).nsteps > table_steps) {
            // The steps grow with the batch: bisect the largest that fits.
            SizeType fit = 0;
            SizeType bad = ntiles;
            while (bad - fit > 1) {
                const SizeType mid = fit + ((bad - fit) / 2);
                if (batch_of(mid).nsteps <= table_steps) {
                    fit = mid;
                } else {
                    bad = mid;
                }
            }
            error_check::check_greater(
                fit, SizeType{0},
                "ffa_complex_cone_band_freq: the phase steps of one tile do "
                "not fit the step table");
            ntiles = fit;
        }
        batches.push_back(batch_of(ntiles));
        c0 = batches.back().c1;
    }
    return batches;
}

/// Tiles per batch: all of them, or at most batch_coords top coordinates
/// (at least one tile).
[[nodiscard]] SizeType cone_max_tiles(SizeType ncoords_top,
                                      SizeType tile_coords,
                                      SizeType batch_coords) noexcept {
    const SizeType all = (ncoords_top + tile_coords - 1) / tile_coords;
    if (batch_coords == 0) {
        return all;
    }
    return std::clamp<SizeType>(batch_coords / tile_coords, 1, all);
}

} // namespace

SizeType
cone_band_working_floats(const coord::FFACoordFreq* const* coords_levels,
                         const SizeType* ncoords,
                         SizeType k_levels,
                         SizeType tile_coords,
                         SizeType nbins) noexcept {
    std::array<SizeType, 17> widths{};
    if (nbins == 0 || !cone_band_widths(coords_levels, ncoords, k_levels,
                                        tile_coords, widths)) {
        return 0;
    }
    SizeType floats = 0;
    for (SizeType level = 0; level <= k_levels; ++level) {
        const SizeType nseg = SizeType{1} << (k_levels - level);
        floats = std::max(floats, nseg * widths[level] * 2 * nbins);
    }
    return floats;
}

SizeType
cone_band_tile_step_bytes(const coord::FFACoordFreq* const* coords_levels,
                          const SizeType* ncoords,
                          SizeType k_levels,
                          SizeType tile_coords) noexcept {
    std::array<SizeType, 17> widths{};
    if (!cone_band_widths(coords_levels, ncoords, k_levels, tile_coords,
                          widths)) {
        return 0;
    }
    // A range of w coordinates rounded out to step blocks.
    SizeType steps = 0;
    for (SizeType level = 1; level <= k_levels; ++level) {
        steps +=
            std::min(widths[level] + (2 * kMergeStepBlock), ncoords[level]);
    }
    return steps * sizeof(PhaseStep);
}

void ffa_cone_band_freq(const float* level_in,
                        const float* ts_e,
                        const float* ts_v,
                        const PhaseRun* runs,
                        const SizeType* run_offsets,
                        SizeType segment_len,
                        float* level_out,
                        const coord::FFACoordFreq* const* coords_levels,
                        const SizeType* ncoords,
                        SizeType nsegments_in,
                        SizeType nbins,
                        SizeType k_levels,
                        SizeType tile_coords,
                        ConeScoreFn score_fn,
                        void* score_ctx,
                        ConeBandThreadSeconds* thread_seconds,
                        SizeType batch_coords,
                        ConeBatchFn batch_fn,
                        void* batch_ctx,
                        int nthreads,
                        SizeType nsamps) {
    if (k_levels == 0 || k_levels > 16 || tile_coords == 0 ||
        nsegments_in == 0 || ncoords == nullptr) {
        return;
    }
    const SizeType nseg_group = SizeType{1} << k_levels;
    if ((nsegments_in % nseg_group) != 0) {
        return;
    }
    nthreads = std::max(nthreads, 1);
    const SizeType total_samps =
        (nsamps == 0) ? (nsegments_in * segment_len) : nsamps;
    const SizeType nseg_out       = nsegments_in >> k_levels;
    const SizeType ncoords_top    = ncoords[k_levels];
    const SizeType scratch_floats = cone_band_working_floats(
        coords_levels, ncoords, k_levels, tile_coords, nbins);
    if (scratch_floats == 0 || ncoords_top == 0 || nseg_out == 0) {
        return;
    }
    const bool bottom            = level_in == nullptr;
    const bool parallel_groups   = std::cmp_greater_equal(nseg_out, nthreads);
    const bool time_it           = thread_seconds != nullptr;
    const SizeType prefix_stride = segment_len + 1;
    // Batches of whole tiles; batch_fn runs after each.
    const SizeType batch_tiles =
        cone_max_tiles(ncoords_top, tile_coords, batch_coords);
    const SizeType batch_span = batch_tiles * tile_coords;

    const SizeType unit = prefix_unit(nseg_group);
    utils::UninitVector<double> shared_prefix_e;
    utils::UninitVector<double> shared_prefix_v;
    if (bottom && !parallel_groups) {
        const auto prefix_start =
            time_it ? ConeClock::now() : ConeClock::time_point{};
        fill_shared_prefix(ts_e, ts_v, nsegments_in, unit, segment_len,
                           total_samps, nthreads, shared_prefix_e,
                           shared_prefix_v);
        if (time_it) {
            thread_seconds->prefix_wall += cone_seconds(prefix_start);
        }
    }

#pragma omp parallel num_threads(nthreads) default(none)                       \
    shared(level_in, ts_e, ts_v, runs, run_offsets, level_out, coords_levels,  \
               ncoords, nbins, k_levels, tile_coords, score_fn, score_ctx,     \
               thread_seconds, nseg_group, nseg_out, ncoords_top,              \
               scratch_floats, bottom, parallel_groups, time_it,               \
               prefix_stride, segment_len, shared_prefix_e, shared_prefix_v,   \
               unit, batch_span, batch_fn, batch_ctx, total_samps)
    {
        double brute_local = 0.0;
        double merge_local = 0.0;
        double score_local = 0.0;
        utils::UninitVector<float> scratch_a(scratch_floats);
        utils::UninitVector<float> scratch_b(scratch_floats);
        utils::UninitVector<double> prefix_e;
        utils::UninitVector<double> prefix_v;
        SizeType cached_group = std::numeric_limits<SizeType>::max();
        if (bottom && parallel_groups) {
            prefix_e.resize(nseg_group * prefix_stride);
            prefix_v.resize(nseg_group * prefix_stride);
        }

        for (SizeType batch0 = 0; batch0 < ncoords_top; batch0 += batch_span) {
            const SizeType batch1 = std::min(batch0 + batch_span, ncoords_top);
            if (parallel_groups) {
#pragma omp for schedule(static)
                for (SizeType group = 0; group < nseg_out; ++group) {
                    if (bottom && group != cached_group) {
                        cached_group            = group;
                        const auto prefix_start = time_it
                                                      ? ConeClock::now()
                                                      : ConeClock::time_point{};
                        const SizeType seg0     = group * nseg_group;
                        fill_segments_prefix(ts_e, seg0, nseg_group, unit,
                                             segment_len, total_samps,
                                             prefix_e.data());
                        fill_segments_prefix(ts_v, seg0, nseg_group, unit,
                                             segment_len, total_samps,
                                             prefix_v.data());
                        if (time_it) {
                            brute_local += cone_seconds(prefix_start);
                        }
                    }
                    for (SizeType coord0 = batch0; coord0 < batch1;
                         coord0 += tile_coords) {
                        const SizeType coord1 =
                            std::min(coord0 + tile_coords, ncoords_top);
                        cone_execute_tile(
                            scratch_a.data(), scratch_b.data(), level_in,
                            prefix_e.data(), prefix_v.data(), runs, run_offsets,
                            prefix_stride, level_out, coords_levels, ncoords,
                            group, coord0, coord1, nbins, k_levels, score_fn,
                            score_ctx, time_it, &brute_local, &merge_local,
                            &score_local);
                    }
                }
            } else {
#pragma omp for schedule(static)
                for (SizeType coord0 = batch0; coord0 < batch1;
                     coord0 += tile_coords) {
                    const SizeType coord1 =
                        std::min(coord0 + tile_coords, ncoords_top);
                    for (SizeType group = 0; group < nseg_out; ++group) {
                        const double* pe = nullptr;
                        const double* pv = nullptr;
                        if (bottom) {
                            const SizeType off =
                                group * nseg_group * prefix_stride;
                            pe = shared_prefix_e.data() + off;
                            pv = shared_prefix_v.data() + off;
                        }
                        cone_execute_tile(
                            scratch_a.data(), scratch_b.data(), level_in, pe,
                            pv, runs, run_offsets, prefix_stride, level_out,
                            coords_levels, ncoords, group, coord0, coord1,
                            nbins, k_levels, score_fn, score_ctx, time_it,
                            &brute_local, &merge_local, &score_local);
                    }
                }
            }
            if (batch_fn != nullptr) {
#pragma omp single
                batch_fn(batch_ctx);
            }
        }

        if (time_it) {
#pragma omp critical
            {
                thread_seconds->brute += brute_local;
                thread_seconds->merge += merge_local;
                thread_seconds->score += score_local;
            }
        }
    }
}

void ffa_complex_cone_band_freq(const ComplexType* level_in,
                                ComplexType* level_out,
                                const coord::FFACoordFreq* const* coords_levels,
                                const SizeType* ncoords,
                                SizeType nsegments_in,
                                SizeType nbins_f,
                                SizeType nbins,
                                SizeType k_levels,
                                SizeType tile_coords,
                                ComplexTileFn tile_fn,
                                void* tile_ctx,
                                std::span<std::byte> step_table,
                                SizeType batch_coords,
                                ConeBatchFn batch_fn,
                                void* batch_ctx,
                                int nthreads,
                                const float* ts_e,
                                const float* ts_v,
                                const PhaseRun* runs,
                                const SizeType* run_offsets,
                                SizeType segment_len,
                                ConeBandThreadSeconds* thread_seconds,
                                SizeType nsamps) {
    const bool bottom = level_in == nullptr;
    if ((bottom && (ts_e == nullptr || ts_v == nullptr || runs == nullptr ||
                    run_offsets == nullptr || segment_len == 0)) ||
        k_levels == 0 || k_levels > 16 || tile_coords == 0 ||
        nsegments_in == 0 || ncoords == nullptr) {
        return;
    }
    const SizeType nseg_group = SizeType{1} << k_levels;
    if ((nsegments_in % nseg_group) != 0) {
        return;
    }
    nthreads = std::max(nthreads, 1);
    const SizeType total_samps =
        (nsamps == 0) ? (nsegments_in * segment_len) : nsamps;
    const SizeType nseg_out      = nsegments_in >> k_levels;
    const SizeType ncoords_top   = ncoords[k_levels];
    const SizeType fold_stride   = 2 * nbins_f;
    const SizeType scratch_elems = cone_band_working_floats(
        coords_levels, ncoords, k_levels, tile_coords, nbins_f);
    if (scratch_elems == 0 || ncoords_top == 0 || nseg_out == 0) {
        return;
    }
    // The phase steps of each level of the band, in the step blocks of the
    // stored merge (ffa_complex_iter_freq), reused by every segment group
    // and tile. They are computed for one batch of top coordinates at a
    // time, into the caller's fixed table.
    const std::span<PhaseStep> table =
        as_phase_steps(step_table, kMergeStepBlock);
    const std::vector<ConeBatch> batches = plan_cone_batches(
        coords_levels, ncoords, k_levels, tile_coords,
        cone_max_tiles(ncoords_top, tile_coords, batch_coords), table.size());
    PhaseStep* const steps       = table.data();
    const bool parallel_groups   = std::cmp_greater_equal(nseg_out, nthreads);
    const bool time_it           = bottom && (thread_seconds != nullptr);
    const SizeType prefix_stride = segment_len + 1;
    if (bottom) {
        lane_fft::EVTransform::prepare(nbins);
    }

    const SizeType unit = prefix_unit(nseg_group);
    utils::UninitVector<double> shared_prefix_e;
    utils::UninitVector<double> shared_prefix_v;
    if (bottom && !parallel_groups) {
        const auto prefix_start =
            time_it ? ConeClock::now() : ConeClock::time_point{};
        fill_shared_prefix(ts_e, ts_v, nsegments_in, unit, segment_len,
                           total_samps, nthreads, shared_prefix_e,
                           shared_prefix_v);
        if (time_it) {
            thread_seconds->prefix_wall += cone_seconds(prefix_start);
        }
    }

#pragma omp parallel num_threads(nthreads) default(none) shared(               \
        level_in, ts_e, ts_v, runs, run_offsets, level_out, coords_levels,     \
            ncoords, nbins_f, nbins, k_levels, tile_coords, tile_fn, tile_ctx, \
            thread_seconds, nseg_group, nseg_out, ncoords_top, fold_stride,    \
            scratch_elems, steps, batches, bottom, parallel_groups, time_it,   \
            prefix_stride, segment_len, shared_prefix_e, shared_prefix_v,      \
            unit, batch_fn, batch_ctx, total_samps)
    {
        double brute_local = 0.0;
        double merge_local = 0.0;
        utils::UninitVector<ComplexType> scratch_a(scratch_elems);
        utils::UninitVector<ComplexType> scratch_b(scratch_elems);
        std::optional<lane_fft::EVTransform> fft;
        utils::UninitVector<double> prefix_e;
        utils::UninitVector<double> prefix_v;
        SizeType cached_group = std::numeric_limits<SizeType>::max();
        if (bottom) {
            fft.emplace(nbins);
            if (parallel_groups) {
                prefix_e.resize(nseg_group * prefix_stride);
                prefix_v.resize(nseg_group * prefix_stride);
            }
        }
        // The 2^k input segments of `group`, merged k levels for the top
        // coordinates [coord0, coord1) of batch `b` in scratch.
        const auto run_tile = [&](const ConeBatch& b, SizeType group,
                                  SizeType coord0, SizeType coord1,
                                  const double* pe, const double* pv) {
            std::array<CoordRange, 17> ranges{};
            tile_input_ranges(coords_levels, k_levels, coord0, coord1,
                              ranges.data());
            ComplexType* cur      = scratch_a.data();
            ComplexType* next     = scratch_b.data();
            const SizeType width0 = ranges[0].hi - ranges[0].lo;
            if (bottom) {
                const auto brute_start =
                    time_it ? ConeClock::now() : ConeClock::time_point{};
                auto* time_buf = reinterpret_cast<float*>(next);
                for (SizeType iseg = 0; iseg < nseg_group; iseg += unit) {
                    ComplexType* dst_c = cur + (iseg * width0 * fold_stride);
                    brute_fold_runs_unit(unit, pe + (iseg * prefix_stride),
                                         pv + (iseg * prefix_stride), time_buf,
                                         reinterpret_cast<float*>(dst_c),
                                         width0 * 2 * nbins, runs, run_offsets,
                                         ranges[0].lo, ranges[0].hi, nbins);
                    const SizeType nrows = unit * width0 * 2;
                    for (SizeType r0 = 0; r0 < nrows;
                         r0 += 2 * lane_fft::kLanes) {
                        const SizeType cnt =
                            std::min(2 * lane_fft::kLanes, nrows - r0);
                        fft->forward_rows(time_buf + (r0 * nbins), cnt,
                                          dst_c + (r0 * nbins_f));
                    }
                }
                if (time_it) {
                    brute_local += cone_seconds(brute_start);
                }
            } else {
                const SizeType in_seg = ncoords[0] * fold_stride;
                for (SizeType iseg = 0; iseg < nseg_group; ++iseg) {
                    const SizeType global_seg = (group * nseg_group) + iseg;
                    std::memcpy(
                        static_cast<void*>(cur + (iseg * width0 * fold_stride)),
                        level_in + (global_seg * in_seg) +
                            (ranges[0].lo * fold_stride),
                        width0 * fold_stride * sizeof(ComplexType));
                }
            }
            const auto merge_start =
                time_it ? ConeClock::now() : ConeClock::time_point{};
            for (SizeType level = 1; level <= k_levels; ++level) {
                const SizeType nseg_lvl = SizeType{1} << (k_levels - level);
                const SizeType width_prv =
                    ranges[level - 1].hi - ranges[level - 1].lo;
                const SizeType width_cur = ranges[level].hi - ranges[level].lo;
                const SizeType seg_prev  = width_prv * fold_stride;
                const SizeType seg_cur   = width_cur * fold_stride;
                const auto* coords       = coords_levels[level];
                const SizeType base      = ranges[level].lo;
                const SizeType prev_base = ranges[level - 1].lo;
                const PhaseStep* level_steps = steps + b.off[level];
                const SizeType steps_lo      = b.lo[level];
                for (SizeType iseg = 0; iseg < nseg_lvl; ++iseg) {
                    const ComplexType* tail = cur + ((iseg * 2) * seg_prev);
                    const ComplexType* head =
                        cur + (((iseg * 2) + 1) * seg_prev);
                    ComplexType* out = next + (iseg * seg_cur);
                    for (SizeType local = 0; local < width_cur; ++local) {
                        const SizeType global = base + local;
                        const SizeType prev =
                            static_cast<SizeType>(coords[global].idx) -
                            prev_base;
                        shift_add_complex_recurrence_linear_steps(
                            tail + (prev * fold_stride),
                            head + (prev * fold_stride),
                            level_steps[global - steps_lo],
                            out + (local * fold_stride), nbins_f);
                    }
                }
                std::swap(cur, next);
            }
            const SizeType width_k = ranges[k_levels].hi - ranges[k_levels].lo;
            if (level_out != nullptr) {
                std::memcpy(
                    static_cast<void*>(level_out +
                                       (group * ncoords_top * fold_stride) +
                                       (ranges[k_levels].lo * fold_stride)),
                    cur, width_k * fold_stride * sizeof(ComplexType));
            }
            if (tile_fn != nullptr) {
                tile_fn(cur, ranges[k_levels].lo, width_k, tile_ctx);
            }
            if (time_it) {
                merge_local += cone_seconds(merge_start);
            }
        };

        for (const ConeBatch& b : batches) {
            // Steps of every level of the batch (disjoint table ranges).
            for (SizeType level = 1; level <= k_levels; ++level) {
                const coord::FFACoordFreq* level_coords = coords_levels[level];
                const SizeType n                        = ncoords[level];
                PhaseStep* level_steps                  = steps + b.off[level];
#pragma omp for schedule(static) nowait
                for (SizeType b0 = b.lo[level]; b0 < b.hi[level];
                     b0 += kMergeStepBlock) {
                    const coord::FFACoordFreq* block = level_coords + b0;
                    fill_merge_phase_steps(
                        [block](SizeType i) { return block[i].shift; },
                        std::min(n - b0, SizeType{kMergeStepBlock}), nbins,
                        level_steps + (b0 - b.lo[level]));
                }
            }
#pragma omp barrier
            if (parallel_groups) {
#pragma omp for schedule(static)
                for (SizeType group = 0; group < nseg_out; ++group) {
                    if (bottom && group != cached_group) {
                        cached_group            = group;
                        const auto prefix_start = time_it
                                                      ? ConeClock::now()
                                                      : ConeClock::time_point{};
                        const SizeType seg0     = group * nseg_group;
                        fill_segments_prefix(ts_e, seg0, nseg_group, unit,
                                             segment_len, total_samps,
                                             prefix_e.data());
                        fill_segments_prefix(ts_v, seg0, nseg_group, unit,
                                             segment_len, total_samps,
                                             prefix_v.data());
                        if (time_it) {
                            brute_local += cone_seconds(prefix_start);
                        }
                    }
                    for (SizeType coord0 = b.c0; coord0 < b.c1;
                         coord0 += tile_coords) {
                        run_tile(b, group, coord0,
                                 std::min(coord0 + tile_coords, b.c1),
                                 prefix_e.data(), prefix_v.data());
                    }
                }
            } else {
#pragma omp for schedule(static)
                for (SizeType coord0 = b.c0; coord0 < b.c1;
                     coord0 += tile_coords) {
                    for (SizeType group = 0; group < nseg_out; ++group) {
                        const double* pe = nullptr;
                        const double* pv = nullptr;
                        if (bottom) {
                            const SizeType off =
                                group * nseg_group * prefix_stride;
                            pe = shared_prefix_e.data() + off;
                            pv = shared_prefix_v.data() + off;
                        }
                        run_tile(b, group, coord0,
                                 std::min(coord0 + tile_coords, b.c1), pe, pv);
                    }
                }
            }
            if (batch_fn != nullptr) {
#pragma omp single
                batch_fn(batch_ctx);
            }
        }
        if (time_it) {
#pragma omp critical
            {
                thread_seconds->brute += brute_local;
                thread_seconds->merge += merge_local;
            }
        }
    }
}

} // namespace loki::core
