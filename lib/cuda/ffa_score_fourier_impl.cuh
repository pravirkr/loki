#pragma once

/**
 * @file ffa_score_fourier_impl.cuh
 * @brief Templates of the fused Fourier final-level scorer: the final FFA
 * level(s) merged on chip, inverted (ffa_mixed_fft.cuh) and scored. Included
 * by one translation unit per coordinate source (ffa_score_fourier_*_cuda.cu),
 * so the instantiations compile in parallel. See docs/fft.md. CUDA only.
 */

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include <cuda_runtime.h>

#include "lib/cuda/cuda_utils.cuh"
#include "lib/cuda/ffa_mixed_fft.cuh"
#include "lib/cuda/ffa_score_cuda.cuh"
#include "lib/cuda/ffa_score_device.cuh"
#include "lib/cuda/fft_cuda.cuh"
#include "lib/detail/error_check.hpp"
#include "lib/detection/glrt_constants.hpp"

namespace loki::core::detail {

// Rows and shifts of one final profile. Depth 1: the final level from its
// two-segment parent level. Depth 2: the last two levels from the
// four-segment level below (row i is segment i), as two complex merge levels
// would form them. Rows are profile indices in the source level.
template <int kDepth> struct FourierRows {
    static constexpr int kRows   = 1 << kDepth;
    static constexpr int kShifts = (2 * kRows) - 2;
    uint32_t row[kRows];
    float shift[kShifts]; // s_t, s_h (final) then s_tt, s_th, s_ht, s_hh
};

// Source rows and shifts of final profile @p icoord (in traversal order).
template <int kDepth, class FinalParents, class PrevParents>
__device__ __forceinline__ FourierRows<kDepth>
load_fourier_rows(const FinalParents& parents,
                  const PrevParents& prev_parents,
                  uint32_t icoord,
                  uint32_t ncoords_src,
                  const FFALevelWindow& source) {
    FourierRows<kDepth> r{};
    const TailHeadF th = parents.get(icoord);
    r.shift[0]         = th.shift_tail;
    r.shift[1]         = th.shift_head;
    if constexpr (kDepth == 1) {
        r.row[0] = th.i_tail;
        r.row[1] = ncoords_src + th.i_head;
    } else {
        const TailHeadF pt = prev_parents.get(th.i_tail);
        const TailHeadF ph = prev_parents.get(th.i_head);
        const auto stored  = [&](uint32_t segment, uint32_t i) {
            return source.first != nullptr ? source.at(segment, i)
                                           : (segment * ncoords_src) + i;
        };
        r.row[0]   = stored(0, pt.i_tail);
        r.row[1]   = stored(1, pt.i_head);
        r.row[2]   = stored(2, ph.i_tail);
        r.row[3]   = stored(3, ph.i_head);
        r.shift[2] = pt.shift_tail;
        r.shift[3] = pt.shift_head;
        r.shift[4] = ph.shift_tail;
        r.shift[5] = ph.shift_head;
    }
    return r;
}

// A profile of a block: its source and the phasors of a step of its lanes.
template <int kDepth> struct ProfileSource {
    FourierRows<kDepth> rows;
    Phasor step[FourierRows<kDepth>::kShifts];
};

/**
 * Final FFA level (complex) + on-chip C2R + boxcar score. A block takes the
 * profiles whose transforms its threads finish at once (MixedFFT::fit). e and
 * v are real, so one complex transform gives both. The merged harmonics go
 * straight into the transforms, and the rows that the time-domain scorers
 * read replace them. T: fft.threads.
 */
template <uint32_t T,
          class FinalParents,
          class PrevParents,
          int kDepth,
          bool kDouble>
__global__ __launch_bounds__(T) void kernel_final_score_c2c(
    const ComplexTypeCUDA* __restrict__ fold_in,
    FinalParents parents,
    PrevParents prev_parents,
    uint32_t ncoords_cur,
    uint32_t ncoords_src,
    MixedFFT fft,
    FFAFinalScoreArgs args,
    float eta_floor,
    GateParams gate) {
    using Rows                = FourierRows<kDepth>;
    constexpr bool kTailShift = FinalParents::kTailShift;
    constexpr uint32_t kWarps = T / kWarpSize;

    extern __shared__ __align__(16) unsigned char smem_raw[]; // NOLINT
    __shared__ WidthConsts s_wc;
    __shared__ bool s_pass[T];
    __shared__ float s_mean[2 * T]; // of e and v per profile
    auto* s_src = reinterpret_cast<ProfileSource<kDepth>*>(smem_raw);
    auto* buf   = reinterpret_cast<float2*>(s_src + fft.fit);
    auto* rows  = reinterpret_cast<float*>(buf);

    const uint32_t n     = fft.n;
    const uint32_t nf    = (n / 2) + 1;
    const uint32_t pitch = n | 1U;
    const auto n_f       = static_cast<float>(n);
    const float inv_n    = 1.0F / n_f;
    const uint32_t tid   = threadIdx.x;
    const uint32_t p0    = args.profile_begin + (blockIdx.x * fft.fit);
    const uint32_t nprof = min(fft.fit, ncoords_cur - p0);

    // Harmonics lane + i lanes of the profile slot are this thread's.
    const uint32_t lanes = T / fft.fit;
    const uint32_t slot  = tid / lanes;
    const uint32_t lane  = tid - (slot * lanes);
    if (tid < nprof) {
        s_src[tid].rows = load_fourier_rows<kDepth>(parents, prev_parents,
                                                    tile_order(p0 + tid, args),
                                                    ncoords_src, args.source);
    }
    __syncthreads();
    for (uint32_t i = tid; i < nprof * Rows::kShifts; i += T) {
        ProfileSource<kDepth>& s = s_src[i / Rows::kShifts];
        const uint32_t j         = i % Rows::kShifts;
        if (kTailShift || (j % 2) == 1) {
            s.step[j] = fourier_phasor(lanes, s.rows.shift[j], n_f, inv_n);
        }
    }
    __syncthreads();
    if (slot < nprof) {
        const ProfileSource<kDepth>& s = s_src[slot];
        const ComplexTypeCUDA* src[Rows::kRows];
#pragma unroll
        for (int j = 0; j < Rows::kRows; ++j) {
            src[j] = fold_in + (static_cast<size_t>(s.rows.row[j]) * 2 * nf);
        }
        // Phasor recurrences from harmonic to harmonic.
        Phasor ph[Rows::kShifts];
        Phasor step[Rows::kShifts];
#pragma unroll
        for (int j = 0; j < Rows::kShifts; ++j) {
            const bool used = kTailShift || (j % 2) == 1;
            ph[j]   = used ? fourier_phasor(lane, s.rows.shift[j], n_f, inv_n)
                           : Phasor{1.0F, 0.0F};
            step[j] = used ? s.step[j] : Phasor{1.0F, 0.0F};
        }
#pragma unroll 4
        for (uint32_t k = lane; k < nf; k += lanes) {
            float2 x[2]; // e, v
#pragma unroll
            for (uint32_t comp = 0; comp < 2; ++comp) {
                ComplexTypeCUDA in[Rows::kRows];
#pragma unroll
                for (int j = 0; j < Rows::kRows; ++j) {
                    in[j] = src[j][(comp * nf) + k];
                }
                ComplexTypeCUDA m;
                if constexpr (kDepth == 1) {
                    m = merge_c<kTailShift>(in[0], in[1], ph[0], ph[1]);
                } else {
                    const auto pt =
                        merge_c<kTailShift>(in[0], in[1], ph[2], ph[3]);
                    const auto phd =
                        merge_c<kTailShift>(in[2], in[3], ph[4], ph[5]);
                    m = merge_c<kTailShift>(pt, phd, ph[0], ph[1]);
                }
                x[comp] = {m.real(), m.imag()};
            }
            if (k == 0) {
                // The means stay out of the transform: V is mostly mean, and
                // its rounding would reach e.
                s_mean[2 * slot]       = x[0].x;
                s_mean[(2 * slot) + 1] = x[1].x;
                x[0] = x[1] = {0.0F, 0.0F};
            }
            mixed_put(fft, buf + (slot * fft.size), k, x[0], x[1]);
#pragma unroll
            for (int j = 0; j < Rows::kShifts; ++j) {
                if (kTailShift || (j % 2) == 1) {
                    ph[j] = phasor_mul(ph[j], step[j]);
                }
            }
        }
    }
    __syncthreads();
    mixed_inverse<T>(fft, buf, rows, pitch, 1.0F, nprof, tid, s_mean);
    __syncthreads();

    // The first pass over all profiles of the block: a lane each while their
    // bins are no more than the threads, a warp each above.
    if (!kDouble && gate.on) {
        bool any = false;
        if (n <= T) {
            if (tid < nprof) {
                const float* e_row = rows + ((tid * 2) * pitch);
                any                = gate_lane(e_row, e_row + pitch, n, gate);
                s_pass[tid]        = any;
            }
        } else {
            for (uint32_t p = tid / kWarpSize; p < nprof; p += kWarps) {
                const float* e_row = rows + ((p * 2) * pitch);
                const bool pass =
                    gate_warp(e_row, e_row + pitch, n, tid % kWarpSize, gate);
                s_pass[p] = pass;
                any       = any || pass;
            }
        }
        if (__syncthreads_or(static_cast<int>(any)) == 0) {
            return;
        }
    }
    load_width_consts(args, static_cast<int>(n), s_wc, tid, T);
    __syncthreads();
    // The profiles that are left, a warp each. They are few: small width
    // groups keep the registers, which bound the blocks on a device, low.
    constexpr uint32_t kWidthGroup = 4;
    const auto lane_id             = static_cast<int>(tid % kWarpSize);
    uint32_t turn                  = 0;
    for (uint32_t p = 0; p < nprof; ++p) {
        if ((!kDouble && gate.on && !s_pass[p]) ||
            turn++ % kWarps != tid / kWarpSize) {
            continue;
        }
        float* e_row        = rows + ((p * 2) * pitch);
        const uint32_t base = score_base(tile_order(p0 + p, args), args);
        if constexpr (kDouble) {
            score_ev_double_glrt_warp_ffa(e_row, e_row + pitch, args.fold_scale,
                                          static_cast<int>(n), s_wc, base, args,
                                          lane_id, eta_floor);
        } else {
            score_ev_warp<kWidthGroup>(e_row, e_row + pitch, args.fold_scale,
                                       static_cast<int>(n), s_wc, base, args,
                                       lane_id, eta_floor);
        }
    }
}

// Spectra of final profiles into device memory, a warp each.
template <class FinalParents, class PrevParents, int kDepth>
__global__ void
kernel_final_spectra(const ComplexTypeCUDA* __restrict__ fold_in,
                     FinalParents parents,
                     PrevParents prev_parents,
                     uint32_t begin,
                     uint32_t nprof,
                     uint32_t ncoords_src,
                     uint32_t nbins,
                     FFAFinalScoreArgs args,
                     ComplexTypeCUDA* __restrict__ out) {
    using Rows                = FourierRows<kDepth>;
    constexpr bool kTailShift = FinalParents::kTailShift;
    constexpr int kFirst      = 2 * (kDepth - 1); // shifts of the first merge
    const uint32_t p =
        (blockIdx.x * (blockDim.x / kWarpSize)) + (threadIdx.x / kWarpSize);
    if (p >= nprof) {
        return;
    }
    const Rows r      = load_fourier_rows<kDepth>(parents, prev_parents,
                                                  tile_order(begin + p, args),
                                                  ncoords_src, args.source);
    const uint32_t nf = (nbins / 2) + 1;
    const auto n_f    = static_cast<float>(nbins);
    const float inv_n = 1.0F / n_f;
    const ComplexTypeCUDA* src[Rows::kRows];
#pragma unroll
    for (int j = 0; j < Rows::kRows; ++j) {
        src[j] = fold_in + (static_cast<size_t>(r.row[j]) * 2 * nf);
    }
    out += static_cast<size_t>(p) * 2 * nf;
    for (uint32_t k = threadIdx.x % kWarpSize; k < nf; k += kWarpSize) {
        Phasor ph[Rows::kShifts];
#pragma unroll
        for (int j = 0; j < Rows::kShifts; ++j) {
            ph[j] = kTailShift || (j % 2) == 1
                        ? fourier_phasor(k, r.shift[j], n_f, inv_n)
                        : Phasor{1.0F, 0.0F};
        }
#pragma unroll
        for (uint32_t at = k; at <= nf + k; at += nf) { // e, v
            auto m = merge_c<kTailShift>(src[0][at], src[1][at], ph[kFirst],
                                         ph[kFirst + 1]);
            if constexpr (kDepth == 2) {
                m = merge_c<kTailShift>(
                    m,
                    merge_c<kTailShift>(src[2][at], src[3][at], ph[4], ph[5]),
                    ph[0], ph[1]);
            }
            out[at] = m;
        }
    }
}

// Bin counts without a transform on chip: batches of spectra, transformed and
// scored in device memory.
template <class FinalParents, class PrevParents, int kDepth>
void launch_through_rows(const ComplexTypeCUDA* fold_in,
                         const FinalParents& parents,
                         const PrevParents& prev_parents,
                         SizeType ncoords_cur,
                         SizeType ncoords_src,
                         SizeType nbins,
                         const FFAFinalScoreArgs& args,
                         cudaStream_t stream) {
    const SizeType nf   = (nbins / 2) + 1;
    const SizeType real = 2 * nbins;
    const SizeType batch_by =
        (real * sizeof(float)) + (2 * nf * sizeof(ComplexTypeCUDA));
    ffa_score_through_rows(
        std::min<SizeType>(ncoords_cur, args.profile_end), nbins, batch_by,
        args, stream, [&](SizeType begin, SizeType count, float* rows) {
            auto* spec =
                reinterpret_cast<ComplexTypeCUDA*>(rows + (count * real));
            kernel_final_spectra<FinalParents, PrevParents, kDepth>
                <<<(count + 3) / 4, 4 * kWarpSize, 0, stream>>>(
                    fold_in, parents, prev_parents,
                    static_cast<uint32_t>(begin), static_cast<uint32_t>(count),
                    static_cast<uint32_t>(ncoords_src),
                    static_cast<uint32_t>(nbins), args, spec);
            cuda_utils::check_last_cuda_error(
                "kernel_final_spectra launch failed");
            args.fft->irfft_batch({spec, count * 2 * nf}, {rows, count * real},
                                  2 * count, nbins, stream,
                                  /*normalize=*/false);
        });
}

template <uint32_t T,
          class FinalParents,
          class PrevParents,
          int kDepth,
          bool kDouble>
void launch_c2c(const ComplexTypeCUDA* fold_in,
                const FinalParents& parents,
                const PrevParents& prev_parents,
                SizeType ncoords_cur,
                SizeType ncoords_src,
                SizeType nbins,
                MixedFFT fft,
                const FFAFinalScoreArgs& args,
                cudaStream_t stream) {
    fft.table = reinterpret_cast<const float2*>(args.fft_table);
    const auto kernel =
        kernel_final_score_c2c<T, FinalParents, PrevParents, kDepth, kDouble>;
    const SizeType smem =
        fft.fit * (sizeof(ProfileSource<kDepth>) + (fft.size * sizeof(float2)));
    cuda_utils::set_kernel_dynamic_smem(kernel, smem);
    constexpr float kEtaFloor = loki::detection::detail::kGlrtDefaultEtaFloor;
    const SizeType end    = std::min<SizeType>(ncoords_cur, args.profile_end);
    const SizeType nrange = end - args.profile_begin;
    kernel<<<(nrange + fft.fit - 1) / fft.fit, T, smem, stream>>>(
        fold_in, parents, prev_parents, static_cast<uint32_t>(end),
        static_cast<uint32_t>(ncoords_src), fft, args, kEtaFloor,
        gate_params(args, args.fold_scale, static_cast<uint32_t>(nbins),
                    kEtaFloor));
    cuda_utils::check_last_cuda_error("kernel_final_score_c2c launch failed");
}

/// Fused Fourier final level(s) + score; depth 1 or 2 (see
/// ffa_final_score_cuda for the level counts).
template <class FinalParents, class PrevParents>
void launch_fourier(const ComplexTypeCUDA* fold_in,
                    const FinalParents& parents,
                    const PrevParents& prev_parents,
                    SizeType ncoords_cur,
                    SizeType ncoords_src,
                    int depth,
                    SizeType nbins,
                    const FFAFinalScoreArgs& args,
                    cudaStream_t stream) {
    if (std::min<SizeType>(ncoords_cur, args.profile_end) <=
        args.profile_begin) {
        return;
    }
    error_check::check_less_equal(
        SizeType{args.nwidths}, SizeType{kMaxWidths},
        "ffa_final_score_fourier_cuda: too many boxcar widths");
    error_check::check_less_equal(
        final_score_indices(ncoords_cur, args), SizeType{UINT32_MAX},
        "ffa_final_score_fourier_cuda: score index exceeds 32 bits");
    error_check::check_less_equal(
        4 * ncoords_src, SizeType{UINT32_MAX},
        "ffa_final_score_fourier_cuda: source rows exceed 32 bits");
    const MixedFFT fft = make_mixed_fft(static_cast<uint32_t>(nbins));
    error_check::check(
        fft.m != 0 ? args.fft_table != nullptr : args.fft != nullptr,
        "ffa_final_score_fourier_cuda: args lack the table or the transforms");
    const auto launch = [&]<int kDepth, bool kDouble>() {
        if (fft.m == 0) {
            launch_through_rows<FinalParents, PrevParents, kDepth>(
                fold_in, parents, prev_parents, ncoords_cur, ncoords_src, nbins,
                args, stream);
            return;
        }
        const auto run = [&]<uint32_t T>() {
            launch_c2c<T, FinalParents, PrevParents, kDepth, kDouble>(
                fold_in, parents, prev_parents, ncoords_cur, ncoords_src, nbins,
                fft, args, stream);
        };
        fft.threads == kMixedThreads
            ? run.template operator()<kMixedThreads>()
            : run.template operator()<kMixedThreadsMany>();
    };
    const bool two =
        args.score_mode == loki::detection::ScoreMode::kDoubleBoxcarGlrt;
    if (depth == 1) {
        two ? launch.template operator()<1, true>()
            : launch.template operator()<1, false>();
    } else if (depth == 2) {
        two ? launch.template operator()<2, true>()
            : launch.template operator()<2, false>();
    } else {
        throw std::invalid_argument(
            "ffa_final_score_fourier_cuda: depth must be 1 or 2");
    }
}

} // namespace loki::core::detail
