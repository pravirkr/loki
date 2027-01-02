#include <algorithm>
#include <bit>
#include <cstdint>
#include <stdexcept>

#include <cuda/std/limits>
#include <cuda_runtime.h>

#include "lib/algorithms/ep_memory.hpp"
#include "lib/cuda/cuda_utils.cuh"
#include "lib/cuda/ep_fourier_device.cuh"
#include "lib/cuda/ep_score_cuda.cuh"
#include "lib/cuda/ep_score_device.cuh"
#include "lib/cuda/ffa_mixed_fft.cuh"
#include "lib/cuda/ffa_score_cuda.cuh"
#include "lib/cuda/ffa_score_device.cuh"
#include "lib/detail/error_check.hpp"
#include "lib/detection/canonical_widths.hpp"
#include "lib/detection/glrt_constants.hpp"

namespace loki::core {

namespace {

using detail::EPBlock;
using detail::kWarpSize;
using detail::width_consts_at;
using detail::width_consts_bytes;
using detail::WidthConstsView;

/// Leaves per block at most: a lane each in the serial scorer.
constexpr uint32_t kMaxPB = 32;

constexpr uint32_t kThreads = detail::kMixedThreads;

/// Shared memory before the rows: the width constants, aligned.
__host__ __device__ constexpr uint32_t consts_bytes(uint32_t nwidths,
                                                    bool kadane) {
    return kadane ? 0U : (width_consts_bytes(nwidths) + 15U) / 16U * 16U;
}

// Harmonics k = lane, lane + lanes, ... of leaf q of a block: put(k, e, v) with
// the merged values, or in rows mode (no FFA term) with the tree's own.
template <uint32_t kPB, bool kTrack, class Put>
__device__ __forceinline__ void merge_leaf(const EPBlock<kPB, kTrack>& b,
                                           const EPFourierScoreArgs& a,
                                           uint32_t q,
                                           uint32_t nf,
                                           uint32_t lane,
                                           uint32_t lanes,
                                           const Put& put) {
    const bool rows_mode = a.indices_tree == nullptr;
    const ComplexTypeCUDA* __restrict__ tree =
        a.folds_tree + (static_cast<size_t>(b.tree[q]) * 2 * nf);
    const ComplexTypeCUDA* __restrict__ ffa =
        a.folds_ffa + (static_cast<size_t>(b.ffa[q]) * 2 * nf);
    const float shift = b.shift[q];
    for (uint32_t k = lane; k < nf; k += lanes) {
        ComplexTypeCUDA e = tree[k];
        ComplexTypeCUDA v = tree[nf + k];
        if (!rows_mode) {
            detail::ep_shift_add_harmonic(e, v, ffa[k], ffa[nf + k], k, shift,
                                          a.nbins, e, v);
        }
        put(k, e, v);
    }
}

/**
 * One pruning batch, fused. A block takes kpb leaves, at most as many as its
 * threads transform at once (MixedFFT::fit). e and v are real, so one complex
 * transform gives both. The merged harmonics (ep_shift_add_harmonic, also
 * stored to folds_out) go straight into the transforms, and the real rows
 * replace them. Then the rows are scored with the thread (kSerial) or warp
 * scorer of snr_boxcar_3d_max_cuda_d, or with the Kadane scorer at kRuns lanes
 * per scan (0: boxcars).
 */
template <bool kSerial, uint32_t kRuns, bool kDouble, bool kWlse>
__global__ __launch_bounds__(kThreads) void kernel_ep_shift_add_score_c2c(
    EPFourierScoreArgs a, uint32_t kpb, float eta_floor) {
    // Few widths at a time keep the registers low, which bound the blocks on a
    // device.
    constexpr uint32_t NW  = 4;
    constexpr bool kKadane = kRuns > 0;
    static_assert(!(kSerial && kKadane), "one scorer");

    extern __shared__ __align__(16) unsigned char smem_raw[]; // NOLINT
    __shared__ EPBlock<kMaxPB, kWlse> b;
    __shared__ detail::EPKadaneSums<kKadane ? kMaxPB : 1U> sums;
    __shared__ float s_mean[2 * kMaxPB]; // of e and v per leaf
    [[maybe_unused]] WidthConstsView s_wc =
        width_consts_at(smem_raw, a.nwidths);
    auto* rows =
        reinterpret_cast<float*>(smem_raw + consts_bytes(a.nwidths, kKadane));

    const detail::MixedFFT& fft = a.fft;
    const uint32_t n            = fft.n;
    const uint32_t nf           = (n / 2) + 1;
    const uint32_t pitch        = n | 1U;
    const uint32_t tid          = threadIdx.x;
    const uint32_t nthreads     = kThreads;
    const bool direct           = a.tree_folds != nullptr;
    uint32_t p0;
    uint32_t nprof;
    detail::ep_block_begin(b, a, kpb, tid, nthreads, p0, nprof);
    if constexpr (!kKadane) {
        detail::load_width_consts(a.widths, a.nwidths, static_cast<int>(n),
                                  s_wc, tid, nthreads);
    }
    __syncthreads();

    // Harmonics lane + i lanes of the leaf q are this thread's.
    const uint32_t lanes = nthreads / kpb;
    const uint32_t q     = tid / lanes;
    const uint32_t lane  = tid - (q * lanes);
    auto* buf            = reinterpret_cast<float2*>(rows);
    const float scale    = kKadane ? 1.0F / static_cast<float>(n) : 1.0F;
    if (q < nprof && b.valid[q] != 0) {
        ComplexTypeCUDA* __restrict__ out =
            direct || a.indices_tree == nullptr || a.folds_out == nullptr
                ? nullptr
                : a.folds_out + (static_cast<size_t>(p0 + q) * 2 * nf);
        merge_leaf(b, a, q, nf, lane, lanes,
                   [&](uint32_t k, const ComplexTypeCUDA& e,
                       const ComplexTypeCUDA& v) {
                       if (out != nullptr) {
                           out[k]      = e;
                           out[nf + k] = v;
                       }
                       if (k == 0) {
                           if constexpr (kKadane) {
                               sums.e[q] = e.real();
                               sums.v[q] = v.real();
                           }
                           // The means stay out of the transform: v is mostly
                           // mean, and its rounding would reach e.
                           s_mean[2 * q]       = e.real() * scale;
                           s_mean[(2 * q) + 1] = v.real() * scale;
                       }
                       const float keep = k == 0 ? 0.0F : 1.0F;
                       detail::mixed_put(fft, buf + (q * fft.size), k,
                                         {e.real() * keep, e.imag()},
                                         {v.real() * keep, v.imag()});
                   });
    }
    __syncthreads();
    detail::mixed_inverse<kThreads>(fft, buf, rows, pitch, scale, nprof, tid,
                                    s_mean);
    // The scorers read rows of every leaf.
    __syncthreads();

    uint32_t npass = 0;
    if constexpr (kKadane) {
        detail::ep_score_kadane_rows<kRuns>(b, sums, a, rows, rows + pitch,
                                            2 * pitch, kpb, eta_floor, p0,
                                            nprof, tid, npass);
    } else if constexpr (kDouble) {
        const float s = 1.0F / static_cast<float>(n);
        if constexpr (kSerial) {
            if (tid < nprof) {
                if (b.valid[tid] != 0) {
                    float* e_row   = rows + ((tid * 2) * pitch);
                    const auto res = detail::score_ev_double_glrt_serial(
                        e_row, e_row + pitch, s, static_cast<int>(n), s_wc,
                        a.widths, a.nwidths, a.double_c2, eta_floor);
                    if (a.winning_widths != nullptr) {
                        a.winning_widths[p0 + tid] = res.winning_width;
                    }
                    detail::ep_block_record(b, a, tid, p0, res.combined, npass);
                } else {
                    a.filtered_mask[p0 + tid] = 0;
                }
            }
        } else {
            const uint32_t warp_id = tid / kWarpSize;
            const auto lane_id     = static_cast<int>(tid % kWarpSize);
            const uint32_t nwarps  = nthreads / kWarpSize;
            for (uint32_t p = warp_id; p < nprof; p += nwarps) {
                if (b.valid[p] == 0) {
                    if (lane_id == 0) {
                        a.filtered_mask[p0 + p] = 0; // not in rows mode
                    }
                    continue;
                }
                float* e_row   = rows + ((p * 2) * pitch);
                const auto res = detail::score_ev_double_glrt_warp(
                    e_row, e_row + pitch, s, static_cast<int>(n), s_wc,
                    a.widths, a.nwidths, a.double_c2, lane_id, eta_floor);
                if (lane_id == 0) {
                    if (a.winning_widths != nullptr) {
                        a.winning_widths[p0 + p] = res.winning_width;
                    }
                    detail::ep_block_record(b, a, p, p0, res.combined, npass);
                }
            }
        }
    } else if constexpr (kWlse) {
        const float s = 1.0F / static_cast<float>(n);
        if constexpr (kSerial) {
            if (tid < nprof) {
                if (b.valid[tid] != 0) {
                    detail::WlseDeviceAccum acc;
                    float* e_row = rows + ((tid * 2) * pitch);
                    detail::score_ev_serial_sink<NW>(
                        e_row, e_row + pitch, s, static_cast<int>(n), s_wc,
                        a.nwidths,
                        [&acc, priors = a.wlse_priors,
                         tau = a.wlse_tau](uint32_t iw, float snr) {
                            acc.update(iw, snr, __ldg(priors + iw), tau);
                        },
                        eta_floor);
                    if (a.winning_widths != nullptr) {
                        a.winning_widths[p0 + tid] = a.widths[acc.best_iw];
                    }
                    detail::ep_block_record(
                        b, a, tid, p0, acc.prune_score(a.wlse_tau, a.nwidths),
                        acc.report_score(), npass);
                } else {
                    a.filtered_mask[p0 + tid] = 0;
                }
            }
        } else {
            const uint32_t warp_id = tid / kWarpSize;
            const auto lane_id     = static_cast<int>(tid % kWarpSize);
            const uint32_t nwarps  = nthreads / kWarpSize;
            for (uint32_t p = warp_id; p < nprof; p += nwarps) {
                if (b.valid[p] == 0) {
                    if (lane_id == 0) {
                        a.filtered_mask[p0 + p] = 0; // not in rows mode
                    }
                    continue;
                }
                detail::WlseDeviceAccum acc;
                float* e_row = rows + ((p * 2) * pitch);
                detail::score_ev_warp_sink<NW>(
                    e_row, e_row + pitch, s, static_cast<int>(n), s_wc,
                    a.nwidths,
                    [&acc, priors = a.wlse_priors,
                     tau = a.wlse_tau](uint32_t iw, float snr) {
                        acc.update(iw, snr, __ldg(priors + iw), tau);
                    },
                    lane_id, eta_floor);
                if (lane_id == 0) {
                    if (a.winning_widths != nullptr) {
                        a.winning_widths[p0 + p] = a.widths[acc.best_iw];
                    }
                    detail::ep_block_record(
                        b, a, p, p0, acc.prune_score(a.wlse_tau, a.nwidths),
                        acc.report_score(), npass);
                }
            }
        }
    } else if constexpr (kSerial) {
        if (tid < nprof) {
            if (b.valid[tid] != 0) {
                float best       = cuda::std::numeric_limits<float>::lowest();
                uint32_t best_iw = 0;
                const float s    = 1.0F / static_cast<float>(n);
                float* e_row     = rows + ((tid * 2) * pitch);
                detail::score_ev_serial_sink<NW>(
                    e_row, e_row + pitch, s, static_cast<int>(n), s_wc,
                    a.nwidths,
                    [&best, &best_iw](uint32_t iw, float snr) {
                        if (snr > best || (snr == best && iw < best_iw)) {
                            best_iw = iw;
                        }
                        best = fmaxf(best, snr);
                    },
                    eta_floor);
                if (a.winning_widths != nullptr) {
                    a.winning_widths[p0 + tid] = a.widths[best_iw];
                }
                detail::ep_block_record(b, a, tid, p0, best, npass);
            } else {
                a.filtered_mask[p0 + tid] = 0;
            }
        }
    } else {
        const uint32_t warp_id = tid / kWarpSize;
        const auto lane_id     = static_cast<int>(tid % kWarpSize);
        const uint32_t nwarps  = nthreads / kWarpSize;
        const float s          = 1.0F / static_cast<float>(n);
        for (uint32_t p = warp_id; p < nprof; p += nwarps) {
            if (b.valid[p] == 0) {
                if (lane_id == 0) {
                    a.filtered_mask[p0 + p] = 0; // not in rows mode
                }
                continue;
            }
            float best       = cuda::std::numeric_limits<float>::lowest();
            uint32_t best_iw = 0;
            float* e_row     = rows + ((p * 2) * pitch);
            detail::score_ev_warp_sink<NW>(
                e_row, e_row + pitch, s, static_cast<int>(n), s_wc, a.nwidths,
                [&best, &best_iw](uint32_t iw, float snr) {
                    if (snr > best || (snr == best && iw < best_iw)) {
                        best_iw = iw;
                    }
                    best = fmaxf(best, snr);
                },
                lane_id, eta_floor);
            if (lane_id == 0) {
                if (a.winning_widths != nullptr) {
                    a.winning_widths[p0 + p] = a.widths[best_iw];
                }
                detail::ep_block_record(b, a, p, p0, best, npass);
            }
        }
    }
    if (!detail::ep_block_finish(b, a, npass, p0, nprof, tid, nthreads)) {
        return;
    }

    // Direct mode: the survivors' folds. They are merged again (the rows
    // are hot in L2), with the same arithmetic, rather than kept on chip for
    // every profile.
    if (q < nprof && b.flag[q] != 0) {
        ComplexTypeCUDA* __restrict__ out =
            a.tree_folds +
            (static_cast<size_t>(detail::ep_block_slot(b, a, q)) * 2 * nf);
        merge_leaf(b, a, q, nf, lane, lanes,
                   [&](uint32_t k, const ComplexTypeCUDA& e,
                       const ComplexTypeCUDA& v) {
                       out[k]      = e;
                       out[nf + k] = v;
                   });
    }
}

/// Shared memory of a block of @p kpb leaves.
SizeType shared_bytes(const EPFourierScoreArgs& args, uint32_t kpb) {
    return consts_bytes(args.nwidths, args.kadane.nscans != 0) +
           (kpb * args.fft.size * sizeof(float2));
}

/**
 * Leaves per block of a batch that runs @p kernel. The warps of a block score
 * its leaves one after another, so a small batch is spread over the blocks
 * that the device holds at once, kWaves times.
 */
template <class Kernel>
uint32_t leaves_per_block(const Kernel& kernel,
                          const EPFourierScoreArgs& args) {
    constexpr uint32_t kWaves = 2;
    const uint32_t most       = std::min(args.fft.fit, kMaxPB);
    int device                = 0;
    int sms                   = 0;
    int per_sm                = 0;
    cuda_utils::check_cuda_call(cudaGetDevice(&device), "cudaGetDevice failed");
    cuda_utils::check_cuda_call(
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device),
        "cudaDeviceGetAttribute failed");
    const SizeType smem = shared_bytes(args, most);
    cuda_utils::set_kernel_dynamic_smem(kernel, smem); // the query needs it
    cuda_utils::check_cuda_call(
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, kThreads,
                                                      smem),
        "cudaOccupancyMaxActiveBlocksPerMultiprocessor failed");
    const auto blocks =
        kWaves * static_cast<uint32_t>(std::max(per_sm * sms, 1));
    return std::clamp((args.n_leaves + blocks - 1) / blocks,
                      std::min(most, kThreads / kWarpSize), most);
}

template <bool kSerial, uint32_t kRuns, bool kDouble, bool kWlse>
void launch_kernel(const EPFourierScoreArgs& args,
                   uint32_t kpb,
                   cudaStream_t stream) {
    constexpr float kEtaFloor = loki::detection::detail::kGlrtDefaultEtaFloor;
    const auto kernel =
        kernel_ep_shift_add_score_c2c<kSerial, kRuns, kDouble, kWlse>;
    const SizeType smem = shared_bytes(args, kpb);
    cuda_utils::set_kernel_dynamic_smem(kernel, smem);
    kernel<<<(args.n_leaves + kpb - 1) / kpb, kThreads, smem, stream>>>(
        args, kpb, kEtaFloor);
    cuda_utils::check_last_cuda_error(
        "kernel_ep_shift_add_score_c2c launch failed");
}

} // namespace

template <>
bool ep_shift_add_score_supported<ComplexTypeCUDA>(SizeType nbins,
                                                   SizeType nwidths) noexcept {
    return algorithms::detail::ep_cuda_fused_rows(nbins) && nwidths >= 1;
}

namespace {

/// The Kadane kernel whose scans take all threads at @p kpb leaves.
template <uint32_t kRuns>
void launch_kadane(const EPFourierScoreArgs& args,
                   uint32_t kpb,
                   cudaStream_t stream) {
    if (kRuns * kpb * detail::kKadaneScans == kThreads) {
        launch_kernel<false, kRuns, false, false>(args, kpb, stream);
    } else if constexpr (kRuns * detail::kKadaneScans < kThreads) {
        launch_kadane<2 * kRuns>(args, kpb, stream);
    }
}

template <bool kSerial, bool kDouble, bool kWlse>
void launch_boxcar(const EPFourierScoreArgs& args, cudaStream_t stream) {
    const uint32_t kpb =
        kSerial ? std::min(args.fft.fit, kMaxPB)
                : leaves_per_block(
                      kernel_ep_shift_add_score_c2c<false, 0, kDouble, kWlse>,
                      args);
    launch_kernel<kSerial, 0, kDouble, kWlse>(args, kpb, stream);
}

void dispatch(const EPFourierScoreArgs& args, cudaStream_t stream) {
    const bool kadane = args.kadane.nscans != 0;
    error_check::check(ep_shift_add_score_supported<ComplexTypeCUDA>(
                           args.nbins, kadane ? 1 : args.nwidths),
                       "ep_shift_add_score_fourier_cuda: unsupported nbins or "
                       "number of widths");
    error_check::check(args.fft.n == args.nbins && args.fft.table != nullptr,
                       "ep_shift_add_score_fourier_cuda: nbins needs its "
                       "transform (args.fft)");
    if (kadane) {
        error_check::check(args.indices_tree != nullptr,
                           "ep_shift_add_score_fourier_cuda: Kadane has no "
                           "rows mode");
        // All threads scan, so the leaves are a power of two.
        const uint32_t kpb = std::min(
            std::bit_ceil(leaves_per_block(
                kernel_ep_shift_add_score_c2c<false, 1, false, false>, args)),
            std::bit_floor(std::min(args.fft.fit, kMaxPB)));
        launch_kadane<1>(args, kpb, stream);
        return;
    }
    const bool two =
        args.score_mode == loki::detection::ScoreMode::kDoubleBoxcarGlrt;
    const bool wlse =
        loki::detection::detail::wlse_prunes(args.score_mode, args.wlse_tau) &&
        args.wlse_priors != nullptr;
    const auto launch = [&]<bool kSerial>() {
        if (two) {
            launch_boxcar<kSerial, true, false>(args, stream);
        } else if (wlse) {
            launch_boxcar<kSerial, false, true>(args, stream);
        } else {
            launch_boxcar<kSerial, false, false>(args, stream);
        }
    };
    // Same regime choice as snr_boxcar_3d_max_cuda_d.
    constexpr uint32_t kThreadRegimeMinProfiles = 1U << 16U;
    if (args.nbins <= 64 && args.n_leaves >= kThreadRegimeMinProfiles) {
        launch.template operator()<true>();
    } else {
        launch.template operator()<false>();
    }
}

} // namespace

template <>
SizeType ep_shift_add_score_tile_words<ComplexTypeCUDA>(SizeType /*nbins*/,
                                                        SizeType n_leaves,
                                                        bool /*kadane*/) {
    return n_leaves + 1; // a block takes one leaf or more
}

void ep_score_rows_fourier_cuda(const ComplexTypeCUDA* folds,
                                SizeType n_rows,
                                SizeType nbins,
                                const uint32_t* widths,
                                SizeType nwidths,
                                float* scores,
                                const detail::MixedFFT& fft,
                                cudaStream_t stream,
                                uint32_t* winning_widths,
                                detection::ScoreMode score_mode,
                                float double_c2,
                                const float* wlse_priors,
                                float wlse_tau) {
    if (n_rows == 0) {
        return;
    }
    error_check::check_less_equal(n_rows, SizeType{UINT32_MAX},
                                  "ep_score_rows_fourier_cuda: too many rows");
    EPFourierScoreArgs args{};
    args.folds_tree     = folds;
    args.scores         = scores;
    args.winning_widths = winning_widths;
    args.widths         = widths;
    args.nwidths        = static_cast<uint32_t>(nwidths);
    args.threshold      = cuda::std::numeric_limits<float>::lowest();
    args.n_leaves       = static_cast<uint32_t>(n_rows);
    args.nbins          = static_cast<uint32_t>(nbins);
    args.fft            = fft;
    args.score_mode     = score_mode;
    args.double_c2      = double_c2;
    args.wlse_priors    = wlse_priors;
    args.wlse_tau       = wlse_tau;
    dispatch(args, stream);
}

template <>
void ep_shift_add_score_cuda<ComplexTypeCUDA>(const EPFourierScoreArgs& args,
                                              cudaStream_t stream) {
    if (args.n_leaves == 0) {
        return;
    }
    dispatch(args, stream);
}

} // namespace loki::core
