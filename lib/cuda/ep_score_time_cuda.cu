#include <algorithm>
#include <bit>
#include <cstdint>

#include <cuda/std/limits>
#include <cuda_runtime.h>

#include "lib/algorithms/ep_memory.hpp"
#include "lib/cuda/cuda_utils.cuh"
#include "lib/cuda/ep_score_cuda.cuh"
#include "lib/cuda/ep_score_device.cuh"
#include "lib/cuda/ffa_score_device.cuh"
#include "lib/detail/error_check.hpp"
#include "lib/detection/canonical_widths.hpp"
#include "lib/detection/glrt_constants.hpp"

namespace loki::core {

namespace {

using detail::EPBlock;
using detail::kWarpSize;
using detail::WidthConstsView;

constexpr uint32_t kThreads = 128;
// The thread scorer takes one leaf per thread of the first warp.
constexpr uint32_t kSerialProfiles = 32;
// Warp scorer: e and v rows of at most this many bytes per block, as the
// Fourier kernels' row budget, and at most kMaxWarpProfiles leaves.
constexpr uint32_t kMaxRowBytes      = 12U * 1024U;
constexpr uint32_t kMaxWarpProfiles  = 16;
constexpr uint32_t kMaxBlockProfiles = 32;
// The largest rows the warp scorer keeps on chip (one leaf per block):
// e and v of kEPCudaFusedMaxNbinsTime bins, 40 KiB.
static_assert(2 * (algorithms::detail::kEPCudaFusedMaxNbinsTime | 1U) *
                  sizeof(float) <=
              40U * 1024U);

// Same regime choice as score_and_filter_max_cuda_d.
bool serial_regime(SizeType nbins, SizeType n_leaves) {
    return nbins <= 64 && n_leaves >= (SizeType{1} << 16U);
}

// Kadane: a power of two, and up to 64 bins kMaxBlockProfiles (one lane per
// scan).
uint32_t profiles_per_block(SizeType nbins, bool serial, bool kadane) {
    if (serial) {
        return kSerialProfiles;
    }
    if (kadane && nbins <= 64) {
        return kMaxBlockProfiles;
    }
    const SizeType fit = kMaxRowBytes / (2 * ((nbins | 1U)) * sizeof(float));
    const auto kpb =
        static_cast<uint32_t>(std::clamp<SizeType>(fit, 1, kMaxWarpProfiles));
    return kadane ? std::bit_floor(kpb) : kpb;
}

// Shift of a leaf in whole bins, as kernel_shift_add_linear rounds it.
__device__ __forceinline__ uint32_t whole_shift(float phase_shift,
                                                uint32_t nbins) {
    uint32_t shift = __float2uint_rz(phase_shift + 0.5F);
    return shift == nbins ? 0U : shift;
}

// Sums of the rows of every leaf, in an order that does not depend on timing:
// the threads of scan slot s take the bins j = s mod kKadaneScans, a run each.
template <uint32_t kRuns, uint32_t kMaxPB>
__device__ __forceinline__ void
kadane_row_sums(const float* e_rows,
                const float* v_rows,
                uint32_t pitch,
                uint32_t n,
                uint32_t kpb,
                uint32_t nprof,
                uint32_t tid,
                detail::EPKadaneSums<kMaxPB>& sums) {
    constexpr uint32_t kSlots = detail::kKadaneScans;
    __shared__ float part[kSlots][kMaxPB][2];
    const uint32_t group = tid / kRuns;
    const uint32_t p     = group % kpb;
    const uint32_t slot  = group / kpb;
    const uint32_t bins  = p < nprof ? n : 0U;
    float e              = 0.0F;
    float v              = 0.0F;
    for (uint32_t j = slot + (kSlots * (tid % kRuns)); j < bins;
         j += kSlots * kRuns) {
        e += e_rows[(p * pitch) + j];
        v += v_rows[(p * pitch) + j];
    }
#pragma unroll
    for (uint32_t o = 1; o < kRuns; o <<= 1U) {
        e += __shfl_xor_sync(0xFFFFFFFF, e, o);
        v += __shfl_xor_sync(0xFFFFFFFF, v, o);
    }
    if (tid % kRuns == 0) {
        part[slot][p][0] = e;
        part[slot][p][1] = v;
    }
    __syncthreads();
    if (tid < nprof) {
        const auto& t = part;
        sums.e[tid] =
            (t[0][tid][0] + t[1][tid][0]) + (t[2][tid][0] + t[3][tid][0]);
        sums.v[tid] =
            (t[0][tid][1] + t[1][tid][1]) + (t[2][tid][1] + t[3][tid][1]);
    }
}

/**
 * One pruning batch, fused, time domain: each block takes kpb leaves. The
 * threads form each leaf's e and v (tree + FFA rotated by the whole-bin
 * shift, kernel_shift_add_linear's arithmetic) into shared-memory rows, and
 * score them with the thread or warp scorer of score_and_filter_max_cuda_d,
 * or (kRuns > 0) with the Kadane scorer, kRuns lanes per scan.
 */
template <bool kSerial,
          uint32_t kRuns,
          uint32_t NW,
          bool kDouble = false,
          bool kWlse   = false>
__global__ __launch_bounds__(kThreads) void kernel_ep_shift_add_score_time(
    EPTimeScoreArgs a, uint32_t kpb, float eta_floor) {
    constexpr bool kKadane = kRuns != 0;
    extern __shared__ __align__(16) unsigned char smem_raw[]; // NOLINT
    __shared__ EPBlock<kMaxBlockProfiles, kWlse> b;
    __shared__ detail::EPKadaneSums<kKadane ? kMaxBlockProfiles : 1U> sums;
    auto* rows = reinterpret_cast<float*>(smem_raw);
    // Width constants (any count) after the rows.
    const uint32_t row_floats             = kpb * 2U * (a.nbins | 1U);
    [[maybe_unused]] WidthConstsView s_wc = detail::width_consts_at(
        reinterpret_cast<unsigned char*>(rows + row_floats), a.nwidths);

    const uint32_t n        = a.nbins;
    const uint32_t stride   = 2 * n;
    const uint32_t pitch    = n | 1U;
    const uint32_t tid      = threadIdx.x;
    const uint32_t nthreads = blockDim.x;
    const bool direct       = a.tree_folds != nullptr;
    uint32_t p0;
    uint32_t nprof;
    detail::ep_block_begin(b, a, kpb, tid, nthreads, p0, nprof);
    if constexpr (!kKadane) {
        detail::load_width_consts(a.widths, a.nwidths, static_cast<int>(n),
                                  s_wc, tid, nthreads);
    }
    __syncthreads();

    // e_j = tree_e[j] + ffa_e[(j - shift) mod n], and v likewise (rows mode in
    // WLSE: direct copy of tree_e/tree_v without an FFA term).
    const auto merge = [&](uint32_t q, uint32_t j, float& e, float& v) {
        const float* __restrict__ tree =
            a.folds_tree + (static_cast<size_t>(b.tree[q]) * stride);
        if constexpr (kWlse) {
            if (a.indices_tree == nullptr) {
                e = tree[j];
                v = tree[n + j];
                return;
            }
        }
        const uint32_t shift   = whole_shift(b.shift[q], n);
        const uint32_t idx_add = (j < shift) ? (j + n - shift) : (j - shift);
        const float* __restrict__ ffa =
            a.folds_ffa + (static_cast<size_t>(b.ffa[q]) * stride);
        e = tree[j] + ffa[idx_add];
        v = tree[n + j] + ffa[n + idx_add];
    };
    for (uint32_t idx = tid; idx < nprof * n; idx += nthreads) {
        const uint32_t q = idx / n;
        const uint32_t j = idx - (q * n);
        if (b.valid[q] == 0) {
            continue;
        }
        float e;
        float v;
        merge(q, j, e, v);
        if constexpr (kKadane) {
            // Every e row, then every v row, as in the Fourier kernel.
            rows[(q * pitch) + j]         = e;
            rows[((kpb + q) * pitch) + j] = v;
        } else {
            rows[(((q * 2) + 0) * pitch) + j] = e;
            rows[(((q * 2) + 1) * pitch) + j] = v;
        }
        if (!direct && a.folds_out != nullptr) {
            float* __restrict__ out =
                a.folds_out + (static_cast<size_t>(p0 + q) * stride);
            out[j]     = e;
            out[n + j] = v;
        }
    }
    __syncthreads();

    uint32_t npass = 0;
    if constexpr (kKadane) {
        const float* v_rows = rows + (kpb * pitch);
        kadane_row_sums<kRuns>(rows, v_rows, pitch, n, kpb, nprof, tid, sums);
        detail::ep_score_kadane_rows<kRuns>(b, sums, a, rows, v_rows, pitch,
                                            kpb, eta_floor, p0, nprof, tid,
                                            npass);
    } else if constexpr (kDouble) {
        if constexpr (kSerial) {
            if (tid < nprof) {
                if (b.valid[tid] != 0) {
                    float* e_row   = rows + ((tid * 2) * pitch);
                    const auto res = detail::score_ev_double_glrt_serial(
                        e_row, e_row + pitch, 1.0F, static_cast<int>(n), s_wc,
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
                        a.filtered_mask[p0 + p] = 0;
                    }
                    continue;
                }
                float* e_row   = rows + ((p * 2) * pitch);
                const auto res = detail::score_ev_double_glrt_warp(
                    e_row, e_row + pitch, 1.0F, static_cast<int>(n), s_wc,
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
        if constexpr (kSerial) {
            if (tid < nprof) {
                if (b.valid[tid] != 0) {
                    detail::WlseDeviceAccum acc;
                    float* e_row = rows + ((tid * 2) * pitch);
                    detail::score_ev_serial_sink<NW>(
                        e_row, e_row + pitch, 1.0F, static_cast<int>(n), s_wc,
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
                        a.filtered_mask[p0 + p] = 0;
                    }
                    continue;
                }
                detail::WlseDeviceAccum acc;
                float* e_row = rows + ((p * 2) * pitch);
                detail::score_ev_warp_sink<NW>(
                    e_row, e_row + pitch, 1.0F, static_cast<int>(n), s_wc,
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
                float* e_row     = rows + ((tid * 2) * pitch);
                detail::score_ev_serial_sink<NW>(
                    e_row, e_row + pitch, 1.0F, static_cast<int>(n), s_wc,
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
        for (uint32_t p = warp_id; p < nprof; p += nwarps) {
            if (b.valid[p] == 0) {
                if (lane_id == 0) {
                    a.filtered_mask[p0 + p] = 0;
                }
                continue;
            }
            float best       = cuda::std::numeric_limits<float>::lowest();
            uint32_t best_iw = 0;
            float* e_row     = rows + ((p * 2) * pitch);
            detail::score_ev_warp_sink<NW>(
                e_row, e_row + pitch, 1.0F, static_cast<int>(n), s_wc,
                a.nwidths,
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
    // Direct mode: the survivors' folds, merged again from the L2-resident
    // rows with the same arithmetic.
    for (uint32_t idx = tid; idx < nprof * n; idx += nthreads) {
        const uint32_t q = idx / n;
        const uint32_t j = idx - (q * n);
        if (b.flag[q] == 0) {
            continue;
        }
        float e;
        float v;
        merge(q, j, e, v);
        float* __restrict__ out =
            a.tree_folds +
            (static_cast<size_t>(detail::ep_block_slot(b, a, q)) * stride);
        out[j]     = e;
        out[n + j] = v;
    }
}

template <bool kSerial,
          uint32_t kRuns,
          uint32_t NW,
          bool kDouble = false,
          bool kWlse   = false>
void launch_cfg(const EPTimeScoreArgs& args,
                float eta_floor,
                cudaStream_t stream) {
    constexpr bool kKadane = kRuns != 0;
    const uint32_t kpb     = profiles_per_block(args.nbins, kSerial, kKadane);
    const SizeType smem =
        (static_cast<SizeType>(kpb) * 2U * (args.nbins | 1U) * sizeof(float)) +
        (kKadane ? SizeType{0}
                 : SizeType{detail::width_consts_bytes(args.nwidths)});
    const auto kernel =
        kernel_ep_shift_add_score_time<kSerial, kRuns, NW, kDouble, kWlse>;
    cuda_utils::set_kernel_dynamic_smem(kernel, smem);
    const SizeType nblocks =
        (static_cast<SizeType>(args.n_leaves) + kpb - 1) / kpb;
    const dim3 grid(static_cast<uint32_t>(nblocks));
    kernel<<<grid, kThreads, smem, stream>>>(args, kpb, eta_floor);
    cuda_utils::check_last_cuda_error(
        "kernel_ep_shift_add_score_time launch failed");
}

template <bool kSerial>
void launch_regime(const EPTimeScoreArgs& args, cudaStream_t stream) {
    constexpr float kEtaFloor = loki::detection::detail::kGlrtDefaultEtaFloor;
    if (args.score_mode == loki::detection::ScoreMode::kDoubleBoxcarGlrt) {
        launch_cfg<kSerial, 0, detail::kEPWidthGroup, true, false>(
            args, kEtaFloor, stream);
        return;
    }
    if (loki::detection::detail::wlse_prunes(args.score_mode, args.wlse_tau) &&
        args.wlse_priors != nullptr) {
        launch_cfg<kSerial, 0, detail::kEPWidthGroup, false, true>(
            args, kEtaFloor, stream);
        return;
    }
    launch_cfg<kSerial, 0, detail::kEPWidthGroup, false, false>(args, kEtaFloor,
                                                                stream);
}

// All threads of the block scan: kRuns lanes per scan and leaf.
template <uint32_t kRuns>
void launch_kadane(const EPTimeScoreArgs& args, cudaStream_t stream) {
    if (kRuns * detail::kKadaneScans *
            profiles_per_block(args.nbins, false, true) ==
        kThreads) {
        launch_cfg<false, kRuns, detail::kEPWidthGroup>(
            args, loki::detection::detail::kGlrtDefaultEtaFloor, stream);
        return;
    }
    if constexpr (kRuns < kWarpSize) {
        launch_kadane<2 * kRuns>(args, stream);
    }
}

} // namespace

template <>
bool ep_shift_add_score_supported<float>(SizeType nbins,
                                         SizeType nwidths) noexcept {
    return nbins >= 2 &&
           nbins <= algorithms::detail::kEPCudaFusedMaxNbinsTime &&
           nwidths >= 1;
}

template <>
SizeType ep_shift_add_score_tile_words<float>(SizeType nbins,
                                              SizeType n_leaves,
                                              bool kadane) {
    const SizeType kpb =
        kadane
            ? profiles_per_block(nbins, false, true)
            : profiles_per_block(nbins, serial_regime(nbins, n_leaves), false);
    return ((n_leaves + kpb - 1) / kpb) + 1;
}

template <>
void ep_shift_add_score_cuda<float>(const EPTimeScoreArgs& args,
                                    cudaStream_t stream) {
    if (args.n_leaves == 0) {
        return;
    }
    const bool kadane = args.kadane.nscans != 0;
    error_check::check(
        ep_shift_add_score_supported<float>(args.nbins,
                                            kadane ? 1 : args.nwidths),
        "ep_shift_add_score_cuda: unsupported nbins or number of widths");
    if (kadane) {
        error_check::check(args.indices_tree != nullptr,
                           "ep_shift_add_score_cuda: Kadane has no rows mode");
        launch_kadane<1>(args, stream);
        return;
    }
    if (serial_regime(args.nbins, args.n_leaves)) {
        launch_regime<true>(args, stream);
    } else {
        launch_regime<false>(args, stream);
    }
}

void ep_score_rows_time_cuda(const float* folds,
                             SizeType n_rows,
                             SizeType nbins,
                             const uint32_t* widths,
                             SizeType nwidths,
                             float* scores,
                             cudaStream_t stream,
                             detection::ScoreMode score_mode,
                             float double_c2,
                             const float* wlse_priors,
                             float wlse_tau) {
    if (n_rows == 0) {
        return;
    }
    error_check::check_less_equal(n_rows, SizeType{UINT32_MAX},
                                  "ep_score_rows_time_cuda: too many rows");
    error_check::check(
        detection::is_wlse_score_mode(score_mode) && wlse_priors != nullptr &&
            wlse_tau > 0.0F,
        "ep_score_rows_time_cuda: requires WLSE score mode with priors and "
        "positive tau");
    EPTimeScoreArgs args{};
    args.folds_tree  = folds;
    args.scores      = scores;
    args.widths      = widths;
    args.nwidths     = static_cast<uint32_t>(nwidths);
    args.threshold   = cuda::std::numeric_limits<float>::lowest();
    args.n_leaves    = static_cast<uint32_t>(n_rows);
    args.nbins       = static_cast<uint32_t>(nbins);
    args.score_mode  = score_mode;
    args.double_c2   = double_c2;
    args.wlse_priors = wlse_priors;
    args.wlse_tau    = wlse_tau;
    ep_shift_add_score_cuda<float>(args, stream);
}

} // namespace loki::core
