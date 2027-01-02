#pragma once

/**
 * @file ep_score_device.cuh
 * @brief Block-level pieces shared by the fused EP kernels
 * (ep_score_fourier_cuda.cu, ep_score_time_cuda.cu): the leaves of a block,
 * the per-leaf results and batch statistics, and the direct write of the
 * survivors into the world tree in leaf order. CUDA only.
 */

#include <cstdint>

#include <cuda_runtime.h>

#include "lib/cuda/ep_score_cuda.cuh"
#include "lib/cuda/ffa_score_device.cuh"
#include "lib/cuda/kadane_glrt_device.cuh"
#include "lib/detection/glrt_constants.hpp"

namespace loki::core::detail {

// Ordered compaction across blocks (decoupled look-back): tile t publishes
// its pass count, then its inclusive prefix once its predecessors' are
// known. Tiles are taken in ticket order, so every predecessor is running.
// One warp looks back over 32 predecessors per step.
constexpr unsigned long long kTileAggregate = 1ULL << 32U;
constexpr unsigned long long kTileInclusive = 2ULL << 32U;

// Called by a whole warp; returns the exclusive prefix on every lane.
__device__ inline uint32_t tile_exclusive_prefix(unsigned long long* state,
                                                 uint32_t tile,
                                                 uint32_t aggregate,
                                                 uint32_t lane) {
    constexpr unsigned int kFullMask = 0xFFFFFFFF;
    if (tile == 0) {
        if (lane == 0) {
            atomicExch(state, kTileInclusive | aggregate);
        }
        return 0;
    }
    if (lane == 0) {
        atomicExch(state + tile, kTileAggregate | aggregate);
    }
    uint32_t exclusive = 0;
    // Window of predecessors [base - 31, base], lane l reads base - l.
    auto base = static_cast<int64_t>(tile) - 1;
    while (true) {
        const int64_t j      = base - static_cast<int64_t>(lane);
        unsigned long long v = kTileInclusive; // before tile 0: prefix 0
        if (j >= 0) {
            do {
                v = *reinterpret_cast<volatile unsigned long long*>(state + j);
            } while ((v >> 32U) == 0);
        }
        // The nearest inclusive predecessor closes the window.
        const unsigned int inc = __ballot_sync(kFullMask, v >= kTileInclusive);
        const int stop = inc == 0 ? 32 : __ffs(static_cast<int>(inc)) - 1;
        uint32_t part  = (static_cast<int>(lane) <= stop && j >= 0)
                             ? static_cast<uint32_t>(v)
                             : 0U;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            part += __shfl_xor_sync(kFullMask, part, off);
        }
        exclusive += part;
        if (inc != 0) {
            break;
        }
        base -= 32;
    }
    if (lane == 0) {
        atomicExch(state + tile, kTileInclusive | (exclusive + aggregate));
    }
    return exclusive;
}

/// Boxcar widths scored per register group by the time-domain EP kernel (more
/// widths are scored in further groups, the maximum being order-free). 8 was
/// the fastest of 4, 8, 16 and 32 at every nbins: wider groups cost registers
/// and slow the whole kernel (32 widths took up to 2x the time of groups
/// of 8).
inline constexpr uint32_t kEPWidthGroup = 8;

/// Streaming 2-register WLSE accumulator for fused CUDA EP kernels.
struct WlseDeviceAccum {
    bool has_valid{false};
    bool all_zero{true};
    float m_max{0.0F};
    float lse_acc{0.0F};
    uint32_t best_iw{0U};

    __device__ __forceinline__ void
    update(uint32_t iw, float snr, float prior, float tau) {
        if ((__float_as_uint(snr) & 0x7F800000U) == 0x7F800000U) {
            snr = 0.0F;
        }
        all_zero = all_zero && (snr == 0.0F);
        if (!has_valid) {
            m_max     = snr;
            lse_acc   = prior;
            best_iw   = iw;
            has_valid = true;
        } else if (snr > m_max) {
            lse_acc = fmaf(lse_acc, expf(tau * (m_max - snr)), prior);
            m_max   = snr;
            best_iw = iw;
        } else {
            if (snr == m_max && iw < best_iw) {
                best_iw = iw;
            }
            lse_acc = fmaf(prior, expf(tau * (snr - m_max)), lse_acc);
        }
    }

    [[nodiscard]] __device__ __forceinline__ float
    prune_score(float tau, uint32_t nwidths) const {
        if (!has_valid || all_zero) {
            return 0.0F;
        }
        if (nwidths <= 1U) {
            return m_max;
        }
        const float safe_acc = fmaxf(lse_acc, 1.17549435e-38F);
        return m_max + (logf(safe_acc) / tau);
    }

    [[nodiscard]] __device__ __forceinline__ float report_score() const {
        return (has_valid && !all_zero) ? m_max : 0.0F;
    }
};

/// Shared-memory state of a block of at most kMaxPB leaves.
template <uint32_t kMaxPB, bool kTrackReport = false> struct EPBlock {
    uint32_t tree[kMaxPB]; // physical parent row
    uint32_t ffa[kMaxPB];  // FFA row
    float shift[kMaxPB];   // phase shift (bins)
    uint8_t valid[kMaxPB]; // validation mask
    uint8_t flag[kMaxPB];  // passes the threshold
    uint32_t rank[kMaxPB]; // rank among the block's survivors
    float best[kMaxPB];    // pruning score (S_wlse in WLSE mode, M_max else)
    uint32_t pass;         // survivors in the block
    uint32_t key_max;      // ep_score_key of the max pruning score
    uint32_t key_min_inv;  // ~ep_score_key of the min pruning score
    uint32_t tile;         // the block's tile (ticket order when direct)
    uint32_t base;         // survivors in the tiles before it
};

template <uint32_t kMaxPB> struct EPBlock<kMaxPB, true> {
    uint32_t tree[kMaxPB];
    uint32_t ffa[kMaxPB];
    float shift[kMaxPB];
    uint8_t valid[kMaxPB];
    uint8_t flag[kMaxPB];
    uint32_t rank[kMaxPB];
    float best[kMaxPB];
    float report[kMaxPB];
    uint32_t pass;
    uint32_t key_max;
    uint32_t key_min_inv;
    uint32_t key_report_max;
    uint32_t tile;
    uint32_t base;
};

/// Takes the block's tile and loads its first leaf p0 and nprof leaves.
template <uint32_t kMaxPB, bool kTrackReport, class FoldT>
__device__ __forceinline__ void ep_block_begin(EPBlock<kMaxPB, kTrackReport>& b,
                                               const EPScoreArgs<FoldT>& a,
                                               uint32_t kpb,
                                               uint32_t tid,
                                               uint32_t nthreads,
                                               uint32_t& p0,
                                               uint32_t& nprof) {
    if (tid == 0) {
        b.tile = a.tree_folds != nullptr ? static_cast<uint32_t>(atomicAdd(
                                               a.tile_state + gridDim.x, 1ULL))
                                         : blockIdx.x;
        b.pass = 0;
        b.key_max     = 0;
        b.key_min_inv = 0;
        if constexpr (kTrackReport) {
            b.key_report_max = 0;
        }
    }
    __syncthreads();
    p0    = b.tile * kpb;
    nprof = min(kpb, a.n_leaves - p0);
    for (uint32_t i = tid; i < nprof; i += nthreads) {
        const uint32_t leaf = p0 + i;
        b.flag[i]           = 0;
        if (a.indices_tree == nullptr) { // rows mode
            b.tree[i]  = leaf;
            b.ffa[i]   = 0;
            b.shift[i] = 0.0F;
            b.valid[i] = 1;
            continue;
        }
        uint32_t tree_idx = a.indices_tree[leaf] + a.physical_start_idx;
        if (tree_idx >= a.capacity) {
            tree_idx -= a.capacity;
        }
        b.tree[i]  = tree_idx;
        b.ffa[i]   = a.indices_ffa[leaf];
        b.shift[i] = a.phase_shift[leaf];
        b.valid[i] = a.validation_mask[leaf];
    }
}

/// Records the max S/N @p best of valid leaf q (one thread).
template <uint32_t kMaxPB, class FoldT>
__device__ __forceinline__ void ep_block_record(EPBlock<kMaxPB, false>& b,
                                                const EPScoreArgs<FoldT>& a,
                                                uint32_t q,
                                                uint32_t p0,
                                                float best,
                                                uint32_t& npass) {
    const bool pass  = best >= a.threshold;
    a.scores[p0 + q] = best;
    if (a.filtered_mask != nullptr) {
        a.filtered_mask[p0 + q] = static_cast<uint8_t>(pass);
    }
    b.flag[q] = static_cast<uint8_t>(pass);
    b.best[q] = best;
    npass += pass ? 1U : 0U;
    const uint32_t key = ep_score_key(__float_as_uint(best));
    atomicMax(&b.key_max, key);
    atomicMax(&b.key_min_inv, ~key);
}

/// WLSE overload: compares @p prune_score against threshold, stores
/// @p prune_score in a.scores / b.best, and optionally writes raw @p
/// report_score (M_max) for harvest gating and recording.
template <uint32_t kMaxPB, class FoldT>
__device__ __forceinline__ void ep_block_record(EPBlock<kMaxPB, true>& b,
                                                const EPScoreArgs<FoldT>& a,
                                                uint32_t q,
                                                uint32_t p0,
                                                float prune_score,
                                                float report_score,
                                                uint32_t& npass) {
    const bool pass  = prune_score >= a.threshold;
    a.scores[p0 + q] = prune_score;
    if (a.report_scores != nullptr && a.tree_folds == nullptr) {
        a.report_scores[p0 + q] = report_score;
    }
    if (a.filtered_mask != nullptr) {
        a.filtered_mask[p0 + q] = static_cast<uint8_t>(pass);
    }
    b.flag[q]   = static_cast<uint8_t>(pass);
    b.best[q]   = prune_score;
    b.report[q] = report_score;
    npass += pass ? 1U : 0U;
    const uint32_t key = ep_score_key(__float_as_uint(prune_score));
    atomicMax(&b.key_max, key);
    atomicMax(&b.key_min_inv, ~key);
    if (a.report_max_key != nullptr) {
        const uint32_t rkey = ep_score_key(__float_as_uint(report_score));
        atomicMax(&b.key_report_max, rkey);
    }
}

/// Scans of a leaf that run side by side. All threads of a block work:
/// kKadaneScans * runs * leaves, with 1 to 32 lanes (runs) per scan.
inline constexpr uint32_t kKadaneScans = 4;

/// Sums of the rows of a block's leaves, and their scores as bits (>= 0).
template <uint32_t kMaxPB> struct EPKadaneSums {
    float e[kMaxPB];
    float v[kMaxPB];
    int score[kMaxPB];
};

/**
 * The Kadane score (kadane_glrt_device.cuh) of the block's leaves from their
 * rows and sums. Valid leaves are recorded, invalid ones masked out. Called
 * by all kKadaneScans * kRuns * @p kpb threads, after a barrier.
 */
template <uint32_t kRuns, uint32_t kMaxPB, class FoldT>
__device__ __forceinline__ void
ep_score_kadane_rows(EPBlock<kMaxPB>& b,
                     EPKadaneSums<kMaxPB>& sums,
                     const EPScoreArgs<FoldT>& a,
                     const float* e_rows,
                     const float* v_rows,
                     uint32_t pitch,
                     uint32_t kpb,
                     float eta_floor,
                     uint32_t p0,
                     uint32_t nprof,
                     uint32_t tid,
                     uint32_t& npass) {
    namespace kd = loki::detection::detail;
    if (tid < nprof) {
        sums.score[tid] = 0;
    }
    __syncthreads();
    const auto n         = static_cast<int>(a.nbins);
    const uint32_t group = tid / kRuns;
    const uint32_t p     = group % kpb;
    const bool valid =
        p < nprof && b.valid[p] != 0 && sums.v[p] > kd::kGlrtEpsAbs32;
    const uint32_t row = valid ? p * pitch : 0U;
    const auto prof    = kd::kadane_profile(
        valid ? sums.e[p] : 0.0F, valid ? sums.v[p] : 1.0F, n, eta_floor);
    for (uint32_t first = 0; first < a.kadane.nscans; first += kKadaneScans) {
        const uint32_t is = first + (group / kpb);
        const bool on     = valid && is < a.kadane.nscans;
        const auto& scan  = a.kadane.scans[on ? is : 0U];
        const float beta =
            kd::kadane_beta(prof, scan, sqrtf(static_cast<float>(n)));
        kd::KadaneWindow win;
        if constexpr (kRuns == 1) {
            if (on) {
                win = kd::kadane_scan(e_rows + row, v_rows + row, n, scan, prof,
                                      beta);
            }
        } else {
            win = kd::kadane_scan_runs<kRuns>(e_rows + row, v_rows + row, n,
                                              scan, prof, beta, tid % kRuns,
                                              tid % kWarpSize, on);
        }
        if (on && tid % kRuns == 0) {
            // As a signed integer, -0.0 loses against the empty score.
            const float z = kd::kadane_window_snr(prof, win, beta);
            atomicMax(&sums.score[p], __float_as_int(fmaxf(z, 0.0F)));
        }
    }
    __syncthreads();
    if (tid < nprof) {
        if (b.valid[tid] != 0) {
            ep_block_record(b, a, tid, p0, __int_as_float(sums.score[tid]),
                            npass);
        } else {
            a.filtered_mask[p0 + tid] = 0;
        }
    }
}

/**
 * After every leaf is recorded: adds the block's statistics. In direct mode
 * it then ranks the survivors (decoupled look-back) and writes their leaves
 * and scores into the tree; returns true, and the caller writes their folds
 * at ep_block_slot(). Called by every thread.
 */
template <uint32_t kMaxPB, bool kTrackReport, class FoldT>
__device__ __forceinline__ bool
ep_block_finish(EPBlock<kMaxPB, kTrackReport>& b,
                const EPScoreArgs<FoldT>& a,
                uint32_t npass,
                uint32_t p0,
                uint32_t nprof,
                uint32_t tid,
                uint32_t nthreads) {
    if (npass != 0) {
        atomicAdd(&b.pass, npass);
    }
    __syncthreads();
    if (tid == 0 && b.key_max != 0 && a.stats != nullptr) {
        if (b.pass != 0) {
            atomicAdd(a.stats, b.pass);
        }
        atomicMax(a.stats + 1, b.key_max);
        atomicMax(a.stats + 2, b.key_min_inv);
        uint32_t nvalid = 0;
        for (uint32_t i = 0; i < nprof; ++i) {
            nvalid += static_cast<uint32_t>(b.valid[i] != 0);
        }
        atomicAdd(a.stats + 3, nvalid);
        if constexpr (kTrackReport) {
            if (b.key_report_max != 0 && a.report_max_key != nullptr) {
                atomicMax(a.report_max_key, b.key_report_max);
            }
        }
    }
    if (a.tree_folds == nullptr) {
        return false;
    }
    if (tid < kWarpSize) {
        uint32_t rank = 0;
        if (tid == 0) {
            for (uint32_t i = 0; i < nprof; ++i) {
                b.rank[i] = rank;
                rank += b.flag[i];
            }
        }
        rank = __shfl_sync(0xFFFFFFFF, rank, 0);
        const uint32_t base =
            tile_exclusive_prefix(a.tile_state, b.tile, rank, tid);
        if (tid == 0) {
            b.base = base;
        }
    }
    __syncthreads();
    for (uint32_t i = tid; i < nprof; i += nthreads) {
        if (b.flag[i] != 0) {
            const uint32_t comp_idx = b.base + b.rank[i];
            uint32_t slot           = a.tree_write_head + comp_idx;
            if (slot >= a.capacity) {
                slot -= a.capacity;
            }
            const double* __restrict__ src =
                a.leaves_batch +
                (static_cast<size_t>(p0 + i) * a.leaves_stride);
            double* __restrict__ dst =
                a.tree_leaves + (static_cast<size_t>(slot) * a.leaves_stride);
            for (uint32_t j = 0; j < a.leaves_stride; ++j) {
                dst[j] = src[j];
            }
            a.tree_scores[slot] = b.best[i];
            if constexpr (kTrackReport) {
                if (a.report_scores != nullptr) {
                    a.report_scores[comp_idx] = b.report[i];
                }
            }
        }
    }
    return true;
}

/// Tree slot of survivor q after ep_block_finish.
template <uint32_t kMaxPB, bool kTrackReport, class FoldT>
__device__ __forceinline__ uint32_t
ep_block_slot(const EPBlock<kMaxPB, kTrackReport>& b,
              const EPScoreArgs<FoldT>& a,
              uint32_t q) {
    uint32_t slot = a.tree_write_head + b.base + b.rank[q];
    if (slot >= a.capacity) {
        slot -= a.capacity;
    }
    return slot;
}

} // namespace loki::core::detail
