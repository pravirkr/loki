#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <source_location>

#include <cuda/std/cmath>
#include <cuda/std/span>
#include <cuda/std/utility>
#include <cuda_runtime.h>
#include <fmt/format.h>

#include "loki/common/types.hpp"

#include "lib/detail/error_check.hpp"
#include "lib/detail/utils.hpp"

namespace loki::utils {

/// Bits of the per-batch flag word (CUBScratchArena::d_reduce_out) that the
/// analyze kernels raise: a parameter whose child count passed branch_max,
/// and, in the circular basis, a crackle shift that needs hole expansion.
inline constexpr uint32_t kBranchFlagCrackle  = 1U;
inline constexpr uint32_t kBranchFlagOverflow = 2U;

/// Slots the branch outputs hold, in leaves: the smallest of the leaves,
/// origins and validation-mask views.
[[nodiscard]] inline SizeType
branch_capacity(cuda::std::span<const double> leaves_branch,
                cuda::std::span<const uint32_t> leaves_origins,
                cuda::std::span<const uint8_t> validation_mask,
                SizeType leaves_stride) noexcept {
    return std::min({leaves_branch.size() / leaves_stride,
                     leaves_origins.size(), validation_mask.size()});
}

/// Reject a branched batch before anything is written to the outputs: a
/// parameter that branched past branch_max (kBranchFlagOverflow), or a total
/// that does not fit in the branch workspace. The CPU kernels throw at the
/// same two points (branch_param_padded, check_branch_product_fits).
inline void check_branch_fits(
    uint32_t branch_flags,
    SizeType n_leaves_branched,
    SizeType capacity,
    SizeType branch_max,
    const std::source_location& loc = std::source_location::current()) {
    if ((branch_flags & kBranchFlagOverflow) != 0U) {
        throw error_check::DetailedException(
            fmt::format("A parameter branches into more than branch_max={} "
                        "children",
                        branch_max),
            loc);
    }
    if (n_leaves_branched > capacity) {
        throw error_check::DetailedException(
            fmt::format("Branching a batch needs {} leaves but the branch "
                        "workspace holds {}",
                        n_leaves_branched, capacity),
            loc);
    }
}

__device__ __forceinline__ double get_param_val_at_idx_device(double vmin,
                                                              double vmax,
                                                              uint32_t count,
                                                              uint32_t i) {
    if (count <= 1) {
        return (vmax + vmin) / 2.0;
    }
    const double dv_actual = (vmax - vmin) / static_cast<double>(count);
    return vmin + (dv_actual * (static_cast<double>(i) + 0.5));
}

__device__ __forceinline__ uint32_t get_nearest_idx_analytical_device(
    double val, double vmin, double vmax, uint32_t count) {
    if (count <= 1) {
        return 0;
    }
    const double raw_idx =
        static_cast<double>(count) * (val - vmin) / (vmax - vmin);
    const auto idx = static_cast<int>(raw_idx + utils::kFloatEps);
    if (idx < 0) {
        return 0;
    }
    if (idx >= static_cast<int>(count)) {
        return count - 1;
    }
    return static_cast<uint32_t>(idx);
}

// Nearest linear scan
__device__ __forceinline__ uint32_t
nearest_linear_scan(const float* __restrict__ arr, uint32_t n, float val) {
    uint32_t best = 0;
    float best_d  = fabsf(arr[0] - val);

#pragma unroll
    for (uint32_t i = 1; i < n; ++i) {
        float d = fabsf(arr[i] - val);
        if (d < best_d) {
            best_d = d;
            best   = i;
        }
    }
    return best;
}

__device__ __forceinline__ uint32_t
lower_bound_scanf(const float* __restrict__ arr, uint32_t n, float val) {
    uint32_t l = 0, r = n;
    while (l < r) {
        uint32_t m = (l + r) >> 1U;
        if (arr[m] < val) {
            l = m + 1;
        } else {
            r = m;
        }
    }
    if (l == n) {
        return n - 1;
    }
    if (l > 0) {
        const float dp = fabsf(val - arr[l - 1]);
        const float dc = fabsf(arr[l] - val);
        if (dp <= dc) {
            --l;
        }
    }
    return l;
}

__device__ __forceinline__ uint32_t
lower_bound_scan(const double* __restrict__ arr, uint32_t n, double val) {
    uint32_t l = 0, r = n;
    while (l < r) {
        uint32_t m = (l + r) >> 1U;
        if (arr[m] < val) {
            l = m + 1;
        } else {
            r = m;
        }
    }
    if (l == n) {
        return n - 1;
    }
    if (l > 0) {
        const double dp = fabs(val - arr[l - 1]);
        const double dc = fabs(arr[l] - val);
        if (dp <= dc) {
            --l;
        }
    }
    return l;
}

// Nearest binary scan
__device__ __forceinline__ uint32_t
binary_search_device(const float* __restrict__ arr, uint32_t n, float target) {
    if (n == 0) {
        return 0;
    }
    uint32_t left   = 0;
    uint32_t right  = n - 1;
    uint32_t best   = 0;
    float best_dist = fabsf(arr[0] - target);

    while (left <= right) {
        uint32_t mid = (left + right) >> 1U;
        float dist   = fabsf(arr[mid] - target);

        if (dist < best_dist) {
            best      = mid;
            best_dist = dist;
        }

        if (arr[mid] < target) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }

    return best;
}

// Helper: Find the index 'i' such that data[i] <= value < data[i+1]
__device__ __forceinline__ uint32_t binary_search_cartesian(
    const uint32_t* __restrict__ data, uint32_t n, uint32_t value) {
    if (n == 0) {
        return 0;
    }
    // Vital safety check to prevent underflow
    if (value < data[0]) {
        return 0;
    }
    uint32_t l = 0;
    uint32_t r = n - 1;
    while (l <= r) {
        uint32_t mid = (l + r) >> 1U;
        if (data[mid] <= value) {
            l = mid + 1;
        } else {
            r = mid - 1; // Safe because mid >= l > 0 here
        }
    }
    return r;
}

__device__ __forceinline__ uint32_t find_ffa_level(
    const uint32_t* __restrict__ offsets, uint32_t tid, uint32_t n_levels) {
    // offsets has size n_levels + 1
    // offsets[0] = 0
    // offsets[n_levels] = total_coords

    uint32_t lo = 0;
    uint32_t hi = n_levels; // invariant: tid < offsets[hi]

    while (lo + 1 < hi) {
        uint32_t mid = (lo + hi) >> 1U;
        if (tid < offsets[mid]) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    return lo;
}

__device__ __forceinline__ float get_phase_idx_device1(double proper_time,
                                                       double freq,
                                                       uint32_t nbins,
                                                       double delay) {
    const double total_phase = (proper_time - delay) * freq;
    double ipart;
    double norm_phase = modf(total_phase, &ipart);
    if (norm_phase < 0.0) {
        norm_phase += 1.0;
    }
    double iphase = norm_phase * static_cast<double>(nbins);
    if (iphase >= static_cast<double>(nbins)) {
        iphase = 0.0;
    }
    return static_cast<float>(iphase);
}

__device__ __forceinline__ float get_phase_idx_device(double proper_time,
                                                      double freq,
                                                      uint32_t nbins,
                                                      double delay) {
    const double total_phase = (proper_time - delay) * freq;
    const double norm_phase  = total_phase - floor(total_phase);
    double iphase            = norm_phase * static_cast<double>(nbins);
    if (iphase >= static_cast<double>(nbins)) {
        iphase = 0.0;
    }
    return static_cast<float>(iphase);
}

// Device helper: Branch a single parameter
// Assumes the decision to split has already been made.
__device__ __forceinline__ cuda::std::pair<double, uint32_t>
branch_param_generate_points_device(double* __restrict__ out_values,
                                    uint32_t out_size,
                                    double param_cur,
                                    double dparam_cur,
                                    double dparam_new) {
    const double ratio = dparam_cur / dparam_new;
    if (ratio <= 1.0) {
        if (out_size > 0) {
            out_values[0] = param_cur;
        }
        return {dparam_cur, 1};
    }
    const uint32_t num_points =
        static_cast<uint32_t>(cuda::std::ceil(ratio - utils::kFloatEps));
    if (num_points <= 1) {
        if (out_size > 0) {
            out_values[0] = param_cur;
        }
        return {dparam_cur, 1};
    }
    // Exact physical span of the newly created child cells
    const double dparam_new_actual =
        dparam_cur / static_cast<double>(num_points);

    // Find the absolute minimum boundary of the parent cell
    const double parent_min = param_cur - (dparam_cur / 2.0);
    // Place the center of the first child cell exactly half a sub-span inward
    const double first_center = parent_min + (dparam_new_actual / 2.0);

    // The slot holds out_size values. The count stays the true need, so the
    // leaf's product reports it and the host rejects the batch
    // (kBranchFlagOverflow) before any child is materialized.
    const uint32_t n_write = min(num_points, out_size);
#pragma unroll 4
    for (uint32_t i = 0; i < n_write; ++i) {
        out_values[i] =
            fma(static_cast<double>(i), dparam_new_actual, first_center);
    }
    return {dparam_new_actual, num_points};
}

/// Raise kBranchFlagOverflow on @p branch_flags when a parameter of the leaf
/// at @p flat_base branched into more than @p branch_max children.
__device__ __forceinline__ void
flag_branch_overflow_device(const uint32_t* __restrict__ scratch_counts,
                            uint32_t flat_base,
                            uint32_t n_params,
                            uint32_t branch_max,
                            uint32_t* __restrict__ branch_flags) {
    for (uint32_t p = 0; p < n_params; ++p) {
        if (scratch_counts[flat_base + p] > branch_max) {
            atomicOr(branch_flags, kBranchFlagOverflow);
            return;
        }
    }
}

__device__ __forceinline__ void
branch_one_param_padded_device(uint32_t p,
                               double cur,
                               double sig_cur,
                               double sig_new,
                               double eta,
                               double shift,
                               double* __restrict__ scratch_params,
                               double* __restrict__ scratch_dparams,
                               uint32_t* __restrict__ scratch_counts,
                               uint32_t flat_base,
                               uint32_t branch_max) {
    const uint32_t pad_offset = (flat_base + p) * branch_max;
    // DECISION LOGIC:
    // 1. Is the shift significant? (shift >= eta)
    // 2. Is the new step size physically possible? (sig_new <= range)
    if (shift >= (eta * (1.0 - utils::kBranchShiftRelTol))) {
        auto [dparam_act, count] = branch_param_generate_points_device(
            scratch_params + pad_offset, branch_max, cur, sig_cur, sig_new);
        scratch_dparams[flat_base + p] = dparam_act;
        scratch_counts[flat_base + p]  = count;
    } else {
        // Retain OLD state (cur, sig_cur).
        scratch_params[pad_offset]     = cur;
        scratch_dparams[flat_base + p] = sig_cur;
        scratch_counts[flat_base + p]  = 1;
    }
};

__device__ __forceinline__ void
branch_one_param_padded_crackle_device(uint32_t p,
                                       double cur,
                                       double sig_cur,
                                       double sig_new,
                                       double eta,
                                       double shift,
                                       double* __restrict__ scratch_params,
                                       double* __restrict__ scratch_dparams,
                                       uint32_t* __restrict__ scratch_counts,
                                       uint32_t flat_base,
                                       uint32_t branch_max) {
    const uint32_t pad_offset = (flat_base + p) * branch_max;
    if (shift >= (eta * (1.0 - utils::kBranchShiftRelTol))) {
        const double ratio = sig_cur / sig_new;
        uint32_t num_points;
        if (ratio <= 1.0) {
            num_points = 1;
        } else {
            num_points = static_cast<uint32_t>(
                cuda::std::ceil(ratio - utils::kFloatEps));
        }
        scratch_dparams[flat_base + p] =
            sig_cur / static_cast<double>(num_points);
        scratch_counts[flat_base + p] = num_points;
    } else {
        scratch_dparams[flat_base + p] = sig_cur;
        scratch_counts[flat_base + p]  = 1;
    }
    scratch_params[pad_offset] = cur;
};

// Helper: Loads the output-to-input mapping into Shared Memory
// Works for any dimension (Accel/Jerk/Snap)
template <uint32_t KBlockSize>
__device__ __forceinline__ void load_block_cooperative_map_device(
    uint32_t* __restrict__ smem_offsets, // Output: Shared mem buffer
    uint32_t& base_leaf_idx,             // Output: Base index for this block
    const uint32_t* __restrict__ global_offsets,
    uint32_t n_leaves) {
    const uint32_t tid = threadIdx.x;

    // Phase 1: Discovery (One thread finds the anchor)
    if (tid == 0) {
        const uint32_t block_out_begin = blockIdx.x * blockDim.x;
        base_leaf_idx = utils::binary_search_cartesian(global_offsets, n_leaves,
                                                       block_out_begin);
    }
    __syncthreads();

    // Phase 2: Cooperative Loading
    // Load 'kBlockSize + 1' offsets starting from base_leaf_idx
    // to handle the full range of the block.
    const uint32_t load_idx = base_leaf_idx + tid;

    // Standard Load (Use 0xFFFFFFFF sentinel, safe assuming n_branches <
    // UINT32_MAX)
    smem_offsets[tid] =
        (load_idx < n_leaves) ? global_offsets[load_idx] : 0xFFFFFFFF;

    // Boundary Load (Last element for upper_bound checks)
    if (tid == 0) {
        const uint32_t last_idx = base_leaf_idx + KBlockSize;
        smem_offsets[KBlockSize] =
            (last_idx < n_leaves) ? global_offsets[last_idx] : 0xFFFFFFFF;
    }
    __syncthreads();
}

// Lanes of the warp holding the same @p value (__match_any_sync, sm_70+;
// the same mask from 32 shuffles on older GPUs). Whole warp only.
__device__ __forceinline__ unsigned warp_match_any(uint32_t value) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    return __match_any_sync(0xFFFFFFFFU, value);
#else
    unsigned peers = 0;
#pragma unroll
    for (int src = 0; src < 32; ++src) {
        if (__shfl_sync(0xFFFFFFFFU, value, src) == value) {
            peers |= 1U << static_cast<unsigned>(src);
        }
    }
    return peers;
#endif
}

/// Output proxy for cub::DeviceScan::ExclusiveSum that stores
/// leaf_output_offset and simultaneously writes the total branched count
/// (last_offset + last_count) to *total_out on the final leaf.
struct BranchOffsetProxy {
    uint32_t* __restrict__ offsets;
    const uint32_t* __restrict__ counts;
    uint32_t* __restrict__ total_out;
    uint32_t idx;
    uint32_t last_idx;

    __device__ __forceinline__ BranchOffsetProxy& operator=(uint32_t val) {
        offsets[idx] = val;
        if (idx == last_idx) {
            *total_out = val + counts[idx];
        }
        return *this;
    }
};

struct BranchOffsetOutIter {
    using iterator_category = std::random_access_iterator_tag;
    using value_type        = uint32_t;
    using difference_type   = ptrdiff_t;
    using pointer           = uint32_t*;
    using reference         = BranchOffsetProxy;

    uint32_t* __restrict__ offsets;
    const uint32_t* __restrict__ counts;
    uint32_t* __restrict__ total_out;
    uint32_t idx;
    uint32_t last_idx;

    __host__ __device__ __forceinline__ BranchOffsetProxy
    operator[](ptrdiff_t n) const {
        return {offsets, counts, total_out,
                static_cast<uint32_t>(static_cast<ptrdiff_t>(idx) + n),
                last_idx};
    }
    __host__ __device__ __forceinline__ BranchOffsetProxy operator*() const {
        return {offsets, counts, total_out, idx, last_idx};
    }
    __host__ __device__ __forceinline__ BranchOffsetOutIter
    operator+(ptrdiff_t n) const {
        return {offsets, counts, total_out,
                static_cast<uint32_t>(static_cast<ptrdiff_t>(idx) + n),
                last_idx};
    }
};

// Branching fast path (every leaf has one child): copy the leaves, the
// identity origins and an all-valid mask in one pass. A template so that
// every .cu including this header can instantiate it without duplicate
// kernel symbols at link time (`inline` on a __global__ is not portable).
template <typename LeafT>
__global__ void kernel_copy_unbranched(const LeafT* __restrict__ leaves_tree,
                                       LeafT* __restrict__ leaves_branch,
                                       uint32_t* __restrict__ leaves_origins,
                                       uint8_t* __restrict__ validation_mask,
                                       uint32_t n_leaves,
                                       uint32_t leaves_stride) {
    const uint32_t tid    = (blockIdx.x * blockDim.x) + threadIdx.x;
    const size_t n_values = static_cast<size_t>(n_leaves) * leaves_stride;
    for (size_t i = tid; i < n_values;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        leaves_branch[i] = leaves_tree[i];
    }
    if (tid < n_leaves) {
        leaves_origins[tid]  = tid;
        validation_mask[tid] = 1;
    }
}

} // namespace loki::utils
