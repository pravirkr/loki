#include "lib/cuda/world_tree_cuda.cuh"

#include <algorithm>

#include <cuda/std/limits>
#include <cuda/std/span>
#include <spdlog/spdlog.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/gather.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/transform.h>

#include "loki/common/types.hpp"

#include "lib/cuda/cub_helpers.cuh"
#include "lib/cuda/cuda_utils.cuh"
#include "lib/detail/error_check.hpp"
#include "lib/detail/utils.hpp"
#include "lib/search/peak_floor.hpp"

namespace loki::memory {
namespace {

/**
 * @brief Resolves a logical index to a physical circular buffer index.
 * @note This is strictly a 1-to-1 mapping as long as logical < capacity.
 */
__host__ __device__ __forceinline__ uint32_t
get_phys_idx_device(uint32_t logical, uint32_t start, uint32_t capacity) {
    // start + logical may not fit in 32 bits.
    const uint32_t to_end = capacity - start;
    return (logical < to_end) ? start + logical : logical - to_end;
}

template <typename T> struct KeepPredicate {
    const T* __restrict__ values;
    uint32_t start;
    uint32_t capacity;
    T minimum;

    __host__ __device__ bool operator()(uint32_t logical_idx) const {
        const uint32_t phys_idx =
            get_phys_idx_device(logical_idx, start, capacity);
        return values[phys_idx] >= minimum;
    }
};

template <typename T> struct NotKeepPredicate {
    KeepPredicate<T> inner;
    __host__ __device__ bool operator()(uint32_t i) const { return !inner(i); }
};

struct ScoreAboveThresholdFunctor {
    const float* __restrict__ scores;
    float threshold;

    __host__ __device__ bool operator()(uint32_t idx) const {
        return scores[idx] >= threshold;
    }
};

struct DirectKeepPredicate {
    const uint8_t* __restrict__ flags;

    __host__ __device__ bool operator()(uint32_t logical_idx) const {
        return flags[logical_idx] != 0U;
    }
};

struct DirectDropPredicate {
    const uint8_t* __restrict__ flags;

    __host__ __device__ bool operator()(uint32_t logical_idx) const {
        return flags[logical_idx] == 0U;
    }
};

constexpr uint32_t kNoPeak = 0xFFFFFFFFU;

// Hash table with the best of the bright leaves of each cell. It has more
// slots than the tree has leaves, so a search always ends at a free one.
struct PeakTable {
    const double* __restrict__ leaves;
    const float* __restrict__ scores;
    volatile uint32_t* slots; // physical index of a leaf, or kNoPeak
    uint32_t n_slots;
    uint32_t start;
    uint32_t capacity;
    uint32_t n_leaves;
    SizeType stride;
    SizeType nparams;
    search::detail::PeakCells cells;

    __device__ uint64_t key(uint32_t leaf) const {
        return cells.key(leaves + (leaf * stride), nparams);
    }

    // The slot of a cell and the leaf in it, or a free slot and kNoPeak.
    __device__ uint32_t find(uint64_t cell, uint32_t& leaf) const {
        // MurmurHash3's 64-bit finalizer
        uint64_t h    = (cell ^ (cell >> 33U)) * 0xff51afd7ed558ccdULL;
        h             = (h ^ (h >> 33U)) * 0xc4ceb9fe1a85ec53ULL;
        uint32_t slot = static_cast<uint32_t>(((h >> 32U) * n_slots) >> 32U);
        for (;; slot = (slot + 1 == n_slots) ? 0 : slot + 1) {
            leaf = slots[slot];
            if (leaf == kNoPeak || key(leaf) == cell) {
                return slot;
            }
        }
    }
};

__global__ void kernel_find_peaks(PeakTable table) {
    const uint32_t i = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (i >= table.n_leaves) {
        return;
    }
    const uint32_t leaf = get_phys_idx_device(i, table.start, table.capacity);
    const float score   = table.scores[leaf];
    if (score < table.cells.min_score) {
        return;
    }
    const uint64_t cell = table.key(leaf);
    for (;;) {
        uint32_t best       = kNoPeak;
        const uint32_t slot = table.find(cell, best);
        if ((best != kNoPeak && table.scores[best] >= score) ||
            atomicCAS(const_cast<uint32_t*>(table.slots) + slot, best, leaf) ==
                best) {
            return;
        }
    }
}

// Flags the leaves to keep, by physical index.
__global__ void kernel_flag_above_peaks(PeakTable table,
                                        uint8_t* __restrict__ flags) {
    const uint32_t i = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (i >= table.n_leaves) {
        return;
    }
    const uint32_t leaf = get_phys_idx_device(i, table.start, table.capacity);
    const uint64_t cell = table.key(leaf);
    float peak          = std::numeric_limits<float>::lowest();
    for (uint32_t j = 0; j < 9; ++j) {
        uint32_t best = kNoPeak;
        table.find(search::detail::PeakCells::neighbour(cell, j), best);
        if (best != kNoPeak) {
            peak = fmaxf(peak, table.scores[best]);
        }
    }
    flags[leaf] = static_cast<uint8_t>(
        table.scores[leaf] >= search::detail::PeakCells::kFraction * peak);
}

// Warp-per-row kernel (for most workloads)
// Multi-warp per-row kernel (for large workloads)
template <SizeType WarpsPerRow, SupportedFoldTypeCUDA FoldTypeCUDA>
__global__ void kernel_rowwise(const double* __restrict__ src_leaves,
                               double* __restrict__ dst_leaves,
                               const FoldTypeCUDA* __restrict__ src_folds,
                               FoldTypeCUDA* __restrict__ dst_folds,
                               const float* __restrict__ src_scores,
                               float* __restrict__ dst_scores,
                               const uint32_t* __restrict__ src_indices,
                               uint32_t dst_start_slot,
                               uint32_t capacity,
                               uint32_t slots_to_write,
                               uint32_t leaves_stride,
                               uint32_t folds_stride) {
    constexpr uint32_t kWarpSize = 32;
    constexpr bool kMultiWarp    = (WarpsPerRow > 1);

    const uint32_t lane            = threadIdx.x & (kWarpSize - 1);
    const uint32_t warp_in_block   = threadIdx.x / kWarpSize;
    const uint32_t warps_per_block = blockDim.x / kWarpSize;
    const uint32_t global_warp = (blockIdx.x * warps_per_block) + warp_in_block;
    const uint32_t total_warps = gridDim.x * warps_per_block;

    uint32_t row, subwarp, row_stride;
    if constexpr (kMultiWarp) {
        row        = global_warp / WarpsPerRow;
        subwarp    = global_warp % WarpsPerRow;
        row_stride = total_warps / WarpsPerRow;
    } else {
        row        = global_warp;
        subwarp    = 0;
        row_stride = total_warps;
    }

    for (; row < slots_to_write; row += row_stride) {
        const uint32_t dst_idx =
            get_phys_idx_device(row, dst_start_slot, capacity);
        const uint32_t src_idx = src_indices[row];
        // 64-bit: capacity * folds_stride can exceed 32 bits.
        const SizeType dst_leaf =
            static_cast<SizeType>(dst_idx) * leaves_stride;
        const SizeType src_leaf =
            static_cast<SizeType>(src_idx) * leaves_stride;
        const SizeType dst_fold = static_cast<SizeType>(dst_idx) * folds_stride;
        const SizeType src_fold = static_cast<SizeType>(src_idx) * folds_stride;

        if (!kMultiWarp || subwarp == 0) {
            for (uint32_t j = lane; j < leaves_stride; j += kWarpSize) {
                dst_leaves[dst_leaf + j] = src_leaves[src_leaf + j];
            }
            if (lane == 0) {
                dst_scores[dst_idx] = src_scores[src_idx];
            }
        }

        if constexpr (kMultiWarp) {
            for (uint32_t j = subwarp * kWarpSize + lane; j < folds_stride;
                 j += WarpsPerRow * kWarpSize) {
                dst_folds[dst_fold + j] = src_folds[src_fold + j];
            }
        } else {
            for (uint32_t j = lane; j < folds_stride; j += kWarpSize) {
                dst_folds[dst_fold + j] = src_folds[src_fold + j];
            }
        }
    }
}

/**
 * @brief In-place rowwise copy: same buffers for read and write (distinct
 * indices per row). Separate from kernel_rowwise so we use one __restrict__
 * pointer per buffer and avoid -Wrestrict when src/dst base addresses would
 * alias.
 */
template <SizeType WarpsPerRow, SupportedFoldTypeCUDA FoldTypeCUDA>
__global__ void kernel_rowwise_inplace(const uint32_t* __restrict__ holes,
                                       const uint32_t* __restrict__ survivors,
                                       double* __restrict__ leaves,
                                       FoldTypeCUDA* __restrict__ folds,
                                       float* __restrict__ scores,
                                       uint32_t start,
                                       uint32_t capacity,
                                       uint32_t swap_count,
                                       uint32_t leaves_stride,
                                       uint32_t folds_stride) {
    constexpr uint32_t kWarpSize = 32;
    constexpr bool kMultiWarp    = (WarpsPerRow > 1);

    const uint32_t lane            = threadIdx.x & (kWarpSize - 1);
    const uint32_t warp_in_block   = threadIdx.x / kWarpSize;
    const uint32_t warps_per_block = blockDim.x / kWarpSize;
    const uint32_t global_warp = (blockIdx.x * warps_per_block) + warp_in_block;
    const uint32_t total_warps = gridDim.x * warps_per_block;

    uint32_t row, subwarp, row_stride;
    if constexpr (kMultiWarp) {
        row        = global_warp / WarpsPerRow;
        subwarp    = global_warp % WarpsPerRow;
        row_stride = total_warps / WarpsPerRow;
    } else {
        row        = global_warp;
        subwarp    = 0;
        row_stride = total_warps;
    }

    for (; row < swap_count; row += row_stride) {
        const uint32_t dst_idx =
            get_phys_idx_device(holes[row], start, capacity);
        const uint32_t src_idx =
            get_phys_idx_device(survivors[row], start, capacity);
        const SizeType dst_leaf =
            static_cast<SizeType>(dst_idx) * leaves_stride;
        const SizeType src_leaf =
            static_cast<SizeType>(src_idx) * leaves_stride;
        const SizeType dst_fold = static_cast<SizeType>(dst_idx) * folds_stride;
        const SizeType src_fold = static_cast<SizeType>(src_idx) * folds_stride;

        if (!kMultiWarp || subwarp == 0) {
            for (uint32_t j = lane; j < leaves_stride; j += kWarpSize) {
                leaves[dst_leaf + j] = leaves[src_leaf + j];
            }
            if (lane == 0) {
                scores[dst_idx] = scores[src_idx];
            }
        }

        if constexpr (kMultiWarp) {
            for (uint32_t j = subwarp * kWarpSize + lane; j < folds_stride;
                 j += WarpsPerRow * kWarpSize) {
                folds[dst_fold + j] = folds[src_fold + j];
            }
        } else {
            for (uint32_t j = lane; j < folds_stride; j += kWarpSize) {
                folds[dst_fold + j] = folds[src_fold + j];
            }
        }
    }
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
void scatter_to_circular_copy_cuda(const double* __restrict__ src_leaves,
                                   const FoldTypeCUDA* __restrict__ src_folds,
                                   const float* __restrict__ src_scores,
                                   const uint32_t* __restrict__ src_indices,
                                   double* __restrict__ dst_leaves,
                                   FoldTypeCUDA* __restrict__ dst_folds,
                                   float* __restrict__ dst_scores,
                                   uint32_t dst_start_slot,
                                   uint32_t capacity,
                                   uint32_t slots_to_write,
                                   uint32_t leaves_stride,
                                   uint32_t folds_stride,
                                   cudaStream_t stream) {
    constexpr SizeType kThreadsPerBlock = 256; // 8 warps
    constexpr SizeType kWarpsPerBlock   = kThreadsPerBlock / 32;

    SizeType warps_per_row = 1;
    if (folds_stride > 512) {
        warps_per_row = 2;
    }
    if (folds_stride > 1024) {
        warps_per_row = 4;
    }
    const SizeType work_warps = slots_to_write * warps_per_row;
    const SizeType blocks_per_grid =
        (work_warps + kWarpsPerBlock - 1) / kWarpsPerBlock;
    const dim3 block_dim(kThreadsPerBlock);
    const dim3 grid_dim(blocks_per_grid);
    cuda_utils::check_kernel_launch_params(grid_dim, block_dim);

    if (warps_per_row == 4) {
        kernel_rowwise<4, FoldTypeCUDA><<<grid_dim, block_dim, 0, stream>>>(
            src_leaves, dst_leaves, src_folds, dst_folds, src_scores,
            dst_scores, src_indices, dst_start_slot, capacity, slots_to_write,
            leaves_stride, folds_stride);
    } else if (warps_per_row == 2) {
        kernel_rowwise<2, FoldTypeCUDA><<<grid_dim, block_dim, 0, stream>>>(
            src_leaves, dst_leaves, src_folds, dst_folds, src_scores,
            dst_scores, src_indices, dst_start_slot, capacity, slots_to_write,
            leaves_stride, folds_stride);
    } else {
        kernel_rowwise<1, FoldTypeCUDA><<<grid_dim, block_dim, 0, stream>>>(
            src_leaves, dst_leaves, src_folds, dst_folds, src_scores,
            dst_scores, src_indices, dst_start_slot, capacity, slots_to_write,
            leaves_stride, folds_stride);
    }
    cuda_utils::check_last_cuda_error("scatter_to_circular_copy_cuda failed");
}

/**
 * @brief Fused kernel to atomically move a payload (leaves, folds, scores).
 * * SAFETY INVARIANT:
 * The `holes` array exclusively contains logical indices < K.
 * The `survivors` array exclusively contains logical indices >= K.
 * Because N <= capacity, the mapping to physical indices is strictly injective.
 * Therefore, `dst` can NEVER equal `src`, making Write-After-Read (WAR)
 * impossible.
 */
template <SupportedFoldTypeCUDA FoldTypeCUDA>
void fused_move_pairs_cuda(const uint32_t* __restrict__ holes,
                           const uint32_t* __restrict__ survivors,
                           double* __restrict__ leaves,
                           FoldTypeCUDA* __restrict__ folds,
                           float* __restrict__ scores,
                           uint32_t start,
                           uint32_t capacity,
                           uint32_t swap_count,
                           uint32_t leaves_stride,
                           uint32_t folds_stride,
                           cudaStream_t stream) {
    if (swap_count == 0) {
        return;
    }
    constexpr SizeType kThreadsPerBlock = 256; // 8 warps
    constexpr SizeType kWarpsPerBlock   = kThreadsPerBlock / 32;

    SizeType warps_per_row = 1;
    if (folds_stride > 512) {
        warps_per_row = 2;
    }
    if (folds_stride > 1024) {
        warps_per_row = 4;
    }

    const SizeType work_warps = swap_count * warps_per_row;
    const SizeType blocks_per_grid =
        (work_warps + kWarpsPerBlock - 1) / kWarpsPerBlock;
    const dim3 block_dim(kThreadsPerBlock);
    const dim3 grid_dim(blocks_per_grid);
    cuda_utils::check_kernel_launch_params(grid_dim, block_dim);

    if (warps_per_row == 4) {
        kernel_rowwise_inplace<4, FoldTypeCUDA>
            <<<grid_dim, block_dim, 0, stream>>>(
                holes, survivors, leaves, folds, scores, start, capacity,
                swap_count, leaves_stride, folds_stride);
    } else if (warps_per_row == 2) {
        kernel_rowwise_inplace<2, FoldTypeCUDA>
            <<<grid_dim, block_dim, 0, stream>>>(
                holes, survivors, leaves, folds, scores, start, capacity,
                swap_count, leaves_stride, folds_stride);
    } else {
        kernel_rowwise_inplace<1, FoldTypeCUDA>
            <<<grid_dim, block_dim, 0, stream>>>(
                holes, survivors, leaves, folds, scores, start, capacity,
                swap_count, leaves_stride, folds_stride);
    }
    cuda_utils::check_last_cuda_error("fused_move_pairs_cuda failed");
}

/// Report scores of the rows that kernel_rowwise wrote.
__global__ void kernel_scatter_report(const float* __restrict__ src,
                                      const uint32_t* __restrict__ src_indices,
                                      float* __restrict__ dst,
                                      uint32_t dst_start_slot,
                                      uint32_t capacity,
                                      uint32_t n) {
    const uint32_t i = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (i < n) {
        dst[get_phys_idx_device(i, dst_start_slot, capacity)] =
            src[src_indices[i]];
    }
}

/// Report scores of the rows that kernel_rowwise_inplace moved.
__global__ void kernel_move_report(const uint32_t* __restrict__ holes,
                                   const uint32_t* __restrict__ survivors,
                                   float* __restrict__ report,
                                   uint32_t start,
                                   uint32_t capacity,
                                   uint32_t n) {
    const uint32_t i = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (i < n) {
        report[get_phys_idx_device(holes[i], start, capacity)] =
            report[get_phys_idx_device(survivors[i], start, capacity)];
    }
}

} // namespace

/**
 * @brief GPU-resident circular buffer for world tree data
 *
 * This class maintains all data in GPU global memory and provides
 * the same circular buffer semantics as the CPU version.
 *
 * Layout (all indices modulo m_capacity):
 *
 * ┌────────┬───────────────┬───────────────┐
 * │ unused │  READ REGION  │  WRITE REGION │
 * └────────┴───────────────┴───────────────┘
 *            ^ m_head         ^ m_write_start
 *            size = m_size_old      size = m_size
 *
 * @tparam FoldTypeCUDA Either float or ComplexTypeCUDA
 */
template <SupportedFoldTypeCUDA FoldTypeCUDA>
WorldTreeCUDA<FoldTypeCUDA>::WorldTreeCUDA(
    SizeType capacity,
    SizeType nparams,
    SizeType nbins,
    SizeType max_batch_size,
    cuda::std::span<FoldTypeCUDA> shared_folds)
    : m_capacity(capacity),
      m_nparams(nparams),
      m_nbins(nbins),
      m_max_batch_size(max_batch_size),
      m_leaves_stride((nparams + 2) * kParamStride),
      m_folds_stride(2 * nbins),
      m_leaves(m_capacity * m_leaves_stride, 0.0),
      m_owned_folds(shared_folds.empty() ? m_capacity * m_folds_stride : 0,
                    FoldTypeCUDA{}),
      m_folds(shared_folds.empty() ? cuda_utils::as_span(m_owned_folds)
                                   : shared_folds),
      m_scores(m_capacity, 0.0F),
      m_scores_ep(m_capacity, 0.0F),
      m_scratch_scores((m_capacity + max_batch_size), 0.0F),
      m_scratch_indices_1(m_capacity, 0),
      m_scratch_indices_2(m_capacity, 0),
      m_scratch_mask(m_capacity, 0) {
    error_check::check_equal(m_folds.size(), m_capacity * m_folds_stride,
                             "WorldTreeCUDA: shared fold size mismatch");
    // Validate inputs
    error_check::check_greater(m_capacity, SizeType{0},
                               "WorldTreeCUDA: capacity must be > 0");
    error_check::check_greater(m_nparams, SizeType{0},
                               "WorldTreeCUDA: nparams must be > 0");
    error_check::check_greater(m_nbins, SizeType{0},
                               "WorldTreeCUDA: nbins must be > 0");
    error_check::check_greater(
        m_capacity, m_max_batch_size,
        "WorldTreeCUDA: capacity must be > max_batch_size");
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
float WorldTreeCUDA<FoldTypeCUDA>::get_size_lb() const noexcept {
    return m_size > 0 ? std::log2(static_cast<float>(m_size)) : 0.0F;
}

// Get raw span of data
template <SupportedFoldTypeCUDA FoldTypeCUDA>
cuda::std::span<const double>
WorldTreeCUDA<FoldTypeCUDA>::get_leaves_span() const noexcept {
    return cuda_utils::as_span(m_leaves);
}
template <SupportedFoldTypeCUDA FoldTypeCUDA>
cuda::std::span<const FoldTypeCUDA>
WorldTreeCUDA<FoldTypeCUDA>::get_folds_span() const noexcept {
    return m_folds;
}
template <SupportedFoldTypeCUDA FoldTypeCUDA>
cuda::std::span<const float>
WorldTreeCUDA<FoldTypeCUDA>::get_scores_span() const noexcept {
    return cuda_utils::as_span(m_scores);
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
cuda::std::span<const float>
WorldTreeCUDA<FoldTypeCUDA>::get_scores_ep_span() const noexcept {
    return cuda_utils::as_span(m_scores_ep);
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
float WorldTreeCUDA<FoldTypeCUDA>::get_score_max(cudaStream_t stream) const {
    if (m_size == 0) {
        return 0.0F;
    }
    auto regions =
        get_active_regions(cuda_utils::as_span(m_scores), SizeType{1});
    float max_val =
        thrust::reduce(thrust::cuda::par.on(stream), regions.first.data(),
                       regions.first.data() + regions.first.size(),
                       cuda::std::numeric_limits<float>::lowest(),
                       cub_helpers::ThrustMaxOp<float>());
    if (!regions.second.empty()) {
        const float max_val2 =
            thrust::reduce(thrust::cuda::par.on(stream), regions.second.data(),
                           regions.second.data() + regions.second.size(),
                           cuda::std::numeric_limits<float>::lowest(),
                           cub_helpers::ThrustMaxOp<float>());
        max_val = cuda::std::max(max_val, max_val2);
    }
    return max_val;
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
float WorldTreeCUDA<FoldTypeCUDA>::get_score_min(cudaStream_t stream) const {
    if (m_size == 0) {
        return 0.0F;
    }
    auto regions =
        get_active_regions(cuda_utils::as_span(m_scores), SizeType{1});
    float min_val =
        thrust::reduce(thrust::cuda::par.on(stream), regions.first.data(),
                       regions.first.data() + regions.first.size(),
                       cuda::std::numeric_limits<float>::max(),
                       cub_helpers::ThrustMinOp<float>());
    if (!regions.second.empty()) {
        const float min_val2 =
            thrust::reduce(thrust::cuda::par.on(stream), regions.second.data(),
                           regions.second.data() + regions.second.size(),
                           cuda::std::numeric_limits<float>::max(),
                           cub_helpers::ThrustMinOp<float>());
        min_val = cuda::std::min(min_val, min_val2);
    }
    return min_val;
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
SizeType WorldTreeCUDA<FoldTypeCUDA>::get_memory_usage_bytes() const noexcept {
    return (m_leaves.size() * sizeof(double)) +
           (m_folds.size() * sizeof(FoldTypeCUDA)) +
           (m_scores.size() * sizeof(float)) +
           (m_scores_ep.size() * sizeof(float)) +
           (m_scratch_scores.size() * sizeof(float)) +
           (m_scratch_indices_1.size() * sizeof(uint32_t)) +
           (m_scratch_indices_2.size() * sizeof(uint32_t)) +
           (m_scratch_mask.size() * sizeof(uint8_t));
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
float WorldTreeCUDA<FoldTypeCUDA>::get_memory_usage_gib() const noexcept {
    return static_cast<float>(get_memory_usage_bytes()) /
           static_cast<float>(utils::kBytesPerGB);
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
std::pair<cuda::std::span<const double>, SizeType>
WorldTreeCUDA<FoldTypeCUDA>::get_leaves_span(SizeType n_leaves) const {
    const SizeType available = m_size_old - m_read_consumed;
    error_check::check_less_equal(
        n_leaves, available,
        "get_leaves_span: n_leaves exceeds available space");

    // Compute physical start: relative to current head of read region
    const auto physical_start =
        get_circular_index(m_read_consumed, m_head, m_capacity);
    // Compute how many contiguous elements we can take before wrap
    const auto actual_size = std::min(n_leaves, m_capacity - physical_start);
    // Return span with correct byte size (actual_size elements, not bytes)
    return {cuda::std::span<const double>(
                thrust::raw_pointer_cast(m_leaves.data()) +
                    (physical_start * m_leaves_stride),
                actual_size * m_leaves_stride),
            actual_size};
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
std::pair<cuda::std::span<double>, SizeType>
WorldTreeCUDA<FoldTypeCUDA>::get_leaves_span(SizeType n_leaves) {
    const SizeType available = m_size_old - m_read_consumed;
    error_check::check_less_equal(
        n_leaves, available,
        "get_leaves_span: n_leaves exceeds available space");

    // Compute physical start: relative to current head of read region
    const auto physical_start =
        get_circular_index(m_read_consumed, m_head, m_capacity);
    // Compute how many contiguous elements we can take before wrap
    const auto actual_size = std::min(n_leaves, m_capacity - physical_start);
    // Return span with correct byte size (actual_size elements, not bytes)
    return {cuda::std::span<double>(thrust::raw_pointer_cast(m_leaves.data()) +
                                        (physical_start * m_leaves_stride),
                                    actual_size * m_leaves_stride),
            actual_size};
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
CircularViewCUDA<double>
WorldTreeCUDA<FoldTypeCUDA>::get_leaves_circular_view() noexcept {
    return get_active_regions(cuda_utils::as_span(m_leaves), m_leaves_stride);
}
template <SupportedFoldTypeCUDA FoldTypeCUDA>
CircularViewCUDA<const double>
WorldTreeCUDA<FoldTypeCUDA>::get_leaves_circular_view() const noexcept {
    return get_active_regions(cuda_utils::as_span(m_leaves), m_leaves_stride);
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
CircularViewCUDA<FoldTypeCUDA>
WorldTreeCUDA<FoldTypeCUDA>::get_folds_circular_view() noexcept {
    return get_active_regions(m_folds, m_folds_stride);
}
template <SupportedFoldTypeCUDA FoldTypeCUDA>
CircularViewCUDA<const FoldTypeCUDA>
WorldTreeCUDA<FoldTypeCUDA>::get_folds_circular_view() const noexcept {
    return get_active_regions(cuda::std::span<const FoldTypeCUDA>(m_folds),
                              m_folds_stride);
}
template <SupportedFoldTypeCUDA FoldTypeCUDA>
CircularViewCUDA<float>
WorldTreeCUDA<FoldTypeCUDA>::get_scores_circular_view() noexcept {
    return get_active_regions(cuda_utils::as_span(m_scores), SizeType{1});
}
template <SupportedFoldTypeCUDA FoldTypeCUDA>
CircularViewCUDA<const float>
WorldTreeCUDA<FoldTypeCUDA>::get_scores_circular_view() const noexcept {
    return get_active_regions(cuda_utils::as_span(m_scores), SizeType{1});
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
CircularViewCUDA<float>
WorldTreeCUDA<FoldTypeCUDA>::get_scores_ep_circular_view() noexcept {
    return get_active_regions(cuda_utils::as_span(m_scores_ep), SizeType{1});
}
template <SupportedFoldTypeCUDA FoldTypeCUDA>
CircularViewCUDA<const float>
WorldTreeCUDA<FoldTypeCUDA>::get_scores_ep_circular_view() const noexcept {
    return get_active_regions(cuda_utils::as_span(m_scores_ep), SizeType{1});
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
SizeType WorldTreeCUDA<FoldTypeCUDA>::get_physical_start_idx() const {
    error_check::check(m_is_updating,
                       "WorldTreeCUDA: get_physical_start_idx only valid "
                       "during updates");
    // Compute physical start: relative to current head of read region
    return get_circular_index(m_read_consumed, m_head, m_capacity);
}

// Mutation operations

template <SupportedFoldTypeCUDA FoldTypeCUDA>
void WorldTreeCUDA<FoldTypeCUDA>::set_size(SizeType size) {
    error_check::check_less_equal(size, m_capacity,
                                  "WorldTreeCUDA: Invalid size in set_size");
    m_size     = size;
    m_head     = 0;
    m_size_old = 0;
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
void WorldTreeCUDA<FoldTypeCUDA>::reset() noexcept {
    m_overload_count = 0;
    m_peak_live      = 0;
    m_size           = 0;
    m_head           = 0;
    m_size_old       = 0;
    m_is_updating    = false;
    m_read_consumed  = 0;
    m_write_head     = 0;
    m_write_start    = 0;
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
void WorldTreeCUDA<FoldTypeCUDA>::prepare_in_place_update() {
    error_check::check_equal(
        m_is_updating, false,
        "Cannot prepare for update while already updating");
    m_size_old      = m_size;
    m_write_start   = get_circular_index(m_size, m_head, m_capacity);
    m_write_head    = m_write_start;
    m_size          = 0; // The new size starts at 0
    m_is_updating   = true;
    m_read_consumed = 0;
    validate_circular_buffer_state();
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
void WorldTreeCUDA<FoldTypeCUDA>::finalize_in_place_update() {
    error_check::check_equal(
        m_read_consumed, m_size_old,
        "finalize_in_place_update: not all old data consumed");
    m_head          = m_write_start;
    m_size_old      = 0;
    m_is_updating   = false;
    m_read_consumed = 0;
    m_write_head    = 0; // Reset for safety
    m_write_start   = 0;
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
void WorldTreeCUDA<FoldTypeCUDA>::consume_read(SizeType n) {
    error_check::check_less_equal(m_read_consumed + n, m_size_old,
                                  "WorldTreeCUDA: read_consumed overflow");
    m_read_consumed += n;

    // Validate circular buffer invariant
    error_check::check_less_equal(
        m_size_old - m_read_consumed + m_size, m_capacity,
        "WorldTreeCUDA: circular buffer invariant violated");
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
void WorldTreeCUDA<FoldTypeCUDA>::add_initial(
    cuda::std::span<const double> leaves_batch,
    cuda::std::span<const FoldTypeCUDA> folds_batch,
    cuda::std::span<const float> scores_batch,
    SizeType slots_to_write,
    cudaStream_t stream) {
    error_check::check_less_equal(
        slots_to_write, m_capacity,
        "WorldTreeCUDA: Suggestions too large to add.");
    // A sweep's seed buffers are sized for the largest chunk of its group:
    // copy the leading slots_to_write seeds, as the CPU WorldTree does.
    error_check::check_greater_equal(
        scores_batch.size(), slots_to_write,
        "add_initial: scores_batch smaller than slots_to_write");
    error_check::check_greater_equal(
        leaves_batch.size(), slots_to_write * m_leaves_stride,
        "add_initial: leaves_batch smaller than slots_to_write");
    error_check::check_greater_equal(
        folds_batch.size(), slots_to_write * m_folds_stride,
        "add_initial: folds_batch smaller than slots_to_write");

    reset(); // Start fresh
    cuda_utils::check_cuda_call(
        cudaMemcpyAsync(thrust::raw_pointer_cast(m_leaves.data()),
                        leaves_batch.data(),
                        slots_to_write * m_leaves_stride * sizeof(double),
                        cudaMemcpyDeviceToDevice, stream),
        "cudaMemcpyAsync leaves failed");
    cuda_utils::check_cuda_call(
        cudaMemcpyAsync(thrust::raw_pointer_cast(m_folds.data()),
                        folds_batch.data(),
                        slots_to_write * m_folds_stride * sizeof(FoldTypeCUDA),
                        cudaMemcpyDeviceToDevice, stream),
        "cudaMemcpyAsync folds failed");
    cuda_utils::check_cuda_call(
        cudaMemcpyAsync(thrust::raw_pointer_cast(m_scores.data()),
                        scores_batch.data(), slots_to_write * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream),
        "cudaMemcpyAsync scores failed");
    m_size = slots_to_write;
    error_check::check_less_equal(
        m_size, m_capacity, "WorldTreeCUDA: Invalid size after add_initial.");
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
void WorldTreeCUDA<FoldTypeCUDA>::add_initial_scattered(
    cuda::std::span<const double> leaves_batch,
    cuda::std::span<const FoldTypeCUDA> folds_batch,
    cuda::std::span<const float> scores_batch,
    cuda::std::span<const uint32_t> indices_batch,
    SizeType n_keep,
    cudaStream_t stream) {
    error_check::check_less_equal(
        n_keep, m_capacity, "WorldTreeCUDA: Suggestions too large to add.");
    error_check::check_greater_equal(
        indices_batch.size(), n_keep,
        "add_initial_scattered: indices_batch smaller than n_keep");
    reset();
    if (n_keep > 0) {
        scatter_to_circular_copy_cuda(
            leaves_batch.data(), folds_batch.data(), scores_batch.data(),
            indices_batch.data(), thrust::raw_pointer_cast(m_leaves.data()),
            thrust::raw_pointer_cast(m_folds.data()),
            thrust::raw_pointer_cast(m_scores.data()), 0, m_capacity, n_keep,
            m_leaves_stride, m_folds_stride, stream);
    }
    m_size = n_keep;
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
void WorldTreeCUDA<FoldTypeCUDA>::reset_report_scores(cudaStream_t stream) {
    const auto copy = [&](cuda::std::span<const float> src,
                          cuda::std::span<float> dst) {
        if (!src.empty()) {
            cuda_utils::check_cuda_call(
                cudaMemcpyAsync(dst.data(), src.data(), src.size_bytes(),
                                cudaMemcpyDeviceToDevice, stream),
                "WorldTreeCUDA: report score reset failed");
        }
    };
    const auto scores = get_scores_circular_view();
    const auto report = get_scores_ep_circular_view();
    copy(scores.first, report.first);
    copy(scores.second, report.second);
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
typename WorldTreeCUDA<FoldTypeCUDA>::DirectWrite
WorldTreeCUDA<FoldTypeCUDA>::get_direct_write() noexcept {
    return {.leaves     = thrust::raw_pointer_cast(m_leaves.data()),
            .folds      = thrust::raw_pointer_cast(m_folds.data()),
            .scores     = thrust::raw_pointer_cast(m_scores.data()),
            .write_head = m_write_head};
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
void WorldTreeCUDA<FoldTypeCUDA>::commit_direct_write(SizeType n) {
    error_check::check_less_equal(
        n, calculate_space_left(),
        "WorldTreeCUDA: direct write larger than the free space");
    m_write_head = get_circular_index(n, m_write_head, m_capacity);
    m_size += n;
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
SizeType WorldTreeCUDA<FoldTypeCUDA>::append_ascended(
    cuda::std::span<const double> leaves_batch,
    cuda::std::span<const FoldTypeCUDA> folds_batch,
    cuda::std::span<const float> scores_batch,
    cuda::std::span<const float> scores_ep_batch,
    SizeType count,
    cudaStream_t stream) {
    error_check::check(
        !m_is_updating,
        "WorldTreeCUDA: append_ascended requires finalized tree");
    const auto avail  = m_capacity > m_size ? m_capacity - m_size : SizeType{0};
    const auto to_add = std::min(count, avail);
    if (to_add == 0) {
        return 0;
    }
    const auto start = get_circular_index(m_size, m_head, m_capacity);
    const auto n1    = std::min(to_add, m_capacity - start);
    const auto n2    = to_add - n1;

    auto* const dst_leaves    = thrust::raw_pointer_cast(m_leaves.data());
    auto* const dst_folds     = m_folds.data();
    auto* const dst_scores    = thrust::raw_pointer_cast(m_scores.data());
    auto* const dst_scores_ep = thrust::raw_pointer_cast(m_scores_ep.data());

    cuda_utils::check_cuda_call(
        cudaMemcpyAsync(dst_leaves + (start * m_leaves_stride),
                        leaves_batch.data(),
                        n1 * m_leaves_stride * sizeof(double),
                        cudaMemcpyDeviceToDevice, stream),
        "WorldTreeCUDA::append_ascended leaves n1 failed");
    cuda_utils::check_cuda_call(
        cudaMemcpyAsync(dst_folds + (start * m_folds_stride),
                        folds_batch.data(),
                        n1 * m_folds_stride * sizeof(FoldTypeCUDA),
                        cudaMemcpyDeviceToDevice, stream),
        "WorldTreeCUDA::append_ascended folds n1 failed");
    cuda_utils::check_cuda_call(
        cudaMemcpyAsync(dst_scores + start, scores_batch.data(),
                        n1 * sizeof(float), cudaMemcpyDeviceToDevice, stream),
        "WorldTreeCUDA::append_ascended scores n1 failed");
    cuda_utils::check_cuda_call(
        cudaMemcpyAsync(dst_scores_ep + start, scores_ep_batch.data(),
                        n1 * sizeof(float), cudaMemcpyDeviceToDevice, stream),
        "WorldTreeCUDA::append_ascended scores_ep n1 failed");
    if (n2 > 0) {
        cuda_utils::check_cuda_call(
            cudaMemcpyAsync(dst_leaves,
                            leaves_batch.data() + (n1 * m_leaves_stride),
                            n2 * m_leaves_stride * sizeof(double),
                            cudaMemcpyDeviceToDevice, stream),
            "WorldTreeCUDA::append_ascended leaves n2 failed");
        cuda_utils::check_cuda_call(
            cudaMemcpyAsync(dst_folds,
                            folds_batch.data() + (n1 * m_folds_stride),
                            n2 * m_folds_stride * sizeof(FoldTypeCUDA),
                            cudaMemcpyDeviceToDevice, stream),
            "WorldTreeCUDA::append_ascended folds n2 failed");
        cuda_utils::check_cuda_call(
            cudaMemcpyAsync(dst_scores, scores_batch.data() + n1,
                            n2 * sizeof(float), cudaMemcpyDeviceToDevice,
                            stream),
            "WorldTreeCUDA::append_ascended scores n2 failed");
        cuda_utils::check_cuda_call(
            cudaMemcpyAsync(dst_scores_ep, scores_ep_batch.data() + n1,
                            n2 * sizeof(float), cudaMemcpyDeviceToDevice,
                            stream),
            "WorldTreeCUDA::append_ascended scores_ep n2 failed");
    }
    m_size += to_add;
    return to_add;
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
SizeType WorldTreeCUDA<FoldTypeCUDA>::commit_direct_write_filtered(
    SizeType n,
    cuda::std::span<const uint8_t> keep_flags,
    cudaStream_t stream) {
    error_check::check(
        m_is_updating,
        "WorldTreeCUDA: commit_direct_write_filtered only during updates");
    error_check::check_less_equal(
        n, calculate_space_left(),
        "WorldTreeCUDA: direct write larger than the free space");
    if (n == 0) {
        return 0;
    }
    error_check::check_greater_equal(
        keep_flags.size(), n,
        "WorldTreeCUDA: keep_flags smaller than direct write count");

    auto begin = thrust::make_counting_iterator<uint32_t>(0);
    auto end   = begin + static_cast<uint32_t>(n);
    const DirectKeepPredicate keep_pred{.flags = keep_flags.data()};
    const auto kept = static_cast<SizeType>(
        thrust::count_if(thrust::cuda::par.on(stream), begin, end, keep_pred));
    if (kept == 0) {
        return 0;
    }
    if (kept == n) {
        commit_direct_write(n);
        return n;
    }

    uint32_t* __restrict__ d_holes =
        thrust::raw_pointer_cast(m_scratch_indices_1.data());
    uint32_t* __restrict__ d_survivors =
        thrust::raw_pointer_cast(m_scratch_indices_2.data());
    const DirectDropPredicate drop_pred{.flags = keep_flags.data()};
    // Extract holes in [0, kept) and stranded survivors in [kept, n) cleanly
    // so parallel moves never collide on circular indices.
    auto holes_end        = thrust::copy_if(thrust::cuda::par.on(stream), begin,
                                            begin + static_cast<uint32_t>(kept),
                                            d_holes, drop_pred);
    const auto swap_count = static_cast<uint32_t>(holes_end - d_holes);
    if (swap_count > 0) {
        thrust::copy_if(thrust::cuda::par.on(stream),
                        begin + static_cast<uint32_t>(kept), end, d_survivors,
                        keep_pred);
        fused_move_pairs_cuda<FoldTypeCUDA>(
            d_holes, d_survivors, thrust::raw_pointer_cast(m_leaves.data()),
            thrust::raw_pointer_cast(m_folds.data()),
            thrust::raw_pointer_cast(m_scores.data()),
            static_cast<uint32_t>(m_write_head), m_capacity, swap_count,
            m_leaves_stride, m_folds_stride, stream);
    }

    m_write_head = get_circular_index(kept, m_write_head, m_capacity);
    m_size += kept;
    return kept;
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
float WorldTreeCUDA<FoldTypeCUDA>::add_batch_scattered(
    cuda::std::span<const double> leaves_batch,
    cuda::std::span<const FoldTypeCUDA> folds_batch,
    cuda::std::span<const float> scores_batch,
    cuda::std::span<const uint32_t> indices_batch,
    float current_threshold,
    SizeType slots_to_write,
    double keep_fraction,
    cudaStream_t stream,
    cuda::std::span<const float> report_batch) {
    if (slots_to_write == 0) {
        return current_threshold;
    }
    error_check::check(!m_carry_report || !report_batch.empty(),
                       "WorldTreeCUDA: the batch has no report scores");
    const auto scatter_report = [&](const uint32_t* indices, SizeType n) {
        if (!m_carry_report) {
            return;
        }
        kernel_scatter_report<<<static_cast<unsigned int>((n + 255) / 256), 256,
                                0, stream>>>(
            report_batch.data(), indices,
            thrust::raw_pointer_cast(m_scores_ep.data()),
            static_cast<uint32_t>(m_write_head),
            static_cast<uint32_t>(m_capacity), static_cast<uint32_t>(n));
        cuda_utils::check_last_cuda_error("kernel_scatter_report failed");
    };
    double* __restrict__ m_leaves_ptr =
        thrust::raw_pointer_cast(m_leaves.data());
    FoldTypeCUDA* __restrict__ m_folds_ptr =
        thrust::raw_pointer_cast(m_folds.data());
    float* __restrict__ m_scores_ptr =
        thrust::raw_pointer_cast(m_scores.data());

    // Fast path: Check if we have enough space immediately
    SizeType space_left = calculate_space_left();
    if (slots_to_write <= space_left) {
        scatter_to_circular_copy_cuda(leaves_batch.data(), folds_batch.data(),
                                      scores_batch.data(), indices_batch.data(),
                                      m_leaves_ptr, m_folds_ptr, m_scores_ptr,
                                      m_write_head, m_capacity, slots_to_write,
                                      m_leaves_stride, m_folds_stride, stream);
        scatter_report(indices_batch.data(), slots_to_write);
        m_write_head =
            get_circular_index(slots_to_write, m_write_head, m_capacity);
        m_size += slots_to_write;
        return current_threshold;
    }

    // Slow path: Overflow & Pruning (Union Top-K Strategy)
    error_check::check_less_equal(
        slots_to_write, m_max_batch_size,
        "WorldTreeCUDA: Suggestions too large to add.");
    // Determine the Global Pruning Threshold
    const float effective_threshold =
        get_prune_threshold(scores_batch, indices_batch, slots_to_write,
                            current_threshold, keep_fraction, stream);
    // Remove old items that are strictly worse than the new global pruning
    // threshold.
    prune_on_overload(effective_threshold, stream);

    uint32_t* __restrict__ m_scratch_pending_indices =
        thrust::raw_pointer_cast(m_scratch_indices_1.data());
    ScoreAboveThresholdFunctor functor{.scores    = scores_batch.data(),
                                       .threshold = effective_threshold};
    // Raw pointers, not span iterators: the Thrust of CUDA < 12.6 cannot take
    // cuda::std::span iterators.
    const auto end_it = thrust::copy_if(
        thrust::cuda::par.on(stream), indices_batch.data(),
        indices_batch.data() + static_cast<IndexType>(slots_to_write),
        indices_batch.data(), // stencil = src_idx
        m_scratch_pending_indices, functor);

    const SizeType pending_count =
        static_cast<SizeType>(end_it - m_scratch_pending_indices);

    space_left          = calculate_space_left();
    const auto n_to_add = std::min(pending_count, space_left);
    if (n_to_add < pending_count) {
        spdlog::warn(
            "WorldTreeCUDA: Unexpected pruning deficit - pending_count={}, "
            "space_left={}, m_size={}, slots_to_write={}, threshold={}",
            pending_count, space_left, m_size, slots_to_write,
            effective_threshold);
    }
    if (n_to_add == 0) {
        return effective_threshold;
    }
    scatter_to_circular_copy_cuda(
        leaves_batch.data(), folds_batch.data(), scores_batch.data(),
        m_scratch_pending_indices, m_leaves_ptr, m_folds_ptr, m_scores_ptr,
        m_write_head, m_capacity, n_to_add, m_leaves_stride, m_folds_stride,
        stream);
    scatter_report(m_scratch_pending_indices, n_to_add);
    m_write_head = get_circular_index(n_to_add, m_write_head, m_capacity);
    m_size += n_to_add;
    return effective_threshold;
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
float WorldTreeCUDA<FoldTypeCUDA>::prepare_scored_batch(
    cuda::std::span<const float> scores,
    cuda::std::span<const uint32_t> indices,
    SizeType count,
    float threshold,
    double keep_fraction,
    cudaStream_t stream) {
    if (count > calculate_space_left()) {
        threshold = get_prune_threshold(scores, indices, count, threshold,
                                        keep_fraction, stream);
        prune_on_overload(threshold, stream);
    }
    return threshold;
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
void WorldTreeCUDA<FoldTypeCUDA>::validate(SizeType capacity,
                                           SizeType nparams,
                                           SizeType nbins,
                                           SizeType max_batch_size) const {
    error_check::check_equal(m_capacity, capacity,
                             "WorldTreeCUDA: capacity mismatch");
    error_check::check_equal(m_nparams, nparams,
                             "WorldTreeCUDA: nparams mismatch");
    error_check::check_equal(m_nbins, nbins, "WorldTreeCUDA: nbins mismatch");
    error_check::check_greater_equal(m_leaves.size(),
                                     capacity * (nparams + 2) * kParamStride,
                                     "WorldTreeCUDA: leaves size mismatch");
    error_check::check_greater_equal(m_folds.size(), capacity * 2 * nbins,
                                     "WorldTreeCUDA: folds size mismatch");
    error_check::check_greater_equal(m_scores.size(), capacity,
                                     "WorldTreeCUDA: scores size mismatch");
    error_check::check_greater_equal(
        m_scratch_scores.size(), capacity + max_batch_size,
        "WorldTreeCUDA: scratch_scores size mismatch");
    error_check::check_greater_equal(
        m_scratch_indices_1.size(), capacity,
        "WorldTreeCUDA: scratch_indices_1 size mismatch");
    error_check::check_greater_equal(
        m_scratch_indices_2.size(), capacity,
        "WorldTreeCUDA: scratch_indices_2 size mismatch");
    error_check::check_greater_equal(
        m_scratch_mask.size(), capacity,
        "WorldTreeCUDA: scratch_mask size mismatch");
}

// Generic helper to get active regions for any vector
template <SupportedFoldTypeCUDA FoldTypeCUDA>
template <typename T>
CircularViewCUDA<T> WorldTreeCUDA<FoldTypeCUDA>::get_active_regions(
    cuda::std::span<T> arr, SizeType stride) const noexcept {
    if (m_size == 0) {
        return {cuda::std::span<T>{}, cuda::std::span<T>{}};
    }

    const auto start = get_current_start_idx();
    // Handle stride for leaves/folds
    const auto start_offset = start * stride;
    if (start + m_size <= m_capacity) {
        return {cuda::std::span<T>{arr.data() + start_offset, m_size * stride},
                cuda::std::span<T>{}};
    }
    const auto first_count  = m_capacity - start;
    const auto second_count = m_size - first_count;
    return {cuda::std::span<T>{arr.data() + start_offset, first_count * stride},
            cuda::std::span<T>{arr.data(), second_count * stride}};
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
template <typename T>
void WorldTreeCUDA<FoldTypeCUDA>::copy_from_circular(
    const T* __restrict__ src,
    SizeType src_start_slot,
    SizeType slots,
    SizeType stride,
    T* __restrict__ dst,
    cudaStream_t stream) const {
    const auto first_slots = std::min(slots, m_capacity - src_start_slot);
    const auto first_elems = first_slots * stride;
    const auto src_offset  = src_start_slot * stride;

    cuda_utils::check_cuda_call(
        cudaMemcpyAsync(dst, src + src_offset, first_elems * sizeof(T),
                        cudaMemcpyDeviceToDevice, stream),
        "cudaMemcpyAsync copy_from_circular failed");
    const auto second_slots = slots - first_slots;
    if (second_slots > 0) {
        const auto second_elems = second_slots * stride;
        cuda_utils::check_cuda_call(
            cudaMemcpyAsync(dst + first_elems, src, second_elems * sizeof(T),
                            cudaMemcpyDeviceToDevice, stream),
            "cudaMemcpyAsync copy_from_circular failed");
    }
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
SizeType WorldTreeCUDA<FoldTypeCUDA>::get_current_start_idx() const noexcept {
    return m_is_updating ? m_write_start : m_head;
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
constexpr SizeType WorldTreeCUDA<FoldTypeCUDA>::get_circular_index(
    SizeType logical_idx, SizeType start, SizeType capacity) noexcept {
    return (start + logical_idx) % capacity;
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
SizeType WorldTreeCUDA<FoldTypeCUDA>::calculate_space_left() const {
    const auto remaining_old = static_cast<IndexType>(m_size_old) -
                               static_cast<IndexType>(m_read_consumed);
    error_check::check_greater_equal(
        remaining_old, 0, "calculate_space_left: Invalid buffer state");

    m_peak_live =
        std::max(m_peak_live, static_cast<SizeType>(remaining_old) + m_size);
    const auto space_left = static_cast<IndexType>(m_capacity) -
                            (remaining_old + static_cast<IndexType>(m_size));
    error_check::check_greater_equal(
        space_left, 0, "calculate_space_left: Invalid buffer state");
    return static_cast<SizeType>(space_left);
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
float WorldTreeCUDA<FoldTypeCUDA>::get_prune_threshold(
    cuda::std::span<const float> scores_batch,
    cuda::std::span<const uint32_t> indices_batch,
    SizeType slots_to_write,
    float current_threshold,
    double keep_fraction,
    cudaStream_t stream) {
    if (slots_to_write == 0) {
        return current_threshold;
    }
    const auto space_left       = calculate_space_left();
    const auto total_candidates = m_size + slots_to_write;
    const auto total_capacity   = m_size + space_left;
    if (total_candidates <= total_capacity) {
        return current_threshold;
    }
    if (total_capacity == 0) {
        // The unread parents fill the tree: nothing can be stored, so there
        // is no score to rank against.
        return current_threshold;
    }
    error_check::check_greater_equal(
        m_scratch_scores.size(), total_candidates,
        "get_prune_threshold: Invalid scratch buffer size");
    // Gather all candidates (Buffer + Batch) into scratch
    // Copy active circular buffer scores to scratch [0 ... m_size]
    const auto start_idx = get_current_start_idx();
    copy_from_circular(
        thrust::raw_pointer_cast(m_scores.data()), start_idx, m_size,
        SizeType{1}, thrust::raw_pointer_cast(m_scratch_scores.data()), stream);
    // Append batch scores [m_size ... total]
    thrust::gather(thrust::cuda::par.on(stream), indices_batch.data(),
                   indices_batch.data() + slots_to_write, scores_batch.data(),
                   m_scratch_scores.begin() + m_size);

    // The item at 'total_capacity-1' (in descending order) is the smallest
    // score we keep (i.e. the threshold).
    thrust::sort(thrust::cuda::par.on(stream), m_scratch_scores.begin(),
                 m_scratch_scores.begin() + total_candidates,
                 cuda::std::greater<float>());
    cuda_utils::check_last_cuda_error("thrust::sort failed");
    cuda_utils::check_cuda_call(
        cudaStreamSynchronize(stream),
        "cudaStreamSynchronize get_prune_threshold failed");
    const float kth = m_scratch_scores[total_capacity - 1];
    // Severity: keep at most keep_fraction of the pool, so that a trim leaves
    // room for the batches after it (0.5: the median of the pool).
    const auto keep_rank =
        std::min(total_candidates - 1,
                 static_cast<SizeType>(keep_fraction *
                                       static_cast<double>(total_candidates)));
    const float mid = m_scratch_scores[keep_rank];
    // To break ties, we use the next representable value greater than the
    // topk and severity scores.
    const float topk_threshold =
        std::nextafter(kth, std::numeric_limits<float>::max());
    const float severity_threshold =
        std::nextafter(mid, std::numeric_limits<float>::max());
    const float raised =
        std::max({current_threshold, topk_threshold, severity_threshold});
    if (m_overload_count == 0) {
        // The raised threshold holds for the rest of the level.
        spdlog::debug("WorldTreeCUDA: first trim raises the threshold from "
                      "{:.3f} to {:.3f} ({} stored, {} new, {} free)",
                      current_threshold, raised, m_size, slots_to_write,
                      space_left);
    }
    return raised;
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
void WorldTreeCUDA<FoldTypeCUDA>::prune_on_overload(float threshold,
                                                    cudaStream_t stream) {
    ++m_overload_count;
    keep_from(thrust::raw_pointer_cast(m_scores.data()), threshold, stream);
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
void WorldTreeCUDA<FoldTypeCUDA>::prune_below_peaks(
    const search::detail::PeakCells& cells, cudaStream_t stream) {
    if (m_size == 0) {
        return; // the first batch of a level overflowed: nothing stored yet
    }
    // Table and flags sit in buffers that only a trim uses.
    auto* const slots = reinterpret_cast<uint32_t*>(
        thrust::raw_pointer_cast(m_scratch_scores.data()));
    auto* const flags = thrust::raw_pointer_cast(m_scratch_mask.data());
    const PeakTable table{
        .leaves   = thrust::raw_pointer_cast(m_leaves.data()),
        .scores   = thrust::raw_pointer_cast(m_scores.data()),
        .slots    = slots,
        .n_slots  = static_cast<uint32_t>(m_scratch_scores.size()),
        .start    = static_cast<uint32_t>(get_current_start_idx()),
        .capacity = static_cast<uint32_t>(m_capacity),
        .n_leaves = static_cast<uint32_t>(m_size),
        .stride   = m_leaves_stride,
        .nparams  = m_nparams,
        .cells    = cells};
    cuda_utils::check_cuda_call(
        cudaMemsetAsync(slots, 0xFF, table.n_slots * sizeof(uint32_t), stream),
        "WorldTreeCUDA: peak table reset failed");
    const auto grid = static_cast<unsigned int>((m_size + 255) / 256);
    kernel_find_peaks<<<grid, 256, 0, stream>>>(table);
    kernel_flag_above_peaks<<<grid, 256, 0, stream>>>(table, flags);
    cuda_utils::check_last_cuda_error("WorldTreeCUDA: peak kernels failed");
    keep_from(flags, uint8_t{1}, stream);
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
template <typename T>
void WorldTreeCUDA<FoldTypeCUDA>::keep_from(const T* values,
                                            T minimum,
                                            cudaStream_t stream) {
    error_check::check(m_is_updating,
                       "WorldTreeCUDA: pruning only allowed during updates");

    error_check::check_less_equal(
        m_size, m_capacity,
        "WorldTreeCUDA: Fatal state. m_size strictly must be <= m_capacity for "
        "injective mapping.");

    if (m_size == 0) {
        return;
    }

    const SizeType start_idx = get_current_start_idx();

    auto begin = thrust::make_counting_iterator<uint32_t>(0);
    auto end   = begin + static_cast<uint32_t>(m_size);
    KeepPredicate<T> keep_pred{.values   = values,
                               .start    = static_cast<uint32_t>(start_idx),
                               .capacity = static_cast<uint32_t>(m_capacity),
                               .minimum  = minimum};
    NotKeepPredicate<T> not_keep_pred{.inner = keep_pred};
    // Count how many elements survive. This defines our 'Keep Zone' [0, kept).
    const uint32_t kept =
        thrust::count_if(thrust::cuda::par.on(stream), begin, end, keep_pred);

    if (kept == 0) {
        m_size       = 0;
        m_write_head = start_idx;
        return;
    }
    if (kept == m_size) {
        return;
    }

    // Use "kept" slots in the scratch buffer for holes and survivors
    uint32_t* __restrict__ d_holes =
        thrust::raw_pointer_cast(m_scratch_indices_1.data());
    uint32_t* __restrict__ d_survivors =
        thrust::raw_pointer_cast(m_scratch_indices_2.data());

    // Disjoint Set Extraction
    // Extract "Holes" strictly from the Keep Zone [0, kept)
    auto holes_end = thrust::copy_if(thrust::cuda::par.on(stream), begin,
                                     begin + kept, d_holes, not_keep_pred);

    const auto swap_count = static_cast<uint32_t>(holes_end - d_holes);
    if (swap_count > 0) {
        // Extract "Stranded Survivors" strictly from the Discard Zone [kept,
        // size) Mathematically, the number of stranded survivors EXACTLY equals
        // the number of holes.
        thrust::copy_if(thrust::cuda::par.on(stream), begin + kept,
                        begin + m_size, d_survivors, keep_pred);

        fused_move_pairs_cuda<FoldTypeCUDA>(
            d_holes, d_survivors, thrust::raw_pointer_cast(m_leaves.data()),
            thrust::raw_pointer_cast(m_folds.data()),
            thrust::raw_pointer_cast(m_scores.data()),
            static_cast<uint32_t>(start_idx), m_capacity, swap_count,
            m_leaves_stride, m_folds_stride, stream);
        if (m_carry_report) {
            kernel_move_report<<<(swap_count + 255) / 256, 256, 0, stream>>>(
                d_holes, d_survivors,
                thrust::raw_pointer_cast(m_scores_ep.data()),
                static_cast<uint32_t>(start_idx),
                static_cast<uint32_t>(m_capacity), swap_count);
            cuda_utils::check_last_cuda_error("kernel_move_report failed");
        }
    }
    // The buffer is now perfectly packed from logical index 0 to kept-1.
    m_size       = kept;
    m_write_head = get_circular_index(kept, start_idx, m_capacity);

    error_check::check_less_equal(m_size, m_capacity,
                                  "WorldTreeCUDA: Invalid size after pruning");
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
void WorldTreeCUDA<FoldTypeCUDA>::validate_circular_buffer_state() {
    // Core invariant: total used space <= capacity
    const auto total_used = (m_size_old - m_read_consumed) + m_size;
    error_check::check_less_equal(total_used, m_capacity,
                                  "Circular buffer invariant violated: "
                                  "total_used > capacity");

    error_check::check_less_equal(m_read_consumed, m_size_old,
                                  "read_consumed cannot exceed size_old");

    error_check::check_less(m_head, m_capacity, "head must be within capacity");

    if (m_is_updating) {
        error_check::check_less(m_write_start, m_capacity,
                                "write_start must be within capacity");
        error_check::check_less(m_write_head, m_capacity,
                                "write_head must be within capacity");
    }
}

// Explicit instantiation
template class WorldTreeCUDA<float>;
template class WorldTreeCUDA<ComplexTypeCUDA>;
template void WorldTreeCUDA<float>::copy_from_circular<float>(
    const float*, SizeType, SizeType, SizeType, float*, cudaStream_t) const;

template void WorldTreeCUDA<ComplexTypeCUDA>::copy_from_circular<float>(
    const float*, SizeType, SizeType, SizeType, float*, cudaStream_t) const;

} // namespace loki::memory
