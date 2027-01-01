#pragma once

/**
 * @file branch_cuda.cuh
 * @brief The branching step that the Taylor, Chebyshev and circular bases
 * share: count the children, place them and write them out (CUDA only).
 */

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include <cub/cub.cuh>
#include <cuda/std/span>
#include <cuda_runtime.h>

#include "loki/common/types.hpp"

#include "lib/cuda/cuda_utils.cuh"
#include "lib/cuda/kernel_utils.cuh"
#include "lib/cuda/workspace_cuda.cuh"

namespace loki::core::detail {

/// Calls @p f.template operator()<N>() for N = @p n_params, which is 2, 3 or 4.
template <typename F>
decltype(auto) dispatch_poly_order(SizeType n_params, F&& f) {
    switch (n_params) {
    case 2:
        return f.template operator()<2>();
    case 3:
        return f.template operator()<3>();
    case 4:
        return f.template operator()<4>();
    default:
        throw std::invalid_argument("Unsupported n_params");
    }
}

/// Writes each child: one combination of the values its parent's parameters
/// branched into, with the last parameter varying fastest. The first kFixed
/// parameters have one value.
template <uint32_t kParams, uint32_t kFixed, uint32_t kThreadsPerBlock>
__global__ void
kernel_materialize_branches(const double* __restrict__ leaves_tree,
                            double* __restrict__ leaves_branch,
                            uint32_t* __restrict__ leaves_origins,
                            uint32_t n_leaves,
                            uint32_t n_leaves_branched,
                            SizeType branch_max,
                            memory::BranchingWorkspaceCUDAView branch_ws) {
    constexpr uint32_t kLeavesStride = (kParams + 2) * 2;

    // Strategy: Block-Cooperative Search
    __shared__ uint32_t smem_offsets[kThreadsPerBlock + 2];
    __shared__ uint32_t base_leaf_idx;

    utils::load_block_cooperative_map_device<kThreadsPerBlock>(
        smem_offsets, base_leaf_idx, branch_ws.leaf_output_offset, n_leaves);

    const uint32_t branch_ileaf = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (branch_ileaf >= n_leaves_branched) {
        return;
    }

    // Phase 3: Shared Memory Binary Search
    const uint32_t search_len =
        min(kThreadsPerBlock + 1, n_leaves - base_leaf_idx);
    const uint32_t local_leaf_idx =
        utils::binary_search_cartesian(smem_offsets, search_len, branch_ileaf);
    // Resolve actual leaf index
    const uint32_t tree_ileaf = base_leaf_idx + local_leaf_idx;
    const SizeType flat_base  = static_cast<SizeType>(tree_ileaf) * kParams;

    // Inverse mapping (Div/Mod)
    uint32_t value[kParams] = {};
    uint32_t rem            = branch_ileaf - smem_offsets[local_leaf_idx];
#pragma unroll
    for (uint32_t p = kParams - 1; p > kFixed; --p) {
        const uint32_t count = branch_ws.scratch_counts[flat_base + p];
        value[p]             = rem % count;
        rem /= count;
    }
    value[kFixed] = rem;

    const SizeType bo = static_cast<SizeType>(branch_ileaf) * kLeavesStride;
    const SizeType lo = static_cast<SizeType>(tree_ileaf) * kLeavesStride;
#pragma unroll
    for (uint32_t p = 0; p < kParams; ++p) {
        leaves_branch[bo + (2 * p)] =
            branch_ws.scratch_params[((flat_base + p) * branch_max) + value[p]];
        leaves_branch[bo + (2 * p) + 1] =
            branch_ws.scratch_dparams[flat_base + p];
    }
// copy d0 + f0 + flag (4 doubles) from parent tree
#pragma unroll
    for (uint32_t k = 2 * kParams; k < kLeavesStride; ++k) {
        leaves_branch[bo + k] = leaves_tree[lo + k];
    }
    leaves_origins[branch_ileaf] = tree_ileaf;
}

/**
 * @brief Branch a batch of leaves; returns the number of children. Waits for
 * that number, not for the children.
 *
 * @p analyze(branch_flags) launches the kernel of the basis that fills
 * @p branch_ws with each parameter's values and the leaf's child count. The
 * flags it raised are in scratch_ws.h_scalars[1] afterwards. Leaves with
 * kBranchFlagCrackle need more work by the caller, which then also sets the
 * validation mask.
 */
template <uint32_t kParams, uint32_t kFixed = 0, typename Analyze>
SizeType branch_batch_cuda(cuda::std::span<const double> leaves_tree,
                           cuda::std::span<double> leaves_branch,
                           cuda::std::span<uint32_t> leaves_origins,
                           cuda::std::span<uint8_t> validation_mask,
                           SizeType branch_max,
                           SizeType n_leaves,
                           memory::BranchingWorkspaceCUDAView branch_ws,
                           memory::CUBScratchArena& scratch_ws,
                           cudaStream_t stream,
                           Analyze&& analyze) {
    constexpr SizeType kLeavesStride    = (kParams + 2) * 2;
    constexpr SizeType kThreadsPerBlock = 256;
    const dim3 block_dim(kThreadsPerBlock);

    // Pack [n_leaves_branched, branch_flags] into the 8-byte d_minmax_out
    // scratch slot (unused during branch) for a single 8-byte D2H copy.
    auto* const d_branch_out =
        reinterpret_cast<uint32_t*>(scratch_ws.d_minmax_out);
    cuda_utils::check_cuda_call(
        cudaMemsetAsync(d_branch_out + 1, 0, sizeof(uint32_t), stream),
        "cudaMemsetAsync failed");

    // ---- Kernel 1: analyze + branch enumeration ----
    analyze(d_branch_out + 1);
    cuda_utils::check_last_cuda_error("Branch analyze kernel launch failed");

    // compute output size and offsets (leaf_output_offset)
    const utils::BranchOffsetOutIter offset_out{
        branch_ws.leaf_output_offset, branch_ws.leaf_branch_count, d_branch_out,
        0U, static_cast<uint32_t>(n_leaves - 1)};
    cuda_utils::check_cuda_call(
        cub::DeviceScan::ExclusiveSum(
            scratch_ws.cub_temp_storage, scratch_ws.cub_temp_bytes,
            branch_ws.leaf_branch_count, offset_out, n_leaves, stream),
        "cub::DeviceScan::ExclusiveSum failed");
    cuda_utils::check_cuda_call(
        cudaMemcpyAsync(scratch_ws.h_scalars, d_branch_out,
                        2 * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
        "cudaMemcpyAsync failed");
    // Unavoidable sync
    cuda_utils::check_cuda_call(cudaStreamSynchronize(stream),
                                "cudaStreamSynchronize branch kernel failed");
    const SizeType n_leaves_branched = scratch_ws.h_scalars[0];
    const uint32_t branch_flags      = scratch_ws.h_scalars[1];
    // Nothing below writes a child past the workspace: reject the batch here.
    utils::check_branch_fits(
        branch_flags, n_leaves_branched,
        utils::branch_capacity(leaves_branch, leaves_origins, validation_mask,
                               kLeavesStride),
        branch_max);
    if (n_leaves_branched == 0) {
        return 0;
    }
    const bool has_crackle = (branch_flags & utils::kBranchFlagCrackle) != 0U;

    if (n_leaves_branched == n_leaves && !has_crackle) {
        // FAST PATH: no branching. Copy, identity origins, all valid.
        const dim3 grid_copy(
            (std::max<SizeType>(n_leaves * kLeavesStride / 4, n_leaves) +
             kThreadsPerBlock - 1) /
            kThreadsPerBlock);
        cuda_utils::check_kernel_launch_params(grid_copy, block_dim);
        utils::kernel_copy_unbranched<double>
            <<<grid_copy, block_dim, 0, stream>>>(
                leaves_tree.data(), leaves_branch.data(), leaves_origins.data(),
                validation_mask.data(), static_cast<uint32_t>(n_leaves),
                static_cast<uint32_t>(kLeavesStride));
        cuda_utils::check_last_cuda_error("kernel_copy_unbranched failed");
        return n_leaves_branched;
    }

    if (!has_crackle) {
        cuda_utils::check_cuda_call(
            cudaMemsetAsync(validation_mask.data(), 1,
                            n_leaves_branched * sizeof(uint8_t), stream),
            "cudaMemsetAsync failed");
    }

    // ---- Kernel 2: materialize ----
    const dim3 grid_dim((n_leaves_branched + kThreadsPerBlock - 1) /
                        kThreadsPerBlock);
    cuda_utils::check_kernel_launch_params(grid_dim, block_dim);
    kernel_materialize_branches<kParams, kFixed, kThreadsPerBlock>
        <<<grid_dim, block_dim, 0, stream>>>(
            leaves_tree.data(), leaves_branch.data(), leaves_origins.data(),
            static_cast<uint32_t>(n_leaves),
            static_cast<uint32_t>(n_leaves_branched), branch_max, branch_ws);
    cuda_utils::check_last_cuda_error("kernel_materialize_branches failed");
    // No need to sync, the next kernel will do it
    return n_leaves_branched;
}

} // namespace loki::core::detail
