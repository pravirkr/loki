#include <catch2/catch_test_macros.hpp>

#include "loki/common/types.hpp"

#include "lib/detail/index_limits.hpp"

#ifdef LOKI_ENABLE_CUDA
#include <cuda_runtime.h>

#include "loki/common/backend.hpp"

#include "lib/cuda/coord_cuda.cuh"
#include "lib/cuda/cuda_utils.cuh"
#include "lib/cuda/ffa_score_cuda.cuh"
#include "lib/cuda/kernels_cuda.cuh"
#endif // LOKI_ENABLE_CUDA

using loki::index_limits::chunk_exceeds_cuda_index_limits;
using loki::index_limits::ChunkIndexUsage;

TEST_CASE("CUDA chunk index guard trips on oversized buffers",
          "[index_limits]") {
    ChunkIndexUsage ok{1000, 100, 64, 8, 32, 512};
    REQUIRE_FALSE(chunk_exceeds_cuda_index_limits(ok));

    ChunkIndexUsage huge_buffer{1ULL << 32U, 10, 64, 8, 10, 512};
    REQUIRE(chunk_exceeds_cuda_index_limits(huge_buffer));
}

TEST_CASE("CUDA chunk index guard is exact at the 31- and 32-bit limits",
          "[index_limits]") {
    using loki::SizeType;
    constexpr SizeType k31 = SizeType{1} << 31U;
    constexpr SizeType k32 = SizeType{1} << 32U;
    const auto exceeds     = [](const ChunkIndexUsage& u) {
        return chunk_exceeds_cuda_index_limits(u);
    };
    const ChunkIndexUsage small{1, 1, 1, 1, 1, 1};

    auto buffer        = small;
    buffer.buffer_size = k31 + 1;
    CHECK_FALSE(exceeds(buffer));
    buffer.buffer_size = k32 - 1;
    CHECK_FALSE(exceeds(buffer));
    buffer.buffer_size = k32 + 1;
    CHECK(exceeds(buffer));

    // Signed fold offsets, 2 * ncoords * nbins, unless scored on chip.
    auto folds    = small;
    folds.ncoords = (k31 / 2) - 1;
    CHECK_FALSE(exceeds(folds));
    folds.ncoords = k31 / 2;
    CHECK(exceeds(folds));
    folds.fused_score = true;
    CHECK_FALSE(exceeds(folds));
    folds.ncoords = k32 + 1;
    CHECK(exceeds(folds));

    auto phases        = small;
    phases.nfreqs      = k31 + 1;
    phases.segment_len = 1;
    CHECK_FALSE(exceeds(phases));
    phases.segment_len = 2;
    CHECK(exceeds(phases));
}

#ifdef LOKI_ENABLE_CUDA
TEST_CASE("CUDA kernels reject sizes past their 32-bit indices",
          "[index_limits][cuda]") {
    // The checks come before the launch, so no buffer is needed.
    if (!loki::is_available(loki::Backend::kCUDA)) {
        SKIP("needs CUDA");
    }
    using loki::SizeType;
    constexpr SizeType k31 = SizeType{1} << 31U;
    constexpr SizeType k32 = SizeType{1} << 32U;
    const loki::cuda_utils::CudaSetDeviceGuard guard(0);

    const auto merge = [](SizeType ncoords_cur, SizeType ncoords_prev,
                          SizeType nsegments, SizeType nbins_f) {
        loki::core::ffa_complex_iter_freq_sweep_cuda(
            nullptr, nullptr, loki::coord::FFACoordFreqDPtrs{}, ncoords_cur,
            ncoords_prev, nsegments, nbins_f, /*nbins=*/64, nullptr);
    };
    CHECK_THROWS(merge(k32 + 1, 1, 1, 1));
    CHECK_THROWS(merge(1, k32 + 1, 1, 1));
    CHECK_THROWS(merge(1, 1, k31 + 1, 1));
    CHECK_THROWS(merge(1, 1, 1, k31 + 1));

    const auto shift_add = [](SizeType nbins, SizeType n_leaves) {
        loki::core::shift_add_linear_batch_cuda(
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nbins, n_leaves, /*physical_start_idx=*/0, /*capacity=*/1, nullptr);
    };
    // 2^32 bins would wrap the kernel's work count to zero.
    CHECK_THROWS(shift_add(2, k31));
    CHECK_THROWS(shift_add(1, k32 + 1));
    CHECK(cudaGetLastError() == cudaSuccess);
}
#endif // LOKI_ENABLE_CUDA
