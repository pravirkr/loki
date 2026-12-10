#ifdef LOKI_ENABLE_CUDA
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <numeric>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cuda/std/span>
#include <cuda/std/utility>
#include <cuda_runtime.h>
#include <thrust/copy.h>
#include <thrust/device_vector.h>

#include "loki/common/backend.hpp"
#include "loki/common/types.hpp"

#include "lib/core/circular.hpp"
#include "lib/cuda/circular_cuda.cuh"
#include "lib/cuda/cuda_utils.cuh"
#include "lib/detail/psr_utils.hpp"

using Catch::Matchers::WithinRel;
using loki::Backend;
using loki::ParamLimit;
using loki::SizeType;

// The GPU counterpart of circular_mask_t.cpp: the CUDA resolve, ascend
// resolve and transform must class each leaf as the CPU does, so a crackle
// within round-off of zero takes the Taylor path on both.

namespace {

constexpr SizeType kParams       = 5;
constexpr SizeType kLeavesStride = (kParams + 2) * 2;
constexpr double kSignificance   = 2.0;
constexpr SizeType kNbins        = 64;
constexpr SizeType kNAccel       = 101;
constexpr SizeType kNFreq        = 4001;
// CPU and GPU differ by round-off only (libm against CUDA sin/cos, FMA), far
// below these; a leaf resolved on the wrong path misses by many bins.
constexpr double kPhaseTolBins = 1e-3;
constexpr double kRelTol       = 1e-9;

const std::array<ParamLimit, kParams> kLimits = {
    {{-1e-6, 1e-6}, {-1e-3, 1e-3}, {-1.0, 1.0}, {-50.0, 50.0}, {99.0, 101.0}}};
constexpr std::pair<double, double> kCoordCur  = {0.0, 400.0};
constexpr std::pair<double, double> kCoordInit = {-206.1, 100.0};
constexpr std::pair<double, double> kCoordAdd  = {412.3, 100.0};

struct Leaf {
    double crackle, dcrackle, snap, dsnap, jerk, djerk, accel, daccel;
};

// A leaf in the crackle hole: snap insignificant, jerk at 37 steps.
constexpr Leaf kHole = {.crackle  = 0.0,
                        .dcrackle = 6.99e-8,
                        .snap     = 0.0,
                        .dsnap    = 8.34e-6,
                        .jerk     = 4.5032e-2,
                        .djerk    = 1.23e-3,
                        .accel    = 11.255,
                        .daccel   = 0.147};

// Leaf 0 has a round-off crackle and leaf 1 an exact zero, so both are
// Taylor; then a real crackle child, a circular snap leaf, and the three
// children of a crackle split around zero, each with both signs of jerk.
std::vector<double> make_leaves() {
    std::vector<Leaf> leaves;
    auto residue    = kHole;
    residue.crackle = -1.4036e-24;
    residue.snap    = -3.5081e-22;
    leaves.push_back(residue);
    leaves.push_back(kHole);
    auto real    = kHole;
    real.crackle = -kHole.dcrackle / 2.0;
    leaves.push_back(real);
    auto snap = kHole;
    snap.snap = -10.0 * kHole.dsnap;
    leaves.push_back(snap);
    constexpr SizeType kChildren = 3;
    std::array<double, kChildren> children{};
    loki::psr_utils::branch_crackle_padded(
        children, 0.0, kChildren * kHole.dcrackle, kChildren);
    for (const auto c : children) {
        auto leaf    = kHole;
        leaf.crackle = c;
        leaves.push_back(leaf);
        leaf.jerk = -leaf.jerk;
        leaves.push_back(leaf);
    }
    // A non-zero velocity: the moving-grid resolve picks the frequency cell
    // from the leaf's absolute velocity, which both backends must agree on.
    constexpr double kVelocity = 750.0;
    std::vector<double> out;
    for (const auto& l : leaves) {
        const std::array<double, kLeavesStride> row = {
            l.crackle, l.dcrackle, l.snap, l.dsnap, l.jerk, l.djerk, l.accel,
            l.daccel,  kVelocity,  1.0e3,  0.0,     0.0,    100.0,   0.0};
        out.insert(out.end(), row.begin(), row.end());
    }
    return out;
}

template <typename T>
std::vector<T> to_host(const thrust::device_vector<T>& d) {
    std::vector<T> h(d.size());
    thrust::copy(d.begin(), d.end(), h.begin());
    return h;
}

void sync_device() {
    loki::cuda_utils::check_cuda_call(cudaDeviceSynchronize(),
                                      "circular mask test sync failed");
    REQUIRE(cudaGetLastError() == cudaSuccess);
}

double phase_distance(double a, double b) {
    const double d = std::abs(a - b);
    return std::min(d, static_cast<double>(kNbins) - d);
}

void check_resolved(const std::vector<SizeType>& idx_cpu,
                    const std::vector<float>& phase_cpu,
                    const std::vector<uint32_t>& idx_gpu,
                    const std::vector<float>& phase_gpu) {
    REQUIRE(idx_cpu.size() == idx_gpu.size());
    for (SizeType i = 0; i < idx_cpu.size(); ++i) {
        INFO("output " << i);
        CHECK(idx_gpu[i] == idx_cpu[i]);
        CHECK(phase_distance(phase_gpu[i], phase_cpu[i]) <= kPhaseTolBins);
    }
}

} // namespace

TEST_CASE("CUDA circular resolve classes leaves as the CPU does",
          "[circular][cuda]") {
    if (!loki::is_available(Backend::kCUDA)) {
        SKIP("needs a CUDA build");
    }
    const loki::cuda_utils::CudaSetDeviceGuard device_guard(0);
    const auto leaves       = make_leaves();
    const SizeType n_leaves = leaves.size() / kLeavesStride;

    std::vector<SizeType> idx_cpu(n_leaves);
    std::vector<float> phase_cpu(n_leaves);
    loki::core::circ_taylor_resolve_batch(
        leaves, idx_cpu, phase_cpu, kLimits, kCoordAdd, kCoordCur, kCoordInit,
        kNAccel, kNFreq, kNbins, n_leaves, kSignificance);

    const thrust::device_vector<double> leaves_d(leaves);
    const thrust::device_vector<uint8_t> mask_d(n_leaves, 1);
    const thrust::device_vector<ParamLimit> limits_d(kLimits.begin(),
                                                     kLimits.end());
    thrust::device_vector<uint32_t> idx_d(n_leaves);
    thrust::device_vector<float> phase_d(n_leaves);
    loki::core::circ_taylor_resolve_batch_cuda(
        loki::cuda_utils::as_span(leaves_d), loki::cuda_utils::as_span(mask_d),
        loki::cuda_utils::as_span(idx_d), loki::cuda_utils::as_span(phase_d),
        loki::cuda_utils::as_span(limits_d), kCoordAdd, kCoordCur, kCoordInit,
        kNAccel, kNFreq, kNbins, n_leaves, kSignificance, nullptr);
    sync_device();
    const auto idx_gpu   = to_host(idx_d);
    const auto phase_gpu = to_host(phase_d);
    check_resolved(idx_cpu, phase_cpu, idx_gpu, phase_gpu);
    // The round-off crackle resolves as the exact zero does
    CHECK(idx_gpu[0] == idx_gpu[1]);
    CHECK(phase_distance(phase_gpu[0], phase_gpu[1]) <= kPhaseTolBins);
}

TEST_CASE("CUDA circular ascend resolve classes leaves as the CPU does",
          "[circular][cuda]") {
    if (!loki::is_available(Backend::kCUDA)) {
        SKIP("needs a CUDA build");
    }
    const loki::cuda_utils::CudaSetDeviceGuard device_guard(0);
    const auto leaves       = make_leaves();
    const SizeType n_leaves = leaves.size() / kLeavesStride;
    const std::array<std::pair<double, double>, 2> segments = {kCoordInit,
                                                               kCoordAdd};
    const SizeType n_out = n_leaves * segments.size();

    std::vector<SizeType> idx_cpu(n_out);
    std::vector<float> phase_cpu(n_out);
    loki::core::circ_taylor_ascend_resolve_batch(
        leaves, idx_cpu, phase_cpu, kLimits, segments, kCoordCur, kNAccel,
        kNFreq, kNbins, n_leaves, segments.size(), kSignificance);

    const thrust::device_vector<double> leaves_d(leaves);
    const thrust::device_vector<ParamLimit> limits_d(kLimits.begin(),
                                                     kLimits.end());
    std::vector<cuda::std::pair<double, double>> segments_h;
    for (const auto& [t0, scale] : segments) {
        segments_h.emplace_back(t0, scale);
    }
    const thrust::device_vector<cuda::std::pair<double, double>> segments_d(
        segments_h);
    thrust::device_vector<uint32_t> idx_d(n_out);
    thrust::device_vector<float> phase_d(n_out);
    loki::core::circ_taylor_ascend_resolve_batch_cuda(
        loki::cuda_utils::as_span(leaves_d), loki::cuda_utils::as_span(idx_d),
        loki::cuda_utils::as_span(phase_d), loki::cuda_utils::as_span(limits_d),
        loki::cuda_utils::as_span(segments_d), kCoordCur, kNAccel, kNFreq,
        kNbins, n_leaves, segments.size(), kSignificance, nullptr);
    sync_device();
    check_resolved(idx_cpu, phase_cpu, to_host(idx_d), to_host(phase_d));
}

TEST_CASE("CUDA circular transform classes leaves as the CPU does",
          "[circular][cuda]") {
    if (!loki::is_available(Backend::kCUDA)) {
        SKIP("needs a CUDA build");
    }
    const loki::cuda_utils::CudaSetDeviceGuard device_guard(0);
    const auto leaves       = make_leaves();
    const SizeType n_leaves = leaves.size() / kLeavesStride;

    auto leaves_cpu = leaves;
    std::vector<SizeType> indices(n_leaves);
    std::iota(indices.begin(), indices.end(), SizeType{0});
    std::array<SizeType, 2> counts_cpu{};
    loki::core::circ_taylor_transform_batch(leaves_cpu, indices, kCoordAdd,
                                            kCoordCur, n_leaves, false,
                                            kSignificance, &counts_cpu);

    thrust::device_vector<double> leaves_d(leaves);
    const thrust::device_vector<uint8_t> mask_d(n_leaves, 1);
    thrust::device_vector<unsigned long long> counts_d(2, 0);
    loki::core::circ_taylor_transform_batch_cuda(
        loki::cuda_utils::as_span(leaves_d), loki::cuda_utils::as_span(mask_d),
        kCoordAdd, kCoordCur, n_leaves, false, kSignificance, nullptr,
        thrust::raw_pointer_cast(counts_d.data()));
    sync_device();
    // Both backends count the leaves they propagate as orbits alike.
    const auto counts_gpu = to_host(counts_d);
    CHECK(counts_gpu[0] == counts_cpu[0]);
    CHECK(counts_gpu[1] == counts_cpu[1]);
    CHECK(counts_cpu[0] + counts_cpu[1] > 0);
    const auto leaves_gpu = to_host(leaves_d);
    for (SizeType i = 0; i < leaves_cpu.size(); ++i) {
        INFO("leaf " << i / kLeavesStride << ", slot " << i % kLeavesStride);
        CHECK_THAT(leaves_gpu[i], WithinRel(leaves_cpu[i], kRelTol));
    }
}
TEST_CASE("CUDA circular validation with p_orb_max keeps the CPU's leaves",
          "[circular][cuda]") {
    if (!loki::is_available(Backend::kCUDA)) {
        SKIP("needs a CUDA build");
    }
    const loki::cuda_utils::CudaSetDeviceGuard device_guard(0);
    // (snap, dsnap, accel, daccel) around omega_min^2 = 1e-4 at k = 5; see
    // the CPU test in circular_mask_t.cpp.
    constexpr double kOmegaMinSq                   = 1e-4;
    constexpr double kValidSig                     = 5.0;
    const std::vector<std::array<double, 4>> cells = {
        {0.0, 1e-7, 1.0, 0.01},     {-2e-4, 1e-6, 1.0, 0.01},
        {-0.9e-4, 2e-6, 1.0, 0.01}, {-0.9e-4, 1e-7, 1.0, 0.01},
        {0.0, 1e-7, 0.03, 0.01},    {0.0, 1e-4, 1.0, 0.01},
        {0.0, 1e-7, -1.0, 0.01},    {2e-4, 1e-6, -1.0, 0.01}};
    const SizeType n_leaves = cells.size();
    std::vector<double> leaves(n_leaves * kLeavesStride, 0.0);
    for (SizeType i = 0; i < n_leaves; ++i) {
        const SizeType lo = i * kLeavesStride;
        leaves[lo + 2]    = cells[i][0];
        leaves[lo + 3]    = cells[i][1];
        leaves[lo + 6]    = cells[i][2];
        leaves[lo + 7]    = cells[i][3];
        leaves[lo + 12]   = 100.0;
    }
    for (const double omega_min_sq : {kOmegaMinSq, 0.0}) {
        INFO("omega_min_sq " << omega_min_sq);
        auto leaves_cpu = leaves;
        std::vector<SizeType> kept(n_leaves);
        std::iota(kept.begin(), kept.end(), SizeType{0});
        kept.resize(loki::core::circ_taylor_validate_batch(
            leaves_cpu, kept, n_leaves, 1e-5, omega_min_sq, 1e6, kValidSig));

        const thrust::device_vector<double> leaves_d(leaves);
        thrust::device_vector<uint8_t> mask_d(n_leaves, 0);
        loki::core::circ_taylor_validate_async_cuda(
            loki::cuda_utils::as_span(leaves_d),
            loki::cuda_utils::as_span(mask_d), n_leaves, 1e-5, omega_min_sq,
            1e6, kValidSig, nullptr);
        sync_device();
        const auto mask = to_host(mask_d);
        std::vector<SizeType> kept_gpu;
        for (SizeType i = 0; i < n_leaves; ++i) {
            if (mask[i] != 0U) {
                kept_gpu.push_back(i);
            }
        }
        CHECK(kept_gpu == kept);
        CHECK(kept.size() == (omega_min_sq > 0.0 ? n_leaves - 3 : n_leaves));
    }
}
TEST_CASE("CUDA circular orbit checks keep the CPU's leaves",
          "[circular][cuda]") {
    if (!loki::is_available(Backend::kCUDA)) {
        SKIP("needs a CUDA build");
    }
    const loki::cuda_utils::CudaSetDeviceGuard device_guard(0);
    // (snap, dsnap, accel, daccel) on both sides of the p_orb_min and mass
    // limits at k = 5; see the CPU test in circular_mask_t.cpp.
    constexpr double kValidSig = 5.0;
    struct Case {
        double p_orb_min, x_mass;
        std::vector<std::array<double, 4>> cells;
        std::vector<SizeType> kept;
    };
    const std::vector<Case> cases = {
        {2.0 * std::numbers::pi / 0.01,
         1e6,
         {{-2e-4, 1e-6, 1.0, 0.01},
          {-1.2e-4, 1e-6, 1.0, 0.01},
          {-1.08e-4, 1e-6, 1.0, 0.01},
          {-0.9e-4, 1e-6, 1.0, 0.01}},
         {2, 3}},
        {1e-5,
         1000.0,
         {{-4e-4, 1e-7, 4.0, 0.01},
          {-2.3e-4, 1e-6, 2.3, 0.05},
          {-2e-4, 1e-6, 2.0, 0.05}},
         {1, 2}},
    };
    for (const auto& c : cases) {
        INFO("p_orb_min " << c.p_orb_min << " x_mass " << c.x_mass);
        const SizeType n_leaves = c.cells.size();
        std::vector<double> leaves(n_leaves * kLeavesStride, 0.0);
        for (SizeType i = 0; i < n_leaves; ++i) {
            const SizeType lo = i * kLeavesStride;
            leaves[lo + 2]    = c.cells[i][0];
            leaves[lo + 3]    = c.cells[i][1];
            leaves[lo + 6]    = c.cells[i][2];
            leaves[lo + 7]    = c.cells[i][3];
            leaves[lo + 12]   = 100.0;
        }
        auto leaves_cpu = leaves;
        std::vector<SizeType> kept(n_leaves);
        std::iota(kept.begin(), kept.end(), SizeType{0});
        kept.resize(loki::core::circ_taylor_validate_batch(
            leaves_cpu, kept, n_leaves, c.p_orb_min, 0.0, c.x_mass, kValidSig));

        const thrust::device_vector<double> leaves_d(leaves);
        thrust::device_vector<uint8_t> mask_d(n_leaves, 0);
        loki::core::circ_taylor_validate_async_cuda(
            loki::cuda_utils::as_span(leaves_d),
            loki::cuda_utils::as_span(mask_d), n_leaves, c.p_orb_min, 0.0,
            c.x_mass, kValidSig, nullptr);
        sync_device();
        const auto mask = to_host(mask_d);
        std::vector<SizeType> kept_gpu;
        for (SizeType i = 0; i < n_leaves; ++i) {
            if (mask[i] != 0U) {
                kept_gpu.push_back(i);
            }
        }
        CHECK(kept == c.kept);
        CHECK(kept_gpu == kept);
    }
}

TEST_CASE("CUDA crackle-jerk validation matches CPU", "[circular][cuda]") {
    if (!loki::is_available(Backend::kCUDA)) {
        SKIP("needs a CUDA build");
    }
    const loki::cuda_utils::CudaSetDeviceGuard device_guard(0);
    constexpr double kValidSig = 5.0;
    struct Case {
        double p_orb_min, omega_min_sq, x_mass;
        std::vector<std::array<double, 4>> cells; // (c, dc, j, dj)
        std::vector<SizeType> kept;
    };
    const std::vector<Case> cases = {
        {1e-5,
         0.0,
         1e12,
         {{+2e-4, 1e-6, +1.0, 0.01},
          {-2e-4, 1e-6, +1.0, 0.01},
          {+2e-6, 1e-6, +1.0, 0.01}},
         {1, 2}},
        {2.0 * std::numbers::pi / 0.01,
         0.0,
         1e12,
         {{-2e-4, 1e-6, 1.0, 0.01},
          {-1.2e-4, 1e-6, 1.0, 0.01},
          {-1.08e-4, 1e-6, 1.0, 0.01},
          {-0.9e-4, 1e-6, 1.0, 0.01}},
         {2, 3}},
        {1e-5,
         1e-4,
         1e12,
         {{0.0, 1e-7, 1.0, 0.01},
          {-2e-4, 1e-6, 1.0, 0.01},
          {-0.9e-4, 2e-6, 1.0, 0.01},
          {-0.9e-4, 1e-7, 1.0, 0.01},
          {0.0, 1e-7, 0.03, 0.01}},
         {1, 2, 4}},
        {1e-5,
         0.0,
         1e5,
         {{-3.0e-4, 1e-7, 3.0, 0.01},
          {-2.3e-4, 1e-6, 2.3, 0.05},
          {-1.5e-4, 1e-6, 1.5, 0.05}},
         {1, 2}},
    };
    for (const auto& c : cases) {
        const SizeType n_leaves = c.cells.size();
        std::vector<double> leaves(n_leaves * kLeavesStride, 0.0);
        for (SizeType i = 0; i < n_leaves; ++i) {
            const SizeType lo = i * kLeavesStride;
            leaves[lo + 0]    = c.cells[i][0];
            leaves[lo + 1]    = c.cells[i][1];
            leaves[lo + 4]    = c.cells[i][2];
            leaves[lo + 5]    = c.cells[i][3];
            leaves[lo + 12]   = 100.0;
        }
        auto leaves_cpu = leaves;
        std::vector<SizeType> kept(n_leaves);
        std::iota(kept.begin(), kept.end(), SizeType{0});
        kept.resize(loki::core::circ_taylor_validate_batch(
            leaves_cpu, kept, n_leaves, c.p_orb_min, c.omega_min_sq, c.x_mass,
            kValidSig));

        const thrust::device_vector<double> leaves_d(leaves);
        thrust::device_vector<uint8_t> mask_d(n_leaves, 0);
        loki::core::circ_taylor_validate_async_cuda(
            loki::cuda_utils::as_span(leaves_d),
            loki::cuda_utils::as_span(mask_d), n_leaves, c.p_orb_min,
            c.omega_min_sq, c.x_mass, kValidSig, nullptr);
        sync_device();
        const auto mask = to_host(mask_d);
        std::vector<SizeType> kept_gpu;
        for (SizeType i = 0; i < n_leaves; ++i) {
            if (mask[i] != 0U) {
                kept_gpu.push_back(i);
            }
        }
        CHECK(kept == c.kept);
        CHECK(kept_gpu == kept);
    }

    // Outside the hole (physical snap & accel significant at
    // propagator_significance), stale crackle must not kill on CPU or GPU.
    {
        std::vector<double> leaves(2 * kLeavesStride, 0.0);
        // Leaf 0: outside hole, stale unphysical crackle -> kept
        leaves[0]  = +2e-4;
        leaves[1]  = 1e-6;
        leaves[2]  = -2e-4;
        leaves[3]  = 1e-6;
        leaves[4]  = +1.0;
        leaves[5]  = 0.01;
        leaves[6]  = +1.0;
        leaves[7]  = 0.01;
        leaves[12] = 100.0;
        // Leaf 1: in hole (snap insignificant), unphysical crackle -> killed
        leaves[kLeavesStride + 0]  = +2e-4;
        leaves[kLeavesStride + 1]  = 1e-6;
        leaves[kLeavesStride + 2]  = 0.0;
        leaves[kLeavesStride + 3]  = 1e-4;
        leaves[kLeavesStride + 4]  = +1.0;
        leaves[kLeavesStride + 5]  = 0.01;
        leaves[kLeavesStride + 6]  = +1.0;
        leaves[kLeavesStride + 7]  = 0.01;
        leaves[kLeavesStride + 12] = 100.0;

        auto leaves_cpu = leaves;
        std::vector<SizeType> kept{0, 1};
        kept.resize(loki::core::circ_taylor_validate_batch(
            leaves_cpu, kept, 2, 1e-5, 0.0, 1e12, kValidSig, kSignificance));

        const thrust::device_vector<double> leaves_d(leaves);
        thrust::device_vector<uint8_t> mask_d(2, 0);
        loki::core::circ_taylor_validate_async_cuda(
            loki::cuda_utils::as_span(leaves_d),
            loki::cuda_utils::as_span(mask_d), 2, 1e-5, 0.0, 1e12, kValidSig,
            nullptr, kSignificance);
        sync_device();
        const auto mask = to_host(mask_d);
        std::vector<SizeType> kept_gpu;
        for (SizeType i = 0; i < 2; ++i) {
            if (mask[i] != 0U) {
                kept_gpu.push_back(i);
            }
        }
        CHECK(kept == std::vector<SizeType>{0});
        CHECK(kept_gpu == kept);
    }
}
#endif // LOKI_ENABLE_CUDA
