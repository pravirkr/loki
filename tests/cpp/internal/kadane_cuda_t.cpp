#ifdef LOKI_ENABLE_CUDA
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

#include "loki/common/backend.hpp"
#include "loki/common/types.hpp"
#include "loki/detection/score.hpp"

#include "lib/cuda/cuda_utils.cuh"
#include "lib/cuda/kadane_glrt_device.cuh"

using loki::SizeType;

namespace {

namespace kd = loki::detection::detail;

/// Block p scores profile p: thread 0 .. S - 1 by the runs, then one lane.
/// out: S/N, width of the runs, then of the one lane.
template <uint32_t S>
__global__ void
kernel_scan_runs(const float* folds, int n, kd::KadaneScan scan, float* out) {
    const float* e = folds + (blockIdx.x * 2 * n);
    const float* v = e + n;
    float v_tot    = 0.0F;
    for (int j = 0; j < n; ++j) {
        v_tot += v[j];
    }
    // Every term is a multiple of 2^-11, so all sums are exact.
    const kd::KadaneProfile p{.v_tot   = v_tot,
                              .mu      = 0.0F,
                              .rsqrt_v = rsqrtf(v_tot),
                              .floor_v = 0.0625F,
                              .u_max   = 0.9F * v_tot,
                              .v_empty = 0.01F};
    const uint32_t tid = threadIdx.x;
    const auto runs    = kd::kadane_scan_runs<S>(e, v, n, scan, p, scan.bias,
                                                 tid % S, tid, tid < S);
    if (tid == 0) {
        const auto one = kd::kadane_scan(e, v, n, scan, p, scan.bias);
        float* o       = out + (blockIdx.x * 4);
        o[0]           = kd::kadane_window_snr(p, runs, scan.bias);
        o[1]           = static_cast<float>(runs.w);
        o[2]           = kd::kadane_window_snr(p, one, scan.bias);
        o[3]           = static_cast<float>(one.w);
    }
}

/// S/N of thread p: noise of 64 bins with a zero sum, and the same on a
/// baseline of 2^13 per bin, which holds only 10 more bits.
__global__ void kernel_baseline(const float* noise, float* out) {
    constexpr int n = 64;
    float e[n], v[n];
    for (int k = 0; k < 2; ++k) {
        const float base = k == 0 ? 0.0F : 8192.0F;
        for (int j = 0; j < n; ++j) {
            e[j] = noise[(threadIdx.x * n) + j] + base;
            v[j] = 1.0F;
        }
        const auto p = kd::kadane_profile(base * n, n, n, 0.1F);
        const kd::KadaneScan scan{
            .bias = 0.3001F, .sign = 1.0F, .w_min = 1, .w_max = 32};
        const float beta           = kd::kadane_beta(p, scan, 8.0F);
        const auto win             = kd::kadane_scan(e, v, n, scan, p, beta);
        out[(2 * threadIdx.x) + k] = kd::kadane_window_snr(p, win, beta);
    }
}

} // namespace

TEST_CASE("A baseline does not move the Kadane score",
          "[kadane][cuda][score]") {
    if (!loki::is_available(loki::Backend::kCUDA)) {
        SKIP("CUDA backend not available");
    }
    const loki::cuda_utils::CudaSetDeviceGuard device_guard(0);
    std::mt19937 rng(5);
    std::vector<float> h(SizeType{128} * 64);
    for (SizeType j = 0; j < h.size(); j += 2) {
        // Multiples of 2^-8: exact on the baseline. Pairs of zero sum.
        h[j] =
            static_cast<float>(static_cast<int>(rng() % 1024U) - 512) / 256.0F;
        h[j + 1] = -h[j];
    }
    const thrust::device_vector<float> noise(h.begin(), h.end());
    thrust::device_vector<float> out(256);
    kernel_baseline<<<1, 128>>>(thrust::raw_pointer_cast(noise.data()),
                                thrust::raw_pointer_cast(out.data()));
    loki::cuda_utils::check_last_cuda_error("kernel_baseline failed");
    const thrust::host_vector<float> o = out;
    float most                         = 0.0F;
    for (SizeType p = 0; p < 128; ++p) {
        most = std::max(most, std::abs(o[2 * p] - o[(2 * p) + 1]));
    }
    CHECK(most < 1.0e-4F);
}

TEST_CASE("A Kadane scan split into runs finds the window of one lane",
          "[kadane][cuda][score]") {
    if (!loki::is_available(loki::Backend::kCUDA)) {
        SKIP("CUDA backend not available");
    }
    const loki::cuda_utils::CudaSetDeviceGuard device_guard(0);
    // Short stretches of bins just below and above the empty limit, so that
    // many runs start in one while a window is open.
    constexpr int kProfiles = 4000;
    constexpr int kBins     = 256;
    std::mt19937 rng(7);
    std::vector<float> h(static_cast<SizeType>(kProfiles) * 2 * kBins);
    for (int p = 0; p < kProfiles; ++p) {
        float* e = h.data() + (static_cast<SizeType>(p) * 2 * kBins);
        for (int j = 0; j < kBins; ++j) {
            const bool low = ((j + p) / 5) % 3 == 0;
            const auto r   = static_cast<int>(rng() % 1024U) - 512;
            e[j]           = static_cast<float>(r) / (low ? 2048.0F : 256.0F);
            e[kBins + j] =
                low ? (rng() % 4U == 0 ? 1.0F / 64 : 1.0F / 128) : 1.0F;
        }
    }
    const thrust::device_vector<float> folds(h.begin(), h.end());
    thrust::device_vector<float> out(static_cast<SizeType>(kProfiles) * 4);
    const auto check = [&](auto kernel, float sign, uint32_t w_min) {
        kernel<<<kProfiles, 32>>>(
            thrust::raw_pointer_cast(folds.data()), kBins,
            kd::KadaneScan{
                .bias = 0.25F, .sign = sign, .w_min = w_min, .w_max = 76},
            thrust::raw_pointer_cast(out.data()));
        loki::cuda_utils::check_last_cuda_error("kernel_scan_runs failed");
        const thrust::host_vector<float> o = out;
        int differ                         = 0;
        for (int p = 0; p < kProfiles; ++p) {
            const float* q = o.data() + (static_cast<SizeType>(p) * 4);
            differ += (q[0] != q[2] || q[1] != q[3]) ? 1 : 0;
        }
        CHECK(differ == 0);
    };
    check(kernel_scan_runs<4>, 1.0F, 1);
    check(kernel_scan_runs<8>, 1.0F, 1);
    check(kernel_scan_runs<32>, 1.0F, 1);
    check(kernel_scan_runs<8>, -1.0F, 20);
}

TEST_CASE("Folds on the device score in a score mode as folds on the host",
          "[cuda][score]") {
    if (!loki::is_available(loki::Backend::kCUDA)) {
        SKIP("needs a CUDA device");
    }
    constexpr SizeType kProfiles = 16;
    constexpr SizeType kBins     = 64;
    std::mt19937 rng(7);
    std::normal_distribution<float> normal;
    std::vector<float> folds(kProfiles * 2 * kBins, 1.0F);
    for (SizeType p = 0; p < kProfiles; ++p) {
        std::generate_n(folds.begin() +
                            static_cast<std::ptrdiff_t>(p * 2 * kBins),
                        kBins, [&] { return normal(rng); });
    }
    const std::vector<SizeType> widths{1, 2, 4, 8, 12};
    const auto mode = loki::detection::ScoreMode::kDoubleBoxcarGlrt;
    std::vector<float> expected(kProfiles);
    loki::detection::snr_boxcar_3d_max(
        folds, widths, expected, kProfiles, kBins, mode, 0.5F,
        loki::Exec{.backend = loki::Backend::kCUDA});

    const thrust::device_vector<float> folds_d(folds.begin(), folds.end());
    const thrust::device_vector<uint32_t> widths_d(widths.begin(),
                                                   widths.end());
    thrust::device_vector<float> scores_d(kProfiles);
    const loki::Device device{.backend = loki::Backend::kCUDA, .id = 0};
    loki::detection::snr_boxcar_3d_max(
        loki::DeviceSpan<const float>(thrust::raw_pointer_cast(folds_d.data()),
                                      folds_d.size(), device),
        loki::DeviceSpan<const uint32_t>(
            thrust::raw_pointer_cast(widths_d.data()), widths_d.size(), device),
        loki::DeviceSpan<float>(thrust::raw_pointer_cast(scores_d.data()),
                                scores_d.size(), device),
        kProfiles, kBins, mode, 0.5F);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<float> scores(kProfiles);
    thrust::copy(scores_d.begin(), scores_d.end(), scores.begin());
    CHECK(scores == expected);
}

#endif // LOKI_ENABLE_CUDA
