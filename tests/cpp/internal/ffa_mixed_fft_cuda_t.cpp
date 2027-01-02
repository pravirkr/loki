#ifdef LOKI_ENABLE_CUDA
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <cuda_runtime.h>
#include <thrust/device_vector.h>

#include "loki/common/backend.hpp"

#include "lib/cuda/cuda_utils.cuh"
#include "lib/cuda/ffa_mixed_fft.cuh"
#include "lib/cuda/ffa_score_cuda.cuh"

// The inverse FFT of the fused FFA kernels against a DFT in double, for a
// variance far above the signal in the same complex transform, as in a long
// search. nvcc compiles this file.

using namespace loki::core::detail; // NOLINT(google-build-using-namespace)

namespace {

template <uint32_t T>
__global__ __launch_bounds__(T) void kernel_inverse(
    MixedFFT f, const float2* __restrict__ spectra, float* __restrict__ out) {
    extern __shared__ __align__(16) unsigned char smem[]; // NOLINT
    auto* buf            = reinterpret_cast<float2*>(smem);
    auto* rows           = reinterpret_cast<float*>(smem);
    const uint32_t nf    = (f.n / 2) + 1;
    const uint32_t pitch = f.n | 1U;
    for (uint32_t t = threadIdx.x; t < f.fit * nf; t += T) {
        const uint32_t q = t / nf;
        const uint32_t k = t % nf;
        const float2* x  = spectra + (q * 2 * nf);
        mixed_put(f, buf + (q * f.size), k, x[k], x[nf + k]);
    }
    __syncthreads();
    mixed_inverse<T>(f, buf, rows, pitch, 1.0F, f.fit, threadIdx.x);
    __syncthreads();
    for (uint32_t t = threadIdx.x; t < f.fit * 2 * f.n; t += T) {
        out[t] = rows[((t / f.n) * pitch) + (t % f.n)];
    }
}

} // namespace

TEST_CASE("The inverse FFT of the fused FFA kernels matches a DFT in double",
          "[ffa][cuda][fft]") {
    if (!loki::is_available(loki::Backend::kCUDA)) {
        SKIP("CUDA backend not available");
    }
    const loki::cuda_utils::CudaSetDeviceGuard device_guard(0);
    constexpr float kV = 1.0e6F; // per bin; e has a deviation near 1000
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.0F, 1000.0F);
    // Every radix, one to three passes, and Bluestein's algorithm.
    for (const uint32_t n :
         {2U,   3U,   4U,   5U,   6U,    7U,    8U,    9U,    10U,  11U,
          12U,  13U,  14U,  15U,  16U,   17U,   48U,   54U,   121U, 182U,
          243U, 365U, 500U, 547U, 1000U, 1024U, 1500U, 2039U, 4096U}) {
        MixedFFT f       = make_mixed_fft(n);
        const auto table = loki::core::ffa_fourier_fft_table(n);
        const thrust::device_vector<loki::ComplexTypeCUDA> table_d(
            table.begin(), table.end());
        f.table = reinterpret_cast<const float2*>(
            thrust::raw_pointer_cast(table_d.data()));
        const uint32_t nf = (n / 2) + 1;
        std::vector<float2> spectra(std::size_t{2} * f.fit * nf, float2{});
        for (uint32_t q = 0; q < f.fit; ++q) {
            for (uint32_t k = 0; k < nf; ++k) {
                spectra[(q * 2 * nf) + k] = {normal(rng), normal(rng)};
            }
            spectra[((q * 2) + 1) * nf] = {kV, 0.0F};
        }
        const thrust::device_vector<float2> spectra_d(spectra.begin(),
                                                      spectra.end());
        thrust::device_vector<float> out_d(std::size_t{2} * f.fit * n);
        const auto kernel = f.threads == kMixedThreads
                                ? kernel_inverse<kMixedThreads>
                                : kernel_inverse<kMixedThreadsMany>;
        const auto smem   = static_cast<int>(f.fit * f.size * sizeof(float2));
        loki::cuda_utils::set_kernel_dynamic_smem(kernel, smem);
        kernel<<<1, f.threads, smem>>>(
            f, thrust::raw_pointer_cast(spectra_d.data()),
            thrust::raw_pointer_cast(out_d.data()));
        loki::cuda_utils::check_last_cuda_error("kernel_inverse failed");
        const std::vector<float> out(out_d.begin(), out_d.end());

        double err_e = 0.0;
        double err_v = 0.0;
        double sum_e = 0.0;
        for (uint32_t q = 0; q < f.fit; ++q) {
            for (uint32_t j = 0; j < n; ++j) {
                double e = 0.0;
                for (uint32_t k = 0; k < nf; ++k) {
                    const float2 x = spectra[(q * 2 * nf) + k];
                    const double a = 2.0 * std::numbers::pi * (k * j % n) / n;
                    const bool single = k == 0 || 2 * k == n;
                    e +=
                        single
                            ? x.x * std::cos(a)
                            : 2.0 * ((x.x * std::cos(a)) - (x.y * std::sin(a)));
                }
                const float* row = out.data() + (std::size_t{2} * q * n) + j;
                err_e += (row[0] - e) * (row[0] - e);
                err_v += (row[n] - kV) * (row[n] - kV);
                sum_e += e * e;
            }
        }
        const double sum_v = 1.0 * f.fit * n * kV * kV;
        INFO("n " << n << " m " << f.m << ": relative errors of e "
                  << std::sqrt(err_e / sum_e) << ", of v "
                  << std::sqrt(err_v / sum_v));
        // A direct transform keeps the constant V out of e exactly.
        CHECK(std::sqrt(err_e) < 3.0e-7 * std::sqrt(f.chirp() ? sum_v : sum_e));
        CHECK(std::sqrt(err_v) < 3.0e-7 * std::sqrt(sum_v));
    }
}
#endif
