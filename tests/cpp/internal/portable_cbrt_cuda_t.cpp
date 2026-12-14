#ifdef LOKI_ENABLE_CUDA
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <cuda_runtime.h>
#include <thrust/copy.h>
#include <thrust/device_vector.h>

#include "loki/common/types.hpp"

#include "lib/io/preprocess_robust.hpp"

// portable_cbrt() (the cube root of the bad-block statistics) gives the
// same bits on the device as in the library's host code, within 4 ulp of the
// root. nvcc compiles this file.

using loki::SizeType;
using loki::io::detail::portable_cbrt;
using loki::io::detail::portable_cbrt_host;

namespace {

bool cuda_device_available() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

__global__ void
kernel_cbrt(const double* __restrict__ x, SizeType n, double* __restrict__ y) {
    const SizeType i = (blockIdx.x * SizeType{blockDim.x}) + threadIdx.x;
    if (i < n) {
        y[i] = portable_cbrt(x[i]);
    }
}

std::int64_t ulp_distance(double a, double b) {
    const auto ia = std::bit_cast<std::int64_t>(a);
    const auto ib = std::bit_cast<std::int64_t>(b);
    return ia > ib ? ia - ib : ib - ia;
}

} // namespace

TEST_CASE("portable_cbrt: device == host, within 4 ulp", "[io][stages]") {
    std::mt19937_64 rng(5);
    std::uniform_real_distribution<double> lg(-300.0, 300.0);
    std::uniform_real_distribution<double> near(0.0, 4.0);
    std::vector<double> x;
    for (int i = 0; i < (1 << 19); ++i) {
        x.push_back(std::pow(10.0, lg(rng)));
        x.push_back(near(rng));
    }
    for (const double v : {0.0, -1.0, 1.0, 8.0, 27.0, 1e-3, 0.125, 1e300}) {
        x.push_back(v);
    }
    std::vector<double> host(x.size());
    std::int64_t worst = 0;
    for (SizeType i = 0; i < x.size(); ++i) {
        host[i] = portable_cbrt_host(x[i]);
        if (x[i] > 0.0) {
            worst = std::max(worst, ulp_distance(host[i], std::cbrt(x[i])));
        } else {
            REQUIRE(host[i] == 0.0);
        }
    }
    WARN("portable_cbrt: worst distance to std::cbrt " << worst << " ulp");
    CHECK(worst <= 4);
    REQUIRE(portable_cbrt_host(8.0) == 2.0);
    REQUIRE(portable_cbrt_host(27.0) == 3.0);
    if (!cuda_device_available()) {
        SKIP("no CUDA device");
    }
    thrust::device_vector<double> dx(x.begin(), x.end());
    thrust::device_vector<double> dy(x.size());
    const auto blocks = static_cast<unsigned int>((x.size() + 255) / 256);
    kernel_cbrt<<<blocks, 256>>>(thrust::raw_pointer_cast(dx.data()), x.size(),
                                 thrust::raw_pointer_cast(dy.data()));
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<double> dev(x.size());
    thrust::copy(dy.begin(), dy.end(), dev.begin());
    SizeType differ = 0;
    for (SizeType i = 0; i < x.size(); ++i) {
        differ += std::bit_cast<std::uint64_t>(dev[i]) !=
                          std::bit_cast<std::uint64_t>(host[i])
                      ? 1
                      : 0;
    }
    CHECK(differ == 0);
}
#endif
