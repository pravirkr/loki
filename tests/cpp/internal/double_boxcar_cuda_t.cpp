#ifdef LOKI_ENABLE_CUDA
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

#include "loki/common/backend.hpp"
#include "loki/common/types.hpp"
#include "loki/detection/score.hpp"

#include "lib/cuda/cuda_utils.cuh"
#include "lib/cuda/score_cuda.cuh"
#include "lib/detection/double_boxcar.hpp"

using Catch::Matchers::WithinAbs;

namespace loki {
namespace {

using detection::ScoreMode;
using detection::detail::double_boxcar_glrt_anchored_f64;
using detection::detail::lookup_double_c2;

void add_wrapped_gaussian(std::vector<float>& prof,
                          double center,
                          double fwhm,
                          double amp) {
    const SizeType n   = prof.size();
    const double sigma = fwhm / 2.3548200450309493;
    for (SizeType i = 0; i < n; ++i) {
        const double phi =
            (static_cast<double>(i) + 0.5) / static_cast<double>(n);
        const double d = std::fmod(phi - center + 1.5, 1.0) - 0.5;
        prof[i] += static_cast<float>(
            amp * std::exp(-0.5 * (d * d) / (sigma * sigma)));
    }
}

TEST_CASE("Double-boxcar CUDA scorer matches CPU and FP64 anchored reference",
          "[cuda][score][double_boxcar]") {
    if (!is_available(Backend::kCUDA)) {
        SKIP("CUDA unavailable");
    }
    cuda_utils::set_device(0);

    const SizeType nbins =
        GENERATE(SizeType{16}, SizeType{32}, SizeType{64}, SizeType{128},
                 SizeType{256}, SizeType{512}, SizeType{1024});
    const auto widths = detection::generate_box_width_trials(nbins, 0.5, 1.5);
    const float c2    = lookup_double_c2(nbins, widths, /*multi_stage=*/false);

    constexpr SizeType kNProf = 8;
    std::vector<float> h_folds(kNProf * 2 * nbins, 0.0F);
    std::mt19937 rng(9001 + static_cast<uint32_t>(nbins));
    std::normal_distribution<float> ndist(0.0F, 1.0F);

    for (SizeType p = 0; p < kNProf; ++p) {
        float* e = h_folds.data() + (p * 2 * nbins);
        float* v = e + nbins;
        std::vector<float> sig(nbins, 0.0F);
        if (p == 0) {
            const SizeType bw = widths[widths.size() / 4];
            for (SizeType i = 0; i < bw; ++i) {
                sig[(nbins / 4 + i) % nbins] = 5.0F;
            }
        } else if (p == 1) {
            add_wrapped_gaussian(sig, 0.20, 0.04, 5.0);
            add_wrapped_gaussian(sig, 0.70, 0.04, 5.0);
        } else if (p == 2) {
            add_wrapped_gaussian(sig, 0.25, 0.05, 6.0);
            add_wrapped_gaussian(sig, 0.73, 0.05, 3.6);
        } else if (p == 3) {
            add_wrapped_gaussian(sig, 0.15, 0.025, 5.5);
            add_wrapped_gaussian(sig, 0.65, 0.10, 3.5);
        } else if (p == 4) {
            add_wrapped_gaussian(sig, 0.10, 0.04, 5.0);
            add_wrapped_gaussian(sig, 0.60, 0.04, 5.0);
            for (SizeType i = 0; i < nbins; ++i) {
                sig[i] += 5.0F;
            }
        } else if (p == 5) {
            add_wrapped_gaussian(sig, 0.25, 0.04, 5.5);
            add_wrapped_gaussian(sig, 0.75, 0.04, 5.5);
        } else if (p == 6) {
            for (SizeType i = 0; i < nbins; ++i) {
                sig[i] = (i < (nbins * 3 / 4)) ? 2.0F : 0.0F;
            }
        }
        for (SizeType i = 0; i < nbins; ++i) {
            float vi = 1.0F;
            if (p == 5) {
                vi = (i < nbins / 2) ? 0.5F : 2.0F;
            }
            v[i] = vi;
            e[i] = (vi > 0.0F)
                       ? ((sig[i] * vi) + (std::sqrt(vi) * ndist(rng) * 0.2F))
                       : 0.0F;
        }
    }

    std::vector<uint32_t> h_widths_u32(widths.begin(), widths.end());
    thrust::device_vector<float> d_folds(h_folds);
    thrust::device_vector<uint32_t> d_widths(h_widths_u32);
    thrust::device_vector<float> d_scores(kNProf, 0.0F);
    thrust::device_vector<uint32_t> d_win_widths(kNProf, 0U);

    detection::snr_boxcar_3d_max_cuda_d(
        cuda::std::span<const float>(thrust::raw_pointer_cast(d_folds.data()),
                                     d_folds.size()),
        cuda::std::span<const uint32_t>(
            thrust::raw_pointer_cast(d_widths.data()), d_widths.size()),
        cuda::std::span<float>(thrust::raw_pointer_cast(d_scores.data()),
                               d_scores.size()),
        kNProf, nbins, /*stream=*/nullptr,
        thrust::raw_pointer_cast(d_win_widths.data()),
        ScoreMode::kDoubleBoxcarGlrt, c2);
    cuda_utils::check_last_cuda_error("snr_boxcar_3d_max_cuda_d double");
    cuda_utils::check_cuda_call(cudaDeviceSynchronize(),
                                "sync double boxcar test");

    const thrust::host_vector<float> gpu_scores    = d_scores;
    const thrust::host_vector<uint32_t> gpu_widths = d_win_widths;

    for (SizeType p = 0; p < kNProf; ++p) {
        std::vector<double> ed(nbins);
        std::vector<double> vd(nbins);
        const float* e = h_folds.data() + (p * 2 * nbins);
        const float* v = e + nbins;
        for (SizeType i = 0; i < nbins; ++i) {
            ed[i] = static_cast<double>(e[i]);
            vd[i] = static_cast<double>(v[i]);
        }
        const auto ref = double_boxcar_glrt_anchored_f64(
            ed, vd, widths, static_cast<double>(c2));
        INFO("nbins=" << nbins << " prof=" << p << " gpu=" << gpu_scores[p]
                      << " ref=" << ref.combined_snr);
        CHECK_THAT(gpu_scores[p], WithinAbs(ref.combined_snr, 5e-3));
        if (p == 1 || p == 4 || ((p == 2 || p == 5) && nbins >= 32)) {
            CHECK(ref.double_won);
            CHECK(gpu_widths[p] == ref.winning_width);
            CHECK(gpu_widths[p] == ref.w1 + ref.w2);
        }
        if (p == 0 || p == 6) {
            CHECK_FALSE(ref.double_won);
            CHECK(gpu_widths[p] == ref.single_width);
        }
    }
}

} // namespace
} // namespace loki
#endif
