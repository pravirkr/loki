#ifdef LOKI_ENABLE_CUDA
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <utility>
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

struct GpuDouble {
    std::vector<float> max_scores;
    std::vector<uint32_t> max_widths;
    std::vector<float> per_width; // [profile][width]
};

// Standalone CUDA double scorer: max over widths (kMax) and per width
// (kPerWidth) of nprof [e, v] folds.
GpuDouble score_double_cuda(const std::vector<float>& folds,
                            SizeType nprof,
                            SizeType nbins,
                            const std::vector<SizeType>& widths,
                            float c2) {
    const std::vector<uint32_t> w32(widths.begin(), widths.end());
    thrust::device_vector<float> d_folds(folds);
    thrust::device_vector<uint32_t> d_widths(w32);
    thrust::device_vector<float> d_max(nprof, 0.0F);
    thrust::device_vector<uint32_t> d_win(nprof, 0U);
    thrust::device_vector<float> d_pw(nprof * widths.size(), 0.0F);
    const cuda::std::span<const float> f(
        thrust::raw_pointer_cast(d_folds.data()), d_folds.size());
    const cuda::std::span<const uint32_t> w(
        thrust::raw_pointer_cast(d_widths.data()), d_widths.size());
    detection::snr_boxcar_3d_max_cuda_d(
        f, w,
        cuda::std::span<float>(thrust::raw_pointer_cast(d_max.data()),
                               d_max.size()),
        nprof, nbins, nullptr, thrust::raw_pointer_cast(d_win.data()),
        ScoreMode::kDoubleBoxcarGlrt, c2);
    detection::snr_boxcar_3d_cuda_d(
        f, w,
        cuda::std::span<float>(thrust::raw_pointer_cast(d_pw.data()),
                               d_pw.size()),
        nprof, nbins, nullptr, ScoreMode::kDoubleBoxcarGlrt, c2);
    cuda_utils::check_cuda_call(cudaDeviceSynchronize(), "double scorer");
    const thrust::host_vector<float> h_max    = d_max;
    const thrust::host_vector<uint32_t> h_win = d_win;
    const thrust::host_vector<float> h_pw     = d_pw;
    return {.max_scores = {h_max.begin(), h_max.end()},
            .max_widths = {h_win.begin(), h_win.end()},
            .per_width  = {h_pw.begin(), h_pw.end()}};
}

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

// The CPU scorer is checked against the same FP64 reference in
// double_boxcar_t.cpp (this file is compiled by nvcc, without the AVX2
// kernels).
TEST_CASE("Double-boxcar CUDA scorer edge cases match the FP64 reference",
          "[cuda][score][double_boxcar]") {
    if (!is_available(Backend::kCUDA)) {
        SKIP("CUDA unavailable");
    }
    cuda_utils::set_device(0);

    const auto to_fold = [](const std::vector<double>& e,
                            const std::vector<double>& v) {
        std::vector<float> fold(2 * e.size());
        for (SizeType i = 0; i < e.size(); ++i) {
            fold[i]            = static_cast<float>(e[i]);
            fold[e.size() + i] = static_cast<float>(v[i]);
        }
        return fold;
    };
    const auto to_double = [](const float* x, SizeType n) {
        return std::vector<double>(x, x + n);
    };

    SECTION("single-width ties go to the first configured width") {
        constexpr SizeType kBins = 8;
        const std::vector<SizeType> widths{1, 2, 7};
        const std::vector<double> e{-2.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0};
        const std::vector<double> v{2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
        const float c2  = lookup_double_c2(kBins, widths, false);
        const auto ref  = double_boxcar_glrt_anchored_f64(e, v, widths, c2);
        const auto fold = to_fold(e, v);
        const auto gpu  = score_double_cuda(fold, 1, kBins, widths, c2);
        CHECK(ref.single_width == 2);
        CHECK(gpu.max_widths[0] == ref.winning_width);
        CHECK_THAT(gpu.max_scores[0], WithinAbs(ref.combined_snr, 1e-5));
    }

    SECTION("decimated scan reaches the last partner start") {
        constexpr SizeType kBins = 259;
        constexpr SizeType kW    = 16;
        const std::vector<SizeType> widths{kW};
        std::vector<double> e(kBins, 0.0);
        const std::vector<double> v(kBins, 1.0);
        for (SizeType i = 0; i < kW; ++i) {
            e[i]              = 6.0;
            e[kBins - kW + i] = 4.0;
        }
        const float c2 = lookup_double_c2(kBins, widths, false);
        const auto ref = double_boxcar_glrt_anchored_f64(e, v, widths, c2);
        REQUIRE(ref.double_won);
        REQUIRE(ref.s2 == kBins - kW);
        const auto fold = to_fold(e, v);
        const auto gpu  = score_double_cuda(fold, 1, kBins, widths, c2);
        CHECK_THAT(gpu.max_scores[0],
                   WithinAbs(ref.combined_snr, 1e-4 * ref.combined_snr));
        CHECK(gpu.max_widths[0] == 2 * kW);
        CHECK_THAT(gpu.per_width[0],
                   WithinAbs(ref.combined_snr, 1e-4 * ref.combined_snr));
    }

    SECTION("two dips: CUDA matches the reference") {
        // After centring, the plateaus between the dips are two positive
        // windows, so the double branch may win; both scorers must agree.
        constexpr SizeType kBins = 64;
        const auto widths =
            detection::generate_box_width_trials(kBins, 0.5, 1.5);
        std::vector<double> e(kBins, 0.0);
        const std::vector<double> v(kBins, 1.0);
        for (SizeType i = 0; i < 4; ++i) {
            e[10 + i] = -6.0;
            e[42 + i] = -6.0;
        }
        const float c2  = lookup_double_c2(kBins, widths, false);
        const auto ref  = double_boxcar_glrt_anchored_f64(e, v, widths, c2);
        const auto fold = to_fold(e, v);
        const auto gpu  = score_double_cuda(fold, 1, kBins, widths, c2);
        CHECK_THAT(gpu.max_scores[0], WithinAbs(ref.combined_snr, 1e-4));
        CHECK(gpu.max_widths[0] == ref.winning_width);
    }

    SECTION("gapped V: max and per-width scores match the FP64 reference") {
        constexpr SizeType kBins  = 128;
        constexpr SizeType kNProf = 16;
        const auto widths =
            detection::generate_box_width_trials(kBins, 0.3, 1.5);
        const float c2 = lookup_double_c2(kBins, widths, false);
        std::mt19937 rng(4242);
        std::normal_distribution<float> ndist(0.0F, 1.0F);
        std::vector<float> folds(kNProf * 2 * kBins, 0.0F);
        for (SizeType p = 0; p < kNProf; ++p) {
            std::vector<float> sig(kBins, 0.0F);
            add_wrapped_gaussian(sig, 0.2, 0.04, 4.0);
            add_wrapped_gaussian(sig, 0.6, 0.04, 3.0);
            float* e = folds.data() + (p * 2 * kBins);
            float* v = e + kBins;
            for (SizeType i = 0; i < kBins; ++i) {
                // A zero-variance gap over a tenth of the profile.
                const bool gap = i >= 70 && i < 83;
                v[i]           = gap ? 0.0F : 1.0F + (0.5F * (i % 3));
                e[i] = gap ? 0.0F
                           : (sig[i] * v[i]) + (std::sqrt(v[i]) * ndist(rng));
            }
        }
        const auto gpu    = score_double_cuda(folds, kNProf, kBins, widths, c2);
        const SizeType nw = widths.size();
        for (SizeType p = 0; p < kNProf; ++p) {
            INFO("profile " << p);
            const float* e = folds.data() + (p * 2 * kBins);
            const auto ref = double_boxcar_glrt_anchored_f64(
                to_double(e, kBins), to_double(e + kBins, kBins), widths, c2);
            CHECK_THAT(gpu.max_scores[p], WithinAbs(ref.combined_snr, 1e-4));
            CHECK(gpu.max_widths[p] == ref.winning_width);
            // Per width: the max over widths is the combined score.
            const auto* pw = gpu.per_width.data() + (p * nw);
            CHECK_THAT(*std::max_element(pw, pw + nw),
                       WithinAbs(gpu.max_scores[p], 1e-6));
        }
    }
}

} // namespace
} // namespace loki
#endif
