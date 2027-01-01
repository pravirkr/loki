#ifdef LOKI_ENABLE_CUDA
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cuda_runtime.h>
#include <highfive/highfive.hpp>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

#include "loki/algorithms/ep_regions.hpp"
#include "loki/algorithms/prune.hpp"
#include "loki/common/backend.hpp"
#include "loki/common/types.hpp"
#include "loki/detection/score.hpp"
#include "loki/detection/thresholds.hpp"
#include "loki/pipelines/ep_freq_sweep.hpp"
#include "loki/search/configs.hpp"

#include "lib/cuda/cuda_utils.cuh"
#include "lib/cuda/ep_score_cuda.cuh"
#include "lib/cuda/ffa_score_cuda.cuh"
#include "lib/cuda/fft_cuda.cuh"
#include "lib/cuda/kernels_cuda.cuh"
#include "lib/detail/utils.hpp"
#include "lib/detection/canonical_widths.hpp"

using Catch::Matchers::WithinAbs;

namespace loki {
namespace {

using detection::DescentOptions;
using detection::DynamicThresholdScheme;
using detection::ScoreMode;
using detection::detail::compute_wlse_priors;
using detection::detail::wlse_stage_tau;

// Independent FP64 boxcar WLSE oracle for a single (e, v) profile.
std::pair<double, double>
reference_boxcar_wlse_f64(const float* e,
                          const float* v,
                          SizeType nbins,
                          const std::vector<SizeType>& widths,
                          const std::vector<float>& priors,
                          double tau) {
    double e_tot = 0.0;
    double v_tot = 0.0;
    for (SizeType i = 0; i < nbins; ++i) {
        e_tot += static_cast<double>(e[i]);
        v_tot += static_cast<double>(v[i]);
    }
    if (v_tot <= 1e-12) {
        return {0.0, 0.0};
    }
    std::vector<double> m_w(widths.size(), 0.0);
    double m_max  = std::numeric_limits<double>::lowest();
    bool all_zero = true;
    for (SizeType iw = 0; iw < widths.size(); ++iw) {
        const SizeType w = widths[iw];
        double best      = std::numeric_limits<double>::lowest();
        bool any_valid   = false;
        for (SizeType s = 0; s < nbins; ++s) {
            double ew = 0.0;
            double vw = 0.0;
            for (SizeType k = 0; k < w; ++k) {
                const SizeType idx = (s + k) % nbins;
                ew += static_cast<double>(e[idx]);
                vw += static_cast<double>(v[idx]);
            }
            const double v_off = v_tot - vw;
            if (vw > 0.0 && v_off > 0.0) {
                const double snr = ((ew * v_off) - ((e_tot - ew) * vw)) /
                                   std::sqrt(vw * v_off * v_tot);
                best             = std::max(best, snr);
                any_valid        = true;
            }
        }
        const double val = any_valid ? best : 0.0;
        m_w[iw]          = val;
        if (val != 0.0) {
            all_zero = false;
        }
        m_max = std::max(m_max, val);
    }
    if (all_zero) {
        return {0.0, 0.0};
    }
    if (widths.size() <= 1) {
        return {m_max, m_max};
    }
    double lse = 0.0;
    for (SizeType iw = 0; iw < widths.size(); ++iw) {
        lse +=
            static_cast<double>(priors[iw]) * std::exp(tau * (m_w[iw] - m_max));
    }
    return {m_max + (std::log(lse) / tau), m_max};
}

template <typename T>
std::vector<T> to_host(const thrust::device_vector<T>& d) {
    const thrust::host_vector<T> h = d;
    return {h.begin(), h.end()};
}

struct ScopedTempDir {
    std::filesystem::path path;
    explicit ScopedTempDir(const std::string& tag)
        : path(std::filesystem::temp_directory_path() /
               (tag + "_" + std::to_string(std::random_device{}()))) {
        std::filesystem::create_directories(path);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    ScopedTempDir(const ScopedTempDir&)            = delete;
    ScopedTempDir& operator=(const ScopedTempDir&) = delete;
};

// Verify CUDA ep_shift_add_score_cuda (both time & Fourier) against CPU
// BoxcarScorer3D::score_wlse on the exact merged time-domain folds.
template <typename FoldT>
void verify_ep_score_wlse_parity(SizeType nbins,
                                 double ducy_max,
                                 ScoreMode mode,
                                 bool single_width,
                                 bool direct_mode,
                                 SizeType n_leaves = 32) {
    constexpr bool kComplex = std::is_same_v<FoldT, ComplexTypeCUDA>;
    const SizeType nf       = kComplex ? (nbins / 2) + 1 : nbins;
    const SizeType stride   = 2 * nf;
    const SizeType capacity =
        direct_mode ? (n_leaves + 4) : (std::min(n_leaves, SizeType{256}) + 4);
    const SizeType phys_start = capacity - 7;

    const std::vector<SizeType> widths =
        single_width
            ? std::vector<SizeType>{1}
            : detection::generate_box_width_trials(nbins, ducy_max, 1.5);
    const std::vector<uint32_t> widths_u32(widths.begin(), widths.end());
    const auto priors = compute_wlse_priors(nbins, widths, mode);
    const float tau   = wlse_stage_tau(10.0F, 8, 64, 0.78F);

    std::mt19937 rng(4242U + static_cast<uint32_t>(nbins) +
                     (kComplex ? 1000U : 0U));
    std::normal_distribution<float> ndist(0.0F, 1.0F);
    const float scale  = 4.0F / std::sqrt(static_cast<float>(nbins));
    const SizeType nyq = (nbins % 2 == 0) ? nbins / 2 : nf;

    const SizeType phys_row0 = phys_start % capacity;
    const SizeType phys_row1 = (phys_start + 1) % capacity;
    const auto make_folds    = [&](SizeType rows, bool is_ffa) {
        std::vector<FoldT> f(rows * stride);
        for (SizeType p = 0; p < rows; ++p) {
            // Logical idx_tree=0 -> phys_row0: bright S/N ~ 40 spike.
            // Logical idx_tree=1 -> phys_row1: zero-V masked profile.
            if (!kComplex && !is_ffa && p == phys_row0) {
                for (SizeType k = 0; k < nf; ++k) {
                    f[(p * stride) + k]      = (k == nbins / 4) ? 42.0F : 0.0F;
                    f[(p * stride) + nf + k] = 1.0F;
                }
                continue;
            }
            if (!kComplex &&
                ((!is_ffa && p == phys_row1) || (is_ffa && p == 1))) {
                for (SizeType k = 0; k < nf; ++k) {
                    f[(p * stride) + k]      = 0.0F;
                    f[(p * stride) + nf + k] = 0.0F;
                }
                continue;
            }
            for (SizeType k = 0; k < nf; ++k) {
                if constexpr (kComplex) {
                    const float boost = (p == 0 && !is_ffa) ? 12.0F : 1.0F;
                    ComplexTypeCUDA e{ndist(rng) * scale * boost,
                                      ndist(rng) * scale * boost};
                    ComplexTypeCUDA v =
                        k == 0
                            ? ComplexTypeCUDA{static_cast<float>(nbins), 0.0F}
                            : ComplexTypeCUDA{0.01F * ndist(rng),
                                              0.01F * ndist(rng)};
                    if (k == 0 || k == nyq) {
                        e = {e.real(), 0.0F};
                        v = {v.real(), 0.0F};
                    }
                    if (is_ffa && k == nyq) {
                        e = {0.0F, 0.0F};
                        v = {0.0F, 0.0F};
                    }
                    f[(p * stride) + k]      = e;
                    f[(p * stride) + nf + k] = v;
                } else {
                    f[(p * stride) + k] = ndist(rng);
                    f[(p * stride) + nf + k] =
                        0.6F + (0.1F * std::abs(ndist(rng)));
                }
            }
        }
        return f;
    };

    const auto h_tree = make_folds(capacity, false);
    const auto h_ffa  = make_folds(16, true);
    thrust::device_vector<FoldT> d_tree(h_tree.begin(), h_tree.end());
    thrust::device_vector<FoldT> d_ffa(h_ffa.begin(), h_ffa.end());

    std::vector<uint32_t> h_idx_tree(n_leaves);
    std::vector<uint32_t> h_idx_ffa(n_leaves);
    std::vector<float> h_shift(n_leaves);
    std::vector<uint8_t> h_valid(n_leaves, 1U);
    std::vector<double> h_leaves(n_leaves * 4, 1.0);
    std::uniform_int_distribution<uint32_t> pick_tree(2, capacity - 1);
    std::uniform_int_distribution<uint32_t> pick_ffa(2, 15);
    std::uniform_real_distribution<float> pick_shift(0.0F,
                                                     static_cast<float>(nbins));

    for (SizeType i = 0; i < n_leaves; ++i) {
        if (i == 0) {
            h_idx_tree[i] = 0;
            h_idx_ffa[i]  = 2;
            h_shift[i]    = 0.0F;
        } else if (i == 1 && !kComplex) {
            // Guaranteed all-zero-V merged leaf (tree row 1 + ffa row 1).
            h_idx_tree[i] = 1;
            h_idx_ffa[i]  = 1;
            h_shift[i]    = 0.0F;
        } else {
            h_idx_tree[i] = pick_tree(rng);
            h_idx_ffa[i]  = pick_ffa(rng);
            h_shift[i]    = pick_shift(rng);
        }
        h_valid[i] = (i == 5) ? 0U : 1U;
    }

    const thrust::device_vector<uint32_t> d_idx_tree(h_idx_tree.begin(),
                                                     h_idx_tree.end());
    const thrust::device_vector<uint32_t> d_idx_ffa(h_idx_ffa.begin(),
                                                    h_idx_ffa.end());
    const thrust::device_vector<float> d_shift(h_shift.begin(), h_shift.end());
    const thrust::device_vector<uint8_t> d_valid(h_valid.begin(),
                                                 h_valid.end());
    const thrust::device_vector<double> d_leaves(h_leaves.begin(),
                                                 h_leaves.end());
    const thrust::device_vector<uint32_t> d_widths(widths_u32.begin(),
                                                   widths_u32.end());
    const thrust::device_vector<float> d_priors(priors.begin(), priors.end());

    // Reference merged folds in time domain for CPU BoxcarScorer3D.
    thrust::device_vector<FoldT> d_ref_folds(n_leaves * stride);
    std::vector<float> h_real_folds(n_leaves * 2 * nbins);
    if constexpr (kComplex) {
        core::shift_add_linear_complex_batch_cuda(
            thrust::raw_pointer_cast(d_tree.data()),
            thrust::raw_pointer_cast(d_idx_tree.data()),
            thrust::raw_pointer_cast(d_valid.data()),
            thrust::raw_pointer_cast(d_ffa.data()),
            thrust::raw_pointer_cast(d_idx_ffa.data()),
            thrust::raw_pointer_cast(d_shift.data()),
            thrust::raw_pointer_cast(d_ref_folds.data()), nf, nbins, n_leaves,
            phys_start, capacity, nullptr);
        thrust::device_vector<ComplexTypeCUDA> d_work = d_ref_folds;
        thrust::device_vector<float> d_real(n_leaves * 2 * nbins);
        math::irfft_batch_cuda(cuda_utils::as_span(d_work),
                               cuda_utils::as_span(d_real), n_leaves * 2, nbins,
                               nullptr, 0);
        cuda_utils::check_cuda_call(cudaDeviceSynchronize(), "irfft ref");
        h_real_folds = to_host(d_real);
    } else {
        core::shift_add_linear_batch_cuda(
            thrust::raw_pointer_cast(d_tree.data()),
            thrust::raw_pointer_cast(d_idx_tree.data()),
            thrust::raw_pointer_cast(d_valid.data()),
            thrust::raw_pointer_cast(d_ffa.data()),
            thrust::raw_pointer_cast(d_idx_ffa.data()),
            thrust::raw_pointer_cast(d_shift.data()),
            thrust::raw_pointer_cast(d_ref_folds.data()), nbins, n_leaves,
            phys_start, capacity, nullptr);
        cuda_utils::check_cuda_call(cudaDeviceSynchronize(), "shift_add ref");
        h_real_folds = to_host(d_ref_folds);
    }

    // Run fused WLSE kernel with report_scores + report_max_key.
    thrust::device_vector<FoldT> d_folds_out(n_leaves * stride);
    thrust::device_vector<float> d_scores(n_leaves, -999.0F);
    thrust::device_vector<float> d_report(n_leaves, -999.0F);
    thrust::device_vector<uint8_t> d_mask(n_leaves, 0U);
    thrust::device_vector<uint32_t> d_report_max_key(1, 0U);
    const SizeType state_words =
        3 + core::ep_shift_add_score_tile_words<FoldT>(nbins, n_leaves, false);
    thrust::device_vector<unsigned long long> d_state(state_words, 0ULL);
    thrust::device_vector<double> d_dst_leaves(capacity * 4, 0.0);
    thrust::device_vector<FoldT> d_dst_folds(capacity * stride);
    thrust::device_vector<float> d_dst_scores(capacity, 0.0F);

    auto* stats_ptr =
        reinterpret_cast<uint32_t*>(thrust::raw_pointer_cast(d_state.data()));
    thrust::device_vector<ComplexTypeCUDA> fft_table;
    const auto fft = core::ffa_fourier_fft(nbins, fft_table);
    core::EPScoreArgs<FoldT> args{
        .folds_tree         = thrust::raw_pointer_cast(d_tree.data()),
        .indices_tree       = thrust::raw_pointer_cast(d_idx_tree.data()),
        .validation_mask    = thrust::raw_pointer_cast(d_valid.data()),
        .folds_ffa          = thrust::raw_pointer_cast(d_ffa.data()),
        .indices_ffa        = thrust::raw_pointer_cast(d_idx_ffa.data()),
        .phase_shift        = thrust::raw_pointer_cast(d_shift.data()),
        .folds_out          = thrust::raw_pointer_cast(d_folds_out.data()),
        .scores             = thrust::raw_pointer_cast(d_scores.data()),
        .filtered_mask      = thrust::raw_pointer_cast(d_mask.data()),
        .stats              = stats_ptr,
        .widths             = thrust::raw_pointer_cast(d_widths.data()),
        .nwidths            = static_cast<uint32_t>(widths.size()),
        .threshold          = -1e6F,
        .n_leaves           = static_cast<uint32_t>(n_leaves),
        .physical_start_idx = static_cast<uint32_t>(phys_start),
        .capacity           = static_cast<uint32_t>(capacity),
        .nbins              = static_cast<uint32_t>(nbins),
        .fft                = fft,
        .score_mode         = mode,
        .wlse_priors        = thrust::raw_pointer_cast(d_priors.data()),
        .wlse_tau           = tau,
        .report_scores      = thrust::raw_pointer_cast(d_report.data()),
        .report_max_key     = thrust::raw_pointer_cast(d_report_max_key.data()),
    };
    if (direct_mode) {
        args.leaves_batch    = thrust::raw_pointer_cast(d_leaves.data());
        args.leaves_stride   = 4;
        args.tree_leaves     = thrust::raw_pointer_cast(d_dst_leaves.data());
        args.tree_folds      = thrust::raw_pointer_cast(d_dst_folds.data());
        args.tree_scores     = thrust::raw_pointer_cast(d_dst_scores.data());
        args.tree_write_head = 3;
        args.tile_state      = thrust::raw_pointer_cast(d_state.data()) + 2;
    }

    core::ep_shift_add_score_cuda<FoldT>(args, nullptr);
    cuda_utils::check_cuda_call(cudaDeviceSynchronize(),
                                "ep_shift_add_score_cuda WLSE");

    const auto h_scores  = to_host(d_scores);
    const auto h_report  = to_host(d_report);
    const auto h_rep_key = to_host(d_report_max_key);

    float expected_report_max = std::numeric_limits<float>::lowest();
    SizeType surv_idx         = 0;
    const SizeType ref_step   = (n_leaves > 256) ? (n_leaves / 64) : 1;
    for (SizeType i = 0; i < n_leaves; ++i) {
        if (h_valid[i] == 0U) {
            continue;
        }
        const SizeType report_idx = direct_mode ? surv_idx++ : i;
        CHECK(utils::is_finite(h_scores[i]));
        CHECK(utils::is_finite(h_report[report_idx]));
        if (n_leaves <= 256 || i < 64 || (i % ref_step == 0) ||
            i == n_leaves - 1) {
            const float* fold = h_real_folds.data() + (i * 2 * nbins);
            const auto [ref_prune, ref_report] =
                reference_boxcar_wlse_f64(fold, fold + nbins, nbins, widths,
                                          priors, static_cast<double>(tau));
            const double tol = 2e-4 * std::max(1.0, std::abs(ref_report));
            CHECK_THAT(static_cast<double>(h_scores[i]),
                       WithinAbs(ref_prune, tol));
            CHECK_THAT(static_cast<double>(h_report[report_idx]),
                       WithinAbs(ref_report, tol));
        }
        if (!kComplex && i == 1) {
            CHECK(h_scores[i] == 0.0F);
            CHECK(h_report[report_idx] == 0.0F);
        }
        expected_report_max =
            std::max(expected_report_max, h_report[report_idx]);
    }
    REQUIRE(h_rep_key[0] != 0U);
    const float gpu_report_max =
        std::bit_cast<float>(core::ep_score_key_bits(h_rep_key[0]));
    CHECK(gpu_report_max == expected_report_max);

    // Also verify ep_score_rows_*_cuda with WLSE matches CPU score_wlse.
    thrust::device_vector<float> d_row_scores(n_leaves, 0.0F);
    if constexpr (kComplex) {
        core::ep_score_rows_fourier_cuda(
            thrust::raw_pointer_cast(d_ref_folds.data()), n_leaves, nbins,
            thrust::raw_pointer_cast(d_widths.data()), widths.size(),
            thrust::raw_pointer_cast(d_row_scores.data()), fft, nullptr,
            nullptr, mode, 0.0F, thrust::raw_pointer_cast(d_priors.data()),
            tau);
    } else {
        core::ep_score_rows_time_cuda(
            thrust::raw_pointer_cast(d_ref_folds.data()), n_leaves, nbins,
            thrust::raw_pointer_cast(d_widths.data()), widths.size(),
            thrust::raw_pointer_cast(d_row_scores.data()), nullptr, mode, 0.0F,
            thrust::raw_pointer_cast(d_priors.data()), tau);
    }
    cuda_utils::check_cuda_call(cudaDeviceSynchronize(), "ep_score_rows WLSE");
    const auto h_row_scores = to_host(d_row_scores);
    for (SizeType i = 0; i < n_leaves; ++i) {
        if (h_valid[i] == 0U) {
            continue;
        }
        CHECK_THAT(static_cast<double>(h_row_scores[i]),
                   WithinAbs(static_cast<double>(h_scores[i]), 1e-4));
    }
}

TEST_CASE("CUDA ep_shift_add_score WLSE matches CPU across regimes",
          "[cuda][score][wlse]") {
    if (!is_available(Backend::kCUDA)) {
        SKIP("CUDA unavailable");
    }
    cuda_utils::set_device(0);

    // Serial (64), boundary (128), and warp (256, 512) Fourier & Time paths.
    const SizeType nbins =
        GENERATE(SizeType{64}, SizeType{128}, SizeType{256}, SizeType{512});
    const double ducy_max = GENERATE(0.3, 0.8);
    verify_ep_score_wlse_parity<float>(
        nbins, ducy_max, ScoreMode::kBoxcarWlseOup4, false, false);
    verify_ep_score_wlse_parity<ComplexTypeCUDA>(
        nbins, ducy_max, ScoreMode::kBoxcarWlseOup4, false, false);
}

TEST_CASE("CUDA ep_shift_add_score WLSE handles K=1, ush6, and direct mode",
          "[cuda][score][wlse]") {
    if (!is_available(Backend::kCUDA)) {
        SKIP("CUDA unavailable");
    }
    cuda_utils::set_device(0);

    verify_ep_score_wlse_parity<float>(64, 0.3, ScoreMode::kBoxcarWlseOup4,
                                       /*single_width=*/true, false);
    verify_ep_score_wlse_parity<ComplexTypeCUDA>(
        256, 0.3, ScoreMode::kBoxcarWlseOup4, /*single_width=*/true, false);
    verify_ep_score_wlse_parity<float>(256, 0.8, ScoreMode::kBoxcarWlseUsh6,
                                       false, /*direct_mode=*/true);
    verify_ep_score_wlse_parity<ComplexTypeCUDA>(
        64, 0.8, ScoreMode::kBoxcarWlseUsh6, false, /*direct_mode=*/true);
}

TEST_CASE("CUDA ep_shift_add_score WLSE exercises serial 65536-leaf kernel",
          "[cuda][score][wlse]") {
    if (!is_available(Backend::kCUDA)) {
        SKIP("CUDA unavailable");
    }
    cuda_utils::set_device(0);

    // Serial EP kernels require nbins <= 64 and n_leaves >= 65536.
    verify_ep_score_wlse_parity<float>(64, 0.3, ScoreMode::kBoxcarWlseOup4,
                                       false, false, /*n_leaves=*/65536);
    verify_ep_score_wlse_parity<ComplexTypeCUDA>(
        64, 0.3, ScoreMode::kBoxcarWlseOup4, false, false, /*n_leaves=*/65536);
}

TEST_CASE("CUDA DTS WLSE matches CPU DTS across thread and warp scorers",
          "[cuda][dts][wlse]") {
    if (!is_available(Backend::kCUDA)) {
        SKIP("CUDA unavailable");
    }
    cuda_utils::set_device(0);

    const SizeType nbins = GENERATE(SizeType{64}, SizeType{128}, SizeType{256});
    const double ducy_max = GENERATE(0.3, 0.8);
    const std::vector<float> bp(15, 1.8F);
    constexpr SizeType kNTrials = 2048;

    const detection::ThresholdProblem problem{
        .branching_pattern = bp,
        .ref_ducy          = 0.1F,
        .nbins             = nbins,
        .snr_final         = 9.0F,
        .ducy_max          = static_cast<float>(ducy_max),
        .wtsp              = 1.5F,
        .min_pd            = 0.2F,
        .score_mode        = ScoreMode::kBoxcarWlseOup4,
        .wlse_tau_scale    = 0.78F};
    DescentOptions opts;
    opts.nsignal = 4096;
    opts.passes  = {{2048, 0.3F, 0.1F, 15, 1}};
    const DynamicThresholdScheme cpu_dts(problem, opts, 42ULL, Exec::cpu(1));
    DynamicThresholdScheme gpu_dts(problem, opts, 42ULL, Exec::cuda(0));

    // Compare H1 mean & std per stage (statistical parity between CPU PCG32
    // and GPU Philox).
    const auto cpu_h1 = cpu_dts.simulate_h1_scores(kNTrials, 101ULL);
    const auto gpu_h1 = gpu_dts.simulate_h1_scores(kNTrials, 202ULL);
    REQUIRE(cpu_h1.size() == bp.size() * kNTrials);
    REQUIRE(gpu_h1.size() == bp.size() * kNTrials);
    for (SizeType s = 0; s < bp.size(); ++s) {
        double sum_c = 0.0;
        double sum_g = 0.0;
        for (SizeType t = 0; t < kNTrials; ++t) {
            const float vc = cpu_h1[(s * kNTrials) + t];
            const float vg = gpu_h1[(s * kNTrials) + t];
            REQUIRE(utils::is_finite(vc));
            REQUIRE(utils::is_finite(vg));
            sum_c += vc;
            sum_g += vg;
        }
        const double mean_c = sum_c / static_cast<double>(kNTrials);
        const double mean_g = sum_g / static_cast<double>(kNTrials);
        CHECK_THAT(mean_g, WithinAbs(mean_c, 0.12));
    }

    // Solve on GPU and cross-evaluate on CPU.
    const auto sol = gpu_dts.solve();
    REQUIRE(sol.thresholds.size() == bp.size());
    CHECK(sol.pd > 0.10);
    CHECK(sol.c > 0.0);
    const auto cpu_eval = cpu_dts.evaluate(sol.thresholds, 2048, 303ULL);
    const auto gpu_eval = gpu_dts.evaluate(sol.thresholds, 2048, 404ULL);
    CHECK_THAT(
        static_cast<double>(gpu_eval.back().success_h1_cumul),
        WithinAbs(static_cast<double>(cpu_eval.back().success_h1_cumul), 0.06));
}

TEST_CASE("CUDA EPFreqSweep WLSE matches the CPU sweep with harvest",
          "[cuda][ep_freq_sweep][wlse]") {
    if (!is_available(Backend::kCUDA)) {
        SKIP("CUDA unavailable");
    }
    cuda_utils::set_device(0);

    const ScopedTempDir dir("loki_wlse_parity_ep");
    const bool use_fourier = GENERATE(false, true);
    // On the CPU's plan, or each backend on its own (batches of the GPU).
    const bool shared_plan               = GENERATE(true, false);
    const std::vector<ParamLimit> limits = {{-10.0, 10.0}, {140.0, 142.0}};
    const auto cfg =
        search::PulsarSearchConfig(
            /*nsamps=*/32768, /*tsamp=*/64e-6, /*nbins=*/32,
            /*eta=*/1.0, limits, /*ducy_max=*/0.2, /*wtsp=*/1.5,
            /*use_fourier=*/use_fourier, /*nthreads=*/1,
            /*max_process_memory_gb=*/4.0,
            /*region_growth_factor=*/2.0, /*nbins_max=*/1024,
            /*nbins_min_lossy_bf=*/64, /*bseg_brute=*/512,
            /*nsegments=*/8, /*snr_min=*/5.0,
            /*max_passing_candidates=*/100000,
            /*prune_poly_order=*/2, /*p_orb_min=*/1e-5,
            /*m_c_max=*/10.0, /*m_p_min=*/1.4,
            /*propagator_significance=*/2.0,
            /*validation_significance=*/5.0,
            /*use_conservative_tile=*/false,
            /*use_boxcar_kadane=*/false,
            /*target_snr=*/std::nullopt,
            /*overflow_keep_fraction=*/0.5, ScoreMode::kBoxcarWlseOup4)
            .with_wlse_tau_scale(0.78);

    std::mt19937 rng(888U);
    std::normal_distribution<float> ndist(0.0F, 1.0F);
    std::vector<float> ts_e(cfg.get_nsamps());
    std::vector<float> ts_v(cfg.get_nsamps(), 1.0F);
    constexpr double kFSignal = 141.0;
    for (SizeType i = 0; i < ts_e.size(); ++i) {
        ts_e[i] = ndist(rng);
        const double phase =
            std::fmod(static_cast<double>(i) * cfg.get_tsamp() * kFSignal, 1.0);
        if (phase < 0.05) {
            ts_e[i] += 4.5F;
        }
    }

    algorithms::PruneRFIConfig rfi;
    rfi.harvest_defaults = algorithms::HarvestDefaults{
        .min_level = 2, .offset = 2.0F, .min_snr = 8.0F};

    const std::vector<SizeType> ref_segs{4U};
    const auto cache_file = dir.path / "wlse_plan.h5";
    const auto gpu_cache =
        shared_plan ? cache_file : dir.path / "wlse_plan_gpu.h5";
    CAPTURE(use_fourier, shared_plan);
    {
        pipelines::EPFreqSweep cpu(cfg, false, 0.1F, "taylor", 0.1F, rfi,
                                   cache_file, std::nullopt, ref_segs,
                                   Exec::cpu(1));
        cpu.execute(ts_e, ts_v, dir.path, "cpu");
    }
    {
        pipelines::EPFreqSweep gpu(cfg, false, 0.1F, "taylor", 0.1F, rfi,
                                   gpu_cache, std::nullopt, ref_segs,
                                   Exec::cuda(0));
        gpu.execute(ts_e, ts_v, dir.path, "gpu");
    }

    const HighFive::File cpu_h5((dir.path / "cpu_ep_results.h5").string(),
                                HighFive::File::ReadOnly);
    const HighFive::File gpu_h5((dir.path / "gpu_ep_results.h5").string(),
                                HighFive::File::ReadOnly);
    const auto run_path    = std::string("/chunks/chunk_0000/runs/004_00");
    const auto cpu_harvest = cpu_h5.getDataSet(run_path + "/harvest/scores")
                                 .read<std::vector<float>>();
    const auto gpu_harvest = gpu_h5.getDataSet(run_path + "/harvest/scores")
                                 .read<std::vector<float>>();
    REQUIRE(!cpu_harvest.empty());
    REQUIRE(!gpu_harvest.empty());
    const float cpu_max = *std::ranges::max_element(cpu_harvest);
    const float gpu_max = *std::ranges::max_element(gpu_harvest);
    CHECK(gpu_max == Catch::Approx(cpu_max).epsilon(0.05));
    CHECK(cpu_max > 20.0F);
}

TEST_CASE("EPMultiPass WLSE forced overflow and late-archive rescue parity",
          "[cuda][ep_prune][wlse]") {
    if (!is_available(Backend::kCUDA)) {
        SKIP("CUDA unavailable");
    }
    cuda_utils::set_device(0);

    constexpr SizeType kNsamps = 32768;
    constexpr double kTsamp    = 64e-6;
    const std::vector<ParamLimit> limits{{.min = -10.0, .max = 10.0},
                                         {.min = 140.0, .max = 142.0}};
    const auto base_cfg =
        search::PulsarSearchConfig(kNsamps, kTsamp, 32, 1.0, limits, 0.3, 1.5,
                                   false, 1, 4.0, 1.5, 1024, 64, SizeType{512},
                                   SizeType{8}, 5.0, 1U << 16U, 2, 1e-5, 10.0,
                                   1.4, 2.0, 5.0, false, false, std::nullopt,
                                   0.5, ScoreMode::kBoxcarWlseOup4)
            .with_wlse_tau_scale(0.78);

    std::mt19937 rng(2026U);
    std::normal_distribution<float> ndist(0.0F, 1.0F);
    std::vector<float> ts_e(kNsamps);
    std::vector<float> ts_v(kNsamps, 1.0F);
    constexpr double kFSignal = 141.0;
    for (SizeType i = 0; i < kNsamps; ++i) {
        ts_e[i] = ndist(rng);
        const double phase =
            std::fmod(static_cast<double>(i) * kTsamp * kFSignal, 1.0);
        if (phase < 0.05) {
            ts_e[i] += 4.5F;
        }
    }
    const std::vector<SizeType> ref_segs{4U};

    // 1. Forced multi-batch world-tree overflow (tiny max_sugg = 64, batch =
    // 16).
    {
        const std::vector<float> low_thresh{0.5F, 0.5F, 0.5F, 0.5F,
                                            0.5F, 0.5F, 5.0F};
        const auto run_overflow = [&](Exec exec, const std::string& tag) {
            const ScopedTempDir dir("loki_wlse_ovf_" + tag);
            algorithms::EPMultiPass<float> ep(
                base_cfg.with_late_archive_top_k(0), low_thresh, std::nullopt,
                ref_segs, {}, /*max_sugg=*/64, /*batch_size=*/16, "taylor",
                false, {}, exec);
            ep.execute(ts_e, ts_v, dir.path, tag);
            const HighFive::File h5(
                (dir.path / (tag + "_pruning_nstages_8_results.h5")).string(),
                HighFive::File::ReadOnly);
            const auto scores = h5.getGroup("runs/004_00")
                                    .getDataSet("scores")
                                    .read<std::vector<float>>();
            REQUIRE(!scores.empty());
            for (const float s : scores) {
                CHECK(utils::is_finite(s));
            }
            return *std::ranges::max_element(scores);
        };
        const float cpu_max = run_overflow(Exec::cpu(1), "cpu");
        const float gpu_max = run_overflow(Exec::cuda(0), "gpu");
        CHECK(cpu_max > 8.0F);
        CHECK(gpu_max == Catch::Approx(cpu_max).epsilon(0.05));
    }

    // 2. Late-archive rescue across a threshold spike (level 5 = 999.0F).
    {
        const std::vector<float> spike_thresh{1.0F, 1.0F,   1.0F, 1.0F,
                                              1.0F, 999.0F, 5.0F};
        const auto run_la = [&](SizeType top_k, Exec exec,
                                const std::string& tag) {
            const ScopedTempDir dir("loki_wlse_la_" + tag);
            algorithms::EPMultiPass<float> ep(
                base_cfg.with_late_archive_top_k(top_k), spike_thresh,
                std::nullopt, ref_segs, {}, 1U << 14U, 1024, "taylor", false,
                {}, exec);
            ep.execute(ts_e, ts_v, dir.path, tag);
            const HighFive::File h5(
                (dir.path / (tag + "_pruning_nstages_8_results.h5")).string(),
                HighFive::File::ReadOnly);
            const auto scores = h5.getGroup("runs/004_00")
                                    .getDataSet("scores")
                                    .read<std::vector<float>>();
            const float mx =
                scores.empty() ? 0.0F : *std::ranges::max_element(scores);
            return std::pair{scores.size(), mx};
        };
        const auto [n_off_c, max_off_c] = run_la(0, Exec::cpu(1), "off_c");
        const auto [n_off_g, max_off_g] = run_la(0, Exec::cuda(0), "off_g");
        CHECK(n_off_c == 0);
        CHECK(n_off_g == 0);
        const auto [n_on_c, max_on_c] = run_la(16, Exec::cpu(1), "on_c");
        const auto [n_on_g, max_on_g] = run_la(16, Exec::cuda(0), "on_g");
        CHECK(n_on_c > 0);
        CHECK(n_on_g == n_on_c);
        CHECK(max_on_c > 8.0F);
        CHECK(max_on_g == Catch::Approx(max_on_c).epsilon(0.02));
    }
}

} // namespace
} // namespace loki
#endif
