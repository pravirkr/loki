#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <highfive/H5File.hpp>

#include "loki/algorithms/ep_regions.hpp"
#include "loki/common/backend.hpp"
#include "loki/common/types.hpp"
#include "loki/detection/score.hpp"
#include "loki/detection/thresholds.hpp"
#include "loki/search/configs.hpp"
#include "loki/simulation/simulation.hpp"

#include "temp_dir.hpp"

using Catch::Matchers::WithinAbs;

namespace loki {
namespace {

using detection::DynamicThresholdScheme;
using detection::SharedOptions;
using detection::State;

class ScopedEnv {
public:
    ScopedEnv(const char* name, const char* value) : m_name(name) {
        if (const char* prev = std::getenv(name); prev != nullptr) {
            m_prev = prev;
        }
        if (value != nullptr) {
            // NOLINTNEXTLINE(misc-include-cleaner): POSIX setenv
            setenv(m_name.c_str(), value, 1);
        } else {
            // NOLINTNEXTLINE(misc-include-cleaner): POSIX unsetenv
            unsetenv(m_name.c_str());
        }
    }
    ~ScopedEnv() {
        if (m_prev.has_value()) {
            // NOLINTNEXTLINE(misc-include-cleaner): POSIX setenv
            setenv(m_name.c_str(), m_prev->c_str(), 1);
        } else {
            // NOLINTNEXTLINE(misc-include-cleaner): POSIX unsetenv
            unsetenv(m_name.c_str());
        }
    }
    ScopedEnv(const ScopedEnv&)            = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;
    ScopedEnv(ScopedEnv&&)                 = delete;
    ScopedEnv& operator=(ScopedEnv&&)      = delete;

private:
    std::string m_name;
    std::optional<std::string> m_prev;
};

Exec exec_of(std::string_view backend) {
    return backend == "cuda" ? Exec::cuda() : Exec::cpu(1);
}

bool skip_backend(std::string_view backend) {
    return backend == "cuda" && !is_available(Backend::kCUDA);
}

float compute_profile_s0(SizeType nbins,
                         float ref_ducy,
                         float ducy_max,
                         float wtsp) {
    const auto profile = simulation::generate_folded_profile(nbins, ref_ducy);
    const auto widths =
        detection::generate_box_width_trials(nbins, ducy_max, wtsp);
    double sum = 0.0;
    for (const float x : profile) {
        sum += static_cast<double>(x);
    }
    const double mean = sum / static_cast<double>(nbins);
    std::vector<float> p_zm(nbins);
    for (SizeType i = 0; i < nbins; ++i) {
        p_zm[i] = static_cast<float>(static_cast<double>(profile[i]) - mean);
    }
    std::vector<float> snrs(widths.size());
    detection::snr_boxcar_1d(p_zm, widths, snrs, 1.0F);
    return *std::ranges::max_element(snrs);
}

bool same_float_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() &&
           std::equal(a.begin(), a.end(), b.begin(), [](float x, float y) {
               return std::bit_cast<uint32_t>(x) == std::bit_cast<uint32_t>(y);
           });
}

bool same_state_bits(const State& a, const State& b) {
    const auto f = [](float x) { return std::bit_cast<uint32_t>(x); };
    return f(a.success_h0) == f(b.success_h0) &&
           f(a.success_h1) == f(b.success_h1) &&
           f(a.complexity) == f(b.complexity) &&
           f(a.complexity_cumul) == f(b.complexity_cumul) &&
           f(a.success_h1_cumul) == f(b.success_h1_cumul) &&
           f(a.nbranches) == f(b.nbranches) &&
           f(a.threshold) == f(b.threshold) && f(a.cost) == f(b.cost) &&
           f(a.threshold_prev) == f(b.threshold_prev) &&
           f(a.success_h1_cumul_prev) == f(b.success_h1_cumul_prev) &&
           a.is_empty == b.is_empty;
}

bool same_states_bits(const std::vector<State>& a,
                      const std::vector<State>& b) {
    return a.size() == b.size() &&
           std::equal(a.begin(), a.end(), b.begin(),
                      [](const State& x, const State& y) {
                          return same_state_bits(x, y);
                      });
}

} // namespace

TEST_CASE("DTS s0 normalization satisfies bit-exact T_new = s0 * T_old "
          "identity",
          "[thresholds][dts_s0]") {
    const auto* backend = GENERATE("cpu", "cuda");
    CAPTURE(backend);
    if (skip_backend(backend)) {
        SKIP("needs a CUDA build");
    }

    const std::vector<float> branching = {2.0F, 3.0F, 2.0F, 2.5F, 2.0F, 2.0F};
    constexpr float kRefDucy           = 0.1F;
    constexpr SizeType kNbins          = 32;
    constexpr float kDucyMax           = 0.3F;
    constexpr float kWtsp              = 1.5F;
    // Power of two so T_new = s0 * T_old has zero float rounding error.
    constexpr float kTOld    = 8.0F;
    constexpr uint64_t kSeed = 42;
    const float s0    = compute_profile_s0(kNbins, kRefDucy, kDucyMax, kWtsp);
    const float t_new = s0 * kTOld;
    REQUIRE(s0 > 0.5F);
    REQUIRE(s0 < 1.0F);

    const auto exec = exec_of(backend);

    SECTION("descent mode solve() is bit-exact") {
        SharedOptions opts;
        opts.min_pd          = 0.5F;
        opts.descent_nsignal = 4096;
        opts.descent_passes  = {{2048, 0.3F, 0.1F, 4, 1}};

        std::vector<float> thr_old;
        {
            const ScopedEnv no_s0("LOKI_BENCH_DTS_NO_S0", "1");
            DynamicThresholdScheme scheme_old(
                branching, kRefDucy, kNbins, /*ntrials=*/256, /*nprobs=*/8,
                0.05F, kTOld, /*nthresholds=*/60, kDucyMax, kWtsp, 0.7F, 1,
                "descent", kSeed, /*batch_size=*/256, "analytic", opts, exec);
            thr_old = scheme_old.solve().thresholds;
        }
        std::vector<float> thr_new;
        {
            const ScopedEnv with_s0("LOKI_BENCH_DTS_NO_S0", nullptr);
            DynamicThresholdScheme scheme_new(
                branching, kRefDucy, kNbins, /*ntrials=*/256, /*nprobs=*/8,
                0.05F, t_new, /*nthresholds=*/60, kDucyMax, kWtsp, 0.7F, 1,
                "descent", kSeed, /*batch_size=*/256, "analytic", opts, exec);
            thr_new = scheme_new.solve().thresholds;
        }
        REQUIRE(thr_old.size() == branching.size());
        REQUIRE(same_float_bits(thr_old, thr_new));
    }

    SECTION("evaluate() and simulate_h1_scores() are bit-exact across modes") {
        const std::vector<float> fixed_thr = {1.5F, 2.0F, 2.5F,
                                              3.0F, 3.5F, 4.0F};
        for (const std::string_view mode : {"improved", "shared"}) {
            CAPTURE(mode);
            std::vector<float> h1_old;
            std::vector<State> eval_old;
            {
                const ScopedEnv no_s0("LOKI_BENCH_DTS_NO_S0", "1");
                const DynamicThresholdScheme scheme_old(
                    branching, kRefDucy, kNbins, /*ntrials=*/128, /*nprobs=*/6,
                    0.05F, kTOld, /*nthresholds=*/40, kDucyMax, kWtsp, 1.0F, 1,
                    mode, kSeed, /*batch_size=*/128, exec);
                h1_old   = scheme_old.simulate_h1_scores(512, 99);
                eval_old = scheme_old.evaluate(fixed_thr, 512, 77);
            }
            std::vector<float> h1_new;
            std::vector<State> eval_new;
            {
                const ScopedEnv with_s0("LOKI_BENCH_DTS_NO_S0", nullptr);
                const DynamicThresholdScheme scheme_new(
                    branching, kRefDucy, kNbins, /*ntrials=*/128, /*nprobs=*/6,
                    0.05F, t_new, /*nthresholds=*/40, kDucyMax, kWtsp, 1.0F, 1,
                    mode, kSeed, /*batch_size=*/128, exec);
                h1_new   = scheme_new.simulate_h1_scores(512, 99);
                eval_new = scheme_new.evaluate(fixed_thr, 512, 77);
            }
            REQUIRE(same_float_bits(h1_old, h1_new));
            REQUIRE(same_states_bits(eval_old, eval_new));
        }
    }

    if (std::string_view(backend) == "cpu") {
        SECTION("evaluate_scheme free function is bit-exact") {
            const std::vector<float> fixed_thr = {1.5F, 2.0F, 2.5F,
                                                  3.0F, 3.5F, 4.0F};
            std::vector<State> eval_old;
            {
                const ScopedEnv no_s0("LOKI_BENCH_DTS_NO_S0", "1");
                eval_old = detection::evaluate_scheme(
                    fixed_thr, branching, kRefDucy, kNbins, /*ntrials=*/512,
                    kTOld, kDucyMax, kWtsp, /*seed=*/123);
            }
            std::vector<State> eval_new;
            {
                const ScopedEnv with_s0("LOKI_BENCH_DTS_NO_S0", nullptr);
                eval_new = detection::evaluate_scheme(
                    fixed_thr, branching, kRefDucy, kNbins, /*ntrials=*/512,
                    t_new, kDucyMax, kWtsp, /*seed=*/123);
            }
            REQUIRE(same_states_bits(eval_old, eval_new));
        }
    }
}

TEST_CASE("DTS noise-free injection achieves exact target boxcar S/N across "
          "nbins",
          "[thresholds][dts_s0]") {
    const ScopedEnv with_s0("LOKI_BENCH_DTS_NO_S0", nullptr);
    const std::vector<float> branching(8, 2.0F);
    const SizeType nstages   = branching.size();
    constexpr float kRefDucy = 0.1F;
    constexpr float kDucyMax = 0.3F;
    constexpr float kWtsp    = 1.5F;
    constexpr float kTarget  = 10.0F;

    for (const SizeType nbins :
         {SizeType{16}, SizeType{32}, SizeType{64}, SizeType{128},
          SizeType{256}, SizeType{1024}}) {
        CAPTURE(nbins);
        const auto profile =
            simulation::generate_folded_profile(nbins, kRefDucy);
        const auto widths =
            detection::generate_box_width_trials(nbins, kDucyMax, kWtsp);
        const float s0 = compute_profile_s0(nbins, kRefDucy, kDucyMax, kWtsp);
        const float bias_snr = static_cast<float>(static_cast<double>(kTarget) /
                                                  static_cast<double>(s0)) /
                               static_cast<float>(std::sqrt(nstages + 1));

        // Sum of (nstages + 1) noise-free segments scored with
        // stdnoise = sqrt(nstages + 1).
        std::vector<float> fold(nbins);
        const float total_scale = bias_snr * static_cast<float>(nstages + 1);
        for (SizeType i = 0; i < nbins; ++i) {
            fold[i] = total_scale * profile[i];
        }
        std::vector<float> snrs(widths.size());
        detection::snr_boxcar_1d(fold, widths, snrs,
                                 static_cast<float>(std::sqrt(nstages + 1)));
        const float measured = *std::ranges::max_element(snrs);
        REQUIRE_THAT(measured, WithinAbs(kTarget, 1e-5));

        // High-S/N end-to-end check on the engine: median final-stage H1 score
        // is centred on T (not s0 * T).
        constexpr float kHighSnr = 1000.0F;
        for (const std::string_view backend : {"cpu", "cuda"}) {
            if (skip_backend(backend)) {
                continue;
            }
            CAPTURE(backend);
            const DynamicThresholdScheme scheme(
                branching, kRefDucy, nbins, /*ntrials=*/64, /*nprobs=*/4, 0.05F,
                kHighSnr, /*nthresholds=*/20, kDucyMax, kWtsp, 0.7F, 1,
                "descent", /*seed=*/7, /*batch_size=*/64, exec_of(backend));
            constexpr SizeType kTrials = 64;
            const auto scores          = scheme.simulate_h1_scores(kTrials, 11);
            std::vector<float> last_stage(
                scores.begin() +
                    static_cast<std::ptrdiff_t>((nstages - 1) * kTrials),
                scores.end());
            std::ranges::sort(last_stage);
            const float median = last_stage[kTrials / 2];
            REQUIRE_THAT(median, WithinAbs(kHighSnr, 5.0));
        }
    }
}

TEST_CASE("shared and improved threshold grids do not saturate at snr_final = "
          "10.0 and save records snr_final and profile_boxcar_s0",
          "[thresholds][dts_s0]") {
    const auto* backend = GENERATE("cpu", "cuda");
    CAPTURE(backend);
    if (skip_backend(backend)) {
        SKIP("needs a CUDA build");
    }

    const ScopedEnv with_s0("LOKI_BENCH_DTS_NO_S0", nullptr);
    const std::vector<float> branching = {2.0F, 3.0F, 2.0F, 2.5F, 2.0F, 2.0F};
    constexpr float kRefDucy           = 0.1F;
    constexpr SizeType kNbins          = 32;
    constexpr float kDucyMax           = 0.3F;
    constexpr float kWtsp              = 1.5F;
    constexpr float kSnrFinal          = 10.0F;
    constexpr SizeType kNthresholds    = 80;
    const float expected_s0 =
        compute_profile_s0(kNbins, kRefDucy, kDucyMax, kWtsp);
    const test::TempDir tmp("loki-dts-s0-save");

    for (const std::string_view mode : {"shared", "improved"}) {
        CAPTURE(mode);
        const std::string_view guess =
            mode == "improved" ? "window" : "analytic";
        DynamicThresholdScheme scheme(
            branching, kRefDucy, kNbins, /*ntrials=*/256, /*nprobs=*/8, 0.05F,
            kSnrFinal, kNthresholds, kDucyMax, kWtsp, 1.0F, 1, mode,
            /*seed=*/123, /*batch_size=*/256, guess, exec_of(backend));
        const auto grid = scheme.get_thresholds();
        REQUIRE(grid.size() == kNthresholds);
        REQUIRE(grid.back() >= kSnrFinal + 5.0F - 1e-5F);

        scheme.run(6, /*show_progress=*/false);

        const auto best_path = scheme.get_best_path_thresholds(0.1F);
        REQUIRE(best_path.size() == branching.size());
        for (const float t : best_path) {
            REQUIRE(t < grid.back() - 1e-5F);
        }

        if (mode == "shared") {
            const auto sol = scheme.solve();
            REQUIRE(sol.search_thresholds.size() == branching.size());
            for (const float t : sol.search_thresholds) {
                REQUIRE(t < grid.back() - 1e-5F);
            }
        }

        const auto saved_path = scheme.save((tmp / mode).string());
        REQUIRE(std::filesystem::exists(saved_path));
        const HighFive::File file(saved_path, HighFive::File::ReadOnly);
        float saved_snr_final{};
        float saved_s0{};
        file.getAttribute("snr_final").read(saved_snr_final);
        file.getAttribute("profile_boxcar_s0").read(saved_s0);
        REQUIRE_THAT(saved_snr_final, WithinAbs(kSnrFinal, 1e-5));
        REQUIRE_THAT(saved_s0, WithinAbs(expected_s0, 1e-5));
    }
}

TEST_CASE("EPRegionPlanner plan cache validates score_mode and records "
          "profile_boxcar_s0",
          "[ep_freq_sweep][dts_s0]") {
    const test::TempDir dir("loki-ep-cache-score-mode");
    const auto cache_file = dir / "ep_plan_score_mode.h5";

    const std::vector<ParamLimit> limits = {{-10.0, 10.0}, {140.0, 142.0}};
    const search::PulsarSearchConfig cfg_single(
        /*nsamps=*/32768, /*tsamp=*/64e-6, /*nbins=*/32, /*eta=*/1.0, limits,
        /*ducy_max=*/0.2, /*wtsp=*/1.5, /*use_fourier=*/false, /*nthreads=*/1,
        /*max_process_memory_gb=*/4.0, /*region_growth_factor=*/2.0,
        /*nbins_max=*/1024, /*nbins_min_lossy_bf=*/64, /*bseg_brute=*/512,
        /*nsegments=*/8, /*snr_min=*/5.0, /*max_passing_candidates=*/100000,
        /*prune_poly_order=*/2, /*p_orb_min=*/1e-5, /*m_c_max=*/10.0,
        /*m_p_min=*/1.4, /*propagator_significance=*/2.0,
        /*validation_significance=*/5.0, /*use_conservative_tile=*/false,
        /*use_boxcar_kadane=*/false, /*target_snr=*/std::nullopt,
        /*overflow_keep_fraction=*/0.5, detection::ScoreMode::kBoxcarGlrt);

    {
        const algorithms::EPRegionPlanner<float> planner(
            cfg_single, /*min_pd=*/0.1F, "taylor", /*ref_ducy=*/0.1F,
            cache_file);
        REQUIRE(planner.get_nchunks() >= 1);
    }

    {
        const HighFive::File file(cache_file.string(),
                                  HighFive::File::ReadOnly);
        std::string version;
        std::string score_mode;
        file.getAttribute("ep_plan_cache_version").read(version);
        file.getAttribute("score_mode").read(score_mode);
        REQUIRE(version == "1.25.0");
        REQUIRE(score_mode == "boxcar_glrt");
        const auto chunk0 = file.getGroup("chunks").getGroup("chunk_0000");
        REQUIRE(chunk0.hasAttribute("profile_boxcar_s0"));
        float chunk_s0{};
        chunk0.getAttribute("profile_boxcar_s0").read(chunk_s0);
        REQUIRE(chunk_s0 > 0.5F);
        REQUIRE(chunk_s0 < 1.0F);
    }

    // Matching score_mode loads cleanly.
    REQUIRE_NOTHROW(algorithms::EPRegionPlanner<float>(
        cfg_single, /*min_pd=*/0.1F, "taylor", /*ref_ducy=*/0.1F, cache_file));

    // Mismatched score_mode is rejected.
    const auto cfg_double =
        cfg_single.with_score_mode(detection::ScoreMode::kDoubleBoxcarGlrt);
    REQUIRE_THROWS_AS(algorithms::EPRegionPlanner<float>(
                          cfg_double, /*min_pd=*/0.1F, "taylor",
                          /*ref_ducy=*/0.1F, cache_file),
                      std::invalid_argument);
}

} // namespace loki
