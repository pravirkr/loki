#include <cstdint>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "loki/algorithms/ffa.hpp"
#include "loki/common/backend.hpp"
#include "loki/common/plans.hpp"
#include "loki/common/types.hpp"
#include "loki/search/configs.hpp"

using Catch::Approx;
using loki::Backend;
using loki::ComplexType;
using loki::Exec;
using loki::ParamLimit;
using loki::SizeType;
using loki::algorithms::compute_ffa;
using loki::algorithms::compute_ffa_scores;
using loki::plans::FFAPlan;
using loki::search::EPSearchConfig;
using loki::search::FFASearchConfig;
using loki::search::FFATomlConfig;

namespace {

constexpr SizeType kNsamps = SizeType{1} << 16U;
constexpr double kTsamp    = 64.0e-6;

// An acceleration search whose acceleration is resolved on the top levels.
FFASearchConfig accel_config(double eta,
                             bool use_fourier,
                             double acc_max  = 25000.0,
                             SizeType nsamps = kNsamps) {
    const std::vector<ParamLimit> limits = {{.min = -acc_max, .max = acc_max},
                                            {.min = 479.0, .max = 481.0}};
    return {nsamps,
            kTsamp,
            /*nbins=*/32,
            eta,
            limits,
            /*ducy_max=*/0.3,
            /*wtsp=*/1.1,
            use_fourier,
            /*nthreads=*/1,
            /*max_process_memory_gb=*/4.0,
            /*region_growth_factor=*/1.5,
            /*nbins_max=*/1024,
            /*nbins_min_lossy_bf=*/64,
            /*bseg_brute=*/64};
}

std::vector<float> noise(SizeType n, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0F, 1.0F);
    std::vector<float> ts(n);
    for (auto& v : ts) {
        v = dist(rng);
    }
    return ts;
}

std::vector<std::vector<SizeType>> counts_of(const FFASearchConfig& cfg) {
    const FFAPlan<ComplexType> plan(cfg);
    return plan.get_param_counts();
}

} // namespace

TEST_CASE("eta schedule of ones is bit-exact against a uniform eta",
          "[ffa][eta_schedule]") {
    const auto ts_e = noise(kNsamps, 11);
    const std::vector<float> ts_v(kNsamps, 1.0F);
    for (const bool use_fourier : {true, false}) {
        CAPTURE(use_fourier);
        const auto cfg = accel_config(1.0, use_fourier).with_eta_schedule({});
        const auto cfg_ones = cfg.with_eta_schedule({1.0, 1.0});
        REQUIRE(counts_of(cfg) == counts_of(cfg_ones));
        std::vector<Exec> execs = {Exec::cpu(1)};
        if (loki::is_available(Backend::kCUDA)) {
            execs.push_back(Exec::cuda(0));
        }
        for (const auto& exec : execs) {
            auto [a, plan_a] =
                compute_ffa_scores(ts_e, ts_v, cfg, true, false, exec);
            auto [b, plan_b] =
                compute_ffa_scores(ts_e, ts_v, cfg_ones, true, false, exec);
            REQUIRE(a == b);
        }
        if (use_fourier) {
            auto [a, plan_a] = compute_ffa<ComplexType>(ts_e, ts_v, cfg, true,
                                                        false, Exec::cpu(1));
            auto [b, plan_b] = compute_ffa<ComplexType>(
                ts_e, ts_v, cfg_ones, true, false, Exec::cpu(1));
            REQUIRE(a == b);
        }
    }
}

TEST_CASE("eta schedule sets the grids below the top level only",
          "[ffa][eta_schedule]") {
    const auto nominal =
        counts_of(accel_config(1.0, true).with_eta_schedule({}));
    const auto half = counts_of(accel_config(0.5, true).with_eta_schedule({}));
    const auto sched =
        counts_of(accel_config(1.0, true).with_eta_schedule({0.5}));
    REQUIRE(sched.size() == nominal.size());
    // Every level below the top as with eta / 2, the top as with eta.
    for (SizeType i = 0; i + 1 < sched.size(); ++i) {
        CAPTURE(i);
        REQUIRE(sched[i] == half[i]);
    }
    REQUIRE(sched.back() == nominal.back());

    // Levels past the end of the schedule repeat its last entry.
    const auto ramp =
        counts_of(accel_config(1.0, true).with_eta_schedule({1.0, 0.5}));
    const auto n = ramp.size();
    REQUIRE(ramp[n - 1] == nominal[n - 1]);
    REQUIRE(ramp[n - 2] == nominal[n - 2]);
    for (SizeType i = 0; i + 2 < n; ++i) {
        CAPTURE(i);
        REQUIRE(ramp[i] == half[i]);
    }
}

TEST_CASE("eta schedule leaves other segment lengths nominal",
          "[ffa][eta_schedule]") {
    // Non-dyadic length: tobs is shorter than the top segment.
    const SizeType nsamps = (SizeType{3} << 14U) + 123;
    const auto cfg        = accel_config(1.0, true, 25000.0, nsamps);
    const auto sched      = cfg.with_eta_schedule({0.5});
    REQUIRE(sched.get_dparams(cfg.get_tobs()) ==
            cfg.get_dparams(cfg.get_tobs()));
    REQUIRE(sched.get_dparams_f(cfg.get_tobs()) ==
            cfg.get_dparams_f(cfg.get_tobs()));
    REQUIRE(sched.get_dparams_f(sched.get_tseg_brute()).back() ==
            Approx(sched.get_dparams(sched.get_tseg_brute()).back()));
    REQUIRE(sched.get_param_grid_count(cfg.get_tobs()) ==
            cfg.get_param_grid_count(cfg.get_tobs()));
    REQUIRE(sched.get_dparams(cfg.get_tseg_ffa()) ==
            cfg.get_dparams(cfg.get_tseg_ffa()));
    // Kept by the derived configs.
    REQUIRE(sched.with_nsegments(2).get_eta_schedule() ==
            std::vector<double>{0.5});
    REQUIRE(
        sched.get_updated_config(32, 1.0, 479.5, 480.5).get_eta_schedule() ==
        std::vector<double>{0.5});
}

TEST_CASE("eta schedule validation", "[ffa][eta_schedule]") {
    const auto cfg = accel_config(1.0, true).with_eta_schedule({});
    REQUIRE(cfg.get_eta_schedule().empty());
    REQUIRE_THROWS_AS(cfg.with_eta_schedule({0.0}), std::invalid_argument);
    REQUIRE_THROWS_AS(cfg.with_eta_schedule({-0.5}), std::invalid_argument);
    REQUIRE_THROWS_AS(
        cfg.with_eta_schedule({std::numeric_limits<double>::infinity()}),
        std::invalid_argument);
    // At most 2x finer than the level above (the top is 1).
    REQUIRE_THROWS_AS(cfg.with_eta_schedule({0.4}), std::invalid_argument);
    REQUIRE_THROWS_AS(cfg.with_eta_schedule({1.0, 0.45}),
                      std::invalid_argument);
    REQUIRE_NOTHROW(cfg.with_eta_schedule({0.5, 0.25, 0.25}));
    REQUIRE_NOTHROW(cfg.with_eta_schedule({2.0, 1.0}));
}

TEST_CASE("EP configs reject an eta schedule", "[ffa][eta_schedule][ep]") {
    const auto ffa     = accel_config(1.0, true).with_nsegments(8);
    const auto make_ep = [](FFASearchConfig cfg) {
        return EPSearchConfig(std::move(cfg), /*prune_poly_order=*/2,
                              /*p_orb_min=*/7200.0, /*m_c_max=*/0.5,
                              /*m_p_min=*/1.2,
                              /*propagator_significance=*/3.0,
                              /*validation_significance=*/4.0,
                              /*use_conservative_tile=*/false);
    };
    REQUIRE_NOTHROW(make_ep(ffa));
    REQUIRE_THROWS_AS(make_ep(ffa.with_eta_schedule({0.5})),
                      std::invalid_argument);
    // The FFA-search default is dropped: an EP run from a default config is
    // the run from an explicitly uniform one.
    const auto ep_default = make_ep(ffa);
    const auto ep_uniform = make_ep(ffa.with_eta_schedule({}));
    REQUIRE(!ffa.get_eta_schedule().empty());
    REQUIRE(ep_default.get_eta_schedule().empty());
    REQUIRE(ep_default.get_bseg_brute() == ep_uniform.get_bseg_brute());
    REQUIRE(counts_of(ep_default) == counts_of(ep_uniform));
    REQUIRE(
        counts_of(ep_default.get_updated_ep_config(32, 1.0, 479.5, 480.5)) ==
        counts_of(ep_uniform.get_updated_ep_config(32, 1.0, 479.5, 480.5)));
}

TEST_CASE("eta schedule default: Fourier acceleration searches only",
          "[ffa][eta_schedule]") {
    const std::vector<double> ladder = {
        1.0, 1.0, std::numbers::sqrt2 / 2, 0.5, std::numbers::sqrt2 / 4, 0.25};
    const auto fourier = accel_config(1.0, true);
    REQUIRE(fourier.get_eta_schedule() == ladder);
    REQUIRE(accel_config(1.0, false).get_eta_schedule().empty());
    // Derived configs keep the default, and an explicit uniform eta.
    REQUIRE(fourier.with_nsegments(2).get_eta_schedule() == ladder);
    REQUIRE(
        fourier.get_updated_config(32, 1.0, 479.5, 480.5).get_eta_schedule() ==
        ladder);
    const auto uniform = fourier.with_eta_schedule({});
    REQUIRE(uniform.with_nsegments(2).get_eta_schedule().empty());
    REQUIRE(uniform.get_updated_config(32, 1.0, 479.5, 480.5)
                .get_eta_schedule()
                .empty());
    // Period-only and jerk searches keep a uniform eta.
    const std::vector<ParamLimit> period = {{.min = 479.0, .max = 481.0}};
    const std::vector<ParamLimit> jerk   = {{.min = -1.0, .max = 1.0},
                                            {.min = -100.0, .max = 100.0},
                                            {.min = 479.0, .max = 481.0}};
    for (const auto& limits : {period, jerk}) {
        const FFASearchConfig cfg(kNsamps, kTsamp, 32, 1.0, limits);
        REQUIRE(cfg.get_eta_schedule().empty());
    }
}

TEST_CASE("TOML eta_ladder switches the default off", "[ffa][eta_schedule]") {
    std::string text(FFATomlConfig::default_toml_string());
    auto toml = FFATomlConfig::from_string(text);
    REQUIRE(toml.eta_ladder);
    toml.acc_min = -100.0;
    toml.acc_max = 100.0;
    REQUIRE(!toml.to_search_config(kNsamps, kTsamp).get_eta_schedule().empty());
    const std::string on = "eta_ladder = true";
    const auto pos       = text.find(on);
    REQUIRE(pos != std::string::npos);
    text.replace(pos, on.size(), "eta_ladder = false");
    auto off = FFATomlConfig::from_string(text);
    REQUIRE(!off.eta_ladder);
    off.acc_min = -100.0;
    off.acc_max = 100.0;
    REQUIRE(off.to_search_config(kNsamps, kTsamp).get_eta_schedule().empty());
}

// A level below the top larger than the top (acceleration unresolved on the
// top levels, a finer level below): buffers are sized by the largest level.
TEST_CASE("eta schedule CPU vs CUDA when a lower level outgrows the top",
          "[ffa][eta_schedule][cuda]") {
    if (!loki::is_available(Backend::kCUDA)) {
        SKIP("needs a CUDA build");
    }
    const auto ts_e = noise(kNsamps, 5);
    const std::vector<float> ts_v(kNsamps, 1.0F);
    for (const double acc_max : {300.0, 25000.0}) {
        for (const bool use_fourier : {true, false}) {
            CAPTURE(acc_max, use_fourier);
            const auto cfg = accel_config(1.0, use_fourier, acc_max)
                                 .with_eta_schedule({0.5, 0.25});
            auto [cpu, plan_c] =
                compute_ffa_scores(ts_e, ts_v, cfg, true, false, Exec::cpu(1));
            auto [gpu, plan_g] =
                compute_ffa_scores(ts_e, ts_v, cfg, true, false, Exec::cuda(0));
            REQUIRE(cpu.size() == gpu.size());
            REQUIRE(!cpu.empty());
            for (SizeType i = 0; i < cpu.size(); ++i) {
                REQUIRE(gpu[i] == Approx(cpu[i]).margin(1.0e-2F));
            }
        }
    }
}
