#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <highfive/highfive.hpp>

#include "loki/algorithms/ep_regions.hpp"
#include "loki/algorithms/ffa.hpp"
#include "loki/algorithms/prune.hpp"
#include "loki/common/backend.hpp"
#include "loki/common/plans.hpp"
#include "loki/common/types.hpp"
#include "loki/search/configs.hpp"

#include "temp_dir.hpp"

using Catch::Approx;
using loki::Backend;
using loki::ComplexType;
using loki::Exec;
using loki::ParamLimit;
using loki::SizeType;
using loki::algorithms::compute_ffa;
using loki::algorithms::compute_ffa_scores;
using loki::algorithms::EPMultiPass;
using loki::algorithms::EPRegionPlanner;
using loki::plans::FFAPlan;
using loki::search::EPSearchConfig;
using loki::search::EPTomlConfig;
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
    std::vector<double> non_finite(1, 0.0);
    const std::uint64_t inf_bits = 0x7FF0000000000000ULL;
    std::memcpy(non_finite.data(), &inf_bits, sizeof(inf_bits));
    REQUIRE_THROWS_AS(cfg.with_eta_schedule(non_finite), std::invalid_argument);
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
    // Fourier multi-parameter EP replaces the FFA-search default with the
    // shallower EP ladder {2^-0.5, 0.5}; an explicitly uniform FFA stays
    // uniform; time-domain EP stays uniform.
    const std::vector<double> ep_ladder = {std::numbers::sqrt2 / 2, 0.5};
    const auto ep_default               = make_ep(ffa);
    const auto ep_uniform               = make_ep(ffa.with_eta_schedule({}));
    const auto ep_time                  = make_ep(accel_config(1.0, false));
    REQUIRE(!ffa.get_eta_schedule().empty());
    REQUIRE(ep_default.get_eta_schedule() == ep_ladder);
    REQUIRE(ep_uniform.get_eta_schedule().empty());
    REQUIRE(ep_time.get_eta_schedule().empty());
    REQUIRE(ep_default.with_ffa_eta_schedule({}).get_bseg_brute() ==
            ep_uniform.get_bseg_brute());
    REQUIRE(counts_of(ep_default.with_ffa_eta_schedule({})) ==
            counts_of(ep_uniform));
    REQUIRE(counts_of(ep_default.get_updated_ep_config(32, 1.0, 479.5, 480.5)
                          .with_ffa_eta_schedule({})) ==
            counts_of(ep_uniform.get_updated_ep_config(32, 1.0, 479.5, 480.5)));
    // Round-tripping an EPSearchConfig through EPSearchConfig(FFASearchConfig,
    // ...) preserves both the implicit EP default and an explicit EP schedule.
    REQUIRE(make_ep(ep_default).get_eta_schedule() == ep_ladder);
    REQUIRE(
        make_ep(ep_default.with_ffa_eta_schedule({0.5})).get_eta_schedule() ==
        std::vector<double>{0.5});
}

TEST_CASE("EP FFA eta schedule default keeps top grid and propagates",
          "[ffa][eta_schedule][ep]") {
    const std::vector<double> ep_ladder   = {std::numbers::sqrt2 / 2, 0.5};
    const std::vector<double> full_ladder = {std::numbers::sqrt2 / 2, 0.5,
                                             std::numbers::sqrt2 / 4, 0.25};
    const auto ffa = accel_config(1.0, true).with_nsegments(8);
    const EPSearchConfig base(ffa, /*prune_poly_order=*/2,
                              /*p_orb_min=*/7200.0, /*m_c_max=*/0.5,
                              /*m_p_min=*/1.2,
                              /*propagator_significance=*/3.0,
                              /*validation_significance=*/4.0,
                              /*use_conservative_tile=*/false);
    const auto uniform   = base.with_ffa_eta_schedule({});
    const auto scheduled = base.with_ffa_eta_schedule(full_ladder);
    REQUIRE(base.get_eta_schedule() == ep_ladder);
    REQUIRE(uniform.get_eta_schedule().empty());
    REQUIRE(scheduled.get_eta_schedule() == full_ladder);
    REQUIRE(base.get_bseg_ffa() == uniform.get_bseg_ffa());
    REQUIRE(scheduled.get_bseg_ffa() == uniform.get_bseg_ffa());

    const FFAPlan<ComplexType> plan_uniform(uniform);
    const FFAPlan<ComplexType> plan_base(base);
    const FFAPlan<ComplexType> plan_sched(scheduled);
    REQUIRE(plan_base.get_ncoords().back() ==
            plan_uniform.get_ncoords().back());
    REQUIRE(plan_base.get_dparams_actual().back() ==
            plan_uniform.get_dparams_actual().back());
    REQUIRE(plan_sched.get_ncoords().back() ==
            plan_uniform.get_ncoords().back());
    REQUIRE(plan_sched.get_dparams_actual().back() ==
            plan_uniform.get_dparams_actual().back());
    // At least one level below the top is strictly finer than uniform.
    bool has_finer      = false;
    const auto n_levels = std::min(plan_uniform.get_ncoords().size(),
                                   plan_base.get_ncoords().size());
    for (SizeType lvl = 0; lvl + 1 < n_levels; ++lvl) {
        if (plan_base.get_ncoords()[lvl] > plan_uniform.get_ncoords()[lvl]) {
            has_finer = true;
        }
    }
    REQUIRE(has_finer);

    // Propagates through get_updated_ep_config and with_ep_default_nsegments.
    const auto updated = base.get_updated_ep_config(32, 1.0, 479.5, 480.5);
    REQUIRE(updated.get_eta_schedule() == ep_ladder);
    REQUIRE(updated.get_bseg_ffa() == base.get_bseg_ffa());
    const auto with_segs = base.with_ep_default_nsegments(16);
    REQUIRE(with_segs.get_eta_schedule() == ep_ladder);

    // Explicitly clearing back to uniform stays uniform across updates.
    const auto cleared = scheduled.with_ffa_eta_schedule({});
    REQUIRE(cleared.get_eta_schedule().empty());
    REQUIRE(counts_of(cleared) == counts_of(uniform));
    REQUIRE(cleared.get_updated_ep_config(32, 1.0, 479.5, 480.5)
                .get_eta_schedule()
                .empty());

    // Plan cache distinguishes default ladder vs uniform vs custom EP plans.
    const loki::test::TempDir dir("loki-ep-eta-sched-cache");
    const auto cache_path = dir / "plan_cache.h5";
    const EPRegionPlanner<ComplexType> planned_base(
        base, /*min_pd=*/0.1F, "taylor", /*ref_ducy=*/0.1F, cache_path, {},
        /*n_workers=*/1, Exec::cpu(1));
    REQUIRE(planned_base.get_nchunks() >= 1);
    REQUIRE_NOTHROW(EPRegionPlanner<ComplexType>(
        base, /*min_pd=*/0.1F, "taylor", /*ref_ducy=*/0.1F, cache_path, {},
        /*n_workers=*/1, Exec::cpu(1)));
    REQUIRE_THROWS_AS(EPRegionPlanner<ComplexType>(
                          uniform, /*min_pd=*/0.1F, "taylor", /*ref_ducy=*/0.1F,
                          cache_path, {}, /*n_workers=*/1, Exec::cpu(1)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(
        EPRegionPlanner<ComplexType>(scheduled, /*min_pd=*/0.1F, "taylor",
                                     /*ref_ducy=*/0.1F, cache_path, {},
                                     /*n_workers=*/1, Exec::cpu(1)),
        std::invalid_argument);
}

TEST_CASE("EP FFA eta schedule default and override run on CPU and CUDA",
          "[ffa][eta_schedule][ep][cuda]") {
    const std::vector<double> ep_ladder = {std::numbers::sqrt2 / 2, 0.5};
    const auto ts_e                     = noise(kNsamps, 11);
    const std::vector<float> ts_v(kNsamps, 1.0F);
    const std::vector<ParamLimit> limits = {{.min = -10.0, .max = 10.0},
                                            {.min = 140.0, .max = 142.0}};
    const EPSearchConfig base(kNsamps, kTsamp, /*nbins=*/32, /*eta=*/1.0,
                              limits, /*ducy_max=*/0.2, /*wtsp=*/1.5,
                              /*use_fourier=*/true, /*nthreads=*/1,
                              /*max_process_memory_gb=*/4.0,
                              /*region_growth_factor=*/1.5, /*nbins_max=*/1024,
                              /*nbins_min_lossy_bf=*/64,
                              /*bseg_brute=*/std::nullopt, /*nsegments=*/8,
                              /*snr_min=*/5.0);
    const auto explicit_def = base.with_ffa_eta_schedule(ep_ladder);
    const auto cleared      = base.with_ffa_eta_schedule({});
    const std::vector<float> thresholds(8, 0.0F);
    const std::vector<SizeType> ref_segs = {0};
    const loki::test::TempDir dir("loki-ep-eta-sched-run");

    auto run_ep = [&](const EPSearchConfig& cfg, const std::string& prefix,
                      Exec exec) {
        EPMultiPass<ComplexType> mp(
            cfg, thresholds, /*n_runs=*/std::nullopt, ref_segs,
            /*ascend_levels=*/{}, /*max_sugg=*/1U << 16U, /*batch_size=*/1024,
            "taylor", /*show_progress=*/false, {}, exec);
        mp.execute(ts_e, ts_v, dir.path(), prefix);
        const auto h5_path = dir / (prefix + "_pruning_nstages_8_results.h5");
        const HighFive::File file(h5_path.string(), HighFive::File::ReadOnly);
        return file.getDataSet("runs/000_00/scores").read<std::vector<float>>();
    };

    const auto cpu_base  = run_ep(base, "cpu_base", Exec::cpu(1));
    const auto cpu_expl  = run_ep(explicit_def, "cpu_expl", Exec::cpu(1));
    const auto cpu_clear = run_ep(cleared, "cpu_clear", Exec::cpu(1));
    REQUIRE(!cpu_base.empty());
    REQUIRE(cpu_expl == cpu_base);
    REQUIRE(!cpu_clear.empty());
    const float cpu_max = *std::max_element(cpu_base.begin(), cpu_base.end());

    if (loki::is_available(Backend::kCUDA)) {
        const auto gpu_base  = run_ep(base, "gpu_base", Exec::cuda(0));
        const auto gpu_expl  = run_ep(explicit_def, "gpu_expl", Exec::cuda(0));
        const auto gpu_clear = run_ep(cleared, "gpu_clear", Exec::cuda(0));
        REQUIRE(!gpu_base.empty());
        REQUIRE(gpu_expl == gpu_base);
        REQUIRE(!gpu_clear.empty());
        const float gpu_max =
            *std::max_element(gpu_base.begin(), gpu_base.end());
        REQUIRE(gpu_max == Approx(cpu_max).margin(1.0e-2F));
    }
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
    const std::vector<ParamLimit> accel  = {{.min = -100.0, .max = 100.0},
                                            {.min = 479.0, .max = 481.0}};
    const std::vector<ParamLimit> jerk   = {{.min = -1.0, .max = 1.0},
                                            {.min = -100.0, .max = 100.0},
                                            {.min = 479.0, .max = 481.0}};
    for (const auto& limits : {period, jerk}) {
        const FFASearchConfig cfg(kNsamps, kTsamp, 32, 1.0, limits);
        REQUIRE(cfg.get_eta_schedule().empty());
    }
    // PulsarSearchConfig / EPSearchConfig with nsegments unset (1 segment)
    // configures pure FFA searches, so 2-param Fourier uses the FFA ladder and
    // 1-param / 3-param / time-domain stay uniform; once segmented for EP
    // (nsegments > 1), Fourier multi-parameter searches switch to {2^-0.5,
    // 0.5}.
    const std::vector<double> ep_ladder = {std::numbers::sqrt2 / 2, 0.5};
    const EPSearchConfig psr_accel(kNsamps, kTsamp, 32, 1.0, accel);
    const EPSearchConfig psr_jerk(kNsamps, kTsamp, 32, 1.0, jerk);
    const EPSearchConfig psr_period(kNsamps, kTsamp, 32, 1.0, period);
    const EPSearchConfig psr_time(kNsamps, kTsamp, 32, 1.0, accel, 0.2, 1.5,
                                  /*use_fourier=*/false);
    REQUIRE(psr_accel.get_eta_schedule() == ladder);
    REQUIRE(psr_jerk.get_eta_schedule().empty());
    REQUIRE(psr_period.get_eta_schedule().empty());
    REQUIRE(psr_time.get_eta_schedule().empty());
    REQUIRE(psr_accel.with_ep_default_nsegments(8).get_eta_schedule() ==
            ep_ladder);
    REQUIRE(psr_accel.with_nsegments(8).get_eta_schedule() == ep_ladder);
    REQUIRE(psr_jerk.with_ep_default_nsegments(8).get_eta_schedule() ==
            ep_ladder);
    REQUIRE(psr_period.with_ep_default_nsegments(8).get_eta_schedule().empty());
    REQUIRE(psr_time.with_ep_default_nsegments(8).get_eta_schedule().empty());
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

    // EP TOML [search] eta_ladder switches the EP default {2^-0.5, 0.5} off.
    const std::vector<double> ep_ladder = {std::numbers::sqrt2 / 2, 0.5};
    std::string ep_text(EPTomlConfig::default_toml_string());
    auto ep_toml = EPTomlConfig::from_string(ep_text);
    REQUIRE(ep_toml.eta_ladder);
    ep_toml.f_min   = 10.0;
    ep_toml.f_max   = 20.0;
    ep_toml.acc_min = -100.0;
    ep_toml.acc_max = 100.0;
    REQUIRE(ep_toml.to_ep_search_config(kNsamps, kTsamp).get_eta_schedule() ==
            ep_ladder);
    const auto ep_pos = ep_text.find(on);
    REQUIRE(ep_pos != std::string::npos);
    ep_text.replace(ep_pos, on.size(), "eta_ladder = false");
    auto ep_off = EPTomlConfig::from_string(ep_text);
    REQUIRE(!ep_off.eta_ladder);
    ep_off.f_min   = 10.0;
    ep_off.f_max   = 20.0;
    ep_off.acc_min = -100.0;
    ep_off.acc_max = 100.0;
    REQUIRE(
        ep_off.to_ep_search_config(kNsamps, kTsamp).get_eta_schedule().empty());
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
