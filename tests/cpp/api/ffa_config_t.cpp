#include <bit>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "loki/common/types.hpp"
#include "loki/detection/score.hpp"
#include "loki/io/preprocess.hpp"
#include "loki/search/configs.hpp"

#include "temp_dir.hpp"

using Catch::Matchers::WithinAbs;
using loki::test::TempDir;

TEST_CASE("FFASearchConfig standard construction and getters",
          "[config][ffa]") {
    const std::vector<loki::ParamLimit> limits = {{1.0, 10.0}};
    const loki::search::FFASearchConfig cfg(
        /*nsamps=*/1048576,
        /*tsamp=*/0.0001,
        /*nbins=*/64,
        /*eta=*/1.0, limits,
        /*ducy_max=*/0.2,
        /*wtsp=*/1.5,
        /*use_fourier=*/true,
        /*nthreads=*/4,
        /*max_process_memory_gb=*/4.0,
        /*region_growth_factor=*/2.0,
        /*nbins_max=*/1024,
        /*nbins_min_lossy_bf=*/64,
        /*bseg_brute=*/32,
        /*nsegments=*/16384,
        /*snr_min=*/6.0,
        /*max_passing_candidates=*/1000000,
        /*use_boxcar_kadane=*/false);

    REQUIRE(cfg.get_nsamps() == 1048576);
    REQUIRE_THAT(cfg.get_tsamp(), WithinAbs(0.0001, 1e-12));
    REQUIRE_THAT(cfg.get_tobs(), WithinAbs(1048576 * 0.0001, 1e-6));
    REQUIRE(cfg.get_nbins() == 64);
    REQUIRE_THAT(cfg.get_eta(), WithinAbs(1.0, 1e-9));
    REQUIRE(cfg.get_param_limits().size() == 1);
    REQUIRE_THAT(cfg.get_param_limits()[0].min, WithinAbs(1.0, 1e-9));
    REQUIRE_THAT(cfg.get_param_limits()[0].max, WithinAbs(10.0, 1e-9));
    REQUIRE_THAT(cfg.get_ducy_max(), WithinAbs(0.2, 1e-9));
    REQUIRE_THAT(cfg.get_wtsp(), WithinAbs(1.5, 1e-9));
    REQUIRE(cfg.get_use_fourier() == true);
    REQUIRE(cfg.get_nthreads() >= 1);
    REQUIRE(cfg.get_nthreads() <= 4);
    REQUIRE_THAT(cfg.get_max_process_memory_gb(), WithinAbs(4.0, 1e-9));
    REQUIRE_THAT(cfg.get_region_growth_factor(), WithinAbs(2.0, 1e-9));
    REQUIRE(cfg.get_nbins_max() == 1024);
    REQUIRE(cfg.get_nbins_min_lossy_bf() == 64);
    REQUIRE(cfg.get_bseg_brute() == 32);
    REQUIRE(cfg.get_bseg_ffa() == 64);
    REQUIRE_THAT(cfg.get_snr_min(), WithinAbs(6.0, 1e-9));
    REQUIRE(cfg.get_max_passing_candidates() == 1000000);
    REQUIRE(cfg.get_use_boxcar_kadane() == false);
    REQUIRE(cfg.get_use_conservative_tile() == false);
}

TEST_CASE("FFASearchConfig copy, move and get_updated_config",
          "[config][ffa]") {
    const std::vector<loki::ParamLimit> limits = {{2.0, 20.0}};
    const loki::search::FFASearchConfig orig(262144, 0.0002, 64, 1.0, limits,
                                             0.15, 1.4, false, 2, 2.0, 2.0, 512,
                                             32, 16, 8192, 5.0, 500000, false);

    // Copy construction
    loki::search::FFASearchConfig copied = orig;
    REQUIRE(copied.get_nsamps() == orig.get_nsamps());
    REQUIRE(copied.get_nbins() == orig.get_nbins());
    REQUIRE(copied.get_use_boxcar_kadane() == false);
    REQUIRE(copied.get_use_fourier() == false);

    // Move construction
    const loki::search::FFASearchConfig moved = std::move(copied);
    REQUIRE(moved.get_nsamps() == 262144);
    REQUIRE(moved.get_nbins() == 64);

    // get_updated_config
    const std::vector<loki::ParamLimit> new_limits = {{10.0, 50.0}};
    const auto updated = orig.get_updated_config(128, 0.5, new_limits);
    REQUIRE(updated.get_nbins() == 128);
    REQUIRE_THAT(updated.get_eta(), WithinAbs(0.5, 1e-9));
    REQUIRE_THAT(updated.get_param_limits()[0].min, WithinAbs(10.0, 1e-9));
    REQUIRE_THAT(updated.get_param_limits()[0].max, WithinAbs(50.0, 1e-9));
    REQUIRE(updated.get_nsamps() == orig.get_nsamps());
    REQUIRE_THAT(updated.get_tsamp(), WithinAbs(orig.get_tsamp(), 1e-12));

    // get_updated_config with f_min, f_max
    const auto updated2 = orig.get_updated_config(32, 1.5, 5.0, 15.0);
    REQUIRE(updated2.get_nbins() == 32);
    REQUIRE_THAT(updated2.get_eta(), WithinAbs(1.5, 1e-9));
    REQUIRE_THAT(updated2.get_param_limits()[0].min, WithinAbs(5.0, 1e-9));
    REQUIRE_THAT(updated2.get_param_limits()[0].max, WithinAbs(15.0, 1e-9));
}

TEST_CASE("FFASearchConfig validation throws on invalid arguments",
          "[config][ffa]") {
    const std::vector<loki::ParamLimit> valid_limits = {{1.0, 10.0}};

    // Zero nsamps
    REQUIRE_THROWS_AS(loki::search::FFASearchConfig(
                          0, 0.0001, 64, 1.0, valid_limits, 0.2, 1.5, true, 1,
                          8.0, 2.0, 1024, 64, std::nullopt, std::nullopt, 5.0,
                          1000, false),
                      std::runtime_error);

    // Negative tsamp
    REQUIRE_THROWS_AS(loki::search::FFASearchConfig(
                          1024, -0.0001, 64, 1.0, valid_limits, 0.2, 1.5, true,
                          1, 8.0, 2.0, 1024, 64, std::nullopt, std::nullopt,
                          5.0, 1000, false),
                      std::runtime_error);

    // Each negative case uses a valid nsamps (a power of two), so it fails
    // on its own rule.
    // nbins below 2
    for (const loki::SizeType nbins : {loki::SizeType{0}, loki::SizeType{1}}) {
        REQUIRE_THROWS_AS(loki::search::FFASearchConfig(
                              1024, 0.0001, nbins, 1.0, valid_limits, 0.2, 1.5,
                              true, 1, 8.0, 2.0, 1024, 64, std::nullopt,
                              std::nullopt, 5.0, 1000, false),
                          std::runtime_error);
    }

    // nbins need not be a power of two
    REQUIRE_NOTHROW(loki::search::FFASearchConfig(
        1024, 0.0001, 63, 1.0, valid_limits, 0.2, 1.5, true, 1, 8.0, 2.0, 1024,
        64, std::nullopt, std::nullopt, 5.0, 1000, false));

    // Invalid ducy_max
    REQUIRE_THROWS_AS(loki::search::FFASearchConfig(
                          1024, 0.0001, 64, 1.0, valid_limits, 0.0, 1.5, true,
                          1, 8.0, 2.0, 1024, 64, std::nullopt, std::nullopt,
                          5.0, 1000, false),
                      std::runtime_error);
    REQUIRE_THROWS_AS(loki::search::FFASearchConfig(
                          1024, 0.0001, 64, 1.0, valid_limits, 1.5, 1.5, true,
                          1, 8.0, 2.0, 1024, 64, std::nullopt, std::nullopt,
                          5.0, 1000, false),
                      std::runtime_error);

    // Empty param_limits
    REQUIRE_THROWS_AS(
        loki::search::FFASearchConfig(1024, 0.0001, 64, 1.0, {}, 0.2, 1.5, true,
                                      1, 8.0, 2.0, 1024, 64, std::nullopt,
                                      std::nullopt, 5.0, 1000, false),
        std::runtime_error);

    // Inverted frequency limits
    const std::vector<loki::ParamLimit> inv_limits = {{10.0, 1.0}};
    REQUIRE_THROWS_AS(loki::search::FFASearchConfig(
                          1024, 0.0001, 64, 1.0, inv_limits, 0.2, 1.5, true, 1,
                          8.0, 2.0, 1024, 64, std::nullopt, std::nullopt, 5.0,
                          1000, false),
                      std::runtime_error);

    // Invalid nsegments (bseg_brute 32 gives 32 brute segments): zero, not
    // a power of two, equal to (no FFA merge level), or more than the brute
    // segments.
    for (const loki::SizeType bad_nsegments :
         {loki::SizeType{0}, loki::SizeType{3}, loki::SizeType{6},
          loki::SizeType{32}, loki::SizeType{64}}) {
        REQUIRE_THROWS_AS(loki::search::FFASearchConfig(
                              1024, 0.0001, 64, 1.0, valid_limits, 0.2, 1.5,
                              true, 1, 8.0, 2.0, 1024, 64, loki::SizeType{32},
                              bad_nsegments, 5.0, 1000, false),
                          std::exception);
    }
    // bseg_brute above nsamps / 2 leaves no FFA level.
    REQUIRE_THROWS_AS(loki::search::FFASearchConfig(
                          1024, 0.0001, 64, 1.0, valid_limits, 0.2, 1.5, true,
                          1, 8.0, 2.0, 1024, 64, loki::SizeType{513}),
                      std::invalid_argument);

    // Kadane is rejected unconditionally in FFASearchConfig and EPSearchConfig.
    REQUIRE_THROWS_AS(
        loki::search::FFASearchConfig(1024, 0.0001, 64, 1.0, valid_limits, 0.2,
                                      1.5, true, 1, 8.0, 2.0, 1024, 64,
                                      std::nullopt, std::nullopt, 5.0, 1000,
                                      /*use_boxcar_kadane=*/true),
        std::invalid_argument);
    REQUIRE_THROWS_AS(loki::search::FFASearchConfig(
                          1024, 0.0001, 64, 1.0, valid_limits, 0.2, 1.5, true,
                          1, 8.0, 2.0, 1024, 64, std::nullopt, std::nullopt,
                          5.0, 1000,
                          /*use_boxcar_kadane=*/true,
                          loki::detection::ScoreMode::kDoubleBoxcarGlrt),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(loki::search::EPSearchConfig(
                          1024, 0.0001, 64, 1.0, valid_limits, 0.2, 1.5, true,
                          1, 8.0, 2.0, 1024, 64, std::nullopt, std::nullopt,
                          5.0, 1000, 2, 1e-5, 10.0, 1.4, 2.0, 5.0, false,
                          /*use_boxcar_kadane=*/true),
                      std::invalid_argument);
}

TEST_CASE("EPSearchConfig inherits and adds EP parameters", "[config][ep]") {
    const std::vector<loki::ParamLimit> limits = {{0.5, 5.0}};
    const loki::search::EPSearchConfig ep_cfg(
        /*nsamps=*/524288,
        /*tsamp=*/0.0001,
        /*nbins=*/64,
        /*eta=*/1.0, limits,
        /*ducy_max=*/0.2,
        /*wtsp=*/1.5,
        /*use_fourier=*/true,
        /*nthreads=*/2,
        /*max_process_memory_gb=*/4.0,
        /*region_growth_factor=*/2.0,
        /*nbins_max=*/1024,
        /*nbins_min_lossy_bf=*/64,
        /*bseg_brute=*/32,
        /*nsegments=*/8192,
        /*snr_min=*/5.0,
        /*max_passing_candidates=*/100000,
        /*prune_poly_order=*/2,
        /*p_orb_min=*/7200.0,
        /*m_c_max=*/0.5,
        /*m_p_min=*/1.2,
        /*propagator_significance=*/3.0,
        /*validation_significance=*/4.0,
        /*use_conservative_tile=*/true,
        /*use_boxcar_kadane=*/false);

    // Verify it is a valid FFASearchConfig
    const loki::search::FFASearchConfig& base_ref = ep_cfg;
    REQUIRE(base_ref.get_nsamps() == 524288);
    REQUIRE(base_ref.get_nbins() == 64);

    // EP specific parameters
    REQUIRE(ep_cfg.get_prune_poly_order() == 2);
    REQUIRE_THAT(ep_cfg.get_p_orb_min(), WithinAbs(7200.0, 1e-9));
    REQUIRE_THAT(ep_cfg.get_m_c_max(), WithinAbs(0.5, 1e-9));
    REQUIRE_THAT(ep_cfg.get_m_p_min(), WithinAbs(1.2, 1e-9));
    REQUIRE_THAT(ep_cfg.get_propagator_significance(), WithinAbs(3.0, 1e-9));
    REQUIRE_THAT(ep_cfg.get_validation_significance(), WithinAbs(4.0, 1e-9));
    REQUIRE(ep_cfg.get_use_conservative_tile() == true);
    REQUIRE(ep_cfg.get_x_mass_const() > 0.0);

    // get_updated_ep_config keeps the EP fields
    const std::vector<loki::ParamLimit> new_limits = {{1.0, 4.0}};
    const auto updated = ep_cfg.get_updated_ep_config(128, 0.5, new_limits);
    REQUIRE(updated.get_nbins() == 128);
    REQUIRE_THAT(updated.get_eta(), WithinAbs(0.5, 1e-9));
    REQUIRE_THAT(updated.get_param_limits()[0].min, WithinAbs(1.0, 1e-9));
    REQUIRE_THAT(updated.get_param_limits()[0].max, WithinAbs(4.0, 1e-9));
    REQUIRE(updated.get_prune_poly_order() == 2);
    REQUIRE_THAT(updated.get_p_orb_min(), WithinAbs(7200.0, 1e-9));
    REQUIRE_THAT(updated.get_validation_significance(), WithinAbs(4.0, 1e-9));
    REQUIRE(updated.get_use_conservative_tile() == true);

    const auto updated2 = ep_cfg.get_updated_ep_config(32, 1.5, 2.0, 3.0);
    REQUIRE(updated2.get_nbins() == 32);
    REQUIRE_THAT(updated2.get_param_limits()[0].min, WithinAbs(2.0, 1e-9));
    REQUIRE_THAT(updated2.get_param_limits()[0].max, WithinAbs(3.0, 1e-9));
    REQUIRE(updated2.get_prune_poly_order() == 2);
    REQUIRE(updated2.get_use_conservative_tile() == true);

    // PulsarSearchConfig alias compatibility
    static_assert(std::is_same_v<loki::search::PulsarSearchConfig,
                                 loki::search::EPSearchConfig>);
}

TEST_CASE("FFATomlConfig default generation and parsing", "[config][toml]") {
    const std::string_view default_toml =
        loki::search::FFATomlConfig::default_toml_string();
    REQUIRE_FALSE(default_toml.empty());
    REQUIRE(default_toml.find("[input]") != std::string_view::npos);
    REQUIRE(default_toml.find("[preprocessing]") != std::string_view::npos);
    REQUIRE(default_toml.find("[search]") != std::string_view::npos);
    REQUIRE(default_toml.find("[performance]") != std::string_view::npos);
    REQUIRE(default_toml.find("[output]") != std::string_view::npos);

    // Parse default TOML
    auto cfg = loki::search::FFATomlConfig::from_string(default_toml);
    REQUIRE(cfg.timeseries_path == "input.tim");
    REQUIRE(cfg.preprocess == true);
    REQUIRE(cfg.preprocessing.method == loki::io::PreprocessMethod::kRobust);
    REQUIRE(cfg.preprocessing.fast_median == true);
    REQUIRE(cfg.preprocessing.fast_median_min_points == 101);
    REQUIRE_THAT(cfg.min_window_periods, WithinAbs(10.0, 0.0));
    // The documented defaults are the struct defaults.
    const loki::io::PreprocessOptions defaults;
    REQUIRE(cfg.preprocessing.block_scales == defaults.block_scales);
    REQUIRE(cfg.preprocessing.window_blocks == defaults.window_blocks);
    REQUIRE(cfg.preprocessing.n_iter == defaults.n_iter);
    REQUIRE(cfg.preprocessing.clip_sigma == defaults.clip_sigma);
    REQUIRE(cfg.preprocessing.zap_periodic == defaults.zap_periodic);
    REQUIRE(cfg.preprocessing.birdies.empty());
    REQUIRE_THAT(cfg.f_min, WithinAbs(0.5, 1e-9));
    REQUIRE_THAT(cfg.f_max, WithinAbs(100.0, 1e-9));
    REQUIRE(cfg.nbins == 64);
    REQUIRE_THAT(cfg.eta, WithinAbs(1.0, 1e-9));
    REQUIRE_THAT(cfg.snr_min, WithinAbs(7.0, 1e-9));
    REQUIRE(cfg.use_fourier == true);
    REQUIRE(cfg.prefix == "loki");

    // Convert to FFASearchConfig with supplied nsamps and tsamp
    const auto search_cfg = cfg.to_search_config(1048576, 0.0001);
    REQUIRE(search_cfg.get_nsamps() == 1048576);
    REQUIRE_THAT(search_cfg.get_tsamp(), WithinAbs(0.0001, 1e-12));
    REQUIRE(search_cfg.get_nbins() == 64);
    REQUIRE_THAT(search_cfg.get_param_limits()[0].min, WithinAbs(0.5, 1e-9));
    REQUIRE_THAT(search_cfg.get_param_limits()[0].max, WithinAbs(100.0, 1e-9));
}

TEST_CASE("FFATomlConfig file roundtrip in temporary directory",
          "[config][toml]") {
    const TempDir tmp("loki-config-tests");
    const auto config_path = tmp.path() / "test_ffa_config.toml";

    // Write default TOML to file
    loki::search::FFATomlConfig::write_default(config_path);
    REQUIRE(std::filesystem::exists(config_path));

    // Load back from file
    auto loaded = loki::search::FFATomlConfig::load(config_path);
    REQUIRE(loaded.timeseries_path == "input.tim");
    REQUIRE(loaded.nbins == 64);

    // Direct FFASearchConfig::from_toml
    const auto search_cfg =
        loki::search::FFASearchConfig::from_toml(config_path, 2097152, 0.00005);
    REQUIRE(search_cfg.get_nsamps() == 2097152);
    REQUIRE_THAT(search_cfg.get_tsamp(), WithinAbs(0.00005, 1e-12));
    REQUIRE(search_cfg.get_nbins() == 64);
}

TEST_CASE("FFATomlConfig multi-dimensional parameter grids", "[config][toml]") {
    // 2D grid: frequency + acceleration
    const std::string toml_2d = R"(
[input]
timeseries = "test.tim"

[search]
f_min = 2.0
f_max = 20.0
acc_min = -1.5
acc_max = 1.5
nbins = 32
eta = 0.8
snr_min = 7.0

[performance]
nthreads = 2
)";
    auto cfg_2d = loki::search::FFATomlConfig::from_string(toml_2d);
    REQUIRE(cfg_2d.acc_min.has_value());
    REQUIRE(cfg_2d.acc_max.has_value());
    REQUIRE_THAT(*cfg_2d.acc_min, WithinAbs(-1.5, 1e-9));
    REQUIRE_THAT(*cfg_2d.acc_max, WithinAbs(1.5, 1e-9));

    const auto sc_2d = cfg_2d.to_search_config(131072, 0.001);
    REQUIRE(sc_2d.get_nparams() == 2);
    REQUIRE_THAT(sc_2d.get_param_limits()[0].min, WithinAbs(-1.5, 1e-9));
    REQUIRE_THAT(sc_2d.get_param_limits()[0].max, WithinAbs(1.5, 1e-9));
    REQUIRE_THAT(sc_2d.get_param_limits()[1].min, WithinAbs(2.0, 1e-9));
    REQUIRE_THAT(sc_2d.get_param_limits()[1].max, WithinAbs(20.0, 1e-9));

    // 3D grid: frequency + acceleration + jerk
    const std::string toml_3d = R"(
[search]
f_min = 5.0
f_max = 15.0
acc_min = -2.0
acc_max = 2.0
jerk_min = -0.05
jerk_max = 0.05
)";
    const auto cfg_3d = loki::search::FFATomlConfig::from_string(toml_3d);
    const auto sc_3d  = cfg_3d.to_search_config(131072, 0.001);
    REQUIRE(sc_3d.get_nparams() == 3);
    REQUIRE_THAT(sc_3d.get_param_limits()[0].min, WithinAbs(-0.05, 1e-9));
    REQUIRE_THAT(sc_3d.get_param_limits()[0].max, WithinAbs(0.05, 1e-9));
    REQUIRE_THAT(sc_3d.get_param_limits()[1].min, WithinAbs(-2.0, 1e-9));
    REQUIRE_THAT(sc_3d.get_param_limits()[1].max, WithinAbs(2.0, 1e-9));
    REQUIRE_THAT(sc_3d.get_param_limits()[2].min, WithinAbs(5.0, 1e-9));
    REQUIRE_THAT(sc_3d.get_param_limits()[2].max, WithinAbs(15.0, 1e-9));
}

namespace {

// Default bseg_brute for a frequency-only chunk (2^21 samples at 64 us).
loki::SizeType default_bseg(loki::SizeType nbins,
                            double f_min,
                            double f_max,
                            bool use_fourier) {
    const std::vector<loki::ParamLimit> limits = {{f_min, f_max}};
    const loki::search::FFASearchConfig cfg(
        /*nsamps=*/2097152, /*tsamp=*/64e-6, nbins, /*eta=*/1.0, limits,
        /*ducy_max=*/0.2, /*wtsp=*/1.5, use_fourier, /*nthreads=*/1,
        /*max_process_memory_gb=*/4.0, /*region_growth_factor=*/1.5,
        /*nbins_max=*/1024, /*nbins_min_lossy_bf=*/64, std::nullopt,
        std::nullopt, /*snr_min=*/6.0, /*max_passing_candidates=*/1000,
        /*use_boxcar_kadane=*/false);
    return cfg.get_bseg_brute();
}

} // namespace

TEST_CASE("FFASearchConfig default bseg_brute tracks cycles at f_max",
          "[config][ffa][bseg]") {
    // Target cycles at f_max: 4 (nbins <= 64), 2 (<= 128), 1.5 (larger);
    // B is the power of two nearest to target / (tsamp * f_max).
    SECTION("ms chunk, narrow profile") {
        REQUIRE(default_bseg(32, 200.0, 300.0, false) == 256);
        REQUIRE(default_bseg(64, 200.0, 300.0, false) == 256);
    }
    SECTION("fewer cycles for wider profiles") {
        REQUIRE(default_bseg(128, 100.0, 150.0, false) == 256);
        REQUIRE(default_bseg(512, 20.0, 30.0, false) == 1024);
    }
    SECTION("lossy Fourier uses the time-domain target") {
        REQUIRE(default_bseg(128, 100.0, 150.0, true) ==
                default_bseg(128, 100.0, 150.0, false));
    }
    SECTION("cycles at f_max stay in the target band") {
        // Cycles at f_max stay within [2.8, 5.7] for the 4-cycle target.
        for (const double f_max : {50.0, 120.0, 300.0}) {
            const auto bseg     = default_bseg(32, f_max / 1.5, f_max, false);
            const double cycles = static_cast<double>(bseg) * 64e-6 * f_max;
            REQUIRE(cycles >= 2.8);
            REQUIRE(cycles <= 5.7);
        }
    }
    SECTION("explicit bseg_brute is a minimum with equal segments") {
        const std::vector<loki::ParamLimit> limits = {{200.0, 300.0}};
        // nsamps = 2^23 + 1: 16384 segments of 513 samples, not 32768
        // segments of 512 (a series padded to twice its length).
        const loki::search::FFASearchConfig odd(
            (loki::SizeType{1} << 23U) + 1, 64e-6, 32, 1.0, limits, 0.2, 1.5,
            false, 1, 4.0, 1.5, 1024, 64, loki::SizeType{512});
        REQUIRE(odd.get_bseg_brute() == 513);
        REQUIRE(odd.get_niters_ffa() == 14);
        REQUIRE(odd.get_bseg_ffa() == 513U << 14U);
        const loki::search::FFASearchConfig twelve_m(
            12000000, 64e-6, 32, 1.0, limits, 0.2, 1.5, false, 1, 4.0, 1.5,
            1024, 64, loki::SizeType{512});
        REQUIRE(twelve_m.get_bseg_brute() == 733);
        REQUIRE(twelve_m.get_niters_ffa() == 14);
        // The effective length maps to itself.
        const loki::search::FFASearchConfig again(
            12000000, 64e-6, 32, 1.0, limits, 0.2, 1.5, false, 1, 4.0, 1.5,
            1024, 64, twelve_m.get_bseg_brute());
        REQUIRE(again.get_bseg_brute() == 733);
        REQUIRE(again.get_niters_ffa() == 14);
    }
    SECTION("explicit bseg_brute is respected") {
        const std::vector<loki::ParamLimit> limits = {{200.0, 300.0}};
        const loki::search::FFASearchConfig cfg(
            2097152, 64e-6, 32, 1.0, limits, 0.2, 1.5, false, 1, 4.0, 1.5, 1024,
            64, loki::SizeType{512}, std::nullopt, 6.0, 1000, false);
        REQUIRE(cfg.get_bseg_brute() == 512);
    }
    SECTION("non-power-of-2 nsamps selects near-target bseg_brute") {
        const std::vector<loki::ParamLimit> limits = {{200.0, 300.0}};
        for (const loki::SizeType nsamps :
             {loki::SizeType{10000}, loki::SizeType{100003},
              loki::SizeType{2000000}}) {
            for (const bool use_fourier : {false, true}) {
                const loki::search::FFASearchConfig cfg(
                    nsamps, 64e-6, 32, 1.0, limits, 0.2, 1.5, use_fourier, 1,
                    4.0, 1.5, 1024, 64, std::nullopt, std::nullopt, 6.0, 1000,
                    false);
                REQUIRE(cfg.get_nsamps() == nsamps);
                REQUIRE(cfg.get_bseg_brute() >= 2);
                REQUIRE(cfg.get_bseg_brute() < nsamps);
                REQUIRE(cfg.get_bseg_ffa() >= nsamps);
                REQUIRE(cfg.get_bseg_ffa() % cfg.get_bseg_brute() == 0);
                REQUIRE(cfg.get_niters_ffa() >= 1);
            }
        }
        // An explicit bseg_brute is a minimum: 10000 samples split into
        // 64 segments of ceil(10000 / 64) = 157 >= 128 (128 segments of 79
        // would be too short), zero-filling 48 samples.
        const loki::search::FFASearchConfig explicit_cfg(
            10000, 64e-6, 32, 1.0, limits, 0.2, 1.5, false, 1, 4.0, 1.5, 1024,
            64, loki::SizeType{128}, std::nullopt, 6.0, 1000, false);
        REQUIRE(explicit_cfg.get_bseg_brute() == 157);
        REQUIRE(explicit_cfg.get_nsegments() == 1);
        REQUIRE(explicit_cfg.get_bseg_ffa() == 10048);
        REQUIRE(explicit_cfg.get_niters_ffa() == 6);

        // EPSearchConfig also supports non-power-of-2 nsamps natively
        const loki::search::EPSearchConfig ep_np2(10000, 64e-6, 32, 1.0,
                                                  limits);
        REQUIRE(ep_np2.get_nsamps() == 10000);
        REQUIRE(ep_np2.get_bseg_ffa() >= 10000);
        const loki::search::EPSearchConfig ep_np2_cap(
            10000, 64e-6, 32, 1.0, limits, 0.2, 1.5, false, 1, 4.0, 1.5, 1024,
            64, std::nullopt, loki::SizeType{16});
        // More than one segment (EP) keeps whole segments only.
        REQUIRE(ep_np2_cap.get_nsamps_input() == 10000);
        REQUIRE(ep_np2_cap.get_nsegments() == 16);
        REQUIRE(ep_np2_cap.get_bseg_ffa() % ep_np2_cap.get_bseg_brute() == 0);
        REQUIRE(ep_np2_cap.get_nsamps() == ep_np2_cap.get_bseg_ffa() * 16);
        REQUIRE(ep_np2_cap.get_nsamps() <= 10000);
        REQUIRE(10000 - ep_np2_cap.get_nsamps() <
                ep_np2_cap.get_nsamps() / ep_np2_cap.get_bseg_brute());
    }
    SECTION("direct-DFT Fourier counts merge work only above level 0") {
        // The brute level's own merge work must not be charged to B: doing
        // so picked B = 64 here instead of 32 (the cost model's minimum).
        const std::vector<loki::ParamLimit> limits = {{50.0, 55.0}};
        const loki::search::FFASearchConfig cfg(loki::SizeType{1} << 17U, 5e-4,
                                                16, 1.0, limits, 0.2, 1.5, true,
                                                1, 64.0);
        REQUIRE(cfg.get_bseg_brute() == 32);
    }
}

TEST_CASE("FFASearchConfig rejects non-finite or <= 1.0 region_growth_factor",
          "[config][ffa]") {
    const std::vector<loki::ParamLimit> limits = {{1.0, 10.0}};
    const double nan =
        std::bit_cast<double>(std::uint64_t{0x7FF8000000000000ULL});
    for (const double growth : {1.0, 0.5, nan}) {
        REQUIRE_THROWS_AS(
            loki::search::FFASearchConfig(
                /*nsamps=*/1048576, /*tsamp=*/0.0001, /*nbins=*/64,
                /*eta=*/1.0, limits, /*ducy_max=*/0.2, /*wtsp=*/1.5,
                /*use_fourier=*/true, /*nthreads=*/1,
                /*max_process_memory_gb=*/4.0, /*region_growth_factor=*/growth),
            std::runtime_error);
    }
}
