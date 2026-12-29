#include <clocale>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <locale>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <highfive/H5File.hpp>
#include <highfive/highfive.hpp>

#include "loki/common/types.hpp"
#include "loki/detection/score.hpp"
#include "loki/io/preprocess.hpp"
#include "loki/search/configs.hpp"
#include "loki/search/provenance.hpp"

#include "temp_dir.hpp"

using loki::SizeType;
using loki::search::EPSearchConfig;
using loki::search::EPTomlConfig;
using loki::search::FFASearchConfig;
using loki::search::FFATomlConfig;

namespace {

/// Every FFA setting away from its default, so a key the writer drops shows
/// up as a field that comes back at its default.
void set_non_defaults(FFATomlConfig& cfg) {
    cfg.timeseries_path         = R"(data/run "1"\obs.tim)";
    cfg.nsamps                  = 1U << 20U;
    cfg.tsamp                   = 6.4e-5;
    cfg.observation.dm          = 42.5;
    cfg.observation.start_mjd   = 60000.123456789;
    cfg.observation.barycentric = true;
    cfg.preprocess              = false;
    auto& o                     = cfg.preprocessing;
    o.method                    = loki::io::PreprocessMethod::kRobust;
    o.gain_model                = loki::io::GainModel::kMultiplicative;
    o.filter_window             = 2.5;
    cfg.min_window_periods      = 7.0;
    o.variance_window           = 3.0;
    o.window_blocks             = 77;
    o.fast_median               = false;
    o.fast_median_min_points    = 55;
    o.n_iter                    = 3;
    o.block_scales              = {0.02, 0.1, 0.5};
    o.block_sigma               = 5.5;
    o.min_good_fraction         = 0.4;
    o.clip_sigma                = 5.0;
    o.zap_periodic              = true;
    o.zap_sigma                 = 7.5;
    o.zap_whiten_bins           = 501;
    o.zap_mode                  = loki::io::ZapMode::kPhaseKept;
    o.zap_seed                  = 1234;
    cfg.birdies_file            = "obs/birdies.txt";
    o.birdies                   = {
        {.freq = 50.0, .width = 0.1},
        {.freq = 60.0, .width = 0.25, .harmonics = 4, .width_grows = false},
        {.freq = 12.5, .width = 0.05, .harmonics = 0, .width_grows = true},
    };
    cfg.f_min                  = 0.1;
    cfg.f_max                  = 123.456;
    cfg.acc_min                = -25.0;
    cfg.acc_max                = 30.0;
    cfg.jerk_min               = -0.5;
    cfg.jerk_max               = 0.75;
    cfg.nbins                  = 128;
    cfg.eta                    = 0.5;
    cfg.ducy_max               = 0.3;
    cfg.wtsp                   = 1.25;
    cfg.snr_min                = 6.5;
    cfg.use_fourier            = false;
    cfg.use_boxcar_kadane      = true;
    cfg.score_mode             = loki::detection::ScoreMode::kDoubleBoxcarGlrt;
    cfg.nthreads               = 3;
    cfg.device                 = 1;
    cfg.max_process_memory_gb  = 12.5;
    cfg.max_host_memory_gb     = 20.0;
    cfg.region_growth_factor   = 1.5;
    cfg.nbins_max              = 512;
    cfg.nbins_min_lossy_bf     = 32;
    cfg.bseg_brute             = 256;
    cfg.max_passing_candidates = 1000;
    cfg.outdir                 = "out dir/";
    cfg.prefix                 = "run_7";
    auto& c                    = cfg.candidates;
    c.enabled                  = false;
    c.cluster                  = false;
    c.grouping                 = "anchored";
    c.radius                   = 2.0;
    c.phase_radius             = 0.1;
    c.retain_detections        = false;
    c.flag_harmonics           = true;
    c.remove_harmonics         = true;
    c.harmonic_denominator_max = 16;
    c.harmonic_phase_distance  = 0.5;
    c.harmonic_snr_distance    = 2.0;
    c.harmonic_doppler_tolerance = 1.0e-4;
    c.harmonic_doppler_min_snr   = 12.0;
    c.max_per_cell               = 1;
    c.cell_bins                  = 0;
    c.cell_log_width             = 2e-4;
    c.dominance_kappa            = 1.5;
    c.max_candidates             = 50;
    c.memory_gb                  = 2.5;
    c.temporary_directory        = "/scratch/tmp";
}

void check_same(const FFATomlConfig& a, const FFATomlConfig& b) {
    CHECK(a.timeseries_path == b.timeseries_path);
    CHECK(a.nsamps == b.nsamps);
    CHECK(a.tsamp == b.tsamp);
    CHECK(a.observation.dm == b.observation.dm);
    CHECK(a.observation.start_mjd == b.observation.start_mjd);
    CHECK(a.observation.barycentric == b.observation.barycentric);
    CHECK(a.preprocess == b.preprocess);
    const auto& o = a.preprocessing;
    const auto& p = b.preprocessing;
    CHECK(o.method == p.method);
    CHECK(o.gain_model == p.gain_model);
    CHECK(o.filter_window == p.filter_window);
    CHECK(a.min_window_periods == b.min_window_periods);
    CHECK(o.variance_window == p.variance_window);
    CHECK(o.window_blocks == p.window_blocks);
    CHECK(o.fast_median == p.fast_median);
    CHECK(o.fast_median_min_points == p.fast_median_min_points);
    CHECK(o.n_iter == p.n_iter);
    CHECK(o.block_scales == p.block_scales);
    CHECK(o.block_sigma == p.block_sigma);
    CHECK(o.min_good_fraction == p.min_good_fraction);
    CHECK(o.clip_sigma == p.clip_sigma);
    CHECK(o.zap_periodic == p.zap_periodic);
    CHECK(o.zap_sigma == p.zap_sigma);
    CHECK(o.zap_whiten_bins == p.zap_whiten_bins);
    CHECK(o.zap_mode == p.zap_mode);
    CHECK(o.zap_seed == p.zap_seed);
    CHECK(a.birdies_file == b.birdies_file);
    REQUIRE(o.birdies.size() == p.birdies.size());
    for (std::size_t i = 0; i < o.birdies.size(); ++i) {
        CHECK(o.birdies[i].freq == p.birdies[i].freq);
        CHECK(o.birdies[i].width == p.birdies[i].width);
        CHECK(o.birdies[i].harmonics == p.birdies[i].harmonics);
        CHECK(o.birdies[i].width_grows == p.birdies[i].width_grows);
    }
    CHECK(a.f_min == b.f_min);
    CHECK(a.f_max == b.f_max);
    CHECK(a.acc_min == b.acc_min);
    CHECK(a.acc_max == b.acc_max);
    CHECK(a.jerk_min == b.jerk_min);
    CHECK(a.jerk_max == b.jerk_max);
    REQUIRE(a.orbit.has_value() == b.orbit.has_value());
    if (a.orbit) {
        CHECK(a.orbit->order == b.orbit->order);
        CHECK(a.orbit->p_orb_min == b.orbit->p_orb_min);
        CHECK(a.orbit->p_orb_min_tobs == b.orbit->p_orb_min_tobs);
        CHECK(a.orbit->m_c_max == b.orbit->m_c_max);
        CHECK(a.orbit->m_p_min == b.orbit->m_p_min);
    }
    CHECK(a.nbins == b.nbins);
    CHECK(a.eta == b.eta);
    CHECK(a.ducy_max == b.ducy_max);
    CHECK(a.wtsp == b.wtsp);
    CHECK(a.snr_min == b.snr_min);
    CHECK(a.use_fourier == b.use_fourier);
    CHECK(a.use_boxcar_kadane == b.use_boxcar_kadane);
    CHECK(a.score_mode == b.score_mode);
    CHECK(a.nthreads == b.nthreads);
    CHECK(a.backend == b.backend);
    CHECK(a.device == b.device);
    CHECK(a.max_process_memory_gb == b.max_process_memory_gb);
    CHECK(a.max_host_memory_gb == b.max_host_memory_gb);
    CHECK(a.region_growth_factor == b.region_growth_factor);
    CHECK(a.nbins_max == b.nbins_max);
    CHECK(a.nbins_min_lossy_bf == b.nbins_min_lossy_bf);
    CHECK(a.bseg_brute == b.bseg_brute);
    CHECK(a.max_passing_candidates == b.max_passing_candidates);
    CHECK(a.outdir == b.outdir);
    CHECK(a.prefix == b.prefix);
    const auto& c = a.candidates;
    const auto& d = b.candidates;
    CHECK(c.enabled == d.enabled);
    CHECK(c.cluster == d.cluster);
    CHECK(c.grouping == d.grouping);
    CHECK(c.radius == d.radius);
    CHECK(c.phase_radius == d.phase_radius);
    CHECK(c.retain_detections == d.retain_detections);
    CHECK(c.flag_harmonics == d.flag_harmonics);
    CHECK(c.remove_harmonics == d.remove_harmonics);
    CHECK(c.harmonic_denominator_max == d.harmonic_denominator_max);
    CHECK(c.harmonic_phase_distance == d.harmonic_phase_distance);
    CHECK(c.harmonic_snr_distance == d.harmonic_snr_distance);
    CHECK(c.harmonic_doppler_tolerance == d.harmonic_doppler_tolerance);
    CHECK(c.harmonic_doppler_min_snr == d.harmonic_doppler_min_snr);
    CHECK(c.max_per_cell == d.max_per_cell);
    CHECK(c.cell_bins == d.cell_bins);
    CHECK(c.cell_log_width == d.cell_log_width);
    CHECK(c.dominance_kappa == d.dominance_kappa);
    CHECK(c.max_candidates == d.max_candidates);
    CHECK(c.memory_gb == d.memory_gb);
    CHECK(c.temporary_directory == d.temporary_directory);
}

void check_same_ep(const EPTomlConfig& a, const EPTomlConfig& b) {
    check_same(a, b);
    CHECK(a.target_snr == b.target_snr);
    CHECK(a.poly_basis == b.poly_basis);
    CHECK(a.min_pd == b.min_pd);
    CHECK(a.ref_ducy == b.ref_ducy);
    CHECK(a.prune_poly_order == b.prune_poly_order);
    CHECK(a.n_runs == b.n_runs);
    CHECK(a.ref_segs == b.ref_segs);
    CHECK(a.nsegments == b.nsegments);
    CHECK(a.p_orb_min == b.p_orb_min);
    CHECK(a.p_orb_max == b.p_orb_max);
    CHECK(a.m_c_max == b.m_c_max);
    CHECK(a.m_p_min == b.m_p_min);
    CHECK(a.propagator_significance == b.propagator_significance);
    CHECK(a.validation_significance == b.validation_significance);
    CHECK(a.use_conservative_tile == b.use_conservative_tile);
    CHECK(a.overflow_keep_fraction == b.overflow_keep_fraction);
    CHECK(a.tree_capacity_factor == b.tree_capacity_factor);
    CHECK(a.late_archive_top_k == b.late_archive_top_k);
    REQUIRE(a.rfi.has_value() == b.rfi.has_value());
    if (a.rfi) {
        CHECK(a.rfi->pulsar_mask == b.rfi->pulsar_mask);
        CHECK(a.rfi->n_harmonics == b.rfi->n_harmonics);
        CHECK(a.rfi->fractional_harmonics == b.rfi->fractional_harmonics);
        CHECK(a.rfi->harvest == b.rfi->harvest);
        CHECK(a.rfi->harvest_min_level == b.rfi->harvest_min_level);
        CHECK(a.rfi->harvest_offset == b.rfi->harvest_offset);
        CHECK(a.rfi->harvest_min_snr == b.rfi->harvest_min_snr);
        CHECK(a.rfi->harvest_mask_ntiles == b.rfi->harvest_mask_ntiles);
        CHECK(a.rfi->max_harvests == b.rfi->max_harvests);
        CHECK(a.rfi->harvest_store_folds == b.rfi->harvest_store_folds);
        CHECK(a.rfi->impulsive_veto == b.rfi->impulsive_veto);
        CHECK(a.rfi->impulsive_kappa == b.rfi->impulsive_kappa);
        CHECK(a.rfi->impulsive_min_level == b.rfi->impulsive_min_level);
        CHECK(a.rfi->impulsive_min_snr == b.rfi->impulsive_min_snr);
    }
    CHECK(a.plan_cache == b.plan_cache);
    CHECK(a.use_plan_cache == b.use_plan_cache);
}

} // namespace

TEST_CASE("FFATomlConfig to_toml_string gives back every setting",
          "[config][ffa]") {
    FFATomlConfig cfg;
    set_non_defaults(cfg);
    const auto text = cfg.to_toml_string();
    CAPTURE(text);
    check_same(cfg, FFATomlConfig::from_string(text));
    // Unset optional settings are left out, as in a file that omits them.
    FFATomlConfig plain;
    const auto plain_text = plain.to_toml_string();
    CHECK_THAT(plain_text, !Catch::Matchers::ContainsSubstring("acc_min"));
    CHECK_THAT(plain_text, !Catch::Matchers::ContainsSubstring("bseg_brute"));
    check_same(plain, FFATomlConfig::from_string(plain_text));
}

TEST_CASE("FFATomlConfig to_toml_string keeps an orbit table",
          "[config][ffa]") {
    auto cfg        = FFATomlConfig::from_string(R"(
[search]
f_min = 100.0
f_max = 200.0
[search.orbit]
order = "jerk"
p_orb_min_tobs = 5.0
m_c_max = 8.0
)");
    const auto text = cfg.to_toml_string();
    CAPTURE(text);
    check_same(cfg, FFATomlConfig::from_string(text));
}

TEST_CASE("EPTomlConfig to_toml_string gives back every setting",
          "[config][ep]") {
    EPTomlConfig cfg;
    set_non_defaults(cfg);
    cfg.target_snr              = 9.5;
    cfg.poly_basis              = "chebyshev";
    cfg.min_pd                  = 0.25F;
    cfg.ref_ducy                = 0.15F;
    cfg.prune_poly_order        = 4;
    cfg.ref_segs                = std::vector<loki::SizeType>{0, 3, 7};
    cfg.nsegments               = 64;
    cfg.p_orb_min               = 3600.0;
    cfg.p_orb_max               = 7200.0;
    cfg.m_c_max                 = 2.0;
    cfg.m_p_min                 = 1.3;
    cfg.propagator_significance = 2.5;
    cfg.validation_significance = 4.5;
    cfg.use_conservative_tile   = true;
    cfg.overflow_keep_fraction  = 0.25;
    cfg.tree_capacity_factor    = 2.5;
    cfg.late_archive_top_k      = 128;
    cfg.rfi                     = loki::search::EPRFIOptions{
        .pulsar_mask          = {{50.0, 50.2}, {100.0, 100.5}},
        .n_harmonics          = 4,
        .fractional_harmonics = true,
        .harvest              = true,
        .harvest_min_level    = 6,
        .harvest_offset       = 8.5F,
        .harvest_min_snr      = 30.0F,
        .harvest_mask_ntiles  = 2.5,
        .max_harvests         = 1024,
        .harvest_store_folds  = false,
        .impulsive_veto       = true,
        .impulsive_kappa      = 4.5,
        .impulsive_min_level  = 4,
        .impulsive_min_snr    = 12.0F};
    cfg.plan_cache     = std::filesystem::path("plans/ep.h5");
    cfg.use_plan_cache = false;
    const auto text    = cfg.to_toml_string();
    CAPTURE(text);
    check_same_ep(cfg, EPTomlConfig::from_string(text));

    cfg.ref_segs.reset();
    cfg.n_runs = 16;
    check_same_ep(cfg, EPTomlConfig::from_string(cfg.to_toml_string()));
}

TEST_CASE("write_run_provenance writes and replaces root attributes",
          "[config][provenance]") {
    const loki::test::TempDir dir("loki-provenance");
    const auto path = dir / "provenance.h5";
    {
        HighFive::File file(path.string(), HighFive::File::Overwrite);
        file.createAttribute("config_toml", std::string("raw = 1"));
    }
    loki::search::write_run_provenance(path, {.config_effective = "a = 1\n",
                                              .command_line = "loki search ffa",
                                              .loki_version = "1.2.3"});
    loki::search::write_run_provenance(path, {.config_effective = "a = 2\n",
                                              .command_line     = "",
                                              .loki_version     = ""});
    {
        const HighFive::File file(path.string(), HighFive::File::ReadOnly);
        CHECK(file.getAttribute("config_effective").read<std::string>() ==
              "a = 2\n");
        CHECK(file.getAttribute("command_line").read<std::string>() ==
              "loki search ffa");
        CHECK(file.getAttribute("loki_version").read<std::string>() == "1.2.3");
        CHECK(file.getAttribute("config_toml").read<std::string>() ==
              "raw = 1");
    }
    std::filesystem::remove(path);
    REQUIRE_THROWS_AS(loki::search::write_run_provenance(path, {}),
                      std::runtime_error);
}

TEST_CASE("candidate_options carries the birdies a robust preprocessing zaps",
          "[config]") {
    loki::search::FFATomlConfig cfg;
    cfg.preprocessing.birdies = {{.freq = 50.0, .width = 0.4},
                                 {.freq = 0.1, .width = 1.0}};
    auto opts                 = cfg.candidate_options();
    REQUIRE(opts.zap_windows.size() == 2);
    CHECK(opts.zap_windows[0].lo == 49.8);
    CHECK(opts.zap_windows[0].hi == 50.2);
    CHECK(opts.zap_windows[1].lo == 0.0); // clamped at zero
    CHECK_NOTHROW(opts.validate());
    // The candidate settings themselves are kept.
    cfg.candidates.flag_harmonics = true;
    CHECK(cfg.candidate_options().flag_harmonics);
    // Nothing is zapped without the robust preprocessing.
    cfg.preprocessing.method = loki::io::PreprocessMethod::kZScore;
    CHECK(cfg.candidate_options().zap_windows.empty());
    cfg.preprocessing.method = loki::io::PreprocessMethod::kRobust;
    cfg.preprocess           = false;
    CHECK(cfg.candidate_options().zap_windows.empty());
    // Not a configuration key: the TOML text is unchanged.
    cfg.preprocess = true;
    CHECK(cfg.to_toml_string().find("zap_windows") == std::string::npos);
}

TEST_CASE("birdies_file merges with inline birdies and expands zap_windows",
          "[config][ffa]") {
    const loki::test::TempDir dir("loki-birdies-cfg");
    const auto birds_path = dir / "rfi.birds";
    {
        std::ofstream out(birds_path);
        out << "# peasoup / PRESTO birdies\n"
            << "50.0 0.01 3\n"
            << "75.0 0.02 2 1\n";
    }
    const std::string toml = "[preprocessing]\n"
                             "birdies = [[10.0, 0.1, 2]]\n"
                             "birdies_file = \"" +
                             birds_path.string() +
                             "\"\n"
                             "[search]\n"
                             "f_min = 1.0\n"
                             "f_max = 200.0\n";
    const auto cfg         = FFATomlConfig::from_string(toml);
    const auto po          = cfg.to_preprocess_options();
    REQUIRE(po.birdies.size() == 3);
    CHECK(po.birdies[0].freq == 10.0);
    CHECK(po.birdies[0].harmonics == 2);
    CHECK(po.birdies[1].freq == 50.0);
    CHECK(po.birdies[1].harmonics == 3);
    CHECK(po.birdies[2].freq == 75.0);
    CHECK(po.birdies[2].harmonics == 2);
    CHECK(po.birdies[2].width_grows);

    const auto co = cfg.candidate_options();
    // 2 + 3 + 2 = 7 expanded windows
    REQUIRE(co.zap_windows.size() == 7);
    CHECK(co.zap_windows[0].lo == 9.95);
    CHECK(co.zap_windows[1].lo == 19.95);
    CHECK(co.zap_windows[6].lo == 150.0 - 0.02);
    CHECK(co.zap_windows[6].hi == 150.0 + 0.02);
}

TEST_CASE("score_mode round-trips and propagates through search configs",
          "[config][ffa][ep]") {
    using loki::detection::ScoreMode;
    using loki::search::EPSearchConfig;
    using loki::search::FFASearchConfig;

    // Defaults
    CHECK(FFATomlConfig{}.score_mode == ScoreMode::kBoxcarGlrt);
    CHECK(EPTomlConfig{}.score_mode == ScoreMode::kBoxcarGlrt);

    // FFA TOML parsing, round-trip, and conversion
    const auto ffa_toml = FFATomlConfig::from_string(R"(
[search]
f_min = 1.0
f_max = 10.0
nbins = 16
score_mode = "double_boxcar_glrt"
)");
    REQUIRE(ffa_toml.score_mode == ScoreMode::kDoubleBoxcarGlrt);
    const auto ffa_text = ffa_toml.to_toml_string();
    CHECK_THAT(ffa_text, Catch::Matchers::ContainsSubstring(
                             R"(score_mode = "double_boxcar_glrt")"));
    CHECK(FFATomlConfig::from_string(ffa_text).score_mode ==
          ScoreMode::kDoubleBoxcarGlrt);

    const FFASearchConfig ffa_cfg = ffa_toml.to_search_config(16384, 1e-3);
    CHECK(ffa_cfg.get_score_mode() == ScoreMode::kDoubleBoxcarGlrt);
    CHECK(ffa_cfg.get_updated_config(32, 1.0, 1.0, 5.0).get_score_mode() ==
          ScoreMode::kDoubleBoxcarGlrt);
    CHECK(ffa_cfg.with_nsegments(8).get_score_mode() ==
          ScoreMode::kDoubleBoxcarGlrt);
    CHECK(ffa_cfg.with_eta_schedule({}).get_score_mode() ==
          ScoreMode::kDoubleBoxcarGlrt);
    CHECK(ffa_cfg.with_score_mode(ScoreMode::kBoxcarGlrt).get_score_mode() ==
          ScoreMode::kBoxcarGlrt);

    // EP TOML parsing, round-trip, and conversion
    const auto ep_toml = EPTomlConfig::from_string(R"(
[search]
f_min = 1.0
f_max = 10.0
acc_min = -5.0
acc_max = 5.0
nbins = 16
score_mode = "double_boxcar_glrt"
[ep]
nsegments = 8
)");
    REQUIRE(ep_toml.score_mode == ScoreMode::kDoubleBoxcarGlrt);
    const auto ep_text = ep_toml.to_toml_string();
    CHECK_THAT(ep_text, Catch::Matchers::ContainsSubstring(
                            R"(score_mode = "double_boxcar_glrt")"));
    CHECK(EPTomlConfig::from_string(ep_text).score_mode ==
          ScoreMode::kDoubleBoxcarGlrt);

    const EPSearchConfig ep_cfg = ep_toml.to_ep_search_config(16384, 1e-3);
    CHECK(ep_cfg.get_score_mode() == ScoreMode::kDoubleBoxcarGlrt);
    CHECK(ep_cfg.get_updated_ep_config(32, 1.0, 1.0, 5.0).get_score_mode() ==
          ScoreMode::kDoubleBoxcarGlrt);
    CHECK(ep_cfg.with_ep_default_nsegments(8).get_score_mode() ==
          ScoreMode::kDoubleBoxcarGlrt);
    CHECK(ep_cfg.with_ffa_eta_schedule({}).get_score_mode() ==
          ScoreMode::kDoubleBoxcarGlrt);
    CHECK(ep_cfg.with_tree_capacity_factor(2.0).get_score_mode() ==
          ScoreMode::kDoubleBoxcarGlrt);
    CHECK(ep_cfg.with_late_archive_top_k(16).get_score_mode() ==
          ScoreMode::kDoubleBoxcarGlrt);
    const EPSearchConfig ep_copy(ep_cfg);
    CHECK(ep_copy.get_score_mode() == ScoreMode::kDoubleBoxcarGlrt);
    CHECK(ep_cfg.with_ep_score_mode(ScoreMode::kBoxcarGlrt).get_score_mode() ==
          ScoreMode::kBoxcarGlrt);

    // Unknown or mistyped score_mode must throw std::invalid_argument
    REQUIRE_THROWS_AS(
        FFATomlConfig::from_string("[search]\nscore_mode = \"unknown\"\n"),
        std::invalid_argument);
    REQUIRE_THROWS_AS(
        EPTomlConfig::from_string("[search]\nscore_mode = \"unknown\"\n"),
        std::invalid_argument);
    REQUIRE_THROWS_AS(FFATomlConfig::from_string("[search]\nscore_mode = 1\n"),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(
        EPTomlConfig::from_string("[search]\nscore_mode = true\n"),
        std::invalid_argument);
}

TEST_CASE("Configurations do not depend on the decimal point of the locale",
          "[config][toml]") {
    struct Comma : std::numpunct<char> {
        char do_decimal_point() const override { return ','; }
    };
    struct Restore {
        std::locale cxx = std::locale();
        std::string c   = std::setlocale(LC_NUMERIC, nullptr);
        ~Restore() {
            std::locale::global(cxx);
            std::setlocale(LC_NUMERIC, c.c_str());
        }
    } const restore;
    // The locale owns its facet.
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory)
    std::locale::global(std::locale(std::locale::classic(), new Comma));
    for (const auto* name : {"de_DE.UTF-8", "de_DE.utf8", "fr_FR.UTF-8"}) {
        if (std::setlocale(LC_NUMERIC, name) != nullptr) {
            break; // not installed everywhere
        }
    }
    EPTomlConfig cfg;
    cfg.min_pd      = 0.35F;
    const auto text = cfg.to_toml_string();
    CHECK(text.find("min_pd = 0.35\n") != std::string::npos);
    CHECK(EPTomlConfig::from_string(text).min_pd == 0.35F);
    const loki::test::TempDir dir("loki-locale");
    std::ofstream(dir / "a.birds") << "50.5 0.25\n";
    CHECK(loki::io::read_birdies_file(dir / "a.birds").at(0).width == 0.25);
}

TEST_CASE("Search configurations check their input before using it",
          "[config]") {
    const auto make = [](double f_min, double f_max, SizeType max_passing) {
        const std::vector<loki::ParamLimit> limits{{f_min, f_max}};
        return FFASearchConfig(16384, 1e-3, 32, 1.0, limits, 0.2, 1.5, true, 1,
                               8.0, 1.5, 1024, 64, std::nullopt, std::nullopt,
                               7.0, max_passing);
    };
    CHECK_NOTHROW(make(1.0, 5.0, 1));
    CHECK_THROWS(make(1.0, 5.0, 0));
    CHECK_THROWS(make(-2.0, -1.0, 1));
    CHECK_THROWS(make(1.0, 0.0, 1));
    CHECK_THROWS(loki::detection::generate_box_width_trials(64, 0.2, 0.9));
    CHECK_THROWS_AS(
        FFATomlConfig::from_string(
            "[preprocessing]\nbirdies = [[0.0, 0.1, 0]]\n[search]\n"),
        std::invalid_argument);
    // A series too short for the default segments gets fewer.
    const std::vector<loki::ParamLimit> limits{{-1.0, 1.0}, {10.0, 12.0}};
    const EPSearchConfig ep(FFASearchConfig(256, 1e-3, 16, 1.0, limits));
    CHECK(ep.with_ep_default_nsegments().get_nsegments() == 64);
    // 16 brute segments, and one FFA level.
    const EPSearchConfig brute(FFASearchConfig(
        256, 1e-3, 16, 1.0, limits, 0.2, 1.5, true, 1, 8.0, 1.5, 1024, 64, 16));
    CHECK(brute.with_ep_default_nsegments().get_nsegments() == 8);
}
