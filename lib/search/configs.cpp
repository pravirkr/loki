#include "loki/search/configs.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <omp.h>
#include <spdlog/spdlog.h>
#include <toml++/toml.hpp> // NOLINT(misc-include-cleaner) -- toml::table, parse, parse_error

#include "loki/common/backend.hpp"
#include "loki/common/types.hpp"
#include "loki/detection/score.hpp"
#include "loki/search/orbit.hpp"

#include "lib/detail/error_check.hpp"
#include "lib/detail/psr_utils.hpp"
#include "lib/detail/toml_schema.hpp"
#include "lib/detail/toml_utils.hpp"
#include "lib/detail/utils.hpp"
#include "lib/detection/canonical_widths.hpp"
#include "lib/search/config_keys.hpp"
#include "lib/search/ep_support.hpp"

namespace loki::search {

namespace {

using toml_utils::array_number;
using toml_utils::read_number;
using toml_utils::read_string;
using toml_utils::reject_nonfinite_floats;

/// Keys removed from the schema, with what replaces them.
[[nodiscard]] std::string_view removed_key_hint(std::string_view path) {
    if (path == "cuda" || path.starts_with("cuda.")) {
        return "the [cuda] table was removed; use [performance] backend = "
               "\"cuda\" and device = <id>";
    }
    if (path == "input.preprocess" || path == "input.filter_window" ||
        path == "input.fast_median" || path == "input.fast_median_min_points") {
        return "moved to the [preprocessing] table";
    }
    if (path == "performance.bseg_ffa") {
        return "loki search ffa always folds the whole series; for EP set "
               "ep.nsegments (the number of segments EP starts from)";
    }
    if (path == "performance.use_cuda") {
        return "use performance.backend = \"cuda\"";
    }
    if (path == "performance.device_id") {
        return "use performance.device";
    }
    if (path == "performance.octave_scale") {
        return "use performance.region_growth_factor";
    }
    return {};
}

/// The order of the tables in a written config, as in the templates.
constexpr std::array kTableOrder{
    std::string_view{"input"},       std::string_view{"preprocessing"},
    std::string_view{"search"},      std::string_view{"ep"},
    std::string_view{"performance"}, std::string_view{"output"},
    std::string_view{"candidates"},
};

using Orbit = FFATomlConfig::OrbitLimits;

// Default tolerance ratios below the top for Fourier acceleration FFA
// searches: the top three levels keep eta (they set the chunk memory), the
// levels below are 2^(-1/2) finer each down to eta / 4. Measured in
// docs/performance.md ("Finer lower FFA levels").
const std::vector<double> kAccelEtaLadder{
    1.0, 1.0, std::numbers::sqrt2 / 2, 0.5, std::numbers::sqrt2 / 4, 0.25};

// Default tolerance ratios below the EP FFA top (128 segments) for Fourier EP
// searches: top level and pruning keep nominal eta; levels below step by
// 2^(-1/2) down to a floor of 0.5 (avoids 4x buffer inflation on frequency-only
// chunks while capturing ~90% of the S/N gain). Measured in
// docs/performance.md.
const std::vector<double> kEPEtaLadder{std::numbers::sqrt2 / 2, 0.5};

const toml_utils::Schema<Orbit>& orbit_schema() {
    using toml_utils::field;
    static const toml_utils::Schema<Orbit> schema{
        toml_utils::required(
            field<Orbit>("", "order", [](auto& o) -> auto& { return o.order; }),
            R"("accel", "jerk", "snap" or "crackle")"),
        field<Orbit>("", "p_orb_min",
                     [](auto& o) -> auto& { return o.p_orb_min; }),
        field<Orbit>("", "p_orb_min_tobs",
                     [](auto& o) -> auto& { return o.p_orb_min_tobs; }),
        field<Orbit>("", "m_c_max", [](auto& o) -> auto& { return o.m_c_max; }),
        field<Orbit>("", "m_p_min", [](auto& o) -> auto& { return o.m_p_min; }),
    };
    return schema;
}

/// The [ep.rfi] table.
const toml_utils::Schema<EPRFIOptions>& rfi_schema() {
    using toml_utils::custom;
    using toml_utils::field;
    using R = EPRFIOptions;
    static const toml_utils::Schema<R> schema{
        custom<R>(
            "", "pulsar_mask",
            [](const toml::table& t, const std::string& path, R& r) {
                const auto* arr = t["pulsar_mask"].as_array();
                if (arr == nullptr) {
                    throw std::invalid_argument(fmt::format(
                        "{} must be an array of [f_lo, f_hi]", path));
                }
                r.pulsar_mask.clear();
                for (const auto& el : *arr) {
                    const auto* pair = el.as_array();
                    if (pair == nullptr || pair->size() != 2) {
                        throw std::invalid_argument(fmt::format(
                            "{} entries must be [f_lo, f_hi] in Hz", path));
                    }
                    r.pulsar_mask.push_back({array_number((*pair)[0], path),
                                             array_number((*pair)[1], path)});
                }
            },
            [](const R& r, toml::table& t) {
                toml::array windows;
                for (const auto& [f_lo, f_hi] : r.pulsar_mask) {
                    windows.push_back(toml::array{f_lo, f_hi});
                }
                t.insert("pulsar_mask", std::move(windows));
            }),
        field<R>("", "n_harmonics",
                 [](auto& r) -> auto& { return r.n_harmonics; }),
        field<R>("", "fractional_harmonics",
                 [](auto& r) -> auto& { return r.fractional_harmonics; }),
        field<R>("", "harvest", [](auto& r) -> auto& { return r.harvest; }),
        field<R>("", "harvest_min_level",
                 [](auto& r) -> auto& { return r.harvest_min_level; }),
        field<R>("", "harvest_offset",
                 [](auto& r) -> auto& { return r.harvest_offset; }),
        field<R>("", "harvest_min_snr",
                 [](auto& r) -> auto& { return r.harvest_min_snr; }),
        field<R>("", "harvest_mask_ntiles",
                 [](auto& r) -> auto& { return r.harvest_mask_ntiles; }),
        field<R>("", "max_harvests",
                 [](auto& r) -> auto& { return r.max_harvests; }),
        field<R>("", "harvest_store_folds",
                 [](auto& r) -> auto& { return r.harvest_store_folds; }),
        field<R>("", "impulsive_veto",
                 [](auto& r) -> auto& { return r.impulsive_veto; }),
        field<R>("", "impulsive_kappa",
                 [](auto& r) -> auto& { return r.impulsive_kappa; }),
        field<R>("", "impulsive_min_level",
                 [](auto& r) -> auto& { return r.impulsive_min_level; }),
        field<R>("", "impulsive_min_snr",
                 [](auto& r) -> auto& { return r.impulsive_min_snr; }),
    };
    return schema;
}

/// The keys of an FFA config, shared by the EP config.
template <typename Cfg> toml_utils::Schema<Cfg> ffa_fields() {
    using toml_utils::choice;
    using toml_utils::custom;
    using toml_utils::field;
    constexpr std::array kMethods{
        std::pair{std::string_view{"robust"}, io::PreprocessMethod::kRobust},
        std::pair{std::string_view{"zscore"}, io::PreprocessMethod::kZScore},
    };
    constexpr std::array kGainModels{
        std::pair{std::string_view{"additive"}, io::GainModel::kAdditive},
        std::pair{std::string_view{"multiplicative"},
                  io::GainModel::kMultiplicative},
    };
    constexpr std::array kRedNoiseModes{
        std::pair{std::string_view{"off"}, io::RedNoiseMode::kOff},
        std::pair{std::string_view{"power_law"}, io::RedNoiseMode::kPowerLaw},
    };
    constexpr std::array kZapModes{
        std::pair{std::string_view{"noise"}, io::ZapMode::kNoise},
        std::pair{std::string_view{"phase_kept"}, io::ZapMode::kPhaseKept},
        std::pair{std::string_view{"zero"}, io::ZapMode::kZero},
    };
    constexpr std::array kScoreModes{
        std::pair{std::string_view{"boxcar_glrt"},
                  detection::ScoreMode::kBoxcarGlrt},
        std::pair{std::string_view{"double_boxcar_glrt"},
                  detection::ScoreMode::kDoubleBoxcarGlrt},
        std::pair{std::string_view{"boxcar_wlse_oup4"},
                  detection::ScoreMode::kBoxcarWlseOup4},
        std::pair{std::string_view{"boxcar_wlse_ush6"},
                  detection::ScoreMode::kBoxcarWlseUsh6},
    };
    return {
        // [input]
        field<Cfg>("input", "timeseries",
                   [](auto& c) -> auto& { return c.timeseries_path; }),
        field<Cfg>("input", "nsamps",
                   [](auto& c) -> auto& { return c.nsamps; }),
        field<Cfg>("input", "tsamp", [](auto& c) -> auto& { return c.tsamp; }),
        // Alias of tsamp, read only when tsamp is not set.
        custom<Cfg>(
            "input", "dt",
            [](const toml::table& t, const std::string& path, Cfg& c) {
                if (!c.tsamp) {
                    c.tsamp = read_number(t, "dt", path);
                }
            },
            [](const Cfg& /*c*/, toml::table& /*t*/) {}),
        field<Cfg>("input", "dm",
                   [](auto& c) -> auto& { return c.observation.dm; }),
        field<Cfg>("input", "start_mjd",
                   [](auto& c) -> auto& { return c.observation.start_mjd; }),
        field<Cfg>("input", "barycentric",
                   [](auto& c) -> auto& { return c.observation.barycentric; }),
        // [preprocessing]
        field<Cfg>("preprocessing", "preprocess",
                   [](auto& c) -> auto& { return c.preprocess; }),
        choice<Cfg>(
            "preprocessing", "method",
            [](auto& c) -> auto& { return c.preprocessing.method; }, kMethods),
        choice<Cfg>(
            "preprocessing", "gain_model",
            [](auto& c) -> auto& { return c.preprocessing.gain_model; },
            kGainModels),
        field<Cfg>(
            "preprocessing", "filter_window",
            [](auto& c) -> auto& { return c.preprocessing.filter_window; }),
        field<Cfg>("preprocessing", "min_window_periods",
                   [](auto& c) -> auto& { return c.min_window_periods; }),
        field<Cfg>(
            "preprocessing", "variance_window",
            [](auto& c) -> auto& { return c.preprocessing.variance_window; }),
        field<Cfg>(
            "preprocessing", "window_blocks",
            [](auto& c) -> auto& { return c.preprocessing.window_blocks; }),
        field<Cfg>(
            "preprocessing", "fast_median",
            [](auto& c) -> auto& { return c.preprocessing.fast_median; }),
        field<Cfg>("preprocessing", "fast_median_min_points",
                   [](auto& c) -> auto& {
                       return c.preprocessing.fast_median_min_points;
                   }),
        field<Cfg>("preprocessing", "n_iter",
                   [](auto& c) -> auto& { return c.preprocessing.n_iter; }),
        field<Cfg>(
            "preprocessing", "block_scales",
            [](auto& c) -> auto& { return c.preprocessing.block_scales; }),
        field<Cfg>(
            "preprocessing", "block_sigma",
            [](auto& c) -> auto& { return c.preprocessing.block_sigma; }),
        field<Cfg>(
            "preprocessing", "min_good_fraction",
            [](auto& c) -> auto& { return c.preprocessing.min_good_fraction; }),
        field<Cfg>("preprocessing", "clip_sigma",
                   [](auto& c) -> auto& { return c.preprocessing.clip_sigma; }),
        choice<Cfg>(
            "preprocessing", "red_noise",
            [](auto& c) -> auto& { return c.preprocessing.red_noise; },
            kRedNoiseModes),
        field<Cfg>(
            "preprocessing", "zap_periodic",
            [](auto& c) -> auto& { return c.preprocessing.zap_periodic; }),
        field<Cfg>("preprocessing", "zap_sigma",
                   [](auto& c) -> auto& { return c.preprocessing.zap_sigma; }),
        field<Cfg>(
            "preprocessing", "zap_whiten_bins",
            [](auto& c) -> auto& { return c.preprocessing.zap_whiten_bins; }),
        choice<Cfg>(
            "preprocessing", "zap_mode",
            [](auto& c) -> auto& { return c.preprocessing.zap_mode; },
            kZapModes),
        field<Cfg>("preprocessing", "zap_seed",
                   [](auto& c) -> auto& { return c.preprocessing.zap_seed; }),
        field<Cfg>("preprocessing", "birdies_file",
                   [](auto& c) -> auto& { return c.birdies_file; }),
        custom<Cfg>(
            "preprocessing", "birdies",
            [](const toml::table& t, const std::string& path, Cfg& c) {
                const auto* arr = t["birdies"].as_array();
                if (arr == nullptr) {
                    throw std::invalid_argument(fmt::format(
                        "{} must be an array of [freq_hz, width_hz] (with "
                        "optional n_harmonics and width_grows)",
                        path));
                }
                auto& birdies = c.preprocessing.birdies;
                birdies.clear();
                for (const auto& el : *arr) {
                    const auto* entry = el.as_array();
                    if (entry == nullptr || entry->size() < 2 ||
                        entry->size() > 4) {
                        throw std::invalid_argument(fmt::format(
                            "{} entries must be [freq_hz, width_hz] or "
                            "[freq_hz, width_hz, n_harmonics[, width_grows]]",
                            path));
                    }
                    SizeType harmonics = 1;
                    bool width_grows   = false;
                    if (entry->size() >= 3) {
                        const auto* h = (*entry)[2].as_integer();
                        if (h == nullptr || h->get() < 0) {
                            throw std::invalid_argument(fmt::format(
                                "{} n_harmonics must be a non-negative integer",
                                path));
                        }
                        harmonics = static_cast<SizeType>(h->get());
                    }
                    if (entry->size() == 4) {
                        if (const auto* b = (*entry)[3].as_boolean()) {
                            width_grows = b->get();
                        } else if (const auto* g = (*entry)[3].as_integer();
                                   g != nullptr &&
                                   (g->get() == 0 || g->get() == 1)) {
                            width_grows = g->get() != 0;
                        } else {
                            throw std::invalid_argument(fmt::format(
                                "{} width_grows must be a boolean or 0/1",
                                path));
                        }
                    }
                    const double freq = array_number((*entry)[0], path);
                    if (!(freq > 0.0)) {
                        throw std::invalid_argument(
                            fmt::format("{} frequency must be positive", path));
                    }
                    birdies.push_back(io::Birdie{
                        .freq        = freq,
                        .width       = array_number((*entry)[1], path),
                        .harmonics   = harmonics,
                        .width_grows = width_grows,
                    });
                }
            },
            [](const Cfg& c, toml::table& t) {
                toml::array birdies;
                for (const auto& birdie : c.preprocessing.birdies) {
                    if (birdie.harmonics == 1 && !birdie.width_grows) {
                        birdies.push_back(
                            toml::array{birdie.freq, birdie.width});
                    } else if (!birdie.width_grows) {
                        birdies.push_back(toml::array{
                            birdie.freq, birdie.width,
                            static_cast<std::int64_t>(birdie.harmonics)});
                    } else {
                        birdies.push_back(toml::array{
                            birdie.freq, birdie.width,
                            static_cast<std::int64_t>(birdie.harmonics),
                            birdie.width_grows});
                    }
                }
                t.insert("birdies", std::move(birdies));
            }),
        // [search]
        field<Cfg>("search", "f_min", [](auto& c) -> auto& { return c.f_min; }),
        field<Cfg>("search", "f_max", [](auto& c) -> auto& { return c.f_max; }),
        field<Cfg>("search", "acc_min",
                   [](auto& c) -> auto& { return c.acc_min; }),
        field<Cfg>("search", "acc_max",
                   [](auto& c) -> auto& { return c.acc_max; }),
        field<Cfg>("search", "jerk_min",
                   [](auto& c) -> auto& { return c.jerk_min; }),
        field<Cfg>("search", "jerk_max",
                   [](auto& c) -> auto& { return c.jerk_max; }),
        toml_utils::sub_table<Cfg>(
            "search", "orbit", [](auto& c) -> auto& { return c.orbit; },
            orbit_schema()),
        field<Cfg>("search", "nbins", [](auto& c) -> auto& { return c.nbins; }),
        field<Cfg>("search", "eta", [](auto& c) -> auto& { return c.eta; }),
        field<Cfg>("search", "eta_ladder",
                   [](auto& c) -> auto& { return c.eta_ladder; }),
        field<Cfg>("search", "ducy_max",
                   [](auto& c) -> auto& { return c.ducy_max; }),
        field<Cfg>("search", "wtsp", [](auto& c) -> auto& { return c.wtsp; }),
        field<Cfg>("search", "snr_min",
                   [](auto& c) -> auto& { return c.snr_min; }),
        field<Cfg>("search", "use_fourier",
                   [](auto& c) -> auto& { return c.use_fourier; }),
        field<Cfg>("search", "use_boxcar_kadane",
                   [](auto& c) -> auto& { return c.use_boxcar_kadane; }),
        choice<Cfg>(
            "search", "score_mode",
            [](auto& c) -> auto& { return c.score_mode; }, kScoreModes),
        // [performance]
        field<Cfg>("performance", "nthreads",
                   [](auto& c) -> auto& { return c.nthreads; }),
        custom<Cfg>(
            "performance", "backend",
            [](const toml::table& t, const std::string& path, Cfg& c) {
                c.backend = parse_backend(*read_string(t, "backend", path));
            },
            [](const Cfg& c, toml::table& t) {
                t.insert("backend", std::string(to_string(c.backend)));
            }),
        field<Cfg>("performance", "device",
                   [](auto& c) -> auto& { return c.device; }),
        field<Cfg>("performance", "max_process_memory_gb",
                   [](auto& c) -> auto& { return c.max_process_memory_gb; }),
        field<Cfg>("performance", "max_host_memory_gb",
                   [](auto& c) -> auto& { return c.max_host_memory_gb; }),
        field<Cfg>("performance", "region_growth_factor",
                   [](auto& c) -> auto& { return c.region_growth_factor; }),
        field<Cfg>("performance", "nbins_max",
                   [](auto& c) -> auto& { return c.nbins_max; }),
        field<Cfg>("performance", "nbins_min_lossy_bf",
                   [](auto& c) -> auto& { return c.nbins_min_lossy_bf; }),
        field<Cfg>("performance", "bseg_brute",
                   [](auto& c) -> auto& { return c.bseg_brute; }),
        field<Cfg>("performance", "max_passing_candidates",
                   [](auto& c) -> auto& { return c.max_passing_candidates; }),
        // [output]
        field<Cfg>("output", "outdir",
                   [](auto& c) -> auto& { return c.outdir; }),
        field<Cfg>("output", "prefix",
                   [](auto& c) -> auto& { return c.prefix; }),
        // [candidates]
        field<Cfg>("candidates", "enabled",
                   [](auto& c) -> auto& { return c.candidates.enabled; }),
        field<Cfg>("candidates", "cluster",
                   [](auto& c) -> auto& { return c.candidates.cluster; }),
        field<Cfg>("candidates", "grouping",
                   [](auto& c) -> auto& { return c.candidates.grouping; }),
        field<Cfg>("candidates", "radius",
                   [](auto& c) -> auto& { return c.candidates.radius; }),
        field<Cfg>("candidates", "phase_radius",
                   [](auto& c) -> auto& { return c.candidates.phase_radius; }),
        field<Cfg>(
            "candidates", "retain_detections",
            [](auto& c) -> auto& { return c.candidates.retain_detections; }),
        field<Cfg>(
            "candidates", "flag_harmonics",
            [](auto& c) -> auto& { return c.candidates.flag_harmonics; }),
        field<Cfg>(
            "candidates", "remove_harmonics",
            [](auto& c) -> auto& { return c.candidates.remove_harmonics; }),
        field<Cfg>("candidates", "harmonic_denominator_max",
                   [](auto& c) -> auto& {
                       return c.candidates.harmonic_denominator_max;
                   }),
        field<Cfg>("candidates", "harmonic_phase_distance",
                   [](auto& c) -> auto& {
                       return c.candidates.harmonic_phase_distance;
                   }),
        field<Cfg>("candidates", "harmonic_snr_distance",
                   [](auto& c) -> auto& {
                       return c.candidates.harmonic_snr_distance;
                   }),
        field<Cfg>("candidates", "harmonic_doppler_tolerance",
                   [](auto& c) -> auto& {
                       return c.candidates.harmonic_doppler_tolerance;
                   }),
        field<Cfg>("candidates", "harmonic_doppler_min_snr",
                   [](auto& c) -> auto& {
                       return c.candidates.harmonic_doppler_min_snr;
                   }),
        field<Cfg>("candidates", "max_per_cell",
                   [](auto& c) -> auto& { return c.candidates.max_per_cell; }),
        field<Cfg>("candidates", "cell_bins",
                   [](auto& c) -> auto& { return c.candidates.cell_bins; }),
        field<Cfg>(
            "candidates", "cell_log_width",
            [](auto& c) -> auto& { return c.candidates.cell_log_width; }),
        field<Cfg>(
            "candidates", "dominance_kappa",
            [](auto& c) -> auto& { return c.candidates.dominance_kappa; }),
        field<Cfg>(
            "candidates", "max_candidates",
            [](auto& c) -> auto& { return c.candidates.max_candidates; }),
        field<Cfg>("candidates", "memory_gb",
                   [](auto& c) -> auto& { return c.candidates.memory_gb; }),
        field<Cfg>(
            "candidates", "temporary_directory",
            [](auto& c) -> auto& { return c.candidates.temporary_directory; }),
    };
}

/// The FFA TOML schema.
const toml_utils::Schema<FFATomlConfig>& ffa_schema() {
    static const auto schema = ffa_fields<FFATomlConfig>();
    return schema;
}

/// The FFA keys and the [ep] table, with the plan cache in [output].
const toml_utils::Schema<EPTomlConfig>& ep_schema() {
    using toml_utils::field;
    using E = EPTomlConfig;
    // An orbit prior of [ep] is not written when [search.orbit] sets it.
    const auto orbit_prior = [](toml_utils::Field<E> f) {
        f.write = [write = std::move(f.write)](const E& c, toml::table& t) {
            if (!c.orbit) {
                write(c, t);
            }
        };
        return f;
    };
    static const auto schema = [&] {
        auto fields = ffa_fields<E>();
        const std::array extra{
            field<E>("ep", "target_snr",
                     [](auto& c) -> auto& { return c.target_snr; }),
            field<E>("ep", "poly_basis",
                     [](auto& c) -> auto& { return c.poly_basis; }),
            field<E>("ep", "min_pd", [](auto& c) -> auto& { return c.min_pd; }),
            field<E>("ep", "ref_ducy",
                     [](auto& c) -> auto& { return c.ref_ducy; }),
            field<E>("ep", "prune_poly_order",
                     [](auto& c) -> auto& { return c.prune_poly_order; }),
            field<E>("ep", "n_runs", [](auto& c) -> auto& { return c.n_runs; }),
            field<E>("ep", "ref_segs",
                     [](auto& c) -> auto& { return c.ref_segs; }),
            field<E>("ep", "nsegments",
                     [](auto& c) -> auto& { return c.nsegments; }),
            orbit_prior(field<E>("ep", "p_orb_min",
                                 [](auto& c) -> auto& { return c.p_orb_min; })),
            field<E>("ep", "p_orb_max",
                     [](auto& c) -> auto& { return c.p_orb_max; }),
            orbit_prior(field<E>("ep", "m_c_max",
                                 [](auto& c) -> auto& { return c.m_c_max; })),
            orbit_prior(field<E>("ep", "m_p_min",
                                 [](auto& c) -> auto& { return c.m_p_min; })),
            field<E>(
                "ep", "propagator_significance",
                [](auto& c) -> auto& { return c.propagator_significance; }),
            field<E>(
                "ep", "validation_significance",
                [](auto& c) -> auto& { return c.validation_significance; }),
            field<E>("ep", "use_conservative_tile",
                     [](auto& c) -> auto& { return c.use_conservative_tile; }),
            field<E>("ep", "overflow_keep_fraction",
                     [](auto& c) -> auto& { return c.overflow_keep_fraction; }),
            field<E>("ep", "tree_capacity_factor",
                     [](auto& c) -> auto& { return c.tree_capacity_factor; }),
            field<E>("ep", "late_archive_top_k",
                     [](auto& c) -> auto& { return c.late_archive_top_k; }),
            toml_utils::sub_table<E>(
                "ep", "rfi", [](auto& c) -> auto& { return c.rfi; },
                rfi_schema()),
            field<E>("output", "plan_cache",
                     [](auto& c) -> auto& { return c.plan_cache; }),
            field<E>("output", "use_plan_cache",
                     [](auto& c) -> auto& { return c.use_plan_cache; }),
        };
        fields.insert(fields.end(), extra.begin(), extra.end());
        return fields;
    }();
    return schema;
}

/// Checks of an FFA config that span several keys or need the whole
/// [preprocessing] table.
void check_ffa_fields(const FFATomlConfig& cfg) {
    if (!utils::is_finite(cfg.min_window_periods) ||
        cfg.min_window_periods < 0.0) {
        throw std::invalid_argument(
            "preprocessing.min_window_periods must be >= 0");
    }
    if (cfg.birdies_file.has_value() && cfg.birdies_file->empty()) {
        throw std::invalid_argument(
            "preprocessing.birdies_file must not be empty");
    }
    try {
        cfg.preprocessing.validate();
    } catch (const std::invalid_argument& err) {
        throw std::invalid_argument(
            fmt::format("Invalid [preprocessing] table: {}", err.what()));
    }
    if (cfg.candidates.harmonic_denominator_max > 10000) {
        throw std::invalid_argument(
            "candidates.harmonic_denominator_max must be at most 10000");
    }
    if (!utils::is_finite(cfg.region_growth_factor) ||
        cfg.region_growth_factor <= 1.0) {
        throw std::invalid_argument(
            "performance.region_growth_factor must be finite and > 1.0");
    }
    if (cfg.max_host_memory_gb.has_value() &&
        (!utils::is_finite(*cfg.max_host_memory_gb) ||
         *cfg.max_host_memory_gb <= 0.0)) {
        throw std::invalid_argument(
            "performance.max_host_memory_gb must be finite and > 0");
    }
    cfg.candidates.validate();
    cfg.observation.validate();
}

/// A relative preprocessing.birdies_file names a file beside the
/// configuration file @p config_path, wherever the program runs.
void resolve_birdies_file(FFATomlConfig& cfg,
                          const std::filesystem::path& config_path) {
    if (!cfg.birdies_file.has_value()) {
        return;
    }
    const std::filesystem::path file(*cfg.birdies_file);
    if (file.is_relative()) {
        cfg.birdies_file = (config_path.parent_path() / file).string();
    }
}

void require_positive(double value, std::string_view path) {
    if (!utils::is_finite(value) || value <= 0.0) {
        throw std::invalid_argument(
            fmt::format("{} must be a positive number (got {})", path, value));
    }
}

} // namespace

// ==============================================================================
// FFATomlConfig Implementation
// ==============================================================================

std::string_view FFATomlConfig::default_toml_string() {
    return R"(# ==============================================================================
# Loki FFA Pulsar Search Configuration
# ==============================================================================

[input]
# Path to input timeseries (.tim or .dat format)
timeseries = "input.tim"

# Sample count and sample interval, for a config used without data (e.g.
# FFASearchConfig.from_toml). A search takes them from the timeseries.
# nsamps = 2097152
# tsamp = 0.0000640

# Observation metadata stored with the candidates; each overrides the
# timeseries header (or --dm, --start-mjd, --barycentric on the command line).
# dm = 0.0              # dispersion measure, pc cm^-3
# start_mjd = 60000.0   # MJD of the first sample
# barycentric = false   # true: barycentric, false: topocentric sample times

[preprocessing]
# Build the folding inputs from the raw timeseries (see docs/preprocessing.md)
preprocess = true

# "robust": local baseline and variance, RFI masking, inverse-variance weights.
# "zscore": legacy running-median detrend + global z-score (unit weights).
method = "robust"

# Robust: noise gain model, "additive" (g = 1) or "multiplicative" (g = baseline)
gain_model = "additive"

# Running-median baseline window in seconds. The effective window is at least
# min_window_periods / f_min, so slow pulsars are not subtracted (0 disables).
filter_window = 1.0
min_window_periods = 10.0

# Robust: local variance window in seconds (0 = the effective baseline window)
variance_window = 0.0

# Robust: statistics blocks per baseline window
window_blocks = 101

# Zscore: approximate long running-median windows by block averaging. Set false
# for the exact sliding median. fast_median_min_points is the short-series width.
fast_median = true
fast_median_min_points = 101

# Robust: rounds of (statistics -> bad-block flags)
n_iter = 2

# Robust: bad-block time scales in seconds ([] disables block masking), the
# robust z-score threshold for a block mean or variance, and the minimum valid
# fraction of a block
block_scales = [0.016, 0.065, 0.26, 1.05]
block_sigma = 6.0
min_good_fraction = 0.3

# Robust: zero samples beyond this many local sigmas (0 disables)
clip_sigma = 6.0

# Robust: whiten power-law red noise, "off" or "power_law" (additive gain
# only; see docs/preprocessing.md)
red_noise = "off"

# Robust: zap periodic RFI in the whitened power spectrum. Off by default:
# a bright pulsar's harmonics can exceed the threshold.
zap_periodic = false
zap_sigma = 8.0
zap_whiten_bins = 1001
# Robust: how zapped bins are replaced. "noise": complex Gaussian noise of
# the local mean power (birdie windows excluded from that mean), drawn from
# a seed hashed from the input (or zap_seed); "phase_kept": bins above the
# local mean keep their phase at the mean power (a residual may remain);
# "zero": set to zero.
zap_mode = "noise"
# zap_seed = 12345

# Robust: known RFI lines, always zapped, as [[freq_hz, width_hz], ...] or
# [[freq_hz, width_hz, n_harmonics, width_grows], ...] (n_harmonics = 0 zaps
# all harmonics to Nyquist). Candidates at a ratio p/q (p, q <= 4) of a window
# are flagged in_zap_window.
birdies = []
# Optional whitespace-separated birdies file (peasoup / PRESTO .birds / .zaplist),
# merged with inline birdies above. A relative path is relative to this file.
# birdies_file = "birdies.txt"

[search]
# Search frequency range in Hz (Period P = 1 / f)
f_min = 0.5
f_max = 100.0

# Optional line-of-sight acceleration limits in m/s^2 (omit or set equal to 0 for freq-only)
acc_min = 0.0
acc_max = 0.0

# Optional line-of-sight jerk limits in m/s^3 (omit or set equal to 0 for no jerk search)
jerk_min = 0.0
jerk_max = 0.0

# Number of profile bins at shortest search period (must be >= 2)
nbins = 64

# Tolerance in bins of phase drift from the segment centre (typically 1.0)
eta = 1.0

# Finer FFA levels below the top three in Fourier acceleration searches
# (eta / 4 at the bottom): more S/N for narrow pulses at a small extra cost.
# Set it to false for the same eta on every level.
eta_ladder = true

# Maximum pulse duty cycle (FWTM in phase) for boxcar template width trials
ducy_max = 0.2

# Boxcar width trial geometric scale factor (typically 1.2 - 1.5)
wtsp = 1.5

# Minimum candidate SNR written to final HDF5
snr_min = 7.0

# Folding domain: true for Fourier-domain FFA (recommended), false for Time-domain FFA
use_fourier = true

# Peak detection must be the multi-width boxcar; Kadane is not supported
use_boxcar_kadane = false

# Scoring statistic: "boxcar_glrt" (default) or "double_boxcar_glrt"
score_mode = "boxcar_glrt"

# Alternative to acc_* and jerk_*: limits of physical circular orbits. The
# acceleration, jerk (snap, crackle) limits and a Doppler-widened frequency
# range are derived from them (f_min and f_max are then intrinsic spin
# frequencies). Exactly one of p_orb_min (seconds) and p_orb_min_tobs (in units
# of the observation length) is required. Coherent Taylor searches commonly
# use p_orb_min_tobs = 10 (accel), 5 (jerk) or 3 (snap).
# [search.orbit]
# order = "jerk"          # "accel" | "jerk" | "snap" | "crackle" (EP only)
# p_orb_min_tobs = 5.0
# p_orb_min = 100.0      # seconds, instead of p_orb_min_tobs
# m_c_max = 10.0          # companion mass, M_sun
# m_p_min = 1.4           # pulsar mass, M_sun

[performance]
# Number of CPU OpenMP threads (clamped to hardware concurrency)
nthreads = 4

# Maximum memory cap in GB used for chunk planning
max_process_memory_gb = 8.0

# Host memory cap in GB of a CUDA EP search (search ep only); FFA searches
# ignore it.
# max_host_memory_gb = 16.0

# Geometric growth factor of the period range from one search region to the
# next (2.0 = octaves). nbins and eta grow with it, so the phase tolerance
# (eta / nbins turns) is the same in every region.
region_growth_factor = 1.5

# Maximum number of fold bins for long-period bands
nbins_max = 1024

# Minimum number of bins for lossy brute force initial stage
nbins_min_lossy_bf = 64

# Maximum candidate buffer capacity held in memory before streaming to disk
max_passing_candidates = 4194304

# Execution backend: "cpu", or "cuda" (requires a CUDA-enabled Loki build)
backend = "cpu"

# GPU device ordinal, used when backend = "cuda"
device = 0

# Minimum brute-force fold segment in samples (default: chosen by the
# planner). The series is split into 2^L segments of equal length
# ceil(nsamps / 2^L) >= bseg_brute, zero-filling fewer than 2^L samples.
# bseg_brute = 1024

[output]
# Directory where candidate HDF5 file will be saved
outdir = "./"

# Output filename prefix (results saved as <outdir>/<prefix>_ffa_results.h5)
prefix = "loki"

[candidates]
# false writes the flat detection file of earlier versions: no grouping or
# selection, and no host memory reserved for them.
enabled = true
# Phase-track friends-of-friends; radius in narrower pulse widths.
cluster = true
grouping = "transitive" # or "anchored" for strongest-representative suppression
radius = 1.0
# Minimum separation in phase cycles. Set 0 for pulse-width-only clustering.
phase_radius = 0.05
retain_detections = true
flag_harmonics = false
remove_harmonics = false
# Harmonic ratios p/q with p, q <= harmonic_denominator_max (1:1 included)
harmonic_denominator_max = 16
harmonic_phase_distance = 1.0
harmonic_snr_distance = 3.0
# Parents of at least this S/N also take children within this fractional
# frequency of p/q times their own, with no track test (bright binaries, e.g.
# 3e-4); 0 disables. Each such parent covers ~2% of the frequencies.
harmonic_doppler_tolerance = 0.0
harmonic_doppler_min_snr = 20.0
# Keep only the strongest max_per_cell trials of each frequency cell of each
# source region, before grouping. 0 keeps every trial. Cells are cell_bins
# Fourier bins (1/tobs) or cell_log_width in ln(frequency) wide; set exactly
# one of them with max_per_cell.
max_per_cell = 0
# cell_bins = <cell width in Fourier bins>
# cell_log_width = <cell width in ln(frequency)>
# Within each run's capped cells, absorb trials a stronger trial explains
# (S/N at most dominance_kappa times what its pulse gives); 0 disables.
dominance_kappa = 0.0
max_candidates = 0 # unlimited; applied after harmonic filtering
memory_gb = 1.0 # additional host budget, reserved within CPU search budget
# temporary_directory = "/scratch/loki"
)";
}

void FFATomlConfig::write_default(const std::filesystem::path& path) {
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    std::ofstream file(path);
    if (!file.is_open()) {
        throw std::runtime_error(
            fmt::format("Could not open file for writing default config: '{}'",
                        path.string()));
    }
    file << default_toml_string();
}

namespace {

[[nodiscard]] std::vector<std::string>
with_orbit_keys(std::vector<std::string> keys) {
    for (const auto& f : orbit_schema()) {
        keys.push_back(fmt::format("search.orbit.{}", f.key));
    }
    return keys;
}

} // namespace

std::vector<std::string> ffa_config_keys() {
    return with_orbit_keys(toml_utils::schema_keys(ffa_schema()));
}

std::vector<std::string> ep_config_keys() {
    auto keys = with_orbit_keys(toml_utils::schema_keys(ep_schema()));
    for (const auto& f : rfi_schema()) {
        keys.push_back(fmt::format("ep.rfi.{}", f.key));
    }
    return keys;
}

std::string FFATomlConfig::to_toml_string() const {
    return toml_utils::to_toml_text(
        toml_utils::write_fields(ffa_schema(), *this), kTableOrder);
}

FFATomlConfig FFATomlConfig::from_string(std::string_view toml_content) {
    const toml::table tbl = toml_utils::parse(toml_content);
    reject_nonfinite_floats(tbl, toml_content, "");
    toml_utils::check_document(ffa_schema(), tbl, "Invalid FFA TOML config",
                               removed_key_hint);
    FFATomlConfig cfg;
    toml_utils::read_fields(ffa_schema(), tbl, cfg);
    check_ffa_fields(cfg);
    return cfg;
}

FFATomlConfig FFATomlConfig::load(const std::filesystem::path& path) {
    auto cfg = toml_utils::load_file(path, &FFATomlConfig::from_string);
    resolve_birdies_file(cfg, path);
    return cfg;
}

CandidateOptions FFATomlConfig::candidate_options() const {
    CandidateOptions out = candidates;
    out.zap_windows.clear();
    if (preprocess && preprocessing.method == io::PreprocessMethod::kRobust) {
        const double max_query =
            static_cast<double>(CandidateOptions::kZapWindowRatioMax) *
            std::max(f_max, 1.0) * 1.1;
        const double f_cap     = (tsamp && *tsamp > 0.0)
                                     ? std::min(0.5 / *tsamp, max_query)
                                     : max_query;
        const auto add_birdies = [&](std::span<const io::Birdie> list) {
            for (const auto& b : list) {
                // Otherwise the harmonics below would not end.
                if (!utils::is_finite(b.freq) || !(b.freq > 0.0) ||
                    !utils::is_finite(b.width) || b.width < 0.0) {
                    throw std::invalid_argument(
                        "birdies need freq > 0 and width >= 0");
                }
                const SizeType limit =
                    b.harmonics == 0 ? std::numeric_limits<SizeType>::max()
                                     : b.harmonics;
                // Harmonic 0 means up to Nyquist; above max_query a window
                // matches no candidate, whatever the harmonic count.
                const double cap = b.harmonics == 0 ? f_cap : max_query;
                for (SizeType k = 1; k <= limit; ++k) {
                    const double fk = static_cast<double>(k) * b.freq;
                    const double wk = b.width_grows
                                          ? static_cast<double>(k) * b.width
                                          : b.width;
                    const double lo = std::max(0.0, fk - (0.5 * wk));
                    const double hi = fk + (0.5 * wk);
                    if (lo > cap) {
                        break;
                    }
                    out.zap_windows.push_back({.lo = lo, .hi = hi});
                    if (hi >= cap) {
                        break;
                    }
                }
            }
        };
        add_birdies(preprocessing.birdies);
        if (birdies_file && !birdies_file->empty()) {
            const auto from_file = io::read_birdies_file(*birdies_file);
            add_birdies(from_file);
        }
    }
    return out;
}

io::PreprocessOptions FFATomlConfig::to_preprocess_options() const {
    io::PreprocessOptions o = preprocessing;
    if (birdies_file && !birdies_file->empty()) {
        auto from_file = io::read_birdies_file(*birdies_file);
        o.birdies.insert(o.birdies.end(), from_file.begin(), from_file.end());
    }
    // filter_window = 0 already means one baseline for the whole series.
    if (min_window_periods > 0.0 && f_min > 0.0 && o.filter_window > 0.0) {
        const double floor = min_window_periods / f_min;
        if (floor > o.filter_window) {
            spdlog::info("Preprocessing: baseline window raised from {:.3g} s "
                         "to {:.3g} s ({} periods of f_min = {} Hz)",
                         o.filter_window, floor, min_window_periods, f_min);
            o.filter_window = floor;
        }
    }
    return o;
}

namespace {

/// [search.orbit]: the parameter limits of the circular orbits it allows.
std::vector<ParamLimit>
orbit_param_limits(const FFATomlConfig::OrbitLimits& orbit,
                   double f_min,
                   double f_max,
                   double tobs,
                   bool has_acc,
                   bool has_jerk) {
    if (has_acc || has_jerk) {
        throw std::invalid_argument(
            "search.orbit sets the parameter limits: remove the non-zero "
            "search.acc_* and search.jerk_* (or the orbit table)");
    }
    SizeType poly_order = 0;
    if (orbit.order == "accel") {
        poly_order = 2;
    } else if (orbit.order == "jerk") {
        poly_order = 3;
    } else if (orbit.order == "snap") {
        poly_order = 4;
    } else if (orbit.order == "crackle") {
        poly_order = 5;
    } else {
        throw std::invalid_argument(fmt::format(
            "search.orbit.order must be \"accel\", \"jerk\", \"snap\" or "
            "\"crackle\", got \"{}\"",
            orbit.order));
    }
    if (orbit.p_orb_min.has_value() == orbit.p_orb_min_tobs.has_value()) {
        throw std::invalid_argument(
            "search.orbit needs exactly one of p_orb_min (seconds) and "
            "p_orb_min_tobs (units of the observation length)");
    }
    if (orbit.p_orb_min_tobs.has_value() &&
        (!utils::is_finite(*orbit.p_orb_min_tobs) ||
         *orbit.p_orb_min_tobs <= 0.0)) {
        throw std::invalid_argument(
            fmt::format("search.orbit.p_orb_min_tobs must be positive, got {}",
                        *orbit.p_orb_min_tobs));
    }
    const double p_orb_min =
        orbit.p_orb_min.value_or(orbit.p_orb_min_tobs.value_or(0.0) * tobs);
    auto limits = circular_param_limits(f_min, f_max, poly_order,
                                        {.p_orb_min = p_orb_min,
                                         .m_c_max   = orbit.m_c_max,
                                         .m_p_min   = orbit.m_p_min});
    if (p_orb_min < tobs) {
        spdlog::warn("search.orbit: p_orb_min = {:.4g} s is shorter than the "
                     "observation ({:.4g} s); a Taylor phase model of order "
                     "{} is not coherent over a whole orbit",
                     p_orb_min, tobs, poly_order);
    }
    static constexpr std::array kNames{"crackle", "snap", "jerk", "accel"};
    std::string derived;
    for (SizeType i = 0; i + 1 < limits.size(); ++i) {
        derived += fmt::format("{} +/- {:.4g}, ",
                               kNames[kNames.size() - (limits.size() - 1) + i],
                               limits[i].max);
    }
    spdlog::info("search.orbit ({}, P_orb >= {:.4g} s = {:.3g} T_obs, m_c <= "
                 "{:.3g}, m_p >= {:.3g}): {}f = [{:.6g}, {:.6g}] Hz",
                 orbit.order, p_orb_min, p_orb_min / tobs, orbit.m_c_max,
                 orbit.m_p_min, derived, limits.back().min, limits.back().max);
    return limits;
}

/// Logs the circular orbit an explicit box with jerk implies, and warns when
/// it is faster than the observation.
void report_implied_orbit(std::span<const ParamLimit> limits, double tobs) {
    const auto implied = implied_circular_orbit(limits);
    if (!implied) {
        return;
    }
    const double ratio = implied->p_orb / tobs;
    if (ratio < 1.0) {
        spdlog::warn(
            "search: the acc/jerk limits reach circular orbits of "
            "P_orb = {:.4g} s ({:.2g} T_obs) with a companion of at "
            "least {:.3g} M_sun (m_p 1.4); a Taylor phase model is not "
            "coherent over a whole orbit. Consider [search.orbit].",
            implied->p_orb, ratio, implied->m_c_min);
    } else {
        spdlog::info("search: the acc/jerk limits reach circular orbits of "
                     "P_orb = {:.4g} s ({:.2g} T_obs) with a companion of at "
                     "least {:.3g} M_sun (m_p 1.4)",
                     implied->p_orb, ratio, implied->m_c_min);
    }
}

} // namespace

FFASearchConfig
FFATomlConfig::to_search_config(std::optional<SizeType> override_nsamps,
                                std::optional<double> override_tsamp) const {
    const SizeType final_nsamps =
        override_nsamps.value_or(nsamps.value_or(1U << 21U));
    const double final_tsamp = override_tsamp.value_or(tsamp.value_or(6.4e-5));

    if (acc_min.has_value() != acc_max.has_value()) {
        throw std::invalid_argument(
            "Both acc_min and acc_max must be specified together.");
    }
    if (jerk_min.has_value() != jerk_max.has_value()) {
        throw std::invalid_argument(
            "Both jerk_min and jerk_max must be specified together.");
    }

    const bool has_jerk = jerk_min.has_value() && jerk_max.has_value() &&
                          (*jerk_min != 0.0 || *jerk_max != 0.0);
    const bool has_acc  = acc_min.has_value() && acc_max.has_value() &&
                          (*acc_min != 0.0 || *acc_max != 0.0);
    const double tobs   = static_cast<double>(final_nsamps) * final_tsamp;

    std::vector<ParamLimit> limits;
    if (orbit.has_value()) {
        limits =
            orbit_param_limits(*orbit, f_min, f_max, tobs, has_acc, has_jerk);
    } else if (has_jerk) {
        limits.push_back({.min = *jerk_min, .max = *jerk_max});
        limits.push_back(
            {.min = acc_min.value_or(0.0), .max = acc_max.value_or(0.0)});
        limits.push_back({.min = f_min, .max = f_max});
        report_implied_orbit(limits, tobs);
    } else if (has_acc) {
        limits.push_back({.min = *acc_min, .max = *acc_max});
        limits.push_back({.min = f_min, .max = f_max});
    } else {
        limits.push_back({.min = f_min, .max = f_max});
    }

    const double eff_f_max = limits.back().max;
    const double p_min     = 1.0 / eff_f_max;
    const double nyquist   = 0.5 / final_tsamp;
    if (!(p_min > 2.0 * final_tsamp)) {
        if (orbit.has_value()) {
            const double max_intrinsic = nyquist / (eff_f_max / f_max);
            throw std::invalid_argument(fmt::format(
                "search.f_max ({:.6g} Hz) Doppler-widens to {:.6f} Hz under "
                "[search.orbit], which meets or exceeds the Nyquist frequency "
                "({:.6f} Hz) for tsamp = {:.9g} s. Lower search.f_max below "
                "{:.6f} Hz or use a finer tsamp.",
                f_max, eff_f_max, nyquist, final_tsamp, max_intrinsic));
        }
        throw std::invalid_argument(fmt::format(
            "search.f_max ({:.6f} Hz) meets or exceeds the Nyquist frequency "
            "({:.6f} Hz) for tsamp = {:.9g} s. Lower search.f_max or use a "
            "finer tsamp.",
            eff_f_max, nyquist, final_tsamp));
    }
    const double nbins_f_max = 1.0 / (static_cast<double>(nbins) * final_tsamp);
    if (!(p_min >= static_cast<double>(nbins) * final_tsamp)) {
        const auto max_nbins =
            static_cast<SizeType>(std::floor(p_min / final_tsamp));
        if (orbit.has_value()) {
            const double max_intrinsic = nbins_f_max / (eff_f_max / f_max);
            throw std::invalid_argument(fmt::format(
                "search.f_max ({:.6g} Hz) Doppler-widens to {:.6f} Hz under "
                "[search.orbit], which exceeds the nbins = {} limit of "
                "{:.6f} Hz for tsamp = {:.9g} s (p_min >= nbins * tsamp). "
                "Lower search.f_max to <= {:.6f} Hz or reduce search.nbins "
                "to <= {}.",
                f_max, eff_f_max, nbins, nbins_f_max, final_tsamp,
                max_intrinsic, max_nbins));
        }
        throw std::invalid_argument(fmt::format(
            "search.f_max ({:.6f} Hz) exceeds the nbins = {} limit of "
            "{:.6f} Hz for tsamp = {:.9g} s (p_min >= nbins * tsamp). "
            "Lower search.f_max to <= {:.6f} Hz or reduce search.nbins "
            "to <= {}.",
            eff_f_max, nbins, nbins_f_max, final_tsamp, nbins_f_max,
            max_nbins));
    }

    if (detection::is_wlse_score_mode(score_mode)) {
        throw std::invalid_argument(fmt::format(
            "score_mode '{}' is an EP stage-tempered pruning statistic and is "
            "not supported for standalone FFA searches",
            detection::to_string(score_mode)));
    }

    // Entry point: 0 (or less) means "all threads". Below this layer the
    // count is only clamped from below (docs/architecture.md, Numerics).
    const int effective_nthreads =
        nthreads <= 0 ? omp_get_max_threads() : nthreads;

    FFASearchConfig cfg{final_nsamps,
                        final_tsamp,
                        nbins,
                        eta,
                        limits,
                        ducy_max,
                        wtsp,
                        use_fourier,
                        effective_nthreads,
                        max_process_memory_gb,
                        region_growth_factor,
                        nbins_max,
                        nbins_min_lossy_bf,
                        bseg_brute,
                        std::nullopt, // one segment: the whole series
                        snr_min,
                        max_passing_candidates,
                        use_boxcar_kadane,
                        score_mode};
    // eta_ladder = false: a uniform eta on every FFA level.
    return eta_ladder ? cfg : cfg.with_eta_schedule({});
}

// ==============================================================================
// FFASearchConfig::Impl Definition
// ==============================================================================

namespace {

/**
 * @brief Relative cost weights for the direct-DFT bseg_brute selector.
 *
 * Only the direct-DFT Fourier brute fold (nbins <= nbins_min_lossy_bf) picks
 * its segment length by cost: there the brute fold is a (sample, frequency,
 * Fourier bin) triple loop and dominates the run time. The time-domain and
 * lossy-Fourier paths use a cycles-at-f_max target instead (see
 * bseg_target_cycles). Weights are in units of one time-domain brute-fold
 * gather-add, fitted with bench/scripts/ffa/bseg_brute_sweep.py +
 * fit_cost_model.py (Apple M1 Pro, 8 threads). The optimum is flat, so they
 * only need to be roughly right; use an explicit `bseg_brute` to override on
 * unusual hardware or backends.
 *
 * - brute_op: cost per (sample, frequency, Fourier bin) of the SIMD DFT
 *             (~0.27 gather-adds).
 * - merge_op: cost per complex merge element-op, i.e. per
 *             2 * ncoords * nsegments * nbins_f (~4.9 gather-adds).
 */
struct DirectDftCostWeights {
    double brute_op;
    double merge_op;
};

constexpr DirectDftCostWeights kDirectDftWeights{
    .brute_op = 0.27,
    .merge_op = 4.9,
};

} // namespace

class FFASearchConfig::Impl {
public:
    enum class EtaScheduleOrigin {
        kDefaultFFA,
        kDefaultAuto,
        kExplicitFFA,
        kExplicitEP,
    };

    Impl(SizeType nsamps,
         double tsamp,
         SizeType nbins,
         double eta,
         std::span<const ParamLimit> param_limits,
         double ducy_max,
         double wtsp,
         bool use_fourier,
         int nthreads,
         double max_process_memory_gb,
         double region_growth_factor,
         SizeType nbins_max,
         SizeType nbins_min_lossy_bf,
         std::optional<SizeType> bseg_brute,
         std::optional<SizeType> nsegments,
         double snr_min,
         SizeType max_passing_candidates,
         bool use_boxcar_kadane,
         detection::ScoreMode score_mode = detection::ScoreMode::kBoxcarGlrt,
         std::optional<SizeType> bseg_ffa_lock = std::nullopt,
         EtaScheduleOrigin eta_schedule_origin = EtaScheduleOrigin::kDefaultFFA,
         std::vector<double> eta_schedule_explicit = {})
        : m_nsamps(nsamps),
          m_tsamp(tsamp),
          m_nbins(nbins),
          m_eta(eta),
          m_param_limits(param_limits.begin(), param_limits.end()),
          m_ducy_max(ducy_max),
          m_wtsp(wtsp),
          m_use_fourier(use_fourier),
          m_nthreads(nthreads),
          m_max_process_memory_gb(max_process_memory_gb),
          m_region_growth_factor(region_growth_factor),
          m_nbins_max(nbins_max),
          m_nbins_min_lossy_bf(nbins_min_lossy_bf),
          m_snr_min(snr_min),
          m_max_passing_candidates(max_passing_candidates),
          m_use_boxcar_kadane(use_boxcar_kadane),
          m_score_mode(score_mode),
          m_bseg_brute_explicit(bseg_brute),
          m_nsegments_explicit(nsegments),
          m_bseg_ffa_lock(bseg_brute.has_value() ? std::nullopt
                                                 : bseg_ffa_lock),
          m_eta_schedule_origin(eta_schedule_origin),
          m_eta_schedule_explicit(std::move(eta_schedule_explicit)) {
        if (m_param_limits.empty()) {
            throw std::runtime_error("coord_limits must be non-empty");
        }
        // Before the defaults below, which depend on nbins and divide by
        // nsamps (an integer divide by zero traps on x86).
        error_check::check_greater_equal(m_nsamps, 4, "nsamps must be >= 4");
        error_check::check_greater(m_tsamp, 0, "tsamp must be positive");
        error_check::check_greater_equal(m_nbins, 2, "nbins must be >= 2");
        m_nbins_f = (m_nbins / 2) + 1;
        m_nparams = m_param_limits.size();
        m_param_names.assign(kParamNames.end() - m_nparams, kParamNames.end());
        m_f_min = m_param_limits[m_nparams - 1].min;
        m_f_max = m_param_limits[m_nparams - 1].max;
        // Before the brute length, chosen from the cycles at f_max.
        error_check::check(utils::is_finite(m_f_min) && m_f_min > 0.0,
                           "Frequency f_min must be positive");
        error_check::check(utils::is_finite(m_f_max) && m_f_max > m_f_min,
                           "Frequency f_max must be greater than f_min");
        // Before the brute length, whose default needs at least this many
        // brute segments.
        m_nsegments = nsegments.value_or(1);
        error_check::check_greater_equal(m_nsegments, 1,
                                         "nsegments must be >= 1");
        error_check::check_power_of_2(m_nsegments, "nsegments");
        m_nsamps_input = m_nsamps;
        m_eta_schedule = resolve_eta_schedule(m_eta_schedule_origin);
        validate_eta_schedule();
        m_bseg_brute = bseg_brute.has_value() ? resolve_bseg_brute(*bseg_brute)
                                              : get_bseg_brute_default();
        if (truncating()) {
            truncate_to_whole_segments();
        }
        m_nsegments_brute = nsegments_init_for(m_bseg_brute);

        m_nthreads = std::max(m_nthreads, 1);
        validate();
        m_niters_ffa = static_cast<SizeType>(
            std::countr_zero(m_nsegments_brute / m_nsegments));
        m_bseg_ffa = m_bseg_brute << m_niters_ffa;
        if (m_bseg_ffa_lock.has_value() && m_bseg_ffa != *m_bseg_ffa_lock) {
            throw std::invalid_argument(fmt::format(
                "no brute segment length gives {} segments of {} samples for "
                "this chunk (got {})",
                m_nsegments, *m_bseg_ffa_lock, m_bseg_ffa));
        }
        m_tseg_brute = static_cast<double>(m_bseg_brute) * m_tsamp;
        m_tseg_ffa   = static_cast<double>(m_bseg_ffa) * m_tsamp;
        m_scoring_widths =
            detection::generate_box_width_trials(m_nbins, m_ducy_max, m_wtsp);
        m_boxcar_kadane_biases = {1.42F, 0.76F, 0.41F};

        spdlog::trace(
            "FFASearchConfig: nsamps={}, tsamp={}, nbins={}, eta={}, "
            "ducy_max={}, wtsp={}, use_fourier={}, nthreads={}, snr_min={}, "
            "bseg_brute={}, nsegments={}, bseg_ffa={}",
            m_nsamps, m_tsamp, m_nbins, m_eta, m_ducy_max, m_wtsp,
            m_use_fourier, m_nthreads, m_snr_min, m_bseg_brute, m_nsegments,
            m_bseg_ffa);
    }

    // Getters
    SizeType get_nsamps() const { return m_nsamps; }
    SizeType get_nsamps_input() const { return m_nsamps_input; }
    double get_tsamp() const { return m_tsamp; }
    double get_tobs() const { return static_cast<double>(m_nsamps) * m_tsamp; }
    SizeType get_nbins() const { return m_nbins; }
    SizeType get_nbins_f() const { return m_nbins_f; }
    double get_eta() const { return m_eta; }
    std::span<const ParamLimit> get_param_limits() const {
        return m_param_limits;
    }
    double get_ducy_max() const { return m_ducy_max; }
    double get_wtsp() const { return m_wtsp; }
    bool get_use_fourier() const { return m_use_fourier; }
    int get_nthreads() const { return m_nthreads; }
    double get_max_process_memory_gb() const { return m_max_process_memory_gb; }
    double get_region_growth_factor() const { return m_region_growth_factor; }
    SizeType get_nbins_max() const { return m_nbins_max; }
    SizeType get_nbins_min_lossy_bf() const { return m_nbins_min_lossy_bf; }
    SizeType get_bseg_brute() const { return m_bseg_brute; }
    SizeType get_bseg_ffa() const { return m_bseg_ffa; }
    SizeType get_nsegments() const { return m_nsegments; }
    bool has_explicit_nsegments() const noexcept {
        return m_nsegments_explicit.has_value();
    }
    double get_snr_min() const { return m_snr_min; }
    SizeType get_max_passing_candidates() const {
        return m_max_passing_candidates;
    }
    bool get_use_boxcar_kadane() const { return m_use_boxcar_kadane; }
    detection::ScoreMode get_score_mode() const noexcept {
        return m_score_mode;
    }
    double get_tseg_brute() const { return m_tseg_brute; }
    double get_tseg_ffa() const { return m_tseg_ffa; }
    SizeType get_niters_ffa() const { return m_niters_ffa; }
    SizeType get_nparams() const { return m_nparams; }
    std::vector<std::string> get_param_names() const { return m_param_names; }
    double get_f_min() const { return m_f_min; }
    double get_f_max() const { return m_f_max; }
    std::vector<SizeType> get_scoring_widths() const {
        return m_scoring_widths;
    }
    SizeType get_n_scoring_widths() const { return m_scoring_widths.size(); }
    std::vector<float> get_boxcar_kadane_biases() const {
        return m_boxcar_kadane_biases;
    }
    SizeType get_n_boxcar_kadane_biases() const {
        return m_boxcar_kadane_biases.size();
    }

    void set_max_process_memory_gb(double max_process_memory_gb) {
        error_check::check_greater(max_process_memory_gb, 0,
                                   "max_process_memory_gb must be positive");
        m_max_process_memory_gb = max_process_memory_gb;
    }

    // The step rule bounds the phase drift from the segment centre for every
    // search, so eta = 1 samples harmonic nbins / 2 at its Nyquist rate. The
    // frequency-only merge keeps its tail-anchored shifts: a constant phase
    // offset is common to both children and costs no S/N.
    std::vector<double> get_dparams_f(double tseg_cur) const {
        const double t_ref = tseg_cur / 2.0;
        return psr_utils::poly_taylor_step_f(m_nparams, tseg_cur, m_nbins,
                                             m_eta * eta_ratio_at(tseg_cur),
                                             t_ref);
    }

    std::vector<double> get_dparams(double tseg_cur) const {
        return get_dparams_at(tseg_cur, eta_ratio_at(tseg_cur));
    }

    const std::vector<double>& get_eta_schedule() const {
        return m_eta_schedule;
    }

    [[nodiscard]] EtaScheduleOrigin eta_schedule_origin() const noexcept {
        return m_eta_schedule_origin;
    }

    FFASearchConfig with_eta_schedule(std::vector<double> ratios) const {
        return make_config(m_nbins, m_eta, m_param_limits, m_nsegments_explicit,
                           m_bseg_ffa_lock, EtaScheduleOrigin::kExplicitFFA,
                           std::move(ratios));
    }

    FFASearchConfig with_ep_eta_schedule(std::vector<double> ratios) const {
        return make_config(m_nbins, m_eta, m_param_limits, m_nsegments_explicit,
                           m_bseg_ffa_lock, EtaScheduleOrigin::kExplicitEP,
                           std::move(ratios));
    }

    FFASearchConfig with_eta_origin(EtaScheduleOrigin next) const {
        if (resolve_eta_schedule(next) == m_eta_schedule) {
            auto copy                   = std::make_unique<Impl>(*this);
            copy->m_eta_schedule_origin = next;
            return FFASearchConfig(std::move(copy));
        }
        return make_config(m_nbins, m_eta, m_param_limits, m_nsegments_explicit,
                           m_bseg_ffa_lock, next, m_eta_schedule_explicit);
    }

    std::vector<double> get_dparams_actual(double tseg_cur) const {
        const std::vector<SizeType> param_grid_count =
            get_param_grid_count(tseg_cur);
        std::vector<double> dparams_act(m_nparams);
        for (SizeType iparam = 0; iparam < m_nparams; ++iparam) {
            dparams_act[iparam] =
                (m_param_limits[iparam].max - m_param_limits[iparam].min) /
                static_cast<double>(param_grid_count[iparam]);
        }
        return dparams_act;
    }

    std::vector<SizeType> get_param_grid_count(double tseg_cur) const {
        return get_param_grid_count_at(tseg_cur, eta_ratio_at(tseg_cur));
    }

    /// Grid counts at segment length tseg_cur with tolerance ratio * eta.
    std::vector<SizeType> get_param_grid_count_at(double tseg_cur,
                                                  double ratio) const {
        const std::vector<double> dparams = get_dparams_at(tseg_cur, ratio);
        std::vector<SizeType> count(m_nparams);
        for (SizeType iparam = 0; iparam < m_nparams; ++iparam) {
            count[iparam] = psr_utils::range_param_count(
                m_param_limits[iparam].min, m_param_limits[iparam].max,
                dparams[iparam]);
        }
        return count;
    }

    FFASearchConfig
    get_updated_config(SizeType nbins,
                       double eta,
                       std::span<const ParamLimit> param_limits) const {
        // EP chunks keep the segments of this config, so a segment index
        // covers the same samples in every chunk; only the brute length
        // (bseg_ffa >> k) is chosen per chunk.
        return make_config(nbins, eta, param_limits, m_nsegments_explicit,
                           m_nsegments_explicit.has_value()
                               ? std::optional<SizeType>(m_bseg_ffa)
                               : std::nullopt);
    }

    FFASearchConfig get_updated_config(SizeType nbins,
                                       double eta,
                                       double f_min,
                                       double f_max) const {
        std::vector<ParamLimit> param_limits(m_param_limits.begin(),
                                             m_param_limits.end());
        param_limits.back().min = f_min;
        param_limits.back().max = f_max;
        return get_updated_config(nbins, eta, param_limits);
    }

    FFASearchConfig with_nsegments(SizeType nsegments) const {
        return make_config(m_nbins, m_eta, m_param_limits, nsegments);
    }

    FFASearchConfig with_score_mode(detection::ScoreMode mode) const {
        auto copy          = std::make_unique<Impl>(*this);
        copy->m_score_mode = mode;
        copy->validate();
        return FFASearchConfig(std::move(copy));
    }

    FFASearchConfig with_ep_default_nsegments(SizeType target_n_segs) const {
        if (m_nsegments_explicit.has_value()) {
            return make_config(m_nbins, m_eta, m_param_limits,
                               m_nsegments_explicit);
        }
        // An explicit brute length fixes the brute segments; otherwise the
        // default brute length is chosen to give at least `target` of them
        // (segments of >= 2 samples). Either way one FFA level stays above it.
        SizeType target = std::bit_floor(std::max<SizeType>(1, target_n_segs));
        target =
            std::min(target, m_bseg_brute_explicit.has_value()
                                 ? std::max<SizeType>(1, m_nsegments_brute / 2)
                                 : std::bit_floor(m_nsamps / 4));
        return make_config(m_nbins, m_eta, m_param_limits, target);
    }

private:
    FFASearchConfig
    make_config(SizeType nbins,
                double eta,
                std::span<const ParamLimit> param_limits,
                std::optional<SizeType> nsegments,
                std::optional<SizeType> bseg_ffa_lock = std::nullopt) const {
        return make_config(nbins, eta, param_limits, nsegments, bseg_ffa_lock,
                           m_eta_schedule_origin, m_eta_schedule_explicit);
    }

    FFASearchConfig
    make_config(SizeType nbins,
                double eta,
                std::span<const ParamLimit> param_limits,
                std::optional<SizeType> nsegments,
                std::optional<SizeType> bseg_ffa_lock,
                EtaScheduleOrigin eta_schedule_origin,
                std::vector<double> eta_schedule_explicit) const {
        return FFASearchConfig(std::make_unique<Impl>(
            m_nsamps_input, m_tsamp, nbins, eta, param_limits, m_ducy_max,
            m_wtsp, m_use_fourier, m_nthreads, m_max_process_memory_gb,
            m_region_growth_factor, m_nbins_max, m_nbins_min_lossy_bf,
            m_bseg_brute_explicit, nsegments, m_snr_min,
            m_max_passing_candidates, m_use_boxcar_kadane, m_score_mode,
            bseg_ffa_lock, eta_schedule_origin,
            std::move(eta_schedule_explicit)));
    }

    [[nodiscard]] std::vector<double>
    resolve_eta_schedule(EtaScheduleOrigin origin) const {
        switch (origin) {
        case EtaScheduleOrigin::kExplicitFFA:
        case EtaScheduleOrigin::kExplicitEP:
            return m_eta_schedule_explicit;
        case EtaScheduleOrigin::kDefaultFFA:
            return (m_use_fourier && m_nparams == 2) ? kAccelEtaLadder
                                                     : std::vector<double>{};
        case EtaScheduleOrigin::kDefaultAuto:
            if (m_nsegments > 1) {
                return (m_use_fourier && m_nparams >= 2)
                           ? kEPEtaLadder
                           : std::vector<double>{};
            }
            return (m_use_fourier && m_nparams == 2) ? kAccelEtaLadder
                                                     : std::vector<double>{};
        }
        return {};
    }

    std::vector<double> get_dparams_at(double tseg_cur, double ratio) const {
        const double t_ref = tseg_cur / 2.0;
        return psr_utils::poly_taylor_step_d_f(m_nparams, tseg_cur, m_nbins,
                                               m_eta * ratio, m_f_max, t_ref);
    }

    /// Tolerance ratio of the level `level_from_top` levels below the top
    /// (0 = top). Levels past the end of the schedule repeat its last entry.
    [[nodiscard]] double schedule_ratio(SizeType level_from_top) const {
        if (level_from_top == 0 || m_eta_schedule.empty()) {
            return 1.0;
        }
        return m_eta_schedule[std::min(level_from_top, m_eta_schedule.size()) -
                              1];
    }

    /// Ratio for a segment length: the schedule applies only to the levels
    /// of this config's tree (segments of bseg_brute << i samples, computed
    /// as FFAPlan does); any other length (e.g. tobs) gets the nominal eta.
    [[nodiscard]] double eta_ratio_at(double tseg_cur) const {
        if (m_eta_schedule.empty()) {
            return 1.0;
        }
        for (SizeType i_level = 0; i_level < m_niters_ffa; ++i_level) {
            const SizeType seg_len = m_bseg_brute * (SizeType{1} << i_level);
            const double tseg      = static_cast<double>(seg_len) * m_tsamp;
            if (!(tseg < tseg_cur) && !(tseg > tseg_cur)) {
                return schedule_ratio(m_niters_ffa - i_level);
            }
        }
        return 1.0;
    }

    /// Levels between a candidate brute segment length and the top, for the
    /// brute-length selection (before m_niters_ffa is known).
    [[nodiscard]] SizeType levels_below_top(SizeType bseg_k) const {
        const SizeType nseg = truncating() ? std::bit_floor(m_nsamps / bseg_k)
                                           : nsegments_init_for(bseg_k);
        const auto lz       = static_cast<SizeType>(std::countr_zero(nseg));
        const auto lt = static_cast<SizeType>(std::countr_zero(m_nsegments));
        return lz > lt ? lz - lt : 0;
    }

    void validate_eta_schedule() const {
        double child_of = 1.0; // ratio of the level above
        for (const double r : m_eta_schedule) {
            if (!utils::is_finite(r) || !(r > 0.0)) {
                throw std::invalid_argument(
                    "eta_schedule entries must be finite and positive");
            }
            if (child_of > 2.0 * r) {
                throw std::invalid_argument(fmt::format(
                    "eta_schedule: a level may be at most 2x finer than the "
                    "level above it (got {} below {})",
                    r, child_of));
            }
            child_of = r;
        }
    }

    /// Samples analysed: the input, or its leading whole segments when
    /// truncating (see truncate_to_whole_segments).
    SizeType m_nsamps;
    SizeType m_nsamps_input{};
    double m_tsamp;
    SizeType m_nbins;
    SizeType m_nbins_f;
    double m_eta;
    std::vector<ParamLimit> m_param_limits;
    double m_ducy_max;
    double m_wtsp;
    bool m_use_fourier;
    int m_nthreads;
    double m_max_process_memory_gb;
    double m_region_growth_factor;
    SizeType m_nbins_max;
    SizeType m_nbins_min_lossy_bf;
    double m_snr_min;
    SizeType m_max_passing_candidates;
    bool m_use_boxcar_kadane;
    detection::ScoreMode m_score_mode{detection::ScoreMode::kBoxcarGlrt};
    std::optional<SizeType> m_bseg_brute_explicit;
    std::optional<SizeType> m_nsegments_explicit;
    /// Segment length a chunk config must keep (default bseg_brute only).
    std::optional<SizeType> m_bseg_ffa_lock;
    /// Whether m_eta_schedule comes from an FFA/EP default or an explicit call.
    EtaScheduleOrigin m_eta_schedule_origin{EtaScheduleOrigin::kDefaultFFA};
    /// Schedule passed to with_eta_schedule / with_ffa_eta_schedule.
    std::vector<double> m_eta_schedule_explicit;
    /// Tolerance ratio to eta per FFA level below the top (index 0 = one
    /// below the top); empty = uniform eta.
    std::vector<double> m_eta_schedule;

    SizeType m_bseg_brute{};
    SizeType m_nsegments{};
    SizeType m_nsegments_brute{};
    SizeType m_bseg_ffa{};
    double m_tseg_brute{};
    double m_tseg_ffa{};
    SizeType m_niters_ffa{};
    SizeType m_nparams{};
    std::vector<std::string> m_param_names;
    double m_f_min{};
    double m_f_max{};
    std::vector<SizeType> m_scoring_widths;
    std::vector<float> m_boxcar_kadane_biases;

    void validate() const {
        error_check::check_greater_equal(m_nsamps, 4, "nsamps must be >= 4");
        error_check::check_greater(m_tsamp, 0, "tsamp must be positive");
        error_check::check_greater(m_eta, 0,
                                   "eta (tolerance bins) must be positive");
        error_check::check_greater(m_ducy_max, 0.0,
                                   "ducy_max must be positive");
        error_check::check_less_equal(m_ducy_max, 1.0,
                                      "ducy_max must be <= 1.0");
        error_check::check_greater_equal(m_wtsp, 1.0, "wtsp must be >= 1.0");
        error_check::check_greater(m_max_process_memory_gb, 0,
                                   "max_process_memory_gb must be positive");
        error_check::check(utils::is_finite(m_region_growth_factor) &&
                               m_region_growth_factor > 1.0,
                           "region_growth_factor must be finite and > 1.0");
        error_check::check_greater_equal(
            m_nbins_max, m_nbins,
            "nbins_max must be greater than or equal to nbins");
        error_check::check_greater_equal(m_bseg_brute, 2,
                                         "bseg_brute must be >= 2");
        error_check::check_less(m_bseg_brute, m_nsamps,
                                "bseg_brute must be less than nsamps");
        error_check::check_power_of_2(m_nsegments_brute,
                                      "bit_ceil(ceil(nsamps / bseg_brute))");
        if (m_nsegments >= m_nsegments_brute) {
            throw std::invalid_argument(fmt::format(
                "nsegments ({}) must be < the number of brute-fold segments "
                "({} of {} samples) so at least one FFA merge level remains; "
                "lower bseg_brute or nsegments",
                m_nsegments, m_nsegments_brute, m_bseg_brute));
        }
        error_check::check_greater_equal(m_nparams, 1,
                                         "nparams must be at least 1");
        error_check::check_greater(m_max_passing_candidates, 0,
                                   "max_passing_candidates must be positive");
        for (SizeType iparam = 0; iparam < m_nparams; ++iparam) {
            const auto& param_limit = m_param_limits[iparam];
            error_check::check_greater_equal(
                param_limit.max, param_limit.min,
                fmt::format(
                    "param_limits[{}] must be increasing (got [{}, {}])",
                    iparam, param_limit.min, param_limit.max));
        }
        if (m_use_boxcar_kadane) {
            throw std::invalid_argument(
                "use_boxcar_kadane is not supported with calibrated GLRT "
                "scoring");
        }
    }

    /**
     * @brief Default brute-fold segment length (the FFA entry level).
     *
     * Chosen by a cycles-at-f_max target, or by a cost model for the
     * direct-DFT Fourier brute fold (see select_bseg_brute). The previous
     * "two cycles at f_min" heuristic is kept as a fallback for degenerate
     * configurations (e.g. parameter ranges the grid-count helpers refuse).
     */
    SizeType get_bseg_brute_default() const {
        try {
            if (const auto bseg = select_bseg_brute()) {
                return *bseg;
            }
        } catch (const std::exception& ex) {
            spdlog::debug("bseg_brute cost model unavailable ({}); using "
                          "legacy heuristic",
                          ex.what());
        }
        return get_bseg_brute_legacy();
    }

    [[nodiscard]] SizeType nsegments_init_for(SizeType bseg) const noexcept {
        return std::bit_ceil((m_nsamps + bseg - 1) / bseg);
    }

    /**
     * @brief Ascending list of valid brute segment lengths B such that
     * B = ceil(nsamps / 2^m) and bit_ceil(ceil(nsamps / B)) = 2^m, with
     * 2^m >= max(2, 2 nsegments): at least one FFA merge level above the
     * brute segments. These pad the series by fewer than 2^m
     * samples. When nsamps is a power of two, these are the exact powers of
     * two 2^1, 2^2, ..., nsamps / 2.
     */
    [[nodiscard]] std::vector<SizeType> candidate_bseg_brute() const {
        if (m_nsamps < 4) {
            return {};
        }
        std::vector<SizeType> cands;
        if (m_bseg_ffa_lock.has_value()) {
            // Brute lengths lock >> k (k >= 1, at least one merge level)
            // that tile nsegments segments of the locked length, ascending.
            const SizeType lock = *m_bseg_ffa_lock;
            const auto max_shift =
                static_cast<SizeType>(std::countr_zero(lock));
            for (SizeType shift = max_shift; shift >= 1; --shift) {
                const SizeType bseg_k = lock >> shift;
                if (bseg_k < 2 || bseg_k >= m_nsamps) {
                    continue;
                }
                const SizeType nseg = m_nsegments << shift;
                if (truncating() ? nseg * bseg_k <= m_nsamps
                                 : nsegments_init_for(bseg_k) == nseg) {
                    cands.push_back(bseg_k);
                }
            }
            return cands;
        }
        const auto max_m =
            static_cast<SizeType>(std::bit_width(m_nsamps / 2)) - 1;
        for (SizeType m = max_m; m >= 1; --m) {
            const SizeType nseg = SizeType{1} << m;
            // Truncating: whole segments of floor(nsamps / 2^m).
            const SizeType bseg_k =
                truncating() ? m_nsamps / nseg : (m_nsamps + nseg - 1) / nseg;
            if (nseg <= m_nsegments || bseg_k < 2 || bseg_k >= m_nsamps) {
                continue;
            }
            if (!truncating() && nsegments_init_for(bseg_k) != nseg) {
                continue;
            }
            if (cands.empty() || cands.back() != bseg_k) {
                cands.push_back(bseg_k);
            }
        }
        return cands;
    }

    /// validate_plan(): level 0 (segments of bseg_k samples) may only have a
    /// frequency grid, i.e. a single trial for every higher-order parameter.
    [[nodiscard]] bool level0_is_frequency_only(SizeType bseg_k) const {
        const auto c0 =
            get_param_grid_count_at(static_cast<double>(bseg_k) * m_tsamp,
                                    schedule_ratio(levels_below_top(bseg_k)));
        return std::all_of(c0.begin(), c0.end() - 1,
                           [](SizeType count) { return count == 1; });
    }

    /**
     * @brief Pick the default brute segment length B, or std::nullopt if no
     * valid choice exists.
     *
     * - Direct-DFT Fourier: minimise a cost model (select_bseg_direct_dft).
     * - Time domain and lossy Fourier: a cycles-at-f_max target
     *   (select_bseg_by_cycles).
     */
    [[nodiscard]] std::optional<SizeType> select_bseg_brute() const {
        const bool direct_dft =
            m_use_fourier && m_nbins <= m_nbins_min_lossy_bf;
        return direct_dft ? select_bseg_direct_dft() : select_bseg_by_cycles();
    }

    /**
     * @brief B from a target number of cycles per segment at f_max.
     *
     * The run-length brute cost per frequency is ~nbins * ceil(B / P): flat
     * up to one period at f_max and then growing with the cycles per
     * segment. The accuracy side is the number of merge levels, each of which
     * rounds the shifts to whole bins and loses S/N (measured with
     * bench/scripts/ffa/bseg_brute_sensitivity.py: about 1% per halving of B
     * below ~8 cycles at nbins 32, with the loss falling as nbins grows). So
     * B is set from a target number of cycles at f_max, the fast end of the
     * chunk, which the planner keeps within region_growth_factor of f_min.
     *
     * Takes the largest valid B at or below the candidate nearest to the
     * target; the smallest valid B if all candidates are above it.
     */
    [[nodiscard]] std::optional<SizeType> select_bseg_by_cycles() const {
        const auto cands = candidate_bseg_brute();
        if (cands.empty()) {
            return std::nullopt;
        }
        const double target_cycles  = bseg_target_cycles();
        const double target_samples = target_cycles / (m_tsamp * m_f_max);
        const double max_target_bseg =
            std::has_single_bit(m_nsamps)
                ? static_cast<double>(
                      SizeType{1} << static_cast<SizeType>(
                          std::max(1L, std::lround(std::log2(
                                           std::max(target_samples, 2.0))))))
                : target_samples * std::sqrt(2.0);
        std::optional<SizeType> largest_below_target;
        std::optional<SizeType> smallest_valid;
        for (const SizeType bseg_k : cands) {
            if (!level0_is_frequency_only(bseg_k)) {
                continue;
            }
            if (!smallest_valid.has_value()) {
                smallest_valid = bseg_k;
            }
            if (static_cast<double>(bseg_k) <= max_target_bseg) {
                largest_below_target = bseg_k;
            }
        }
        const auto chosen = largest_below_target.has_value()
                                ? largest_below_target
                                : smallest_valid;
        if (chosen.has_value()) {
            spdlog::trace("bseg_brute cycle target: nbins={}, nparams={}, "
                          "f=[{:.4g}, {:.4g}] Hz -> bseg_brute={} (target "
                          "{:.2f} cycles at f_max, got {:.2f})",
                          m_nbins, m_nparams, m_f_min, m_f_max, *chosen,
                          target_cycles,
                          static_cast<double>(*chosen) * m_tsamp * m_f_max);
        }
        return chosen;
    }

    /**
     * @brief B minimising W_brute * brute_ops(B) + W_merge * merge_ops(B) for
     * the direct-DFT Fourier brute fold.
     *
     * - Brute fold at segment length B costs ~2 * nsamps * F(B) * nbins_f
     *   (sample, frequency, bin) triples, F(B) being the level-0 frequency
     *   grid size (proportional to B).
     * - Every FFA merge level costs ~2 * ncoords * nsegments * nbins_f
     *   element ops. For a frequency-only search F * N is constant, so each
     *   level costs the same.
     * - Halving B halves the brute cost and adds one merge level, which pays
     *   off while B > ~2 * W_merge/W_brute * nbins_f.
     *
     * Level counts come from the real parameter grids, so higher-order
     * searches and the F>=1 floor are handled, and candidates that violate
     * the "level 0 has a single higher-order trial" plan constraint are
     * skipped.
     */
    [[nodiscard]] std::optional<SizeType> select_bseg_direct_dft() const {
        const auto cands = candidate_bseg_brute();
        if (cands.empty()) {
            return std::nullopt;
        }
        const auto n_cands = cands.size();
        const auto width   = static_cast<double>(m_nbins_f);
        const auto nsamps  = static_cast<double>(m_nsamps);
        const auto& w      = kDirectDftWeights;

        // Level-0 frequency counts and merge work per candidate segment length.
        std::vector<SizeType> nfreqs0(n_cands, 0);
        std::vector<double> merge_elems(n_cands, 0.0);
        for (SizeType idx = 0; idx < n_cands; ++idx) {
            const SizeType bseg_k = cands[idx];
            const double tseg     = static_cast<double>(bseg_k) * m_tsamp;
            const auto counts     = get_param_grid_count_at(
                tseg, schedule_ratio(levels_below_top(bseg_k)));
            nfreqs0[idx]   = counts.back();
            double ncoords = 1.0;
            for (const auto c : counts) {
                ncoords *= static_cast<double>(c);
            }
            const auto nsegments =
                static_cast<double>(nsegments_init_for(bseg_k));
            merge_elems[idx] = ncoords * nsegments * 2.0 * width;
        }
        // Suffix sums: merge work of all levels above idx.
        std::vector<double> merge_above(n_cands + 1, 0.0);
        // merge_above[idx] excludes merge_elems[idx]: with B = cands[idx],
        // level 0 is the brute fold, so only longer segments are merged.
        for (SizeType idx = n_cands - 1; idx >= 1; --idx) {
            merge_above[idx - 1] = merge_above[idx] + merge_elems[idx];
        }

        // Beyond ~16 bins' worth of samples a larger B can no longer pay for
        // itself. Without this guard a very narrow chunk, where F(B) floors
        // at 1, would pick an enormous B and make its brute-fold plan shape
        // larger than that of the wider chunks around it, breaking the
        // planner's assumption that narrowing a chunk never increases its
        // memory. Fall back to the unrestricted scan only if the guard
        // leaves no valid candidate.
        constexpr SizeType kMaxBsegPerBin = 16;
        const SizeType bseg_guard         = kMaxBsegPerBin * m_nbins;

        std::optional<SizeType> best;
        double best_cost = 0.0;
        for (const bool guarded : {true, false}) {
            for (SizeType idx = 0; idx < n_cands; ++idx) {
                const SizeType bseg_k = cands[idx];
                if (guarded && bseg_k > bseg_guard) {
                    break;
                }
                if (!level0_is_frequency_only(bseg_k)) {
                    continue;
                }
                const double brute_ops =
                    2.0 * nsamps * static_cast<double>(nfreqs0[idx]) * width;
                const double cost =
                    (w.brute_op * brute_ops) + (w.merge_op * merge_above[idx]);
                if (!best.has_value() || cost <= best_cost) {
                    best      = bseg_k;
                    best_cost = cost;
                }
            }
            if (best.has_value()) {
                break;
            }
        }
        if (best.has_value()) {
            spdlog::trace("bseg_brute direct-DFT cost model: nbins={}, "
                          "f=[{:.4g}, {:.4g}] Hz -> bseg_brute={} (model cost "
                          "{:.3e})",
                          m_nbins, m_f_min, m_f_max, *best, best_cost);
        }
        return best;
    }

    /**
     * @brief Target cycles per brute segment at f_max for the run-length
     * (time-domain and lossy-Fourier) fold.
     *
     * Fitted from injection sweeps (2^21 samples, eta = 1, chunk ratio 1.5):
     * the per-level shift rounding costs S/N roughly in proportion to
     * 1/nbins^2 (pulse width in bins), so wide-profile chunks need fewer
     * cycles. Acceleration searches have more merge dimensions and need
     * about twice as many. The chosen B is the power of two nearest to the
     * target (never above it by more than the rounding).
     */
    [[nodiscard]] double bseg_target_cycles() const {
        double cycles = 1.5;
        if (m_nbins <= 64) {
            cycles = 4.0;
        } else if (m_nbins <= 128) {
            cycles = 2.0;
        }
        return (m_nparams > 1) ? 2.0 * cycles : cycles;
    }

    /// Legacy heuristic: roughly two cycles at f_min (four for nparams > 1).
    SizeType get_bseg_brute_legacy() const {
        const auto cands  = candidate_bseg_brute();
        const auto tobs   = static_cast<double>(m_nsamps) * m_tsamp;
        const auto cycles = tobs * m_f_min;
        SizeType target   = std::min(m_nsamps / 2, SizeType{64});
        if (cycles > 1.0) {
            const auto levels = static_cast<int>(std::floor(std::log2(cycles)));
            const int init_levels = (m_nparams == 1) ? 1 : 2;
            const int shift       = std::max(1, levels - init_levels);
            const auto bseg =
                static_cast<SizeType>(m_nsamps >> static_cast<unsigned>(shift));
            target = std::clamp(bseg, SizeType{2}, m_nsamps / 2);
        }
        if (cands.empty()) {
            return target;
        }
        SizeType best = cands.front();
        for (const SizeType c : cands) {
            if (c <= target) {
                best = c;
            }
        }
        return best;
    }

    /**
     * @brief Brute segment length for an explicit `bseg_brute`, which is a
     * minimum.
     *
     * The FFA tree has 2^L brute segments of equal length ceil(nsamps / 2^L),
     * L the largest with that length >= `bseg_brute`. Only the tail of the
     * last segments is zero-filled: fewer than 2^L samples, a fraction below
     * 1 / bseg_brute of the series. Zero-filled samples have zero weight in
     * the variance channel, so they cost no S/N. When truncating (EP), the
     * length is floor(nsamps / 2^L) and the tail is dropped instead. The
     * result maps to itself, so a config built from its own effective
     * length is the same config.
     */
    /// EP (nsegments > 1) analyses whole segments only: every EP segment
    /// then holds the same number of samples, which the pruning thresholds
    /// assume. A pure FFA search (one segment) zero-fills the tail instead,
    /// which costs no S/N.
    [[nodiscard]] bool truncating() const noexcept { return m_nsegments > 1; }

    /**
     * @brief Keep the leading 2^L * bseg_brute samples, bseg_brute =
     * floor(nsamps / 2^L), dropping fewer than 2^L samples (a fraction
     * below 1 / bseg_brute). An EP chunk keeps the segments of its sweep:
     * nsegments * bseg_ffa samples.
     */
    void truncate_to_whole_segments() {
        SizeType nseg_brute = 1;
        if (m_bseg_ffa_lock.has_value()) {
            if (*m_bseg_ffa_lock % m_bseg_brute != 0) {
                throw std::invalid_argument(fmt::format(
                    "no brute segment length gives {} segments of {} samples "
                    "for this chunk (got bseg_brute {})",
                    m_nsegments, *m_bseg_ffa_lock, m_bseg_brute));
            }
            nseg_brute = m_nsegments * (*m_bseg_ffa_lock / m_bseg_brute);
        } else {
            while (m_nsamps / (nseg_brute * 2) >= m_bseg_brute) {
                nseg_brute *= 2;
            }
            m_bseg_brute = m_nsamps / nseg_brute;
        }
        if (nseg_brute * m_bseg_brute > m_nsamps) {
            throw std::invalid_argument(
                fmt::format("{} segments of {} samples exceed nsamps ({})",
                            nseg_brute, m_bseg_brute, m_nsamps));
        }
        m_nsamps = nseg_brute * m_bseg_brute;
        if (m_nsamps != m_nsamps_input) {
            spdlog::debug("FFASearchConfig: EP analyses the first {} of {} "
                          "samples ({} brute segments of {})",
                          m_nsamps, m_nsamps_input, nseg_brute, m_bseg_brute);
        }
    }

    [[nodiscard]] SizeType resolve_bseg_brute(SizeType bseg_min) const {
        error_check::check_greater_equal(bseg_min, 2,
                                         "bseg_brute must be >= 2");
        std::optional<SizeType> best;
        for (SizeType nseg = 2; nseg <= m_nsamps / 2; nseg *= 2) {
            const SizeType bseg_k =
                truncating() ? m_nsamps / nseg : (m_nsamps + nseg - 1) / nseg;
            if (bseg_k < bseg_min) {
                break;
            }
            if (truncating() || nsegments_init_for(bseg_k) == nseg) {
                best = bseg_k;
            }
        }
        if (!best.has_value()) {
            throw std::invalid_argument(
                fmt::format("bseg_brute ({}) must be at most nsamps / 2 ({})",
                            bseg_min, m_nsamps / 2));
        }
        return *best;
    }
};

// ==============================================================================
// FFASearchConfig Implementation
// ==============================================================================

FFASearchConfig::FFASearchConfig(SizeType nsamps,
                                 double tsamp,
                                 SizeType nbins,
                                 double eta,
                                 std::span<const ParamLimit> param_limits,
                                 double ducy_max,
                                 double wtsp,
                                 bool use_fourier,
                                 int nthreads,
                                 double max_process_memory_gb,
                                 double region_growth_factor,
                                 SizeType nbins_max,
                                 SizeType nbins_min_lossy_bf,
                                 std::optional<SizeType> bseg_brute,
                                 std::optional<SizeType> nsegments,
                                 double snr_min,
                                 SizeType max_passing_candidates,
                                 bool use_boxcar_kadane,
                                 detection::ScoreMode score_mode)
    : m_impl(std::make_unique<Impl>(nsamps,
                                    tsamp,
                                    nbins,
                                    eta,
                                    param_limits,
                                    ducy_max,
                                    wtsp,
                                    use_fourier,
                                    nthreads,
                                    max_process_memory_gb,
                                    region_growth_factor,
                                    nbins_max,
                                    nbins_min_lossy_bf,
                                    bseg_brute,
                                    nsegments,
                                    snr_min,
                                    max_passing_candidates,
                                    use_boxcar_kadane,
                                    score_mode)) {}

FFASearchConfig::FFASearchConfig(std::unique_ptr<Impl> impl)
    : m_impl(std::move(impl)) {}

FFASearchConfig::~FFASearchConfig()                          = default;
FFASearchConfig::FFASearchConfig(FFASearchConfig&&) noexcept = default;
FFASearchConfig&
FFASearchConfig::operator=(FFASearchConfig&&) noexcept = default;
FFASearchConfig::FFASearchConfig(const FFASearchConfig& other)
    : m_impl(std::make_unique<Impl>(*other.m_impl)) {}

FFASearchConfig& FFASearchConfig::operator=(const FFASearchConfig& other) {
    if (this != &other) {
        m_impl = std::make_unique<Impl>(*other.m_impl);
    }
    return *this;
}

SizeType FFASearchConfig::get_nsamps() const noexcept {
    return m_impl->get_nsamps();
}
SizeType FFASearchConfig::get_nsamps_input() const noexcept {
    return m_impl->get_nsamps_input();
}
double FFASearchConfig::get_tsamp() const noexcept {
    return m_impl->get_tsamp();
}
double FFASearchConfig::get_tobs() const noexcept { return m_impl->get_tobs(); }
SizeType FFASearchConfig::get_nbins() const noexcept {
    return m_impl->get_nbins();
}
SizeType FFASearchConfig::get_nbins_f() const noexcept {
    return m_impl->get_nbins_f();
}
double FFASearchConfig::get_eta() const noexcept { return m_impl->get_eta(); }
std::span<const ParamLimit> FFASearchConfig::get_param_limits() const noexcept {
    return m_impl->get_param_limits();
}
double FFASearchConfig::get_ducy_max() const noexcept {
    return m_impl->get_ducy_max();
}
double FFASearchConfig::get_wtsp() const noexcept { return m_impl->get_wtsp(); }
bool FFASearchConfig::get_use_fourier() const noexcept {
    return m_impl->get_use_fourier();
}
int FFASearchConfig::get_nthreads() const noexcept {
    return m_impl->get_nthreads();
}
double FFASearchConfig::get_max_process_memory_gb() const noexcept {
    return m_impl->get_max_process_memory_gb();
}
double FFASearchConfig::get_region_growth_factor() const noexcept {
    return m_impl->get_region_growth_factor();
}
SizeType FFASearchConfig::get_nbins_max() const noexcept {
    return m_impl->get_nbins_max();
}
SizeType FFASearchConfig::get_nbins_min_lossy_bf() const noexcept {
    return m_impl->get_nbins_min_lossy_bf();
}
SizeType FFASearchConfig::get_bseg_brute() const noexcept {
    return m_impl->get_bseg_brute();
}
SizeType FFASearchConfig::get_bseg_ffa() const noexcept {
    return m_impl->get_bseg_ffa();
}
SizeType FFASearchConfig::get_nsegments() const noexcept {
    return m_impl->get_nsegments();
}
bool FFASearchConfig::has_explicit_nsegments() const noexcept {
    return m_impl->has_explicit_nsegments();
}
double FFASearchConfig::get_snr_min() const noexcept {
    return m_impl->get_snr_min();
}
SizeType FFASearchConfig::get_max_passing_candidates() const noexcept {
    return m_impl->get_max_passing_candidates();
}
bool FFASearchConfig::get_use_boxcar_kadane() const noexcept {
    return m_impl->get_use_boxcar_kadane();
}
detection::ScoreMode FFASearchConfig::get_score_mode() const noexcept {
    return m_impl->get_score_mode();
}
double FFASearchConfig::get_tseg_brute() const noexcept {
    return m_impl->get_tseg_brute();
}
double FFASearchConfig::get_tseg_ffa() const noexcept {
    return m_impl->get_tseg_ffa();
}
SizeType FFASearchConfig::get_niters_ffa() const noexcept {
    return m_impl->get_niters_ffa();
}
SizeType FFASearchConfig::get_nparams() const noexcept {
    return m_impl->get_nparams();
}
std::vector<std::string> FFASearchConfig::get_param_names() const {
    return m_impl->get_param_names();
}
double FFASearchConfig::get_f_min() const noexcept {
    return m_impl->get_f_min();
}
double FFASearchConfig::get_f_max() const noexcept {
    return m_impl->get_f_max();
}
std::vector<SizeType> FFASearchConfig::get_scoring_widths() const {
    return m_impl->get_scoring_widths();
}
SizeType FFASearchConfig::get_n_scoring_widths() const noexcept {
    return m_impl->get_n_scoring_widths();
}
std::vector<float> FFASearchConfig::get_boxcar_kadane_biases() const {
    return m_impl->get_boxcar_kadane_biases();
}
SizeType FFASearchConfig::get_n_boxcar_kadane_biases() const noexcept {
    return m_impl->get_n_boxcar_kadane_biases();
}
void FFASearchConfig::set_max_process_memory_gb(double max_process_memory_gb) {
    m_impl->set_max_process_memory_gb(max_process_memory_gb);
}
std::vector<double> FFASearchConfig::get_dparams_f(double tseg_cur) const {
    return m_impl->get_dparams_f(tseg_cur);
}
std::vector<double> FFASearchConfig::get_dparams(double tseg_cur) const {
    return m_impl->get_dparams(tseg_cur);
}
std::vector<double> FFASearchConfig::get_dparams_actual(double tseg_cur) const {
    return m_impl->get_dparams_actual(tseg_cur);
}
std::vector<SizeType>
FFASearchConfig::get_param_grid_count(double tseg_cur) const {
    return m_impl->get_param_grid_count(tseg_cur);
}
FFASearchConfig FFASearchConfig::get_updated_config(
    SizeType nbins,
    double eta,
    std::span<const ParamLimit> param_limits) const {
    return m_impl->get_updated_config(nbins, eta, param_limits);
}
FFASearchConfig FFASearchConfig::get_updated_config(SizeType nbins,
                                                    double eta,
                                                    double f_min,
                                                    double f_max) const {
    return m_impl->get_updated_config(nbins, eta, f_min, f_max);
}

std::vector<double> FFASearchConfig::get_eta_schedule() const {
    return m_impl->get_eta_schedule();
}
FFASearchConfig
FFASearchConfig::with_eta_schedule(std::vector<double> ratios) const {
    return m_impl->with_eta_schedule(std::move(ratios));
}
FFASearchConfig FFASearchConfig::with_nsegments(SizeType nsegments) const {
    return m_impl->with_nsegments(nsegments);
}
FFASearchConfig
FFASearchConfig::with_score_mode(detection::ScoreMode mode) const {
    return m_impl->with_score_mode(mode);
}

FFASearchConfig FFASearchConfig::from_toml(const std::filesystem::path& path,
                                           std::optional<SizeType> nsamps,
                                           std::optional<double> tsamp) {
    const auto toml_cfg = FFATomlConfig::load(path);
    return toml_cfg.to_search_config(nsamps, tsamp);
}

FFASearchConfig
FFASearchConfig::from_toml_string(std::string_view toml_content,
                                  std::optional<SizeType> nsamps,
                                  std::optional<double> tsamp) {
    const auto toml_cfg = FFATomlConfig::from_string(toml_content);
    return toml_cfg.to_search_config(nsamps, tsamp);
}

void FFASearchConfig::write_default_toml(const std::filesystem::path& path) {
    FFATomlConfig::write_default(path);
}

std::string_view FFASearchConfig::default_toml_string() {
    return FFATomlConfig::default_toml_string();
}

// ==============================================================================
// EPSearchConfig::EPImpl Definition
// ==============================================================================

class EPSearchConfig::EPImpl {
public:
    EPImpl(SizeType prune_poly_order,
           double p_orb_min,
           double m_c_max,
           double m_p_min,
           double propagator_significance,
           double validation_significance,
           bool use_conservative_tile,
           SizeType nparams,
           std::optional<double> target_snr,
           double overflow_keep_fraction)
        : m_prune_poly_order(prune_poly_order),
          m_p_orb_min(p_orb_min),
          m_m_c_max(m_c_max),
          m_m_p_min(m_p_min),
          m_propagator_significance(propagator_significance),
          m_validation_significance(validation_significance),
          m_use_conservative_tile(use_conservative_tile),
          m_target_snr_override(target_snr),
          m_target_snr(target_snr.value_or(nparams <= 2   ? 8.5
                                           : nparams == 3 ? 9.2
                                           : nparams == 4 ? 9.8
                                                          : 10.0)),
          m_overflow_keep_fraction(overflow_keep_fraction) {
        if (!utils::is_finite(m_target_snr) || m_target_snr <= 0.0) {
            throw std::invalid_argument(
                "target_snr must be finite and positive");
        }
        if (!utils::is_finite(m_overflow_keep_fraction) ||
            m_overflow_keep_fraction <= 0.0 || m_overflow_keep_fraction > 1.0) {
            throw std::invalid_argument(
                fmt::format("overflow_keep_fraction must be in (0, 1] (got {})",
                            m_overflow_keep_fraction));
        }
    }

    SizeType m_prune_poly_order;
    double m_p_orb_min;
    std::optional<double> m_p_orb_max;
    double m_m_c_max;
    double m_m_p_min;
    double m_propagator_significance;
    double m_validation_significance;
    bool m_use_conservative_tile;
    std::optional<double> m_target_snr_override;
    double m_target_snr;
    double m_overflow_keep_fraction;
    double m_tree_capacity_factor{1.0};
    SizeType m_late_archive_top_k{64};
    double m_wlse_tau_scale{1.0};
    std::vector<float> m_wlse_priors;

    double get_x_mass_const() const noexcept {
        constexpr double kSafety = 1.1;
        return utils::kGMsunOneThird * kSafety * m_m_c_max /
               std::pow(m_m_p_min + m_m_c_max, 2.0 / 3.0);
    }
};

// ==============================================================================
// EPSearchConfig Implementation
// ==============================================================================

EPSearchConfig::EPSearchConfig(SizeType nsamps,
                               double tsamp,
                               SizeType nbins,
                               double eta,
                               std::span<const ParamLimit> param_limits,
                               double ducy_max,
                               double wtsp,
                               bool use_fourier,
                               int nthreads,
                               double max_process_memory_gb,
                               double region_growth_factor,
                               SizeType nbins_max,
                               SizeType nbins_min_lossy_bf,
                               std::optional<SizeType> bseg_brute,
                               std::optional<SizeType> nsegments,
                               double snr_min,
                               SizeType max_passing_candidates,
                               SizeType prune_poly_order,
                               double p_orb_min,
                               double m_c_max,
                               double m_p_min,
                               double propagator_significance,
                               double validation_significance,
                               bool use_conservative_tile,
                               bool use_boxcar_kadane,
                               std::optional<double> target_snr,
                               double overflow_keep_fraction,
                               detection::ScoreMode score_mode)
    : FFASearchConfig(
          std::make_unique<Impl>(nsamps,
                                 tsamp,
                                 nbins,
                                 eta,
                                 param_limits,
                                 ducy_max,
                                 wtsp,
                                 use_fourier,
                                 nthreads,
                                 max_process_memory_gb,
                                 region_growth_factor,
                                 nbins_max,
                                 nbins_min_lossy_bf,
                                 bseg_brute,
                                 nsegments,
                                 snr_min,
                                 max_passing_candidates,
                                 use_boxcar_kadane,
                                 score_mode,
                                 std::nullopt,
                                 Impl::EtaScheduleOrigin::kDefaultAuto)),
      m_ep_impl(std::make_unique<EPImpl>(prune_poly_order,
                                         p_orb_min,
                                         m_c_max,
                                         m_p_min,
                                         propagator_significance,
                                         validation_significance,
                                         use_conservative_tile,
                                         get_nparams(),
                                         target_snr,
                                         overflow_keep_fraction)) {}

void FFASearchConfig::use_ep_eta_default() {
    // Reject a non-empty schedule explicitly set on an FFASearchConfig before
    // wrapping it in EP (use EPSearchConfig::with_ffa_eta_schedule instead).
    // An explicit empty schedule (e.g. from TOML eta_ladder = false) stays
    // uniform; an implicit schedule uses the FFA default at nsegments == 1 and
    // kEPEtaLadder once segmented for EP (nsegments > 1).
    switch (m_impl->eta_schedule_origin()) {
    case Impl::EtaScheduleOrigin::kExplicitFFA:
        if (!m_impl->get_eta_schedule().empty()) {
            throw std::invalid_argument(
                "eta_schedule is supported for FFA searches only, not EP");
        }
        *this = m_impl->with_eta_origin(Impl::EtaScheduleOrigin::kExplicitEP);
        return;
    case Impl::EtaScheduleOrigin::kDefaultFFA:
        *this = m_impl->with_eta_origin(Impl::EtaScheduleOrigin::kDefaultAuto);
        return;
    case Impl::EtaScheduleOrigin::kDefaultAuto:
    case Impl::EtaScheduleOrigin::kExplicitEP:
        return;
    }
}

EPSearchConfig::EPSearchConfig(FFASearchConfig ffa_cfg,
                               SizeType prune_poly_order,
                               double p_orb_min,
                               double m_c_max,
                               double m_p_min,
                               double propagator_significance,
                               double validation_significance,
                               bool use_conservative_tile,
                               std::optional<double> target_snr,
                               double overflow_keep_fraction)
    : FFASearchConfig(std::move(ffa_cfg)),
      m_ep_impl(std::make_unique<EPImpl>(prune_poly_order,
                                         p_orb_min,
                                         m_c_max,
                                         m_p_min,
                                         propagator_significance,
                                         validation_significance,
                                         use_conservative_tile,
                                         get_nparams(),
                                         target_snr,
                                         overflow_keep_fraction)) {
    use_ep_eta_default();
}

EPSearchConfig::EPSearchConfig(FFASearchConfig ffa_cfg, const EPImpl& ep_impl)
    : FFASearchConfig(std::move(ffa_cfg)),
      m_ep_impl(std::make_unique<EPImpl>(ep_impl.m_prune_poly_order,
                                         ep_impl.m_p_orb_min,
                                         ep_impl.m_m_c_max,
                                         ep_impl.m_m_p_min,
                                         ep_impl.m_propagator_significance,
                                         ep_impl.m_validation_significance,
                                         ep_impl.m_use_conservative_tile,
                                         get_nparams(),
                                         ep_impl.m_target_snr_override,
                                         ep_impl.m_overflow_keep_fraction)) {
    m_ep_impl->m_p_orb_max            = ep_impl.m_p_orb_max;
    m_ep_impl->m_tree_capacity_factor = ep_impl.m_tree_capacity_factor;
    m_ep_impl->m_late_archive_top_k   = ep_impl.m_late_archive_top_k;
    m_ep_impl->m_wlse_tau_scale       = ep_impl.m_wlse_tau_scale;
    m_ep_impl->m_wlse_priors          = ep_impl.m_wlse_priors;
}

EPSearchConfig::~EPSearchConfig()                                    = default;
EPSearchConfig::EPSearchConfig(EPSearchConfig&&) noexcept            = default;
EPSearchConfig& EPSearchConfig::operator=(EPSearchConfig&&) noexcept = default;
EPSearchConfig::EPSearchConfig(const EPSearchConfig& other)
    : FFASearchConfig(other),
      m_ep_impl(std::make_unique<EPImpl>(*other.m_ep_impl)) {}

EPSearchConfig& EPSearchConfig::operator=(const EPSearchConfig& other) {
    if (this != &other) {
        FFASearchConfig::operator=(other);
        m_ep_impl = std::make_unique<EPImpl>(*other.m_ep_impl);
    }
    return *this;
}

SizeType EPSearchConfig::get_prune_poly_order() const noexcept {
    return m_ep_impl->m_prune_poly_order;
}
double EPSearchConfig::get_target_snr() const noexcept {
    return m_ep_impl->m_target_snr;
}
double EPSearchConfig::get_p_orb_min() const noexcept {
    return m_ep_impl->m_p_orb_min;
}
std::optional<double> EPSearchConfig::get_p_orb_max() const noexcept {
    return m_ep_impl->m_p_orb_max;
}
double EPSearchConfig::get_m_c_max() const noexcept {
    return m_ep_impl->m_m_c_max;
}
double EPSearchConfig::get_m_p_min() const noexcept {
    return m_ep_impl->m_m_p_min;
}
double EPSearchConfig::get_propagator_significance() const noexcept {
    return m_ep_impl->m_propagator_significance;
}
double EPSearchConfig::get_validation_significance() const noexcept {
    return m_ep_impl->m_validation_significance;
}
bool EPSearchConfig::get_use_conservative_tile() const noexcept {
    return m_ep_impl->m_use_conservative_tile;
}
double EPSearchConfig::get_x_mass_const() const noexcept {
    return m_ep_impl->get_x_mass_const();
}
double EPSearchConfig::get_overflow_keep_fraction() const noexcept {
    return m_ep_impl->m_overflow_keep_fraction;
}
double EPSearchConfig::get_tree_capacity_factor() const noexcept {
    return m_ep_impl->m_tree_capacity_factor;
}
SizeType EPSearchConfig::get_late_archive_top_k() const noexcept {
    return m_ep_impl->m_late_archive_top_k;
}
double EPSearchConfig::get_wlse_tau_scale() const noexcept {
    return m_ep_impl->m_wlse_tau_scale;
}
std::span<const float> EPSearchConfig::get_wlse_priors() const noexcept {
    return m_ep_impl->m_wlse_priors;
}

EPSearchConfig EPSearchConfig::get_updated_ep_config(
    SizeType nbins,
    double eta,
    std::span<const ParamLimit> param_limits) const {
    return {get_updated_config(nbins, eta, param_limits), *m_ep_impl};
}

EPSearchConfig EPSearchConfig::get_updated_ep_config(SizeType nbins,
                                                     double eta,
                                                     double f_min,
                                                     double f_max) const {
    return {get_updated_config(nbins, eta, f_min, f_max), *m_ep_impl};
}

EPSearchConfig
EPSearchConfig::with_ep_default_nsegments(SizeType target_n_segs) const {
    return {m_impl->with_ep_default_nsegments(target_n_segs), *m_ep_impl};
}

EPSearchConfig
EPSearchConfig::with_ffa_eta_schedule(std::vector<double> ratios) const {
    return {m_impl->with_ep_eta_schedule(std::move(ratios)), *m_ep_impl};
}

EPSearchConfig
EPSearchConfig::with_p_orb_max(std::optional<double> p_orb_max) const {
    if (p_orb_max.has_value()) {
        if (get_nparams() != 5) {
            throw std::invalid_argument(fmt::format(
                "p_orb_max applies only to a circular-orbit (five-parameter) "
                "search, not to one with {} parameters",
                get_nparams()));
        }
        if (!utils::is_finite(*p_orb_max) ||
            !(*p_orb_max > m_ep_impl->m_p_orb_min)) {
            throw std::invalid_argument(fmt::format(
                "p_orb_max ({} s) must be finite and above p_orb_min ({} s)",
                *p_orb_max, m_ep_impl->m_p_orb_min));
        }
    }
    auto out                   = *this;
    out.m_ep_impl->m_p_orb_max = p_orb_max;
    return out;
}

EPSearchConfig EPSearchConfig::with_tree_capacity_factor(double factor) const {
    if (!utils::is_finite(factor) || factor < 1.0) {
        throw std::invalid_argument(fmt::format(
            "tree_capacity_factor must be finite and at least 1 (got {})",
            factor));
    }
    auto out                              = *this;
    out.m_ep_impl->m_tree_capacity_factor = factor;
    return out;
}

EPSearchConfig EPSearchConfig::with_late_archive_top_k(SizeType top_k) const {
    auto out                            = *this;
    out.m_ep_impl->m_late_archive_top_k = top_k;
    return out;
}

EPSearchConfig
EPSearchConfig::with_ep_score_mode(detection::ScoreMode mode) const {
    detection::detail::validate_wlse_mode_compat(
        mode, m_ep_impl->m_wlse_tau_scale, m_ep_impl->m_wlse_priors);
    return {FFASearchConfig::with_score_mode(mode), *m_ep_impl};
}

EPSearchConfig EPSearchConfig::with_wlse_tau_scale(double scale) const {
    detection::detail::validate_wlse_mode_compat(get_score_mode(), scale,
                                                 m_ep_impl->m_wlse_priors);
    auto out                        = *this;
    out.m_ep_impl->m_wlse_tau_scale = scale;
    return out;
}

EPSearchConfig
EPSearchConfig::with_wlse_priors(std::vector<float> priors) const {
    detection::detail::validate_wlse_mode_compat(
        get_score_mode(), m_ep_impl->m_wlse_tau_scale, priors);
    auto out                     = *this;
    out.m_ep_impl->m_wlse_priors = std::move(priors);
    return out;
}

EPSearchConfig EPSearchConfig::from_toml(const std::filesystem::path& path,
                                         std::optional<SizeType> nsamps,
                                         std::optional<double> tsamp) {
    const auto toml_cfg = EPTomlConfig::load(path);
    return toml_cfg.to_ep_search_config(nsamps, tsamp);
}

EPSearchConfig EPSearchConfig::from_toml_string(std::string_view toml_content,
                                                std::optional<SizeType> nsamps,
                                                std::optional<double> tsamp) {
    const auto toml_cfg = EPTomlConfig::from_string(toml_content);
    return toml_cfg.to_ep_search_config(nsamps, tsamp);
}

void EPSearchConfig::write_default_toml(const std::filesystem::path& path) {
    EPTomlConfig::write_default(path);
}

std::string_view EPSearchConfig::default_toml_string() {
    return EPTomlConfig::default_toml_string();
}

// ==============================================================================
// EPTomlConfig Implementation
// ==============================================================================

namespace {

/// Range checks that the types cannot express. Used on parse and before a
/// config is turned into a search config.
void validate_ep_config(const EPTomlConfig& cfg) {
    if (cfg.nbins_max > detail::kEPMaxNbins ||
        cfg.nbins > detail::kEPMaxNbins) {
        throw std::invalid_argument(fmt::format(
            "EP nbins and nbins_max must be <= {}", detail::kEPMaxNbins));
    }
    if (cfg.target_snr &&
        (!utils::is_finite(*cfg.target_snr) || *cfg.target_snr <= 0.0)) {
        throw std::invalid_argument(
            "ep.target_snr must be finite and positive");
    }
    if (cfg.poly_basis != "taylor" && cfg.poly_basis != "chebyshev") {
        throw std::invalid_argument(fmt::format(
            "ep.poly_basis must be 'taylor' or 'chebyshev' (got '{}')",
            cfg.poly_basis));
    }
    if (!utils::is_finite(cfg.min_pd) || cfg.min_pd <= 0.0F ||
        cfg.min_pd > 1.0F) {
        throw std::invalid_argument(
            fmt::format("ep.min_pd must be in (0, 1] (got {})", cfg.min_pd));
    }
    // The threshold scheme needs a pulse narrower than the period.
    if (!utils::is_finite(cfg.ref_ducy) || cfg.ref_ducy <= 0.0F ||
        cfg.ref_ducy >= 1.0F) {
        throw std::invalid_argument(fmt::format(
            "ep.ref_ducy must be in (0, 1) (got {})", cfg.ref_ducy));
    }
    if (cfg.prune_poly_order < 1) {
        throw std::invalid_argument(fmt::format(
            "ep.prune_poly_order must be >= 1 (got {})", cfg.prune_poly_order));
    }
    if (cfg.nsegments.has_value() &&
        (*cfg.nsegments < 2 || !std::has_single_bit(*cfg.nsegments))) {
        throw std::invalid_argument(fmt::format(
            "ep.nsegments must be a power of 2 >= 2 (got {})", *cfg.nsegments));
    }
    if (cfg.n_runs.has_value() && *cfg.n_runs < 1) {
        throw std::invalid_argument("ep.n_runs must be >= 1");
    }
    if (cfg.ref_segs.has_value()) {
        if (cfg.ref_segs->empty()) {
            throw std::invalid_argument(
                "ep.ref_segs must not be empty (omit it to prune every run)");
        }
        auto segs = *cfg.ref_segs;
        std::ranges::sort(segs);
        if (std::ranges::adjacent_find(segs) != segs.end()) {
            throw std::invalid_argument("ep.ref_segs must not repeat a run");
        }
    }
    require_positive(cfg.p_orb_min, "ep.p_orb_min");
    if (cfg.p_orb_max.has_value()) {
        require_positive(*cfg.p_orb_max, "ep.p_orb_max");
    }
    require_positive(cfg.m_c_max, "ep.m_c_max");
    require_positive(cfg.m_p_min, "ep.m_p_min");
    require_positive(cfg.propagator_significance, "ep.propagator_significance");
    require_positive(cfg.validation_significance, "ep.validation_significance");
    if (!utils::is_finite(cfg.overflow_keep_fraction) ||
        cfg.overflow_keep_fraction <= 0.0 || cfg.overflow_keep_fraction > 1.0) {
        throw std::invalid_argument(
            fmt::format("ep.overflow_keep_fraction must be in (0, 1] (got {})",
                        cfg.overflow_keep_fraction));
    }
    if (!utils::is_finite(cfg.tree_capacity_factor) ||
        cfg.tree_capacity_factor < 1.0) {
        throw std::invalid_argument(fmt::format(
            "ep.tree_capacity_factor must be finite and at least 1 (got {})",
            cfg.tree_capacity_factor));
    }
    if (cfg.rfi.has_value()) {
        cfg.rfi->validate();
    }
}

} // namespace

std::string_view EPTomlConfig::default_toml_string() {
    return R"(# ==============================================================================
# Loki EP Pulsar Search Configuration (Extreme Pruning)
# ==============================================================================
# Every [input], [preprocessing], [search], [performance] and [output] key of
# the FFA file has the same meaning here. This file adds the [ep] table and
# output.plan_cache.

[input]
# Path to input timeseries (.tim or .dat format), read by `search ep`
timeseries = "input.tim"

# Sample count and sample interval, for `search ep --plan-only` without a
# timeseries. Otherwise the header of the timeseries gives them.
nsamps = 2097152
tsamp = 0.0000640

# Observation metadata stored with the candidates; each overrides the
# timeseries header (or --dm, --start-mjd, --barycentric on the command line).
# dm = 0.0              # dispersion measure, pc cm^-3
# start_mjd = 60000.0   # MJD of the first sample
# barycentric = false   # true: barycentric, false: topocentric sample times

[preprocessing]
# Build the folding inputs from the raw timeseries (see docs/preprocessing.md)
preprocess = true

# "robust": local baseline and variance, RFI masking, inverse-variance weights.
# "zscore": legacy running-median detrend + global z-score (unit weights).
method = "robust"

# Robust: noise gain model, "additive" (g = 1) or "multiplicative" (g = baseline)
gain_model = "additive"

# Running-median baseline window in seconds. The effective window is at least
# min_window_periods / f_min, so slow pulsars are not subtracted (0 disables).
filter_window = 1.0
min_window_periods = 10.0

# Robust: local variance window in seconds (0 = the effective baseline window)
variance_window = 0.0

# Robust: statistics blocks per baseline window
window_blocks = 101

# Zscore: approximate long running-median windows by block averaging. Set false
# for the exact sliding median. fast_median_min_points is the short-series width.
fast_median = true
fast_median_min_points = 101

# Robust: rounds of (statistics -> bad-block flags)
n_iter = 2

# Robust: bad-block time scales in seconds ([] disables block masking), the
# robust z-score threshold for a block mean or variance, and the minimum valid
# fraction of a block
block_scales = [0.016, 0.065, 0.26, 1.05]
block_sigma = 6.0
min_good_fraction = 0.3

# Robust: zero samples beyond this many local sigmas (0 disables)
clip_sigma = 6.0

# Robust: whiten power-law red noise, "off" or "power_law" (additive gain
# only; see docs/preprocessing.md)
red_noise = "off"

# Robust: zap periodic RFI in the whitened power spectrum. Off by default:
# a bright pulsar's harmonics can exceed the threshold.
zap_periodic = false
zap_sigma = 8.0
zap_whiten_bins = 1001
# Robust: how zapped bins are replaced. "noise": complex Gaussian noise of
# the local mean power (birdie windows excluded from that mean), drawn from
# a seed hashed from the input (or zap_seed); "phase_kept": bins above the
# local mean keep their phase at the mean power (a residual may remain);
# "zero": set to zero.
zap_mode = "noise"
# zap_seed = 12345

# Robust: known RFI lines, always zapped, as [[freq_hz, width_hz], ...] or
# [[freq_hz, width_hz, n_harmonics, width_grows], ...] (n_harmonics = 0 zaps
# all harmonics to Nyquist). Candidates at a ratio p/q (p, q <= 4) of a window
# are flagged in_zap_window.
birdies = []
# Optional whitespace-separated birdies file (peasoup / PRESTO .birds / .zaplist),
# merged with inline birdies above. A relative path is relative to this file.
# birdies_file = "birdies.txt"

[search]
# Search frequency range in Hz (Period P = 1 / f)
f_min = 0.5
f_max = 100.0

# Line-of-sight acceleration limits in m/s^2: set a physical search range.
# Frequency-only EP is unsupported; use the FFA pipeline for that search.
# Edit these zero placeholders before executing this template.
acc_min = 0.0
acc_max = 0.0

# Optional line-of-sight jerk limits in m/s^3 (omit or set equal to 0 for no jerk search)
jerk_min = 0.0
jerk_max = 0.0

# Number of profile bins at shortest search period (must be >= 2)
nbins = 64

# Tolerance in bins of phase drift from the segment centre (typically 1.0)
eta = 1.0

# Finer FFA levels below the EP segment top in Fourier searches (eta / 2 at the
# bottom; top segment level and pruning keep nominal eta). Set to false for a
# uniform eta on every FFA level.
eta_ladder = true

# Maximum pulse duty cycle (FWTM in phase) for boxcar template width trials
ducy_max = 0.2

# Boxcar width trial geometric scale factor (typically 1.2 - 1.5)
wtsp = 1.5

# Minimum candidate SNR written to final HDF5; diagnostic-only EP output keeps all leaves
snr_min = 7.0

# Folding domain: true for Fourier-domain FFA (recommended), false for Time-domain FFA
use_fourier = true

# Peak detection must be the multi-width boxcar; Kadane is not supported
use_boxcar_kadane = false

# Scoring statistic: "boxcar_glrt" (default), "double_boxcar_glrt",
# "boxcar_wlse_oup4", or "boxcar_wlse_ush6"
score_mode = "boxcar_glrt"

[ep]
# Entropic information limit for EP multipass/pipeline threshold design only.
# Omit to use the search default (from the parameter count):
# frequency/accel 8.5, jerk 9.2, snap 9.8, circular 10.0. Independent of search.snr_min.
# target_snr = 9.2

# Polynomial basis of the pruning: "taylor" or "chebyshev"
poly_basis = "taylor"

# Requested detection probability cutoff, in (0, 1].
# Shortfalls during selection or evaluation warn and are accepted temporarily.
min_pd = 0.1

# Reference duty cycle of the pruning, in (0, 1]
ref_ducy = 0.1

# Polynomial order of the pruning (>= 1)
prune_poly_order = 3

# Number of runs (reference segments) to prune. Set either n_runs or ref_segs,
# not both. If neither is set, loki search ep prunes 16 runs (fewer on a
# short series).
n_runs = 16

# Explicit reference segments, instead of n_runs (exclusive with n_runs)
# ref_segs = [0, 1]

# Number of segments the pruning starts from: the FFA stops when it has merged
# the brute-fold segments down to this many. A power of 2 (default 128).
# nsegments = 128

# Orbit and mass priors of the circular (crackle) pruning. A [search.orbit]
# table sets them instead.
# p_orb_min = 0.00001
# m_c_max = 10.0
# m_p_min = 1.4

# Circular (crackle) pruning only: the longest orbital period to keep, in
# seconds (default: no limit). Leaves whose cell holds only slower orbits are
# killed once their acceleration is significant. It saves work only for a
# limit within one or two observation lengths, where the snap is resolved
# (docs/performance.md). Leave headroom (e.g. 1.2-1.5 times the longest target
# period) for mildly eccentric orbits.
# p_orb_max = 3600.0

# Significance levels of the propagator and the validation
propagator_significance = 2.0
validation_significance = 5.0

# Use the conservative tile of the Fourier search
use_conservative_tile = false

# When a batch overflows the world tree, keep at most this fraction of the
# stage's survivors and the batch, in (0, 1]. 0.5 keeps the upper half; a
# larger value keeps more of the best leaves but trims more often.
overflow_keep_fraction = 0.5

# Factor, at least 1, on the forecast population the world tree is sized for.
# 1 sizes it for the noise forecast and its margin; a larger factor leaves room
# for RFI or a bright source, and the planner narrows the chunks to keep the
# memory limit (docs/memory.md, "Ring capacity").
tree_capacity_factor = 1.0

# Per-level top-K leaves archived from level nsegments / 2 onward and extended
# greedily (best child per parent, no threshold pruning) at the end of each
# run. Set to 0 to disable completely.
late_archive_top_k = 64

# RFI control of the pruning (impulsive_veto: CPU only). Omit the table for
# none.
# pulsar_mask: frequency windows [f_lo, f_hi] in Hz, masked at every
#   acceleration. n_harmonics also masks f*k and f/k for k in [2, n], for
#   the mask windows and for every harvest window. fractional_harmonics masks
#   every reduced p/q != 1 with p, q <= n_harmonics instead (3/2, 3/4, ...;
#   n_harmonics <= 32).
# harvest: record and remove leaves far above the pruning threshold (a bright
#   source or RFI line), and mask their neighbourhood for the rest of the run.
#   From level harvest_min_level on, a level's harvest threshold is
#   max(harvest_min_snr, pruning threshold + harvest_offset), computed for each
#   chunk from its own threshold scheme. The window is harvest_mask_ntiles
#   tiles wide plus the Doppler sweep. At most max_harvests records per run
#   (masking continues beyond); harvest_store_folds keeps their profiles.
# impulsive_veto: drop a leaf (S/N >= impulsive_min_snr, from level
#   impulsive_min_level on) whose last segment adds more than
#   impulsive_kappa times a coherent signal's share of the S/N squared.
# Options of a mechanism that is off are kept but unused.
# [ep.rfi]
# pulsar_mask = [[49.9, 50.1], [59.9, 60.1]]
# n_harmonics = 0
# fractional_harmonics = false
# harvest = false
# harvest_min_level = 10
# harvest_offset = 10.0
# harvest_min_snr = 40.0
# harvest_mask_ntiles = 4.0
# max_harvests = 4096
# harvest_store_folds = true
# impulsive_veto = false
# impulsive_kappa = 6.0
# impulsive_min_level = 6
# impulsive_min_snr = 8.0

# Alternative to acc_* and jerk_*: limits of physical circular orbits. The
# acceleration, jerk (snap, crackle) limits and a Doppler-widened frequency
# range are derived from them (f_min and f_max are then intrinsic spin
# frequencies). Exactly one of p_orb_min (seconds) and p_orb_min_tobs (in units
# of the observation length) is required. Coherent Taylor searches commonly
# use p_orb_min_tobs = 10 (accel), 5 (jerk) or 3 (snap).
# [search.orbit]
# order = "jerk"          # "accel" | "jerk" | "snap" | "crackle" (EP only)
# p_orb_min_tobs = 5.0
# p_orb_min = 100.0      # seconds, instead of p_orb_min_tobs
# m_c_max = 10.0          # companion mass, M_sun
# m_p_min = 1.4           # pulsar mass, M_sun

[performance]
# Number of CPU OpenMP threads (0 = all hardware threads)
nthreads = 4

# Maximum memory cap in GB: process RSS on CPU, device memory on CUDA
max_process_memory_gb = 8.0

# Host memory cap in GB of a CUDA search; unset = no cap. The search stops
# before it loads the series when its host-memory forecast is above it.
# Ignored on the CPU, where max_process_memory_gb caps host memory.
# max_host_memory_gb = 16.0

# Geometric growth factor of the period range from one search region to the
# next (2.0 = octaves). nbins and eta grow with it, so the phase tolerance
# (eta / nbins turns) is the same in every region.
region_growth_factor = 1.5

# Maximum number of EP fold bins for long-period bands (cannot exceed 1024)
nbins_max = 1024

# Minimum number of bins for lossy brute force initial stage
nbins_min_lossy_bf = 64

# Maximum candidate buffer capacity held in memory before streaming to disk
max_passing_candidates = 4194304

# Execution backend: "cpu", or "cuda" (requires a CUDA-enabled Loki build)
backend = "cpu"

# GPU device ordinal, used when backend = "cuda"
device = 0

# Minimum brute-force fold segment in samples (default: chosen by the
# planner). The series is split into 2^L segments of equal length
# ceil(nsamps / 2^L) >= bseg_brute, zero-filling fewer than 2^L samples.
# bseg_brute = 1024

[candidates]
# Postprocess the merged final Taylor runs after all pruning has finished.
# Other polynomial bases/models currently retain diagnostic-only output.
# false writes the run diagnostics of earlier versions only.
enabled = true
cluster = true
grouping = "transitive" # or "anchored"
radius = 1.0
phase_radius = 0.05
retain_detections = true
flag_harmonics = false
remove_harmonics = false
# Harmonic ratios p/q with p, q <= harmonic_denominator_max (1:1 included)
harmonic_denominator_max = 16
harmonic_phase_distance = 1.0
harmonic_snr_distance = 3.0
# Parents of at least this S/N also take children within this fractional
# frequency of p/q times their own, with no track test (bright binaries, e.g.
# 3e-4); 0 disables. Each such parent covers ~2% of the frequencies.
harmonic_doppler_tolerance = 0.0
harmonic_doppler_min_snr = 20.0
# Per-run reduction of the final leaves, before grouping: keep the
# max_per_cell strongest leaves of each frequency cell of each run, then absorb
# leaves a stronger leaf of the run explains (dominance_kappa; 0 disables).
# max_per_cell = 0 keeps every leaf. Set exactly one cell width.
max_per_cell = 32
cell_bins = 64.0 # cell width in Fourier bins (1/tobs)
# cell_log_width = <cell width in ln(frequency)>
dominance_kappa = 1.5
max_candidates = 0
# Separate host candidate budget; reserved before CPU chunk planning.
memory_gb = 1.0
# temporary_directory = "/scratch/loki"

[output]
# Directory where the results file is saved
outdir = "./"

# Output filename prefix (results saved as <outdir>/<prefix>_ep_results.h5)
prefix = "loki"

# Plan cache (HDF5). `search ep --plan-only` writes <outdir>/<prefix>_ep_plan.h5
# when this is omitted. Searches also cache here by default.
# Disable automatic plan caching (explicit plan_cache paths still apply).
use_plan_cache = true
# plan_cache = "./loki_ep_plan.h5"
)";
}

void EPTomlConfig::write_default(const std::filesystem::path& path) {
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    std::ofstream file(path);
    if (!file.is_open()) {
        throw std::runtime_error(
            fmt::format("Could not open file for writing default config: '{}'",
                        path.string()));
    }
    file << default_toml_string();
}

std::string EPTomlConfig::to_toml_string() const {
    return toml_utils::to_toml_text(
        toml_utils::write_fields(ep_schema(), *this), kTableOrder);
}

EPTomlConfig EPTomlConfig::from_string(std::string_view toml_content) {
    const toml::table tbl = toml_utils::parse(toml_content);
    reject_nonfinite_floats(tbl, toml_content, "");
    toml_utils::check_document(ep_schema(), tbl, "Invalid EP TOML config",
                               removed_key_hint);
    EPTomlConfig cfg;
    toml_utils::read_fields(ep_schema(), tbl, cfg);
    check_ffa_fields(cfg);
    // [search.orbit] sets the orbit of the pruning too: one source.
    if (cfg.orbit.has_value()) {
        if (const auto* ep = tbl["ep"].as_table()) {
            for (const auto key : {"p_orb_min", "m_c_max", "m_p_min"}) {
                if (ep->contains(key)) {
                    throw std::invalid_argument(fmt::format(
                        "ep.{} is set by [search.orbit]: remove it", key));
                }
            }
        }
    }
    validate_ep_config(cfg);
    return cfg;
}

EPTomlConfig EPTomlConfig::load(const std::filesystem::path& path) {
    auto cfg = toml_utils::load_file(path, &EPTomlConfig::from_string);
    resolve_birdies_file(cfg, path);
    return cfg;
}

EPSearchConfig
EPTomlConfig::to_ep_search_config(std::optional<SizeType> override_nsamps,
                                  std::optional<double> override_tsamp) const {
    validate_ep_config(*this);
    // Checked here, not on parse: the command line may still set the backend.
    check_rfi_backend();
    // Checked here, not on parse: the command line may still set the runs.
    if (n_runs.has_value() && ref_segs.has_value()) {
        throw std::invalid_argument(
            "ep.n_runs and ep.ref_segs are exclusive: set one of them");
    }
    // With neither set, the CLI defaults to 16 runs (clamped to the
    // reference-segment pool); the library prunes every pool segment.
    // Switch to the EP default eta policy before segmenting so bseg_brute,
    // whole-segment truncation, and tobs reflect the EP FFA schedule.
    FFATomlConfig base_toml = *this;
    if (detection::is_wlse_score_mode(base_toml.score_mode)) {
        base_toml.score_mode = detection::ScoreMode::kBoxcarGlrt;
    }
    const EPSearchConfig base_ep =
        EPSearchConfig(
            base_toml.to_search_config(override_nsamps, override_tsamp))
            .with_ep_score_mode(score_mode);
    auto ffa = nsegments.has_value() ? base_ep.with_nsegments(*nsegments)
                                     : base_ep.with_ep_default_nsegments(
                                           EPSearchConfig::kDefaultEPSegments);
    if (ffa.get_nparams() < 2) {
        throw std::invalid_argument(
            "frequency-only EP is unsupported: set a search range in "
            "search.acc_min/acc_max (or --acc-min/--acc-max), or a "
            "[search.orbit] table; use 'loki search ffa' for a frequency-only "
            "search");
    }
    // The pruning needs at least two segments, each shorter than the series.
    if (ffa.get_nsegments() < 2 || ffa.get_bseg_ffa() >= ffa.get_nsamps()) {
        throw std::invalid_argument(fmt::format(
            "the EP pruning needs at least two segments shorter than the "
            "series (nsegments {}, segments of {} samples, nsamps {})",
            ffa.get_nsegments(), ffa.get_bseg_ffa(), ffa.get_nsamps()));
    }
    // The pruning checks its leaves against the orbit of [search.orbit].
    double orbit_p_min = p_orb_min;
    double orbit_m_c   = m_c_max;
    double orbit_m_p   = m_p_min;
    if (orbit.has_value()) {
        orbit_p_min = orbit->p_orb_min.value_or(
            orbit->p_orb_min_tobs.value_or(0.0) * ffa.get_tobs());
        orbit_m_c = orbit->m_c_max;
        orbit_m_p = orbit->m_p_min;
    }
    return EPSearchConfig(std::move(ffa), prune_poly_order, orbit_p_min,
                          orbit_m_c, orbit_m_p, propagator_significance,
                          validation_significance, use_conservative_tile,
                          target_snr, overflow_keep_fraction)
        .with_p_orb_max(p_orb_max)
        .with_tree_capacity_factor(tree_capacity_factor)
        .with_late_archive_top_k(late_archive_top_k);
}

void EPRFIOptions::validate() const {
    for (const auto& [f_lo, f_hi] : pulsar_mask) {
        if (!utils::is_finite(f_lo) || !utils::is_finite(f_hi) || f_lo <= 0.0 ||
            f_hi < f_lo) {
            throw std::invalid_argument(fmt::format(
                "ep.rfi.pulsar_mask windows need 0 < f_lo <= f_hi (got [{}, "
                "{}])",
                f_lo, f_hi));
        }
    }
    if (n_harmonics > 1024) {
        throw std::invalid_argument("ep.rfi.n_harmonics must be at most 1024");
    }
    if (fractional_harmonics &&
        n_harmonics > algorithms::kMaxFractionalHarmonics) {
        throw std::invalid_argument(
            "ep.rfi.fractional_harmonics needs n_harmonics <= 32");
    }
    if (harvest_min_level < 1) {
        throw std::invalid_argument("ep.rfi.harvest_min_level must be >= 1");
    }
    if (!utils::is_finite(harvest_offset)) {
        throw std::invalid_argument("ep.rfi.harvest_offset must be finite");
    }
    if (!utils::is_finite(harvest_min_snr) || harvest_min_snr <= 0.0F) {
        throw std::invalid_argument("ep.rfi.harvest_min_snr must be positive");
    }
    if (!utils::is_finite(harvest_mask_ntiles) || harvest_mask_ntiles <= 0.0) {
        throw std::invalid_argument(
            "ep.rfi.harvest_mask_ntiles must be positive");
    }
    if (max_harvests < 1) {
        throw std::invalid_argument("ep.rfi.max_harvests must be >= 1");
    }
    if (!utils::is_finite(impulsive_kappa) || impulsive_kappa <= 0.0) {
        throw std::invalid_argument("ep.rfi.impulsive_kappa must be positive");
    }
    if (impulsive_min_level < 1) {
        throw std::invalid_argument("ep.rfi.impulsive_min_level must be >= 1");
    }
    if (!utils::is_finite(impulsive_min_snr)) {
        throw std::invalid_argument("ep.rfi.impulsive_min_snr must be finite");
    }
}

algorithms::PruneRFIConfig EPRFIOptions::to_prune_rfi_config() const {
    algorithms::PruneRFIConfig rfi;
    rfi.pulsar_mask.reserve(pulsar_mask.size());
    for (const auto& [f_lo, f_hi] : pulsar_mask) {
        rfi.pulsar_mask.push_back(
            algorithms::ParamWindow{.f_lo = f_lo, .f_hi = f_hi});
    }
    rfi.n_harmonics          = n_harmonics;
    rfi.fractional_harmonics = fractional_harmonics;
    if (harvest) {
        rfi.harvest_defaults = algorithms::HarvestDefaults{
            .min_level = harvest_min_level,
            .offset    = harvest_offset,
            .min_snr   = harvest_min_snr,
        };
    }
    rfi.harvest_mask_ntiles = harvest_mask_ntiles;
    rfi.max_harvests        = max_harvests;
    rfi.harvest_store_folds = harvest_store_folds;
    rfi.impulsive_veto      = impulsive_veto;
    rfi.impulsive_kappa     = impulsive_kappa;
    rfi.impulsive_min_level = impulsive_min_level;
    rfi.impulsive_min_snr   = impulsive_min_snr;
    return rfi;
}

algorithms::PruneRFIConfig EPTomlConfig::prune_rfi_config() const {
    return rfi.has_value() ? rfi->to_prune_rfi_config()
                           : algorithms::PruneRFIConfig{};
}

void EPTomlConfig::check_rfi_backend() const {
    if (rfi.has_value() && rfi->is_active() && rfi->impulsive_veto &&
        backend != Backend::kCPU) {
        throw std::invalid_argument(
            fmt::format("[ep.rfi] impulsive_veto runs on the CPU only, but "
                        "performance.backend = \"{}\": use backend = \"cpu\" "
                        "(--backend cpu), or set impulsive_veto = false",
                        to_string(backend)));
    }
}

} // namespace loki::search
