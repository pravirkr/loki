#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <highfive/highfive.hpp>

#include "loki/algorithms/ep_regions.hpp"
#include "loki/algorithms/ffa.hpp"
#include "loki/algorithms/prune.hpp"
#include "loki/algorithms/regions.hpp"
#include "loki/common/backend.hpp"
#include "loki/common/types.hpp"
#include "loki/detection/score.hpp"
#include "loki/detection/thresholds.hpp"
#include "loki/pipelines/ep_freq_sweep.hpp"
#include "loki/pipelines/ffa_freq_sweep.hpp"
#include "loki/search/configs.hpp"

#include "lib/cpu/boxcar_kernels.hpp"
#include "lib/detail/utils.hpp"
#include "lib/detection/canonical_widths.hpp"
#include "lib/detection/scheme.hpp"

using Catch::Matchers::WithinAbs;

namespace loki {
namespace {

using detection::DescentOptions;
using detection::DynamicThresholdScheme;
using detection::ScoreMode;
using detection::detail::BoxcarScorer3D;
using detection::detail::compute_wlse_priors;
using detection::detail::DtsWlseScorer;
using detection::detail::wlse_stage_tau;
using detection::detail::WlseAccumulator;

// Reference FP64 WLSE prior computation.
std::pair<std::vector<double>, std::vector<double>>
reference_wlse_priors_f64(SizeType nbins, const std::vector<SizeType>& widths) {
    const SizeType k = widths.size();
    if (k == 1) {
        return {{1.0}, {1.0}};
    }
    const auto n   = static_cast<double>(nbins);
    const auto rho = [n](SizeType wa, SizeType wb) {
        const auto lo = static_cast<double>(std::min(wa, wb));
        const auto hi = static_cast<double>(std::max(wa, wb));
        return std::sqrt((lo * (n - hi)) / (hi * (n - lo)));
    };
    std::vector<double> r(k - 1);
    for (SizeType i = 0; i + 1 < k; ++i) {
        r[i] = std::pow(rho(widths[i], widths[i + 1]), 4.0);
    }
    std::vector<double> u_o4(k);
    u_o4[0]     = 1.0 / (1.0 + r[0]);
    u_o4[k - 1] = 1.0 / (1.0 + r[k - 2]);
    for (SizeType i = 1; i + 1 < k; ++i) {
        u_o4[i] = (1.0 / (1.0 + r[i - 1])) + (1.0 / (1.0 + r[i])) - 1.0;
    }
    const double sum_o4 = std::accumulate(u_o4.begin(), u_o4.end(), 0.0);
    for (double& x : u_o4) {
        x /= sum_o4;
    }

    std::vector<double> u_u6(k);
    for (SizeType i = 0; i < k; ++i) {
        double row = 0.0;
        for (SizeType j = 0; j < k; ++j) {
            row += std::pow(rho(widths[i], widths[j]), 6.0);
        }
        u_u6[i] = 1.0 / row;
    }
    const double sum_u6 = std::accumulate(u_u6.begin(), u_u6.end(), 0.0);
    for (double& x : u_u6) {
        x /= sum_u6;
    }
    return {u_o4, u_u6};
}

double reference_wlse_reduce_f64(const std::vector<double>& m_w,
                                 const std::vector<float>& priors,
                                 double tau) {
    if (m_w.size() == 1) {
        return m_w[0];
    }
    const double m_max = *std::ranges::max_element(m_w);
    double acc         = 0.0;
    for (SizeType i = 0; i < m_w.size(); ++i) {
        acc +=
            static_cast<double>(priors[i]) * std::exp(tau * (m_w[i] - m_max));
    }
    return m_max + (std::log(acc) / tau);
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

search::PulsarSearchConfig make_ep_cfg(ScoreMode mode,
                                       double tau_scale          = 1.0,
                                       std::vector<float> priors = {},
                                       bool use_fourier          = false,
                                       SizeType nsegments        = 8,
                                       double ducy_max           = 0.2) {
    const std::vector<ParamLimit> limits = {{-10.0, 10.0}, {140.0, 142.0}};
    auto cfg                             = search::PulsarSearchConfig(
        /*nsamps=*/32768, /*tsamp=*/64e-6, /*nbins=*/32, /*eta=*/1.0, limits,
        /*ducy_max=*/ducy_max, /*wtsp=*/1.5, /*use_fourier=*/use_fourier,
        /*nthreads=*/1, /*max_process_memory_gb=*/4.0,
        /*region_growth_factor=*/2.0, /*nbins_max=*/1024,
        /*nbins_min_lossy_bf=*/64, /*bseg_brute=*/512,
        /*nsegments=*/nsegments, /*snr_min=*/5.0,
        /*max_passing_candidates=*/100000, /*prune_poly_order=*/2,
        /*p_orb_min=*/1e-5, /*m_c_max=*/10.0, /*m_p_min=*/1.4,
        /*propagator_significance=*/2.0, /*validation_significance=*/5.0,
        /*use_conservative_tile=*/false, /*use_boxcar_kadane=*/false,
        /*target_snr=*/std::nullopt, /*overflow_keep_fraction=*/0.5, mode);
    if (detection::is_wlse_score_mode(mode)) {
        cfg = cfg.with_wlse_tau_scale(tau_scale);
        if (!priors.empty()) {
            cfg = cfg.with_wlse_priors(std::move(priors));
        }
    }
    return cfg;
}

TEST_CASE("WLSE priors match the closed forms in FP64", "[score][wlse]") {
    // Stored oup4 priors at 64 bins.
    {
        const auto ws = detection::generate_box_width_trials(64, 0.3, 1.5);
        REQUIRE(ws == std::vector<SizeType>{1, 2, 3, 4, 5, 7, 9, 12, 16, 19});
        const std::array<double, 10> golden_o64 = {
            0.19692123,  0.12334317, 0.08482093, 0.06489401, 0.072191425,
            0.077566795, 0.07463287, 0.08351174, 0.07143354, 0.15068428};
        const auto pi = compute_wlse_priors(64, ws, ScoreMode::kBoxcarWlseOup4);
        REQUIRE(pi.size() == golden_o64.size());
        double sum = 0.0;
        for (SizeType i = 0; i < pi.size(); ++i) {
            CHECK_THAT(static_cast<double>(pi[i]),
                       WithinAbs(golden_o64[i], 1e-6));
            sum += static_cast<double>(pi[i]);
        }
        CHECK_THAT(sum, WithinAbs(1.0, 1e-6));
    }

    // Four width banks against FP64.
    const std::array<std::tuple<SizeType, double, double>, 4> cases = {{
        {64, 0.3, 1.5},
        {256, 0.3, 1.5},
        {64, 0.8, 1.5},
        {256, 0.3, 1.2},
    }};
    for (const auto& [nb, dmax, wtsp] : cases) {
        const auto ws = detection::generate_box_width_trials(nb, dmax, wtsp);
        const auto [ref_o4, ref_u6] = reference_wlse_priors_f64(nb, ws);
        const auto pi_o4 =
            compute_wlse_priors(nb, ws, ScoreMode::kBoxcarWlseOup4);
        const auto pi_u6 =
            compute_wlse_priors(nb, ws, ScoreMode::kBoxcarWlseUsh6);
        REQUIRE(pi_o4.size() == ws.size());
        REQUIRE(pi_u6.size() == ws.size());
        for (SizeType i = 0; i < ws.size(); ++i) {
            CHECK_THAT(static_cast<double>(pi_o4[i]),
                       WithinAbs(ref_o4[i], 1e-6));
            CHECK_THAT(static_cast<double>(pi_u6[i]),
                       WithinAbs(ref_u6[i], 1e-6));
        }

        // Unsorted widths yield the exact permuted priors.
        std::vector<SizeType> rev_ws(ws.rbegin(), ws.rend());
        const auto rev_o4 =
            compute_wlse_priors(nb, rev_ws, ScoreMode::kBoxcarWlseOup4);
        for (SizeType i = 0; i < ws.size(); ++i) {
            CHECK(rev_o4[i] == pi_o4[ws.size() - 1 - i]);
        }
    }

    // K = 1 -> exact {1.0F}.
    {
        const std::vector<SizeType> w1{1};
        const auto p_o4 =
            compute_wlse_priors(64, w1, ScoreMode::kBoxcarWlseOup4);
        const auto p_u6 =
            compute_wlse_priors(64, w1, ScoreMode::kBoxcarWlseUsh6);
        REQUIRE(p_o4 == std::vector<float>{1.0F});
        REQUIRE(p_u6 == std::vector<float>{1.0F});
    }

    // Custom weights are normalized.
    {
        const auto ws = detection::generate_box_width_trials(64, 0.3, 1.5);
        const std::vector<float> tuned_64 = {
            0.20722397F, 0.16279410F, 0.05134252F, 0.11784199F, 0.07282970F,
            0.03912630F, 0.06293716F, 0.09859448F, 0.06023920F, 0.12707058F};
        std::vector<float> scaled = tuned_64;
        for (float& x : scaled) {
            x *= 2.5F;
        }
        const auto pi =
            compute_wlse_priors(64, ws, ScoreMode::kBoxcarWlseOup4, scaled);
        double sum = 0.0;
        for (SizeType i = 0; i < pi.size(); ++i) {
            CHECK_THAT(static_cast<double>(pi[i]),
                       WithinAbs(static_cast<double>(tuned_64[i]), 1e-6));
            sum += static_cast<double>(pi[i]);
        }
        CHECK_THAT(sum, WithinAbs(1.0, 1e-6));
    }

    // Error handling: duplicates, non-positive, NaN, subnormal, wrong length.
    {
        const std::vector<SizeType> dup{1, 2, 2, 4};
        CHECK_THROWS_AS(
            compute_wlse_priors(64, dup, ScoreMode::kBoxcarWlseOup4),
            std::invalid_argument);
        const std::vector<SizeType> w3{1, 2, 4};
        const std::vector<float> bad_len{0.5F, 0.5F};
        const std::vector<float> has_zero{0.5F, 0.0F, 0.5F};
        const std::vector<float> has_neg{0.5F, -0.1F, 0.6F};
        const std::vector<float> has_nan{
            0.5F, std::numeric_limits<float>::quiet_NaN(), 0.5F};
        const std::vector<float> has_subnorm{1.0F, 1e-40F, 1.0F};
        CHECK_THROWS_AS(
            compute_wlse_priors(64, w3, ScoreMode::kBoxcarWlseOup4, bad_len),
            std::invalid_argument);
        CHECK_THROWS_AS(
            compute_wlse_priors(64, w3, ScoreMode::kBoxcarWlseOup4, has_zero),
            std::invalid_argument);
        CHECK_THROWS_AS(
            compute_wlse_priors(64, w3, ScoreMode::kBoxcarWlseOup4, has_neg),
            std::invalid_argument);
        CHECK_THROWS_AS(
            compute_wlse_priors(64, w3, ScoreMode::kBoxcarWlseOup4, has_nan),
            std::invalid_argument);
        CHECK_THROWS_AS(compute_wlse_priors(64, w3, ScoreMode::kBoxcarWlseOup4,
                                            has_subnorm),
                        std::invalid_argument);
    }
}

TEST_CASE("WLSE score of an impulse matches the stored values",
          "[score][wlse]") {
    constexpr SizeType kNb = 256;
    const auto ws    = detection::generate_box_width_trials(kNb, 0.3, 1.5);
    const auto pi_o4 = compute_wlse_priors(kNb, ws, ScoreMode::kBoxcarWlseOup4);
    const auto pi_u6 = compute_wlse_priors(kNb, ws, ScoreMode::kBoxcarWlseUsh6);
    const float tau  = wlse_stage_tau(10.0F, 10, 127, 1.0F);
    const float tau_cooled = wlse_stage_tau(10.0F, 10, 127, 0.78F);
    CHECK_THAT(static_cast<double>(tau_cooled),
               WithinAbs(0.78 * static_cast<double>(tau), 1e-5));
    // Floor at 0.5
    CHECK(wlse_stage_tau(0.1F, 0, 127, 1.0F) == 0.5F);

    // Direct WlseAccumulator check on impulse response z_unit / z_unit[0] * 4.0
    const auto z_unit = [](SizeType w) {
        const auto n  = static_cast<double>(kNb);
        const auto dw = static_cast<double>(w);
        return std::sqrt((n - dw) / (n * dw));
    };
    const double z0 = z_unit(ws[0]);
    WlseAccumulator acc_o4;
    WlseAccumulator acc_u6;
    for (SizeType i = 0; i < ws.size(); ++i) {
        const auto m_w = static_cast<float>(4.0 * (z_unit(ws[i]) / z0));
        acc_o4.update(m_w, pi_o4[i], tau);
        acc_u6.update(m_w, pi_u6[i], tau);
    }
    const auto res_o4 = acc_o4.finalize(tau, ws.size() <= 1);
    const auto res_u6 = acc_u6.finalize(tau, ws.size() <= 1);
    CHECK_THAT(static_cast<double>(res_u6.prune), WithinAbs(3.30868, 1e-4));
    CHECK_THAT(static_cast<double>(res_o4.prune), WithinAbs(3.38246, 1e-4));
    CHECK_THAT(static_cast<double>(res_o4.report), WithinAbs(4.0, 1e-5));

    // Same impulse through BoxcarScorer3D::score_wlse (v_i = 1, single spike).
    std::vector<float> fold(2 * kNb, 0.0F);
    fold[0] = static_cast<float>(4.0 / z0);
    std::fill(fold.begin() + static_cast<std::ptrdiff_t>(kNb), fold.end(),
              1.0F);
    BoxcarScorer3D scorer_o4(kNb, ws.data(), ws.size(),
                             ScoreMode::kBoxcarWlseOup4);
    BoxcarScorer3D scorer_u6(kNb, ws.data(), ws.size(),
                             ScoreMode::kBoxcarWlseUsh6);
    float s3_o4_prune  = 0.0F;
    float s3_o4_report = 0.0F;
    float s3_u6_prune  = 0.0F;
    scorer_o4.score_wlse(fold.data(), 1, tau, &s3_o4_prune, &s3_o4_report);
    scorer_u6.score_wlse(fold.data(), 1, tau, &s3_u6_prune);
    CHECK_THAT(static_cast<double>(s3_u6_prune), WithinAbs(3.30868, 1e-4));
    CHECK_THAT(static_cast<double>(s3_o4_prune), WithinAbs(3.38246, 1e-4));
    CHECK_THAT(static_cast<double>(s3_o4_report), WithinAbs(4.0, 1e-5));
}

TEST_CASE("BoxcarScorer3D and DtsWlseScorer match FP64 across edge cases",
          "[score][wlse]") {
    const SizeType nbins =
        GENERATE(SizeType{32}, SizeType{64}, SizeType{128}, SizeType{256});
    const double ducy_max = GENERATE(0.3, 0.8);
    const auto widths =
        detection::generate_box_width_trials(nbins, ducy_max, 1.5);
    const auto pi_o4 =
        compute_wlse_priors(nbins, widths, ScoreMode::kBoxcarWlseOup4);
    const float tau = wlse_stage_tau(10.0F, 5, 64, 0.78F);

    BoxcarScorer3D scorer_o4(nbins, widths.data(), widths.size(),
                             ScoreMode::kBoxcarWlseOup4);
    const DtsWlseScorer dts_o4(nbins, widths, pi_o4);
    std::vector<float> pc(nbins + dts_o4.max_k + 1);

    std::mt19937 rng(12345U + static_cast<uint32_t>(nbins));
    std::normal_distribution<float> ndist(0.0F, 1.0F);

    // Cases: 0 = noise, 1 = wide pulse, 2 = bright S/N=40 (overflow check),
    // 3 = zero-V masked (exact 0.0F), 4 = skewed V, 5 = flat zero profile.
    for (int c = 0; c < 6; ++c) {
        std::vector<float> fold(2 * nbins, 0.0F);
        float* e = fold.data();
        float* v = fold.data() + nbins;
        std::fill_n(v, nbins, 1.0F);
        if (c == 0) {
            for (SizeType i = 0; i < nbins; ++i) {
                e[i] = ndist(rng);
            }
        } else if (c == 1) {
            for (SizeType i = 0; i < nbins; ++i) {
                e[i] =
                    (i < (nbins * 3 / 4) ? 2.5F : 0.0F) + (0.2F * ndist(rng));
            }
        } else if (c == 2) {
            // Bright S/N ~ 40 pulse: must never overflow expf(tau * M_w).
            e[nbins / 3] = 45.0F;
        } else if (c == 3) {
            std::fill_n(v, nbins, 0.0F);
            for (SizeType i = 0; i < nbins; ++i) {
                e[i] = ndist(rng);
            }
        } else if (c == 4) {
            for (SizeType i = 0; i < nbins; ++i) {
                v[i] = (i < nbins / 2) ? 0.3F : 2.5F;
                e[i] = ndist(rng) * std::sqrt(v[i]);
            }
        }
        float res_prune  = 0.0F;
        float res_report = 0.0F;
        scorer_o4.score_wlse(fold.data(), 1, tau, &res_prune, &res_report);
        CHECK(utils::is_finite(res_prune));
        CHECK(utils::is_finite(res_report));
        if (c == 3 || c == 5) {
            CHECK(res_prune == 0.0F);
            CHECK(res_report == 0.0F);
            continue;
        }
        // Reported score must equal raw BoxcarScorer3D::score_max().
        float raw_max = 0.0F;
        scorer_o4.score_max(fold.data(), 1, &raw_max);
        CHECK_THAT(static_cast<double>(res_report),
                   WithinAbs(static_cast<double>(raw_max), 1e-5));

        // Compare against per-width FP64 LSE reference.
        std::vector<double> per_w_d(widths.size(), 0.0);
        scorer_o4.score(fold.data(), 1,
                        [&](SizeType /*p*/, SizeType iw, float s) {
                            per_w_d[iw] = static_cast<double>(s);
                        });
        const double ref_s = reference_wlse_reduce_f64(per_w_d, pi_o4, tau);
        CHECK_THAT(static_cast<double>(res_prune),
                   WithinAbs(ref_s, 1e-4 * std::max(1.0, std::abs(ref_s))));

        // Homoscedastic cases (v == 1.0) must match DtsWlseScorer.
        if (c != 4) {
            const float dts_s = dts_o4.score_one(
                std::span<const float>(e, nbins), 1.0F, tau, pc);
            CHECK_THAT(static_cast<double>(dts_s),
                       WithinAbs(ref_s, 1e-4 * std::max(1.0, std::abs(ref_s))));
        }
    }

    // K = 1 exact bypass: S_wlse == M_max for both BoxcarScorer3D &
    // DtsWlseScorer.
    {
        const std::vector<SizeType> w1{1};
        const std::vector<float> p1{1.0F};
        BoxcarScorer3D s1(nbins, w1.data(), w1.size(),
                          ScoreMode::kBoxcarWlseOup4);
        const DtsWlseScorer d1(nbins, w1, p1);
        std::vector<float> fold(2 * nbins, 1.0F);
        for (SizeType i = 0; i < nbins; ++i) {
            fold[i] = ndist(rng);
        }
        float r1_prune  = 0.0F;
        float r1_report = 0.0F;
        float raw1      = 0.0F;
        s1.score_wlse(fold.data(), 1, tau, &r1_prune, &r1_report);
        s1.score_max(fold.data(), 1, &raw1);
        const float dts1 = d1.score_one(
            std::span<const float>(fold.data(), nbins), 1.0F, tau, pc);
        CHECK(r1_prune == raw1);
        CHECK(r1_report == raw1);
        CHECK_THAT(static_cast<double>(dts1),
                   WithinAbs(static_cast<double>(raw1), 1e-5));
    }
}

TEST_CASE("WLSE guards reject FFA and non-WLSE parameter overrides",
          "[config][wlse]") {
    const std::vector<ParamLimit> limits = {{-10.0, 10.0}, {140.0, 142.0}};
    const auto cfg_glrt                  = make_ep_cfg(ScoreMode::kBoxcarGlrt);
    CHECK_THROWS_AS(cfg_glrt.with_wlse_tau_scale(0.78), std::invalid_argument);
    CHECK_THROWS_AS(cfg_glrt.with_wlse_priors({0.5F, 0.5F}),
                    std::invalid_argument);

    const auto cfg_wlse = make_ep_cfg(ScoreMode::kBoxcarWlseOup4, 0.78);
    CHECK(cfg_wlse.get_wlse_tau_scale() == 0.78);
    CHECK_THROWS_AS(cfg_wlse.with_ep_score_mode(ScoreMode::kBoxcarGlrt),
                    std::invalid_argument);

    // FFA TOML rejects WLSE, EP TOML accepts WLSE.
    search::FFATomlConfig ffa_toml;
    ffa_toml.nsamps     = 32768;
    ffa_toml.tsamp      = 64e-6;
    ffa_toml.f_min      = 140.0;
    ffa_toml.f_max      = 142.0;
    ffa_toml.nbins      = 32;
    ffa_toml.score_mode = ScoreMode::kBoxcarWlseOup4;
    CHECK_THROWS_AS(ffa_toml.to_search_config(), std::invalid_argument);

    search::EPTomlConfig ep_toml;
    ep_toml.nsamps          = 32768;
    ep_toml.tsamp           = 64e-6;
    ep_toml.f_min           = 140.0;
    ep_toml.f_max           = 142.0;
    ep_toml.acc_min         = -10.0;
    ep_toml.acc_max         = 10.0;
    ep_toml.nbins           = 32;
    ep_toml.nsegments       = 8;
    ep_toml.score_mode      = ScoreMode::kBoxcarWlseOup4;
    const auto ep_from_toml = ep_toml.to_ep_search_config();
    CHECK(ep_from_toml.get_score_mode() == ScoreMode::kBoxcarWlseOup4);

    // FFA planner, FFA pipeline, and single-stage snr_boxcar_3d_max reject
    // WLSE.
    const search::FFASearchConfig ffa_cfg(
        32768, 64e-6, 32, 1.0, limits, 0.2, 1.5, false, 1, 4.0, 2.0, 1024, 64,
        512, 8, 5.0, 100000, false, ScoreMode::kBoxcarWlseOup4);
    CHECK_THROWS_AS(algorithms::FFARegionPlanner<float>(ffa_cfg),
                    std::invalid_argument);
    CHECK_THROWS_AS(pipelines::FFAFreqSweep(ffa_cfg), std::invalid_argument);

    std::vector<float> fold(2 * 32, 1.0F);
    std::vector<float> out(1, 0.0F);
    const std::vector<SizeType> ws{1, 2};
    CHECK_THROWS_AS(detection::snr_boxcar_3d_max(
                        fold, ws, out, 1, 32, ScoreMode::kBoxcarWlseOup4, 0.0F),
                    std::invalid_argument);
}

TEST_CASE("CPU DTS supports WLSE modes with descent and custom priors",
          "[dts][wlse][slow]") {
    const std::vector<float> bp(6, 1.8F);
    const auto ws = detection::generate_box_width_trials(64, 0.3, 1.5);
    const std::vector<float> tuned_64 = {
        0.20722397F, 0.16279410F, 0.05134252F, 0.11784199F, 0.07282970F,
        0.03912630F, 0.06293716F, 0.09859448F, 0.06023920F, 0.12707058F};
    REQUIRE(tuned_64.size() == ws.size());

    for (const auto& [mode, scale, priors] :
         std::vector<std::tuple<ScoreMode, float, std::vector<float>>>{
             {ScoreMode::kBoxcarWlseOup4, 0.78F, tuned_64},
             {ScoreMode::kBoxcarWlseUsh6, 1.0F, {}},
         }) {
        DescentOptions opts;
        opts.nsignal = 2048;
        opts.passes  = {{1024, 0.3F, 0.1F, 15, 1}};
        DynamicThresholdScheme dts({.branching_pattern = bp,
                                    .ref_ducy          = 0.1F,
                                    .nbins             = 64,
                                    .snr_final         = 8.0F,
                                    .ducy_max          = 0.3F,
                                    .wtsp              = 1.5F,
                                    .min_pd            = 0.2F,
                                    .score_mode        = mode,
                                    .wlse_tau_scale    = scale,
                                    .wlse_priors       = priors},
                                   opts, /*seed=*/42ULL, Exec::cpu(1));
        const auto sol = dts.solve();
        REQUIRE(sol.thresholds.size() == bp.size());
        CHECK(sol.pd > 0.05);
        CHECK(sol.c > 0.0);
        for (const float t : sol.thresholds) {
            CHECK(utils::is_finite(t));
        }

        const auto states = detection::evaluate_scheme(
            sol.thresholds, bp, 0.1F, 64, 512, 8.0F, 0.3F, 1.5F, 99ULL, mode,
            std::nullopt, scale, priors);
        REQUIRE(states.size() == bp.size());
        CHECK(states.back().complexity_cumul > 0.0F);
    }
}

TEST_CASE("EPRegionPlanner WLSE plan cache validates mode, tau_scale, priors",
          "[ep_freq_sweep][wlse]") {
    const ScopedTempDir dir("loki_wlse_cache_t");
    const auto cache_file = dir.path / "wlse_plan.h5";

    const auto cfg_o = make_ep_cfg(ScoreMode::kBoxcarWlseOup4, 1.0);
    {
        const algorithms::EPRegionPlanner<float> planner(
            cfg_o, /*min_pd=*/0.1F, "taylor", /*ref_ducy=*/0.1F, cache_file);
        REQUIRE(planner.get_nchunks() >= 1);
    }

    // Reload with exact same config succeeds.
    REQUIRE_NOTHROW(algorithms::EPRegionPlanner<float>(
        cfg_o, /*min_pd=*/0.1F, "taylor", /*ref_ducy=*/0.1F, cache_file));

    // Mismatched score_mode (ush6 or glrt) rejected.
    const auto cfg_u = make_ep_cfg(ScoreMode::kBoxcarWlseUsh6, 1.0);
    CHECK_THROWS_AS(algorithms::EPRegionPlanner<float>(cfg_u, 0.1F, "taylor",
                                                       0.1F, cache_file),
                    std::invalid_argument);
    const auto cfg_g = make_ep_cfg(ScoreMode::kBoxcarGlrt);
    CHECK_THROWS_AS(algorithms::EPRegionPlanner<float>(cfg_g, 0.1F, "taylor",
                                                       0.1F, cache_file),
                    std::invalid_argument);

    // Mismatched wlse_tau_scale rejected.
    const auto cfg_scaled = make_ep_cfg(ScoreMode::kBoxcarWlseOup4, 0.78);
    CHECK_THROWS_AS(algorithms::EPRegionPlanner<float>(
                        cfg_scaled, 0.1F, "taylor", 0.1F, cache_file),
                    std::invalid_argument);

    // Custom priors vs analytic priors rejected.
    const auto ws = cfg_o.get_scoring_widths();
    const std::vector<float> uniform(ws.size(), 1.0F);
    const auto cfg_custom =
        make_ep_cfg(ScoreMode::kBoxcarWlseOup4, 1.0, uniform);
    CHECK_THROWS_AS(algorithms::EPRegionPlanner<float>(
                        cfg_custom, 0.1F, "taylor", 0.1F, cache_file),
                    std::invalid_argument);
}

TEST_CASE("CPU EPFreqSweep WLSE runs with harvest and impulsive veto",
          "[ep_freq_sweep][wlse]") {
    const ScopedTempDir dir("loki_wlse_cpu_ep");
    const auto cfg = make_ep_cfg(ScoreMode::kBoxcarWlseOup4, 0.78);
    std::mt19937 rng(777U);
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
    rfi.impulsive_veto      = true;
    rfi.impulsive_min_level = 2;
    rfi.impulsive_min_snr   = 12.0F;

    const std::vector<SizeType> ref_segs{4U};
    pipelines::EPFreqSweep sweep(cfg, /*show_progress=*/false, /*min_pd=*/0.1F,
                                 "taylor", /*ref_ducy=*/0.1F, rfi, std::nullopt,
                                 std::nullopt, ref_segs, Exec::cpu(1));
    sweep.execute(ts_e, ts_v, dir.path, "wlse_cpu");

    const HighFive::File h5((dir.path / "wlse_cpu_ep_results.h5").string(),
                            HighFive::File::ReadOnly);
    const auto run_path = std::string("/chunks/chunk_0000/runs/004_00");
    REQUIRE(h5.exist(run_path + "/harvest/scores"));
    const auto h_scores =
        h5.getDataSet(run_path + "/harvest/scores").read<std::vector<float>>();
    REQUIRE(!h_scores.empty());
    const float max_harvest_snr = *std::ranges::max_element(h_scores);
    CHECK(max_harvest_snr > 20.0F);
}

TEST_CASE("CPU EPMultiPassTime WLSE impulsive veto matches GLRT after "
          "mid-run ascend",
          "[ep_freq_sweep][wlse]") {
    const ScopedTempDir dir("loki_wlse_veto_ascend");
    const auto cfg_glrt = make_ep_cfg(ScoreMode::kBoxcarGlrt, 1.0, {},
                                      /*use_fourier=*/false,
                                      /*nsegments=*/8, /*ducy_max=*/0.3);
    const auto cfg_wlse =
        make_ep_cfg(ScoreMode::kBoxcarWlseOup4, 0.78, {},
                    /*use_fourier=*/false, /*nsegments=*/8, /*ducy_max=*/0.3);

    std::mt19937 rng(909U);
    std::normal_distribution<float> ndist(0.0F, 1.0F);
    std::vector<float> ts_e(cfg_glrt.get_nsamps());
    std::vector<float> ts_v(cfg_glrt.get_nsamps(), 1.0F);
    constexpr double kFSignal = 141.0;
    for (SizeType i = 0; i < ts_e.size(); ++i) {
        ts_e[i]            = ndist(rng);
        const double phase = std::fmod(
            static_cast<double>(i) * cfg_glrt.get_tsamp() * kFSignal, 1.0);
        if (phase < 0.05) {
            ts_e[i] += 2.0F;
        }
    }

    const SizeType nsegments =
        plans::FFAPlan<float>(cfg_glrt).get_nsegments().back();
    REQUIRE(nsegments >= 5);
    // Negative thresholds keep every non-vetoed leaf so GLRT and WLSE carry
    // the exact same tree; impulsive_veto and harvest must therefore behave
    // identically on raw M_max even immediately after a mid-run ascend. The
    // Chebyshev basis has no floor around a bright source, which WLSE lacks.
    const std::vector<float> thresholds(nsegments - 1, -10.0F);
    const std::vector<SizeType> ref_segs{nsegments / 2};
    const std::vector<SizeType> ascend_levels{2U};

    algorithms::PruneRFIConfig rfi;
    // Keep harvest dormant through level 3 so the signal traverses the mid-run
    // ascend at level 2 and the impulsive veto at level 3 before harvesting.
    rfi.harvest_scheme.assign(nsegments - 1, 15.0F);
    rfi.harvest_scheme[0]   = 1000.0F;
    rfi.harvest_scheme[1]   = 1000.0F;
    rfi.harvest_scheme[2]   = 1000.0F;
    rfi.impulsive_veto      = true;
    rfi.impulsive_min_level = 3;
    rfi.impulsive_min_snr   = 8.0F;
    rfi.impulsive_kappa     = 0.5;

    algorithms::EPMultiPassTime ep_glrt(cfg_glrt, thresholds, std::nullopt,
                                        ref_segs, ascend_levels, 1U << 15U, 256,
                                        "chebyshev", false, rfi);
    ep_glrt.execute(ts_e, ts_v, dir.path, "glrt_veto");

    algorithms::EPMultiPassTime ep_wlse(cfg_wlse, thresholds, std::nullopt,
                                        ref_segs, ascend_levels, 1U << 15U, 256,
                                        "chebyshev", false, rfi);
    ep_wlse.execute(ts_e, ts_v, dir.path, "wlse_veto");

    const auto glrt_path =
        dir.path / ("glrt_veto_pruning_nstages_" + std::to_string(nsegments) +
                    "_results.h5");
    const auto wlse_path =
        dir.path / ("wlse_veto_pruning_nstages_" + std::to_string(nsegments) +
                    "_results.h5");
    const HighFive::File f_glrt(glrt_path.string(), HighFive::File::ReadOnly);
    const HighFive::File f_wlse(wlse_path.string(), HighFive::File::ReadOnly);

    const auto run_name = f_glrt.getGroup("runs").listObjectNames().front();
    const auto g_run    = f_glrt.getGroup("runs").getGroup(run_name);
    const auto w_run    = f_wlse.getGroup("runs").getGroup(run_name);

    const auto g_scores = g_run.getDataSet("scores").read<std::vector<float>>();
    const auto w_scores = w_run.getDataSet("scores").read<std::vector<float>>();
    REQUIRE(!g_scores.empty());
    REQUIRE(w_scores.size() == g_scores.size());
    for (SizeType i = 0; i < g_scores.size(); ++i) {
        CHECK_THAT(static_cast<double>(w_scores[i]),
                   WithinAbs(static_cast<double>(g_scores[i]), 1e-4));
    }

    REQUIRE(g_run.exist("harvest/scores"));
    REQUIRE(w_run.exist("harvest/scores"));
    const auto g_h =
        g_run.getDataSet("harvest/scores").read<std::vector<float>>();
    const auto w_h =
        w_run.getDataSet("harvest/scores").read<std::vector<float>>();
    REQUIRE(!g_h.empty());
    REQUIRE(w_h.size() == g_h.size());
    for (SizeType i = 0; i < g_h.size(); ++i) {
        CHECK_THAT(static_cast<double>(w_h[i]),
                   WithinAbs(static_cast<double>(g_h[i]), 1e-4));
    }
}

TEST_CASE("EP vetoes a burst on CUDA as on the CPU",
          "[ep_freq_sweep][rfi][wlse][cuda]") {
    if (!is_available(Backend::kCUDA)) {
        SKIP("needs a CUDA build");
    }
    // WLSE prunes on another score than the veto compares.
    const auto mode =
        GENERATE(ScoreMode::kBoxcarGlrt, ScoreMode::kBoxcarWlseOup4);
    const auto cfg = make_ep_cfg(mode, 1.0, {}, /*use_fourier=*/true);
    std::mt19937 rng(909U);
    std::normal_distribution<float> ndist(0.0F, 1.0F);
    std::vector<float> ts_e(cfg.get_nsamps());
    const std::vector<float> ts_v(cfg.get_nsamps(), 1.0F);
    for (SizeType i = 0; i < ts_e.size(); ++i) {
        ts_e[i]           = ndist(rng);
        const bool in_seg = i / (cfg.get_nsamps() / 8) == 6;
        if (in_seg &&
            std::fmod(static_cast<double>(i) * cfg.get_tsamp() * 141.0, 1.0) <
                0.05) {
            ts_e[i] += 2.5F;
        }
    }
    const std::vector<float> thresholds(7, 0.5F);
    algorithms::PruneRFIConfig rfi;
    rfi.impulsive_min_level = 3;
    rfi.impulsive_kappa     = 3.0;
    rfi.impulsive_min_snr   = 5.0F;

    const auto run = [&](bool veto, Exec exec) {
        const ScopedTempDir dir("loki_burst_veto");
        rfi.impulsive_veto = veto;
        algorithms::EPMultiPassFourier ep(cfg, thresholds, std::nullopt,
                                          std::vector<SizeType>{4U},
                                          std::vector<SizeType>{4U}, 1U << 15U,
                                          256, "taylor", false, rfi, exec);
        ep.execute(ts_e, ts_v, dir.path, "run");
        const HighFive::File h5(
            (dir.path / "run_pruning_nstages_8_results.h5").string(),
            HighFive::File::ReadOnly);
        const auto runs   = h5.getGroup("runs");
        const auto name   = runs.listObjectNames().front();
        const auto group  = runs.getGroup(name);
        const auto params = group.getDataSet("param_sets");
        const auto dims   = params.getDimensions();
        const auto scores =
            group.getDataSet("scores").read<std::vector<float>>();
        std::vector<double> flat(dims[0] * dims[1] * dims[2]);
        params.read_raw(flat.data());
        std::vector<std::array<double, 3>> leaves; // accel, freq, score
        for (SizeType i = 0; i < scores.size(); ++i) {
            const auto* leaf = flat.data() + (i * dims[1] * dims[2]);
            leaves.push_back({leaf[0], leaf[2], scores[i]});
        }
        std::ranges::sort(leaves);
        return leaves;
    };
    const auto plain = run(false, Exec::cpu());
    const auto cpu   = run(true, Exec::cpu());
    const auto gpu   = run(true, Exec::cuda(0));
    REQUIRE_FALSE(cpu.empty());
    CHECK(cpu.size() < plain.size());
    REQUIRE(gpu.size() == cpu.size());
    for (SizeType i = 0; i < cpu.size(); ++i) {
        CHECK_THAT(gpu[i][0], WithinAbs(cpu[i][0], 1e-6));
        CHECK_THAT(gpu[i][1], WithinAbs(cpu[i][1], 1e-9));
        CHECK_THAT(gpu[i][2], WithinAbs(cpu[i][2], 1e-4));
    }
}

} // namespace
} // namespace loki
