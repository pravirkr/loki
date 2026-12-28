#include "lib/detection/double_boxcar.hpp"

#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "loki/common/backend.hpp"
#include "loki/common/types.hpp"
#include "loki/detection/score.hpp"
#include "loki/detection/thresholds.hpp"
#include "loki/search/refold.hpp"
#include "loki/simulation/simulation.hpp"

#include "lib/cpu/boxcar_kernels.hpp"
#include "lib/detection/scheme.hpp"

using Catch::Matchers::WithinAbs;

namespace loki {
namespace {

using detection::DescentOptions;
using detection::DynamicThresholdScheme;
using detection::ScoreMode;
using detection::detail::BoxcarScorer3D;
using detection::detail::compute_dts_double_amplitude;
using detection::detail::double_boxcar_glrt_anchored_f64;
using detection::detail::double_boxcar_glrt_oracle_f64;
using detection::detail::generate_double_folded_profile;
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
        double d = std::fmod(phi - center + 1.5, 1.0) - 0.5;
        prof[i] += static_cast<float>(
            amp * std::exp(-0.5 * (d * d) / (sigma * sigma)));
    }
}

TEST_CASE("Double-boxcar CPU scorer matches FP64 anchored reference",
          "[score][double_boxcar]") {
    const SizeType nbins =
        GENERATE(SizeType{16}, SizeType{32}, SizeType{64}, SizeType{128},
                 SizeType{256}, SizeType{512});
    const auto widths = detection::generate_box_width_trials(nbins, 0.5, 1.5);
    const float c2    = lookup_double_c2(nbins, widths, /*multi_stage=*/false);

    // 10 diverse profiles: single, symmetric interpulse, J0737A-like,
    // asymmetric-width double, high-DC, skewed V, gapped V, and noise.
    constexpr SizeType kNProf = 10;
    std::vector<float> folds(kNProf * 2 * nbins, 0.0F);
    std::mt19937 rng(4242 + static_cast<uint32_t>(nbins));
    std::normal_distribution<float> ndist(0.0F, 1.0F);

    for (SizeType p = 0; p < kNProf; ++p) {
        float* e = folds.data() + (p * 2 * nbins);
        float* v = e + nbins;
        std::vector<float> sig(nbins, 0.0F);
        if (p == 0) {
            // Flat boxcar single pulse at an exact trial width -> single wins
            const SizeType bw = widths[widths.size() / 4];
            for (SizeType i = 0; i < bw; ++i) {
                sig[(nbins / 4 + i) % nbins] = 5.0F;
            }
        } else if (p == 1) {
            add_wrapped_gaussian(sig, 0.20, 0.04, 7.0);
            add_wrapped_gaussian(sig, 0.70, 0.04, 7.0);
        } else if (p == 2) {
            add_wrapped_gaussian(sig, 0.25, 0.05, 6.0);
            add_wrapped_gaussian(sig, 0.73, 0.05, 3.6);
        } else if (p == 3) {
            add_wrapped_gaussian(sig, 0.15, 0.025, 5.5);
            add_wrapped_gaussian(sig, 0.65, 0.10, 3.5);
        } else if (p == 4) {
            add_wrapped_gaussian(sig, 0.10, 0.04, 7.0);
            add_wrapped_gaussian(sig, 0.60, 0.04, 7.0);
            for (SizeType i = 0; i < nbins; ++i) {
                sig[i] += 5.0F; // High DC offset
            }
        } else if (p == 5) {
            add_wrapped_gaussian(sig, 0.25, 0.04, 5.5);
            add_wrapped_gaussian(sig, 0.75, 0.04, 5.5);
        } else if (p == 6) {
            add_wrapped_gaussian(sig, 0.25, 0.04, 5.5);
            add_wrapped_gaussian(sig, 0.75, 0.04, 5.5);
        } else if (p == 7) {
            // Wide single pulse > nbins/2 -> must stay on single branch
            for (SizeType i = 0; i < nbins; ++i) {
                sig[i] = (i < (nbins * 3 / 4)) ? 2.0F : 0.0F;
            }
        } else if (p == 8) {
            // Pure noise
        } else {
            // Two-dip RFI (negative peaks) -> positive amplitude constraint
            add_wrapped_gaussian(sig, 0.20, 0.04, -5.0);
            add_wrapped_gaussian(sig, 0.70, 0.04, -5.0);
        }

        for (SizeType i = 0; i < nbins; ++i) {
            float vi = 1.0F;
            if (p == 5) {
                vi = (i < nbins / 2) ? 0.4F : 2.0F; // Skewed V
            } else if (p == 6) {
                vi = ((i >= nbins / 2 - 1) && (i <= nbins / 2 + 1)) ? 0.0F
                                                                    : 1.0F;
            }
            v[i] = vi;
            e[i] = (vi > 0.0F)
                       ? (sig[i] * vi + std::sqrt(vi) * ndist(rng) * 0.2F)
                       : 0.0F;
        }
    }

    BoxcarScorer3D scorer(nbins, widths.data(), widths.size(),
                          ScoreMode::kDoubleBoxcarGlrt, /*multi_stage=*/false);
    std::vector<float> scores(kNProf, 0.0F);
    std::vector<uint32_t> win_widths(kNProf, 0U);
    scorer.score_max_with_widths(folds.data(), kNProf, scores.data(),
                                 win_widths.data());

    for (SizeType p = 0; p < kNProf; ++p) {
        std::vector<double> ed(nbins);
        std::vector<double> vd(nbins);
        const float* e = folds.data() + (p * 2 * nbins);
        const float* v = e + nbins;
        for (SizeType i = 0; i < nbins; ++i) {
            ed[i] = static_cast<double>(e[i]);
            vd[i] = static_cast<double>(v[i]);
        }
        const auto ref = double_boxcar_glrt_anchored_f64(
            ed, vd, widths, static_cast<double>(c2));
        INFO("nbins=" << nbins << " prof=" << p);
        CHECK_THAT(scores[p], WithinAbs(ref.combined_snr, 5e-3));
        if (p == 1 || p == 4 || (p == 2 && nbins >= 32)) {
            CHECK(ref.double_won);
            CHECK(win_widths[p] == ref.winning_width);
            CHECK(win_widths[p] == ref.w1 + ref.w2);
        }
        if (p == 0 || p == 7) {
            CHECK_FALSE(ref.double_won);
            CHECK(win_widths[p] == ref.single_width);
        }
        if (p == 1 && nbins <= 128) {
            const auto oracle = double_boxcar_glrt_oracle_f64(
                ed, vd, widths, static_cast<double>(c2));
            CHECK_THAT(ref.combined_snr, WithinAbs(oracle.combined_snr, 1e-2));
        }
    }
}

TEST_CASE("Double-boxcar DTS #38 penalized inversion and CPU/CUDA execution",
          "[thresholds][double_boxcar][slow]") {
    const auto backend = GENERATE(as<std::string_view>{}, "cpu", "cuda");
    if (backend == "cuda" && !is_available(Backend::kCUDA)) {
        SKIP("CUDA unavailable");
    }
    const Exec exec = (backend == "cuda") ? Exec::cuda() : Exec::cpu(1);

    constexpr SizeType kBins   = 64;
    constexpr float kTargetSnr = 10.0F;
    const auto widths = detection::generate_box_width_trials(kBins, 0.2, 1.5);
    const float c2    = lookup_double_c2(kBins, widths, /*multi_stage=*/true);

    // Check exact penalized inversion on both single and double profiles.
    const auto single_prof = simulation::generate_folded_profile(kBins, 0.1F);
    const float a_single =
        compute_dts_double_amplitude(single_prof, widths, kTargetSnr, c2);
    {
        std::vector<double> e(kBins);
        std::vector<double> v(kBins, 1.0);
        double mean = 0.0;
        for (float x : single_prof) {
            mean += static_cast<double>(x);
        }
        mean /= static_cast<double>(kBins);
        for (SizeType i = 0; i < kBins; ++i) {
            e[i] = static_cast<double>(a_single) *
                   (static_cast<double>(single_prof[i]) - mean);
        }
        const auto res = double_boxcar_glrt_anchored_f64(e, v, widths, c2);
        CHECK_THAT(res.combined_snr, WithinAbs(kTargetSnr, 1e-4));
    }

    const detection::DoubleProfileSpec dspec{
        .sep = 0.48F, .amp_ratio = 0.6F, .ducy1 = 0.05F, .ducy2 = 0.05F};
    std::vector<float> double_prof(kBins, 0.0F);
    generate_double_folded_profile(double_prof, kBins, dspec);
    const float a_double =
        compute_dts_double_amplitude(double_prof, widths, kTargetSnr, c2);
    {
        std::vector<double> e(kBins);
        std::vector<double> v(kBins, 1.0);
        double mean = 0.0;
        for (float x : double_prof) {
            mean += static_cast<double>(x);
        }
        mean /= static_cast<double>(kBins);
        for (SizeType i = 0; i < kBins; ++i) {
            e[i] = static_cast<double>(a_double) *
                   (static_cast<double>(double_prof[i]) - mean);
        }
        const auto res = double_boxcar_glrt_anchored_f64(e, v, widths, c2);
        CHECK(res.double_won);
        CHECK_THAT(res.combined_snr, WithinAbs(kTargetSnr, 1e-4));
    }

    // Run a quick 8-stage DTS descent in double_boxcar_glrt mode on CPU/CUDA.
    const std::vector<float> bf(8, 2.0F);
    DescentOptions opts;
    opts.nsignal = 4096;
    opts.passes  = {
        {.ntrials   = 256,
         .margin    = 0.2F,
         .step      = 0.05F,
         .max_block = 2,
         .min_block = 1},
    };
    DynamicThresholdScheme dts({.branching_pattern = bf,
                                .ref_ducy          = 0.1F,
                                .nbins             = kBins,
                                .snr_final         = 9.0F,
                                .ducy_max          = 0.2F,
                                .wtsp              = 1.5F,
                                .min_pd            = 0.8F,
                                .score_mode     = ScoreMode::kDoubleBoxcarGlrt,
                                .double_profile = dspec},
                               opts, /*seed=*/12345ULL, exec);
    const auto res = dts.solve();
    REQUIRE(res.thresholds.size() == bf.size());
    CHECK(res.pd > 0.65F);
    CHECK(res.pd < 0.95F);
    CHECK(res.cost > 0.0);
}

TEST_CASE("Refold double_diag reports the anchored double-boxcar S/N",
          "[refold][double_boxcar]") {
    constexpr SizeType kNsamps = 16384;
    constexpr double kTsamp    = 1e-3;
    constexpr double kFreq     = 10.0;
    constexpr SizeType kBins   = 64;

    std::vector<float> ts_e(kNsamps, 0.0F);
    std::vector<float> ts_v(kNsamps, 1.0F);
    std::mt19937 rng(777);
    std::normal_distribution<float> ndist(0.0F, 1.0F);
    const double sigma = 0.04 / 2.3548200450309493;
    for (SizeType i = 0; i < kNsamps; ++i) {
        const double phi =
            std::fmod(static_cast<double>(i) * kTsamp * kFreq, 1.0);
        const double d1 = std::fmod(phi - 0.25 + 1.5, 1.0) - 0.5;
        const double d2 = std::fmod(phi - 0.75 + 1.5, 1.0) - 0.5;
        const double p  = std::exp(-0.5 * d1 * d1 / (sigma * sigma)) +
                          std::exp(-0.5 * d2 * d2 / (sigma * sigma));
        ts_e[i]         = ndist(rng) + static_cast<float>(0.65 * p);
    }

    search::RefoldOptions opts;
    opts.nbins        = kBins;
    opts.nsub         = 16;
    opts.df_steps     = 2;
    opts.ducy_max     = 0.25;
    opts.wtsp         = 1.5;
    opts.double_diag  = true;
    const auto target = search::refold_taylor_target(kFreq, {});
    const auto res    = search::refold(ts_e, ts_v, kTsamp, 0.0, target, opts);
    CHECK(res.snr_double > res.snr);
    CHECK(res.double_w1 >= 1);
    CHECK(res.double_w2 >= 1);
    CHECK(res.double_w1 + res.double_w2 <= kBins / 2);
    // Same-width pair, as the search's anchored scorer.
    CHECK(res.double_w1 == res.double_w2);
}

TEST_CASE("Decimated partner scan always includes the last partner start",
          "[score][double_boxcar]") {
    using detection::detail::double_partner_count;
    using detection::detail::double_partner_offset;
    using detection::detail::double_partner_stride;
    // Undecimated: every offset 0..arc-1.
    CHECK(double_partner_count(57U, 1U) == 57U);
    CHECK(double_partner_offset(56U, 1U, 57U) == 56U);
    // arc - 1 = 227 is not a multiple of sp = 4: 0, 4, ..., 224, then 227.
    CHECK(double_partner_count(228U, 4U) == 58U);
    CHECK(double_partner_offset(56U, 4U, 228U) == 224U);
    CHECK(double_partner_offset(57U, 4U, 228U) == 227U);
    // arc - 1 = 228 is a multiple of sp = 4: no repeated offset.
    CHECK(double_partner_count(229U, 4U) == 58U);
    CHECK(double_partner_offset(57U, 4U, 229U) == 228U);
    CHECK(double_partner_count(1U, 4U) == 1U);

    // nbins = 259, w = 16: stride 4, arc 228. Anchor pulse on bins
    // [0, 16) and partner on [243, 259), the start reached only by the
    // terminal offset (16 + 227).
    constexpr SizeType kBins = 259;
    constexpr SizeType kW    = 16;
    REQUIRE(double_partner_stride(kBins, kW) == 4U);
    const std::vector<SizeType> widths{kW};
    std::vector<float> fold(2 * kBins, 0.0F);
    std::vector<double> ed(kBins, 0.0);
    std::vector<double> vd(kBins, 1.0);
    for (SizeType i = 0; i < kBins; ++i) {
        float e_i = 0.0F;
        if (i < kW) {
            e_i = 6.0F;
        } else if (i >= kBins - kW) {
            e_i = 4.0F;
        }
        fold[i]         = e_i;
        fold[kBins + i] = 1.0F;
        ed[i]           = e_i;
    }
    const float c2 = lookup_double_c2(kBins, widths, /*multi_stage=*/false);
    const auto ref = double_boxcar_glrt_anchored_f64(ed, vd, widths, c2);
    REQUIRE(ref.double_won);
    CHECK(ref.s1 == 0);
    CHECK(ref.s2 == kBins - kW);
    // The oracle scans every partner start: the anchored scan now finds the
    // same pair.
    const auto oracle = double_boxcar_glrt_oracle_f64(ed, vd, widths, c2);
    CHECK_THAT(ref.combined_snr,
               WithinAbs(oracle.combined_snr, 1e-9 * oracle.combined_snr));

    BoxcarScorer3D scorer(kBins, widths.data(), widths.size(),
                          ScoreMode::kDoubleBoxcarGlrt, /*multi_stage=*/false);
    float score    = 0.0F;
    uint32_t win_w = 0U;
    scorer.score_max_with_widths(fold.data(), 1, &score, &win_w);
    CHECK_THAT(score, WithinAbs(ref.combined_snr, 1e-4 * ref.combined_snr));
    CHECK(win_w == 2 * kW);
}

TEST_CASE("Double-boxcar single-width ties go to the first configured width",
          "[score][double_boxcar]") {
    // Widths 2 and 7 = 8 - 1 tie exactly; canonical traversal visits 7 (the
    // complement of 1) before 2.
    constexpr SizeType kBins = 8;
    const std::vector<SizeType> widths{1, 2, 7};
    const std::vector<double> ed{-2.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0};
    const std::vector<double> vd{2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    const float c2 = lookup_double_c2(kBins, widths, /*multi_stage=*/false);
    const auto ref = double_boxcar_glrt_anchored_f64(ed, vd, widths, c2);
    CHECK(ref.single_width == 2);

    std::vector<float> fold(2 * kBins);
    for (SizeType i = 0; i < kBins; ++i) {
        fold[i]         = static_cast<float>(ed[i]);
        fold[kBins + i] = static_cast<float>(vd[i]);
    }
    BoxcarScorer3D scorer(kBins, widths.data(), widths.size(),
                          ScoreMode::kDoubleBoxcarGlrt, /*multi_stage=*/false);
    float score    = 0.0F;
    uint32_t win_w = 0U;
    scorer.score_max_with_widths(fold.data(), 1, &score, &win_w);
    CHECK_THAT(score, WithinAbs(ref.combined_snr, 1e-5));
    CHECK(win_w == ref.winning_width);
}

TEST_CASE("DTS double-boxcar amplitude rejects a constant reference profile",
          "[double_boxcar]") {
    constexpr SizeType kBins = 64;
    const auto widths = detection::generate_box_width_trials(kBins, 0.2, 1.5);
    const float c2    = lookup_double_c2(kBins, widths, /*multi_stage=*/true);
    const std::vector<float> flat(kBins, 1.0F);
    REQUIRE_THROWS_AS(compute_dts_double_amplitude(flat, widths, 10.0F, c2),
                      std::invalid_argument);
}

} // namespace
} // namespace loki
