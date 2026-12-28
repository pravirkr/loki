#include "loki/detection/score.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "loki/common/backend.hpp"
#include "loki/common/types.hpp"

using Catch::Matchers::WithinAbs;
using loki::SizeType;
using loki::detection::generate_box_width_trials;

namespace {

double boxcar_corr(SizeType w1, SizeType w2, SizeType n) {
    if (w1 > w2) {
        std::swap(w1, w2);
    }
    const double dw1 = static_cast<double>(w1);
    const double dw2 = static_cast<double>(w2);
    const double dn  = static_cast<double>(n);
    return std::sqrt((dw1 * (dn - dw2)) / (dw2 * (dn - dw1)));
}

double direct_alpha_boxcar_snr(const std::vector<float>& prof,
                               SizeType w,
                               float stdnoise = 1.0F) {
    const SizeType n = prof.size();
    double sum       = 0.0;
    for (float x : prof) {
        sum += static_cast<double>(x);
    }
    const double h =
        std::sqrt(static_cast<double>(n - w) / static_cast<double>(n * w));
    const double b  = static_cast<double>(w) * h / static_cast<double>(n - w);
    double best_snr = -1e30;
    for (SizeType j = 0; j < n; ++j) {
        double wsum = 0.0;
        for (SizeType t = 0; t < w; ++t) {
            wsum += static_cast<double>(prof[(j + t) % n]);
        }
        const double snr = (((h + b) * wsum) - (b * sum)) / stdnoise;
        best_snr         = std::max(best_snr, snr);
    }
    return best_snr;
}

double
direct_glrt_boxcar_snr(const float* e, const float* v, SizeType n, SizeType w) {
    double e_tot = 0.0;
    double v_tot = 0.0;
    for (SizeType i = 0; i < n; ++i) {
        e_tot += static_cast<double>(e[i]);
        v_tot += static_cast<double>(v[i]);
    }
    if (!(v_tot > 1e-12)) {
        return 0.0;
    }
    constexpr double kEtaFloor = 0.1;
    const double mu            = e_tot / v_tot;
    const double fl_base       = std::max(1e-12, 1e-6 * v_tot);
    const double fk            = static_cast<double>(w);
    const double fnmk          = static_cast<double>(n - w);
    const double fl_w =
        std::max(fl_base, kEtaFloor * (fk / static_cast<double>(n)) * v_tot);
    const double fl_off =
        std::max(fl_base, kEtaFloor * (fnmk / static_cast<double>(n)) * v_tot);
    double best    = -1e30;
    bool any_valid = false;
    for (SizeType j = 0; j < n; ++j) {
        double cw = 0.0;
        double vw = 0.0;
        for (SizeType t = 0; t < w; ++t) {
            const SizeType b = (j + t) % n;
            const double vb  = static_cast<double>(v[b]);
            cw += static_cast<double>(e[b]) - (mu * vb);
            vw += vb;
        }
        const double voff = v_tot - vw;
        if (vw > fl_w && voff > fl_off) {
            const double s = cw / std::sqrt(vw * (voff / v_tot));
            best           = std::max(best, s);
            any_valid      = true;
        }
    }
    return any_valid ? best : 0.0;
}

} // namespace

TEST_CASE("generate_box_width_trials mirrored log-odds grid", "[score]") {
    // Log-odds floor stepping guarantees worst-case correlation >= wtsp^(-1/4)
    REQUIRE(generate_box_width_trials(64) ==
            std::vector<SizeType>{1, 2, 3, 4, 5, 7, 9, 12});
    // Log-odds progression to nbins / 2
    REQUIRE(generate_box_width_trials(64, 0.5, 2.0) ==
            std::vector<SizeType>{1, 2, 3, 5, 9, 15, 24, 32});
    // Mirrored progression up to nbins - 1
    REQUIRE(generate_box_width_trials(64, 1.0, 2.0) ==
            std::vector<SizeType>{1, 2, 3, 5, 9, 15, 24, 32, 40, 49, 55, 59, 61,
                                  62, 63});
}

TEST_CASE("generate_box_width_trials bounds and correlation", "[score]") {
    const double ducy_max = GENERATE(0.1, 0.2, 0.3, 0.5, 0.8, 0.99, 1.0);
    const double wtsp     = GENERATE(1.2, 1.5, 2.0, 2.45);
    for (SizeType nbins :
         {SizeType{2}, SizeType{4}, SizeType{16}, SizeType{32}, SizeType{63},
          SizeType{64}, SizeType{128}, SizeType{256}, SizeType{1024}}) {
        const auto widths = generate_box_width_trials(nbins, ducy_max, wtsp);
        const auto wmax =
            std::clamp(static_cast<SizeType>(
                           std::floor(ducy_max * static_cast<double>(nbins))),
                       SizeType{1}, nbins - 1);
        INFO("nbins=" << nbins << " ducy_max=" << ducy_max << " wtsp=" << wtsp);
        REQUIRE(widths.front() == 1);
        REQUIRE(widths.back() == wmax);
        for (SizeType i = 1; i < widths.size(); ++i) {
            REQUIRE(widths[i] > widths[i - 1]);
            REQUIRE(widths[i] < nbins);
        }
        if (wtsp <= 1.5 + 1e-12 && nbins >= 4) {
            double worst_rho = 1.0;
            for (SizeType wt = 1; wt <= wmax; ++wt) {
                double best_rho = 0.0;
                for (SizeType w : widths) {
                    best_rho = std::max(best_rho, boxcar_corr(wt, w, nbins));
                }
                worst_rho = std::min(worst_rho, best_rho);
            }
            REQUIRE(worst_rho >= 0.90);
        }
    }
}

TEST_CASE("Complement dual-extrema scan matches direct boxcar on wide ducy_max",
          "[score]") {
    std::mt19937 rng(42);
    std::normal_distribution<float> norm(0.25F, 1.0F);
    std::uniform_real_distribution<float> var_dist(0.5F, 5.0F);

    for (SizeType nbins :
         {SizeType{16}, SizeType{63}, SizeType{64}, SizeType{128}}) {
        const auto widths = generate_box_width_trials(nbins, 0.99, 1.5);
        const SizeType nw = widths.size();
        const SizeType np = 20;

        std::vector<float> prof2d(np * nbins);
        std::vector<float> prof3d(np * 2 * nbins);
        for (SizeType p = 0; p < np; ++p) {
            for (SizeType b = 0; b < nbins; ++b) {
                const float v                       = var_dist(rng);
                const float e                       = norm(rng) * std::sqrt(v);
                prof2d[(p * nbins) + b]             = e / std::sqrt(v);
                prof3d[(p * 2 * nbins) + b]         = e;
                prof3d[(p * 2 * nbins) + nbins + b] = v;
            }
        }

        // 1D + BoxcarWidthsCache check on profile 0
        std::vector<float> s1d(nw);
        const std::vector<float> p0(prof2d.begin(),
                                    prof2d.begin() +
                                        static_cast<std::ptrdiff_t>(nbins));
        loki::detection::snr_boxcar_1d(p0, widths, s1d, 1.0F);
        double ref_max = -1e30;
        for (SizeType iw = 0; iw < nw; ++iw) {
            const double ref = direct_alpha_boxcar_snr(p0, widths[iw], 1.0F);
            REQUIRE_THAT(s1d[iw], WithinAbs(ref, 1e-4));
            ref_max = std::max(ref_max, ref);
        }
        loki::detection::BoxcarWidthsCache cache(widths, nbins);
        REQUIRE_THAT(
            loki::detection::snr_boxcar_max_with_cache(p0, nbins, cache),
            WithinAbs(ref_max, 1e-4));
        // The threshold test passes just below the maximum, not at it
        const float snr_max =
            loki::detection::snr_boxcar_max_with_cache(p0, nbins, cache);
        REQUIRE_FALSE(loki::detection::snr_boxcar_threshold_with_cache(
            p0, nbins, cache, snr_max));
        REQUIRE(loki::detection::snr_boxcar_threshold_with_cache(
            p0, nbins, cache,
            std::nextafter(snr_max, std::numeric_limits<float>::lowest())));

        // 2D & 3D CPU
        std::vector<float> s2d_cpu(np * nw);
        std::vector<float> s2d_max_cpu(np);
        std::vector<float> s3d_cpu(np * nw);
        std::vector<float> s3d_max_cpu(np);
        loki::detection::snr_boxcar_2d(prof2d, widths, s2d_cpu, np, nbins, 1.0F,
                                       loki::Exec::cpu(1));
        loki::detection::snr_boxcar_2d_max(prof2d, widths, s2d_max_cpu, np,
                                           nbins, 1.0F, loki::Exec::cpu(1));
        loki::detection::snr_boxcar_3d(prof3d, widths, s3d_cpu, np, nbins,
                                       loki::Exec::cpu(1));
        loki::detection::snr_boxcar_3d_max(prof3d, widths, s3d_max_cpu, np,
                                           nbins, loki::Exec::cpu(1));
        double ref3d_max = -1e30;
        for (SizeType iw = 0; iw < nw; ++iw) {
            REQUIRE_THAT(s2d_cpu[iw], WithinAbs(s1d[iw], 1e-4));
            const double ref3d = direct_glrt_boxcar_snr(
                prof3d.data(), prof3d.data() + nbins, nbins, widths[iw]);
            REQUIRE_THAT(s3d_cpu[iw], WithinAbs(ref3d, 5e-4));
            ref3d_max = std::max(ref3d_max, ref3d);
        }
        REQUIRE_THAT(s2d_max_cpu[0], WithinAbs(ref_max, 1e-4));
        REQUIRE_THAT(s3d_max_cpu[0], WithinAbs(ref3d_max, 5e-4));

        if (loki::is_available(loki::Backend::kCUDA)) {
            std::vector<float> s2d_gpu(np * nw);
            std::vector<float> s2d_max_gpu(np);
            std::vector<float> s3d_gpu(np * nw);
            std::vector<float> s3d_max_gpu(np);
            loki::detection::snr_boxcar_2d(prof2d, widths, s2d_gpu, np, nbins,
                                           1.0F, loki::Exec::cuda());
            loki::detection::snr_boxcar_2d_max(prof2d, widths, s2d_max_gpu, np,
                                               nbins, 1.0F, loki::Exec::cuda());
            loki::detection::snr_boxcar_3d(prof3d, widths, s3d_gpu, np, nbins,
                                           loki::Exec::cuda());
            loki::detection::snr_boxcar_3d_max(prof3d, widths, s3d_max_gpu, np,
                                               nbins, loki::Exec::cuda());
            for (SizeType i = 0; i < np * nw; ++i) {
                REQUIRE_THAT(s2d_gpu[i], WithinAbs(s2d_cpu[i], 1e-4));
                REQUIRE_THAT(s3d_gpu[i], WithinAbs(s3d_cpu[i], 5e-4));
            }
            for (SizeType p = 0; p < np; ++p) {
                REQUIRE_THAT(s2d_max_gpu[p], WithinAbs(s2d_max_cpu[p], 1e-4));
                REQUIRE_THAT(s3d_max_gpu[p], WithinAbs(s3d_max_cpu[p], 5e-4));
            }
        }
    }
}

TEST_CASE("GLRT FP64 parity, edge cases, and skewed-DC H0 invariance",
          "[score]") {
    std::mt19937 rng(2026);
    std::normal_distribution<float> z_dist(0.0F, 1.0F);
    std::uniform_real_distribution<float> v_dist(50.0F, 150.0F);

    // 1. High-DC stress at nb=1024, mu0=5.0, ducy_max=0.8 (FP64 parity <= 1e-3)
    {
        constexpr SizeType nb = 1024;
        const auto widths     = generate_box_width_trials(nb, 0.8, 1.5);
        const SizeType nw     = widths.size();
        constexpr SizeType np = 4;
        std::vector<float> folds(np * 2 * nb);
        for (SizeType p = 0; p < np; ++p) {
            for (SizeType b = 0; b < nb; ++b) {
                const float v = (p == 1 && b < 256)   ? 0.0F
                                : (p == 2 && b < 512) ? 12.0F
                                : (p == 2)            ? 188.0F
                                                      : v_dist(rng);
                const float e =
                    (v > 0.0F) ? ((5.0F * v) + (z_dist(rng) * std::sqrt(v)))
                               : 0.0F;
                folds[(p * 2 * nb) + b]      = e;
                folds[(p * 2 * nb) + nb + b] = v;
            }
        }
        // Profile 3: all-zero variance -> must produce exact 0.0F, no NaN
        std::fill_n(folds.begin() + static_cast<std::ptrdiff_t>(3 * 2 * nb),
                    2 * nb, 0.0F);

        std::vector<float> cpu_out(np * nw);
        std::vector<float> cpu_max(np);
        loki::detection::snr_boxcar_3d(folds, widths, cpu_out, np, nb,
                                       loki::Exec::cpu(1));
        loki::detection::snr_boxcar_3d_max(folds, widths, cpu_max, np, nb,
                                           loki::Exec::cpu(1));
        for (SizeType p = 0; p < np; ++p) {
            double ref_max = 0.0;
            for (SizeType iw = 0; iw < nw; ++iw) {
                const double ref = direct_glrt_boxcar_snr(
                    folds.data() + (p * 2 * nb),
                    folds.data() + (p * 2 * nb) + nb, nb, widths[iw]);
                REQUIRE_THAT(cpu_out[(p * nw) + iw], WithinAbs(ref, 1e-3));
                ref_max = std::max(ref_max, ref);
            }
            REQUIRE_THAT(cpu_max[p], WithinAbs(ref_max, 1e-3));
        }
        REQUIRE(cpu_max[3] == 0.0F);

        if (loki::is_available(loki::Backend::kCUDA)) {
            std::vector<float> gpu_out(np * nw);
            std::vector<float> gpu_max(np);
            loki::detection::snr_boxcar_3d(folds, widths, gpu_out, np, nb,
                                           loki::Exec::cuda());
            loki::detection::snr_boxcar_3d_max(folds, widths, gpu_max, np, nb,
                                               loki::Exec::cuda());
            for (SizeType i = 0; i < np * nw; ++i) {
                REQUIRE_THAT(gpu_out[i], WithinAbs(cpu_out[i], 1e-3));
            }
            for (SizeType p = 0; p < np; ++p) {
                REQUIRE_THAT(gpu_max[p], WithinAbs(cpu_max[p], 1e-3));
            }
            REQUIRE(gpu_max[3] == 0.0F);
        }
    }

    // 2. Skewed V (12:188) + DC mu0 = 0.2 H0 invariance (p99 ~ 3.9, not 7.3)
    {
        constexpr SizeType nb = 64;
        constexpr SizeType np = 4000;
        const auto widths     = generate_box_width_trials(nb, 0.2, 1.5);
        std::vector<float> folds(np * 2 * nb);
        for (SizeType p = 0; p < np; ++p) {
            for (SizeType b = 0; b < nb; ++b) {
                const float v = (b < 32) ? 12.0F : 188.0F;
                const float e = (0.2F * v) + (z_dist(rng) * std::sqrt(v));
                folds[(p * 2 * nb) + b]      = e;
                folds[(p * 2 * nb) + nb + b] = v;
            }
        }
        std::vector<float> scores(np);
        loki::detection::snr_boxcar_3d_max(folds, widths, scores, np, nb,
                                           loki::Exec::cpu(1));
        std::ranges::sort(scores);
        const float p99 = scores[static_cast<SizeType>(0.99 * np)];
        REQUIRE(p99 > 3.2F);
        REQUIRE(p99 < 4.5F);
    }

    // 3. Relative exposure floor (eta_floor = 0.1) rejects tiny-V spikes
    {
        constexpr SizeType nb = 64;
        const std::vector<SizeType> w1{1};
        std::vector<float> fold(2 * nb, 0.0F);
        for (SizeType b = 0; b < nb; ++b) {
            fold[nb + b] = 100.0F;
        }
        // Single low-exposure bin: v[0] = 1.0 < 0.1 * v_bar (~9.85)
        fold[nb] = 1.0F;
        fold[0]  = 50.0F;
        std::vector<float> cpu_score(1, -1.0F);
        loki::detection::snr_boxcar_3d(fold, w1, cpu_score, 1, nb,
                                       loki::Exec::cpu(1));
        const double ref =
            direct_glrt_boxcar_snr(fold.data(), fold.data() + nb, nb, 1);
        REQUIRE_THAT(cpu_score[0], WithinAbs(ref, 1e-4));
        REQUIRE(cpu_score[0] < 1.0F);
        if (loki::is_available(loki::Backend::kCUDA)) {
            std::vector<float> gpu_score(1, -1.0F);
            loki::detection::snr_boxcar_3d(fold, w1, gpu_score, 1, nb,
                                           loki::Exec::cuda());
            REQUIRE_THAT(gpu_score[0], WithinAbs(cpu_score[0], 1e-4));
        }
    }
}

TEST_CASE("GLRT width with no valid window scores zero in the max", "[score]") {
    // Width 1 has valid windows, all with negative Z (min -0.143); width 2
    // has none (every two-bin window fails a variance floor). The empty
    // width scores 0, so the max over widths is 0 on every backend.
    constexpr SizeType nb = 8;
    const std::vector<SizeType> widths{1, 2};
    std::vector<float> fold(2 * nb, 0.0F);
    fold[0]      = 1.0F;
    fold[nb]     = 0.98F;
    fold[nb + 1] = 0.02F;
    std::vector<float> per_width(widths.size(), -1.0F);
    loki::detection::snr_boxcar_3d(fold, widths, per_width, 1, nb,
                                   loki::Exec::cpu(1));
    REQUIRE(per_width[0] < 0.0F);
    REQUIRE(per_width[1] == 0.0F);
    std::vector<float> cpu_max(1, -1.0F);
    loki::detection::snr_boxcar_3d_max(fold, widths, cpu_max, 1, nb,
                                       loki::Exec::cpu(1));
    REQUIRE(cpu_max[0] == 0.0F);
    if (loki::is_available(loki::Backend::kCUDA)) {
        std::vector<float> gpu_per_width(widths.size(), -1.0F);
        loki::detection::snr_boxcar_3d(fold, widths, gpu_per_width, 1, nb,
                                       loki::Exec::cuda());
        REQUIRE_THAT(gpu_per_width[0], WithinAbs(per_width[0], 1e-5));
        REQUIRE(gpu_per_width[1] == 0.0F);
        std::vector<float> gpu_max(1, -1.0F);
        loki::detection::snr_boxcar_3d_max(fold, widths, gpu_max, 1, nb,
                                           loki::Exec::cuda());
        REQUIRE(gpu_max[0] == 0.0F);
    }
}

TEST_CASE("Boxcar scorers reject out-of-range and empty width lists",
          "[score]") {
    constexpr SizeType nb = 16;
    const std::vector<float> fold(2 * nb, 1.0F);
    std::vector<float> score(1, 0.0F);
    for (const SizeType bad : {SizeType{0}, nb}) {
        const std::vector<SizeType> widths{bad};
        REQUIRE_THROWS_AS(loki::detection::snr_boxcar_3d(
                              fold, widths, score, 1, nb, loki::Exec::cpu(1)),
                          std::invalid_argument);
        REQUIRE_THROWS_AS(loki::detection::snr_boxcar_3d_max(
                              fold, widths, score, 1, nb, loki::Exec::cpu(1)),
                          std::invalid_argument);
    }
    if (loki::is_available(loki::Backend::kCUDA)) {
        const std::vector<SizeType> none;
        std::vector<float> empty_scores;
        REQUIRE_THROWS(loki::detection::snr_boxcar_3d(
            fold, none, empty_scores, 1, nb, loki::Exec::cuda()));
    }
}

TEST_CASE("snr_boxcar_3d_max with a score mode matches across backends",
          "[score][double_boxcar]") {
    using loki::detection::ScoreMode;
    constexpr SizeType nb        = 64;
    constexpr SizeType nprofiles = 8;
    const std::vector<SizeType> widths{1, 2, 4, 8, 12};
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<float> folds(nprofiles * 2 * nb);
    for (SizeType p = 0; p < nprofiles; ++p) {
        for (SizeType b = 0; b < nb; ++b) {
            folds[(p * 2 * nb) + b]      = normal(rng);
            folds[(p * 2 * nb) + nb + b] = 1.0F;
        }
    }
    std::vector<float> single(nprofiles);
    loki::detection::snr_boxcar_3d_max(folds, widths, single, nprofiles, nb,
                                       loki::Exec::cpu(1));
    // Mode overload with the single statistic: the same as the plain call.
    std::vector<float> via_mode(nprofiles);
    loki::detection::snr_boxcar_3d_max(folds, widths, via_mode, nprofiles, nb,
                                       ScoreMode::kBoxcarGlrt, 0.0F,
                                       loki::Exec::cpu(1));
    REQUIRE(via_mode == single);
    // Double mode: never below the single max; a huge penalty leaves it.
    std::vector<float> dbl(nprofiles);
    loki::detection::snr_boxcar_3d_max(folds, widths, dbl, nprofiles, nb,
                                       ScoreMode::kDoubleBoxcarGlrt, 0.0F,
                                       loki::Exec::cpu(1));
    std::vector<float> dbl_big(nprofiles);
    loki::detection::snr_boxcar_3d_max(folds, widths, dbl_big, nprofiles, nb,
                                       ScoreMode::kDoubleBoxcarGlrt, 1.0e6F,
                                       loki::Exec::cpu(1));
    for (SizeType p = 0; p < nprofiles; ++p) {
        CHECK(dbl[p] >= single[p] - 1e-5F);
        CHECK_THAT(dbl_big[p], WithinAbs(single[p], 1e-5));
    }
    REQUIRE_THROWS(loki::detection::snr_boxcar_3d_max(
        folds, widths, dbl, nprofiles, nb, ScoreMode::kDoubleBoxcarGlrt, -1.0F,
        loki::Exec::cpu(1)));
    REQUIRE_THROWS(loki::detection::snr_boxcar_3d_max(
        folds, widths, dbl, nprofiles, nb, ScoreMode::kDoubleBoxcarGlrt,
        std::nanf(""), loki::Exec::cpu(1)));
    if (loki::is_available(loki::Backend::kCUDA)) {
        std::vector<float> gpu(nprofiles);
        loki::detection::snr_boxcar_3d_max(folds, widths, gpu, nprofiles, nb,
                                           ScoreMode::kDoubleBoxcarGlrt, 0.0F,
                                           loki::Exec::cuda());
        for (SizeType p = 0; p < nprofiles; ++p) {
            CHECK_THAT(gpu[p], WithinAbs(dbl[p], 1e-5));
        }
    }
}

TEST_CASE("Host scorers reject empty and out-of-range widths", "[score]") {
    using namespace loki::detection;
    constexpr SizeType kNbins = 16;
    const std::vector<float> folds(2 * kNbins, 1.0F);
    const auto profile = std::span(folds).first(kNbins);
    std::vector<float> scores(4);
    for (const auto& widths :
         {std::vector<SizeType>{}, std::vector<SizeType>{0},
          std::vector<SizeType>{1, kNbins},
          std::vector<SizeType>{kNbins + 5}}) {
        CAPTURE(widths);
        const auto out = std::span(scores).first(widths.size());
        const auto one = std::span(scores).first(1);
        CHECK_THROWS_AS(snr_boxcar_1d(profile, widths, out),
                        std::invalid_argument);
        CHECK_THROWS_AS(snr_boxcar_2d(profile, widths, out, 1, kNbins),
                        std::invalid_argument);
        CHECK_THROWS_AS(snr_boxcar_2d_max(profile, widths, one, 1, kNbins),
                        std::invalid_argument);
        CHECK_THROWS_AS(snr_boxcar_3d(folds, widths, out, 1, kNbins),
                        std::invalid_argument);
        CHECK_THROWS_AS(snr_boxcar_3d_max(folds, widths, one, 1, kNbins),
                        std::invalid_argument);
        CHECK_THROWS_AS(snr_boxcar_3d_max(folds, widths, one, 1, kNbins,
                                          ScoreMode::kBoxcarGlrt, 0.0F),
                        std::invalid_argument);
        CHECK_THROWS_AS(BoxcarWidthsCache(widths, kNbins),
                        std::invalid_argument);
    }
}

TEST_CASE("A width cache serves the bin count it was built for", "[score]") {
    using namespace loki::detection;
    const std::vector<SizeType> widths = {1, 2, 4};
    BoxcarWidthsCache cache(widths, 16);
    CHECK(cache.nbins == 16);
    // More bins would run past its scratch, fewer would use wrong constants.
    for (const SizeType nbins : {SizeType{8}, SizeType{64}}) {
        CAPTURE(nbins);
        const std::vector<float> folds(2 * nbins, 1.0F);
        const auto profile = std::span(folds).first(nbins);
        std::vector<float> score(1);
        CHECK_THROWS_AS(snr_boxcar_max_with_cache(profile, nbins, cache),
                        std::invalid_argument);
        CHECK_THROWS_AS(
            snr_boxcar_threshold_with_cache(profile, nbins, cache, 5.0F),
            std::invalid_argument);
        CHECK_THROWS_AS(
            snr_boxcar_3d_max_with_cache(folds, score, 1, nbins, cache),
            std::invalid_argument);
    }
}
