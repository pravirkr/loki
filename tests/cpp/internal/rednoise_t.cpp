#include "lib/io/rednoise.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "loki/common/types.hpp"
#include "loki/io/preprocess.hpp"

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
using Catch::Matchers::WithinULP;
using loki::SizeType;
namespace pd = loki::io::detail;

TEST_CASE("rednoise: decimation block and octave count", "[io][rednoise]") {
    CHECK(pd::decimation_block(1e-3) == 4);
    CHECK(pd::decimation_block(64e-6) == 64);
    CHECK(pd::decimation_block(60.235294e-6) == 64);
    CHECK(pd::decimation_block(1.0 / 200.0) == 0);
    // 2^19 samples: W = 100 s at 1 ms keeps 14 scales, W = 20 s 12.
    CHECK(pd::octave_count(SizeType{1} << 19U, 12.5 / 1e-3) == 14);
    CHECK(pd::octave_count(SizeType{1} << 19U, 2.5 / 1e-3) == 12);
    CHECK(pd::octave_count(SizeType{1} << 18U, 12.5 / 1e-3) == 13);
    CHECK(pd::gate_table_threshold(SizeType{1} << 19U, 14).has_value());
    CHECK_FALSE(pd::gate_table_threshold(100000, 12).has_value());
}

TEST_CASE("rednoise: gate table covers validated K and N domain",
          "[io][rednoise]") {
    CHECK(pd::kGateTableVersion == "v2-k-varnorm-2026-12-13");

    // Out-of-domain K and N return empty (never extrapolate).
    CHECK_FALSE(pd::gate_table_threshold(SizeType{1} << 20U, 11).has_value());
    CHECK_FALSE(pd::gate_table_threshold(SizeType{1} << 26U, 21).has_value());
    CHECK_FALSE(pd::gate_table_threshold(SizeType{1} << 20U, 0).has_value());
    CHECK_FALSE(
        pd::gate_table_threshold((SizeType{1} << 18U) - 1, 12).has_value());
    CHECK_FALSE(
        pd::gate_table_threshold((SizeType{1} << 27U) + 1, 16).has_value());
    // Exact kMinLevel * 2^(K - 1) lower edge.
    CHECK_FALSE(
        pd::gate_table_threshold((SizeType{48} << 13U) - 1, 14).has_value());
    CHECK(pd::gate_table_threshold(SizeType{48} << 13U, 14) == 18.4748);
    CHECK_FALSE(
        pd::gate_table_threshold((SizeType{48} << 19U) - 1, 20).has_value());
    CHECK(pd::gate_table_threshold(SizeType{48} << 19U, 20) == 23.0164);
    CHECK(pd::gate_table_threshold(SizeType{1} << 27U, 20) == 23.0164);

    // Production powers of two 2^23..2^26 share the asymptotic K threshold.
    for (unsigned p = 23; p <= 26; ++p) {
        const SizeType n = SizeType{1} << p;
        CHECK(pd::gate_table_threshold(n, 16) == 20.3559);
        CHECK(pd::gate_table_threshold(n, 18) == 22.2218);
    }

    // Non-power-of-two lengths at 64 us and 49.152 us.
    const SizeType n_a = 8700001;
    CHECK(pd::octave_count(n_a, 20.0 / 8.0 / 64e-6) == 16);
    CHECK(pd::octave_count(n_a, 100.0 / 8.0 / 64e-6) == 18);
    CHECK(pd::gate_table_threshold(n_a, 16) == 20.3559);
    CHECK(pd::gate_table_threshold(n_a, 18) == 22.2218);

    const SizeType n_b = 73000001;
    CHECK(pd::octave_count(n_b, 20.0 / 8.0 / 49.152e-6) == 16);
    CHECK(pd::octave_count(n_b, 100.0 / 8.0 / 49.152e-6) == 18);
    CHECK(pd::gate_table_threshold(n_b, 16) == 20.3559);
    CHECK(pd::gate_table_threshold(n_b, 18) == 22.2218);
}

TEST_CASE("rednoise: validity-weighted octave variances preserve unmasked and "
          "masked white noise",
          "[io][rednoise]") {
    // Unmasked data: the validity weights reduce to 1 / sqrt(6). The two
    // expressions round differently (fast-math reciprocals, and 1 / median of
    // chi^2_1 as a factor), by at most 5 ULP over 300 draws.
    {
        const SizeType n = SizeType{1} << 16U;
        std::mt19937_64 rng(17);
        std::normal_distribution<float> nd(0.0F, 1.0F);
        std::vector<float> z(n);
        for (auto& v : z) {
            v = nd(rng);
        }
        const std::vector<std::uint8_t> mask(n, 1U);
        const auto o = pd::octave_variances(z, mask, 1024.0);
        std::vector<double> d2(n - 2);
        for (SizeType i = 0; i + 2 < n; ++i) {
            const double d = (static_cast<double>(z[i + 2]) -
                              (2.0 * static_cast<double>(z[i + 1])) +
                              static_cast<double>(z[i])) /
                             std::sqrt(6.0);
            d2[i]          = d * d;
        }
        const SizeType h = d2.size() / 2;
        std::nth_element(d2.begin(),
                         d2.begin() + static_cast<std::ptrdiff_t>(h), d2.end());
        const double hi = d2[h];
        const double lo = *std::max_element(
            d2.begin(), d2.begin() + static_cast<std::ptrdiff_t>(h));
        const double direct_var = 0.5 * (lo + hi) / 0.454936423119572;
        CHECK_THAT(o.var[0], WithinULP(direct_var, 8));
    }

    // 3% scattered single-sample masking keeps coarse octaves flat and below
    // the white-noise gate threshold (unnormalised sqrt(6) inflates this).
    {
        const SizeType n = SizeType{1} << 19U;
        std::mt19937_64 rng(23);
        std::normal_distribution<float> nd(0.0F, 1.0F);
        std::uniform_real_distribution<double> ud(0.0, 1.0);
        std::vector<float> z(n);
        std::vector<std::uint8_t> mask(n, 1U);
        for (SizeType i = 0; i < n; ++i) {
            z[i] = nd(rng);
            if (ud(rng) < 0.03) {
                mask[i] = 0U;
            }
        }
        auto o = pd::octave_variances(z, mask, 12.5 / 1e-3);
        REQUIRE(o.scale.size() == 14);
        REQUIRE(pd::normalise_octaves(o));
        const auto thr = pd::gate_table_threshold(n, 14);
        REQUIRE(thr.has_value());
        CHECK(pd::gate_statistic(o) < *thr);
        // The same draw unmasked. A median of few coarse triples scatters:
        // over 64 draws the sd is ~2.6 sqrt(2^j / n) per octave and ~1.5
        // sqrt(2^j / n) for masked minus unmasked, with no bias in either
        // (means within 0.006 of 1 and of 0 up to j = 9). Tolerances are
        // four of those sds.
        auto u = pd::octave_variances(z, std::vector<std::uint8_t>(n, 1U),
                                      12.5 / 1e-3);
        REQUIRE(pd::normalise_octaves(u));
        for (SizeType j = 0; j < 10; ++j) {
            const double r = std::sqrt(std::ldexp(1.0, static_cast<int>(j)) /
                                       static_cast<double>(n));
            CHECK_THAT(o.var[j], WithinAbs(1.0, 4.0 * 2.6 * r));
            CHECK_THAT(o.var[j], WithinAbs(u.var[j], 4.0 * 1.5 * r));
        }
    }
}

TEST_CASE("rednoise: octave variances of white noise are flat",
          "[io][rednoise]") {
    const SizeType n = SizeType{1} << 16U;
    std::mt19937_64 rng(9);
    std::normal_distribution<float> nd(0.0F, 1.0F);
    std::vector<float> z(n);
    for (auto& v : z) {
        v = nd(rng);
    }
    std::vector<std::uint8_t> mask(n, 1U);
    auto o = pd::octave_variances(z, mask, 1024.0);
    REQUIRE(o.scale.size() == 11);
    REQUIRE(pd::normalise_octaves(o));
    // Scales with many differences read 1 (median of ~n / 2^j values).
    for (SizeType j = 0; j < 6; ++j) {
        CHECK_THAT(o.var[j], WithinAbs(1.0, 0.1));
    }
    // A masked half costs counts, not scales.
    std::fill(mask.begin(), mask.begin() + (n / 2), std::uint8_t{0});
    const auto h = pd::octave_variances(z, mask, 1024.0);
    CHECK(h.scale.size() == 11);
    CHECK_THAT(h.count[0], WithinAbs(static_cast<double>(n / 2) - 2, 1.0));
}

TEST_CASE("rednoise: kernel constant and fit of an exact power law",
          "[io][rednoise]") {
    // c(alpha) is the alpha-th inverse moment of a normalised kernel.
    CHECK_THAT(pd::power_law_kernel(0.0), WithinRel(1.0, 1e-9));
    const double dt = 1e-3;
    const loki::io::PsdModel truth{.f_knee = 2.0, .alpha = 3.0};
    pd::OctaveStats o;
    for (int j = 0; j < 14; ++j) {
        const double b = std::ldexp(1.0, j);
        o.scale.push_back(b);
        o.var.push_back(1.0 + (pd::power_law_kernel(truth.alpha) *
                               std::pow(truth.f_knee * b * dt, truth.alpha)));
        o.count.push_back(static_cast<double>(1U << (19 - j)));
    }
    const auto m = pd::fit_power_law(o, dt);
    CHECK_THAT(m.alpha, WithinAbs(3.0, 0.01));
    CHECK_THAT(m.f_knee, WithinRel(2.0, 0.01));
}

TEST_CASE("rednoise: low-pass designs meet the 2 % error bound",
          "[io][rednoise]") {
    for (const double k : {0.05, 2.0, 20.0}) {
        for (const double a : {1.0, 2.0, 3.0, 4.0, 4.5}) {
            for (const double h : {0.03, 0.15}) {
                const auto d = pd::design_lowpass(1.0 / 250.0,
                                                  {.f_knee = k, .alpha = a}, h);
                INFO("k " << k << " alpha " << a << " h " << h << " err "
                          << d.error);
                CHECK(d.ok);
                CHECK(d.error < 0.02);
            }
        }
    }
}

TEST_CASE("rednoise: the low-pass of a constant is the constant",
          "[io][rednoise]") {
    const auto d =
        pd::design_lowpass(1.0 / 250.0, {.f_knee = 2.0, .alpha = 3.0}, 0.03);
    REQUIRE(d.ok);
    const std::vector<double> zb(20000, 1.5);
    const auto l = pd::lowpass_remove(zb, 1.0 / 250.0, 0.03, d);
    for (const double v : l) {
        REQUIRE_THAT(v, WithinAbs(1.5, 1e-9));
    }
}

TEST_CASE("rednoise: anchored fill", "[io][rednoise]") {
    std::vector<double> v{1, 1, 1, 0, 0, 0, 5, 5, 5};
    const std::vector<std::uint8_t> have{1, 1, 1, 0, 0, 0, 1, 1, 1};
    pd::anchored_fill(v, have);
    // Anchors: mean 1 at position 1, mean 5 at position 7.
    CHECK_THAT(v[3], WithinAbs(1.0 + (4.0 * 2.0 / 6.0), 1e-12));
    CHECK_THAT(v[5], WithinAbs(1.0 + (4.0 * 4.0 / 6.0), 1e-12));
    CHECK(v[0] == 1.0);
    CHECK(v[8] == 5.0);
}

TEST_CASE("rednoise: gate shape metrics", "[io][rednoise]") {
    SECTION("monotone power law passes") {
        const double dt = 1e-3;
        pd::OctaveStats o;
        for (int j = 0; j < 14; ++j) {
            const double b = std::ldexp(1.0, j);
            o.scale.push_back(b);
            o.var.push_back(1.0 + (pd::power_law_kernel(2.0) *
                                   std::pow(2.0 * b * dt, 2.0)));
            o.count.push_back(static_cast<double>(1U << (19 - j)));
        }
        const auto sm = pd::gate_shape_metrics(o);
        CHECK(sm.z_drop == 0.0);
        CHECK(sm.z_slope > pd::kGateShapeSlopeMin);
        CHECK(pd::gate_shape_passes(sm));
    }
    SECTION("pulsar bump with post-peak drop fails z_drop") {
        pd::OctaveStats o;
        const std::vector<double> vars{1.0,  1.0,  1.0,  1.02, 1.04, 1.08, 1.15,
                                       1.25, 1.40, 1.60, 1.90, 2.50, 0.80};
        for (SizeType j = 0; j < vars.size(); ++j) {
            o.scale.push_back(std::ldexp(1.0, static_cast<int>(j)));
            o.var.push_back(vars[j]);
            o.count.push_back(static_cast<double>(1U << (19 - j)));
        }
        const auto sm = pd::gate_shape_metrics(o);
        CHECK(sm.z_drop >= pd::kGateShapeDropMax);
        CHECK_FALSE(pd::gate_shape_passes(sm));
    }
    SECTION("flat shallow tilt fails z_slope") {
        pd::OctaveStats o;
        for (int j = 0; j < 14; ++j) {
            o.scale.push_back(std::ldexp(1.0, j));
            o.var.push_back(j < 3 ? 1.0 : 1.02);
            o.count.push_back(static_cast<double>(1U << (19 - j)));
        }
        const auto sm = pd::gate_shape_metrics(o);
        CHECK_THAT(sm.z_drop, WithinAbs(0.0, 1e-12));
        CHECK(sm.z_slope <= pd::kGateShapeSlopeMin);
        CHECK_FALSE(pd::gate_shape_passes(sm));
    }
    SECTION("short arrays are handled cleanly") {
        for (const SizeType k : {SizeType{0}, SizeType{3}, SizeType{4}}) {
            pd::OctaveStats o;
            o.scale.assign(k, 1.0);
            o.var.assign(k, 2.0);
            o.count.assign(k, 1000.0);
            const auto sm = pd::gate_shape_metrics(o);
            CHECK(sm.z_drop == 0.0);
            CHECK(sm.z_slope == 0.0);
            CHECK_FALSE(pd::gate_shape_passes(sm));
        }
    }
}

TEST_CASE("rednoise: predicted boxcar null std", "[io][rednoise]") {
    SECTION("analytical alpha = 2 values") {
        const double duty = 0.2;
        const double f0   = 0.1;
        const double fk   = 1.0;
        // Single harmonic when f_nyq < 2 * f0.
        const double s1 = std::sin(std::numbers::pi * duty);
        const double w1 =
            (2.0 * s1 * s1) /
            (std::numbers::pi * std::numbers::pi * duty * (1.0 - duty));
        const double expect1 = std::sqrt(1.0 + (w1 * (fk / f0) * (fk / f0)));
        CHECK_THAT(pd::predicted_boxcar_null_std({.f_knee = fk, .alpha = 2.0},
                                                 f0, 0.15, duty, 128),
                   WithinRel(expect1, 1e-12));
        // Full sum matches closed-form pi^2 / 3 * d * (1 - d) * (fk / f0)^2.
        const double expect_full =
            std::sqrt(1.0 + ((std::numbers::pi * std::numbers::pi / 3.0) *
                             duty * (1.0 - duty) * (fk / f0) * (fk / f0)));
        CHECK_THAT(pd::predicted_boxcar_null_std({.f_knee = fk, .alpha = 2.0},
                                                 f0, 500.0, duty, 128),
                   WithinRel(expect_full, 1e-5));
    }
    SECTION("benefit gate separates shallow tilt from true red noise") {
        const double weak = pd::predicted_boxcar_null_std(
            {.f_knee = 0.05, .alpha = 1.0}, 0.15, 500.0);
        CHECK(weak <= pd::kGateBenefitStdMin);
        CHECK_FALSE(pd::gate_benefit_passes(weak));

        const double red = pd::predicted_boxcar_null_std(
            {.f_knee = 2.0, .alpha = 2.0}, 0.03, 500.0);
        CHECK(red > pd::kGateBenefitStdMin);
        CHECK(pd::gate_benefit_passes(red));

        CHECK(pd::predicted_boxcar_null_std({.f_knee = 0.0, .alpha = 2.0}, 0.03,
                                            500.0) == 1.0);
        CHECK(pd::predicted_boxcar_null_std({.f_knee = 2.0, .alpha = 2.0},
                                            500.0, 500.0) == 1.0);
    }
}
