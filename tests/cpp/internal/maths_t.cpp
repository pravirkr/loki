#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "loki/common/types.hpp"

#include "lib/detail/math.hpp"
#include "lib/detail/utils.hpp"

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
using loki::SizeType;

TEST_CASE("factorial", "[math]") {
    SECTION("Small integers") {
        REQUIRE(loki::math::factorial(0) == 1);
        REQUIRE(loki::math::factorial(1) == 1);
        REQUIRE(loki::math::factorial(5) == 120);
        REQUIRE(loki::math::factorial(10) == 3628800);
    }

    SECTION("Floating-point uses gamma") {
        REQUIRE_THAT(loki::math::factorial(4.0), WithinAbs(24.0, 1e-9));
        REQUIRE_THAT(loki::math::factorial(5.5),
                     WithinRel(287.8852778159886, 1e-9));
    }

    SECTION("Negative integer throws") {
        REQUIRE_THROWS_AS(loki::math::factorial(-5), std::invalid_argument);
    }
}

TEST_CASE("is_power_of_two", "[math]") {
    REQUIRE(loki::math::is_power_of_two(1));
    REQUIRE(loki::math::is_power_of_two(2));
    REQUIRE(loki::math::is_power_of_two(16384));
    REQUIRE_FALSE(loki::math::is_power_of_two(0));
    REQUIRE_FALSE(loki::math::is_power_of_two(3));
    REQUIRE_FALSE(loki::math::is_power_of_two(1023));
}

TEST_CASE("StatLookupTables exact reference", "[math]") {
    // Full table construction can overflow in Boost for extreme tail values;
    // smoke-test the exact reference helpers used to build the LUT.
    SECTION("norm_isf is finite at moderate minus_logsf") {
        REQUIRE(loki::utils::is_finite(
            loki::math::StatTables::exact_norm_isf(1.0F)));
    }

    SECTION("chi_sq_minus_logsf is finite for valid input") {
        REQUIRE(loki::utils::is_finite(
            loki::math::StatTables::exact_chi_sq_minus_logsf(5.0F, 4)));
    }

    SECTION("chi_sq_minus_logsf rejects invalid df") {
        REQUIRE_THROWS_AS(
            loki::math::StatTables::exact_chi_sq_minus_logsf(1.0F, 0),
            std::out_of_range);
    }
}

namespace {
template <typename T> void check_stat_tables() {
    using Tables = loki::math::StatLookupTables<T>;
    const Tables tables; // builds every entry, also in float
    // Chi-squared: the table row of df, at every df including the last.
    for (const loki::SizeType df : {1U, 2U, 16U, 63U, 64U}) {
        for (const double x : {1.0, 3.0, 40.25, 150.0}) {
            const double exact =
                Tables::exact_chi_sq_minus_logsf(static_cast<T>(x), df);
            const double table =
                tables.chi_sq_minus_logsf(static_cast<T>(x), df);
            INFO("df " << df << " chi_sq " << x);
            REQUIRE(loki::utils::is_finite(table));
            CHECK(std::abs(table - exact) <= 0.02 * std::abs(exact) + 1e-3);
        }
    }
    // Normal ISF: finite and increasing in minus_logsf, also below 0, in the
    // first table cell and beyond the table.
    double previous = std::numeric_limits<double>::lowest();
    for (const double m : {-5.0, -0.05, 0.0, 0.05, 0.1, 10.0, 400.0, 800.0}) {
        const double value = tables.norm_isf(static_cast<T>(m));
        INFO("minus_logsf " << m);
        REQUIRE(loki::utils::is_finite(value));
        CHECK(value > previous);
        previous = value;
    }
    CHECK(std::abs(tables.norm_isf(T(10)) - Tables::exact_norm_isf(T(10))) <
          1e-3);
}
} // namespace

TEST_CASE("StatLookupTables builds and interpolates its tables", "[math]") {
    check_stat_tables<float>();
    check_stat_tables<double>();
}

TEST_CASE("PCG32", "[math]") {
    SECTION("Fixed seed is deterministic") {
        loki::math::PCG32 rng_a(42U, 7U);
        loki::math::PCG32 rng_b(42U, 7U);
        for (int i = 0; i < 16; ++i) {
            REQUIRE(rng_a() == rng_b());
        }
    }

    SECTION("Different seeds diverge") {
        loki::math::PCG32 rng_a(1U);
        loki::math::PCG32 rng_b(2U);
        REQUIRE(rng_a() != rng_b());
    }
}

TEST_CASE("NormalSampler::generate draws one table normal per word", "[math]") {
    // Every length around the vector widths, and one long enough for the
    // table's tail cells (one word in 2^15).
    const float* lut            = loki::math::NormalSampler::lut().data();
    std::vector<SizeType> sizes = {SizeType{1} << 18U};
    for (SizeType n = 0; n <= 70; ++n) {
        sizes.push_back(n);
    }
    for (const SizeType n : sizes) {
        CAPTURE(n);
        auto rng = loki::math::make_keyed_pcg32(7, 1, 2, 3, 0, n);
        auto ref = rng;
        std::vector<float> got(n);
        loki::math::NormalSampler::generate(rng, got, 0.5F, 1.25F);
        SizeType ntail = 0;
        SizeType nbad  = 0;
        for (const float x : got) {
            const float z =
                loki::math::normal_from_lut(ref(), lut, 0.5F, 1.25F);
            ntail += std::abs(z - 0.5F) > 4.17F * 1.25F ? 1 : 0;
            nbad += std::bit_cast<uint32_t>(x) == std::bit_cast<uint32_t>(z)
                        ? 0
                        : 1;
        }
        REQUIRE(nbad == 0);
        REQUIRE(rng.state() == ref.state());
        REQUIRE((n < 1000 || ntail > 0));
    }
}

TEST_CASE("NormalSampler", "[math]") {
    SECTION("Produces finite samples with fixed seed") {
        loki::math::PCG32 rng(12345U);
        std::vector<float> samples(128);
        loki::math::NormalSampler::generate(rng, samples, 2.0F, 0.5F);
        REQUIRE(std::ranges::all_of(
            samples, [](float s) { return loki::utils::is_finite(s); }));
        const float mean =
            std::accumulate(samples.begin(), samples.end(), 0.0F) /
            static_cast<float>(samples.size());
        REQUIRE_THAT(mean, WithinAbs(2.0F, 0.5F));
    }

    SECTION("Draws depend only on the stream") {
        loki::math::PCG32 rng_a(7U, 3U);
        loki::math::PCG32 rng_b(7U, 3U);
        std::vector<float> a(64);
        std::vector<float> b(64);
        loki::math::NormalSampler::generate(rng_a, a, 0.0F, 1.0F);
        loki::math::NormalSampler::generate(rng_b, b, 0.0F, 1.0F);
        REQUIRE(a == b);
    }

    SECTION("Neighbouring keyed streams are independent") {
        // Keys that differ in one field by one are the riskiest case for
        // correlated streams. Fixed seed, so the bounds are deterministic.
        constexpr SizeType kStreams = 256;
        constexpr SizeType kDraws   = 4096;
        const auto draws            = [](auto make) {
            std::vector<std::vector<float>> out(kStreams,
                                                std::vector<float>(kDraws));
            for (SizeType k = 0; k < kStreams; ++k) {
                auto rng = make(static_cast<uint32_t>(k));
                loki::math::NormalSampler::generate(rng, out[k], 0.0F, 1.0F);
            }
            return out;
        };
        const auto corr = [](const std::vector<float>& a,
                             const std::vector<float>& b) {
            double sab = 0.0;
            double saa = 0.0;
            double sbb = 0.0;
            for (SizeType i = 0; i < a.size(); ++i) {
                sab += static_cast<double>(a[i]) * b[i];
                saa += static_cast<double>(a[i]) * a[i];
                sbb += static_cast<double>(b[i]) * b[i];
            }
            return sab / std::sqrt(saa * sbb);
        };
        const auto by_target = draws([](uint32_t k) {
            return loki::math::make_keyed_pcg32(42U, 5U, 3U, 7U, 0U, k);
        });
        const auto by_parent = draws([](uint32_t k) {
            return loki::math::make_keyed_pcg32(42U, 5U, 3U, k, 0U, 0U);
        });
        const auto by_branch = draws([](uint32_t k) {
            return loki::math::make_keyed_pcg32(42U, 5U, 3U, 7U, 1U, k);
        });
        // One correlation has sd 1/sqrt(4096) ~ 0.016; 0.08 is 5 sd.
        constexpr double kMaxCorr = 0.08;
        double sum                = 0.0;
        double sum2               = 0.0;
        for (SizeType k = 0; k < kStreams; ++k) {
            if (k + 1 < kStreams) {
                CHECK(std::abs(corr(by_target[k], by_target[k + 1])) <
                      kMaxCorr);
                CHECK(std::abs(corr(by_parent[k], by_parent[k + 1])) <
                      kMaxCorr);
            }
            // H0 vs H1 of the same item
            CHECK(std::abs(corr(by_target[k], by_branch[k])) < kMaxCorr);
            for (const float x : by_target[k]) {
                sum += x;
                sum2 += static_cast<double>(x) * x;
            }
        }
        // Pooled moments of 2^20 samples: sd(mean) ~ 0.001, sd(var) ~ 0.0014.
        const auto n     = static_cast<double>(kStreams * kDraws);
        const double mu  = sum / n;
        const double var = (sum2 / n) - (mu * mu);
        CHECK(std::abs(mu) < 0.005);
        CHECK(std::abs(var - 1.0) < 0.01);
    }

    SECTION("The tails follow N(0, 1) out to 5.5 sigma, on both sides") {
        const float* lut = loki::math::NormalSampler::lut().data();
        const auto draw  = [lut](uint32_t r) {
            return loki::math::normal_from_lut(r, lut, 0.0F, 1.0F);
        };
        // The draw rises with the word, so bisection gives the exact number
        // of the 2^32 words above x.
        const auto words_above = [&draw](float x) {
            uint64_t lo = 0; // draw(lo) <= x
            uint64_t hi = std::numeric_limits<uint32_t>::max();
            while (hi - lo > 1) {
                const uint64_t mid = lo + ((hi - lo) / 2);
                (draw(static_cast<uint32_t>(mid)) > x ? hi : lo) = mid;
            }
            return static_cast<double>((uint64_t{1} << 32U) - hi);
        };
        for (const float x : {0.0F, 0.5F, 1.0F, 2.0F, 3.0F, 4.0F, 4.1F, 4.17F,
                              4.2F, 4.3255F, 4.4F, 4.75F, 5.0F, 5.25F, 5.5F}) {
            CAPTURE(x);
            const double expected =
                0x1p32 * 0.5 *
                std::erfc(static_cast<double>(x) / std::numbers::sqrt2);
            const double right = words_above(x);
            const double left  = 0x1p32 - words_above(-x);
            CHECK(std::abs(right - expected) < 1.0 + (0.01 * expected));
            CHECK(std::abs(left - expected) < 1.0 + (0.01 * expected));
        }
        CHECK(draw(std::numeric_limits<uint32_t>::max()) > 6.0F);
    }

    SECTION("Draws of complementary words are exactly opposite") {
        const float* lut = loki::math::NormalSampler::lut().data();
        const auto draw  = [lut](uint32_t r) {
            return loki::math::normal_from_lut(r, lut, 0.0F, 1.0F);
        };
        SizeType asymmetric = 0;
        SizeType decreasing = 0;
        // Every word of the tail and of the first interpolated cells, then a
        // stride through the rest of the lower half.
        float previous = draw(0U);
        for (uint32_t r = 0; r < (1U << 31U);
             r += r < (1U << 18U) ? 1U : 4099U) {
            const float z = draw(r);
            asymmetric += draw(~r) != -z ? 1U : 0U;
            decreasing += z < previous ? 1U : 0U;
            previous = z;
        }
        CHECK(asymmetric == 0);
        CHECK(decreasing == 0);
        CHECK(previous < 0.0F);
    }

    SECTION("uniform_index stays within bounds") {
        loki::math::PCG32 rng(99U);
        for (int i = 0; i < 100; ++i) {
            const auto idx = loki::math::NormalSampler::uniform_index(rng, 7);
            REQUIRE(idx <= 7);
        }
    }
}
