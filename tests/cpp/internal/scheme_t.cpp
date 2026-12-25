#include "lib/detection/scheme.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "loki/common/types.hpp"

#include "lib/detection/thresholds_engine.hpp"

using Catch::Matchers::WithinAbs;
using loki::SizeType;
namespace detail = loki::detection::detail;

TEST_CASE("derive_seed: nearby seeds and salts never share a sample",
          "[thresholds]") {
    std::vector<uint64_t> derived;
    for (uint64_t seed = 5096; seed < 5096 + 64; ++seed) {
        for (const uint64_t base :
             {0x5A9E0000ULL, 0xDE5C0000ULL, 0xDE5C1000ULL}) {
            for (uint64_t salt = base; salt < base + 16; ++salt) {
                derived.push_back(detail::derive_seed(seed, salt));
            }
        }
    }
    std::ranges::sort(derived);
    CHECK(std::ranges::adjacent_find(derived) == derived.end());
}

TEST_CASE("HostSignalBank margins are the worst stage of each trial",
          "[thresholds]") {
    // Two stages of three trials
    const detail::HostSignalBank bank({1.0F, 2.0F, 3.0F, 6.0F, 5.0F, 4.0F}, 3);
    const auto margins = bank.margins(std::vector<float>{0.5F, 4.0F});
    REQUIRE(margins == std::vector<float>{0.5F, 1.0F, 0.0F});
}

TEST_CASE("resample_zscores carries z-scores to another stage count",
          "[thresholds][descent]") {
    const std::vector<float> z = {2.0F, 0.0F, 1.0F, 3.0F};
    // The same count: unchanged
    REQUIRE(detail::resample_zscores(z, 4) == z);
    // Linear in the fractional stage position, the ends kept
    const auto longer = detail::resample_zscores(z, 7);
    REQUIRE(longer.size() == 7);
    const std::vector<float> expected = {2.0F, 1.0F, 0.0F, 0.5F,
                                         1.0F, 2.0F, 3.0F};
    for (SizeType s = 0; s < expected.size(); ++s) {
        CAPTURE(s);
        REQUIRE_THAT(longer[s], WithinAbs(expected[s], 1e-6));
    }
    const auto shorter = detail::resample_zscores(longer, 4);
    REQUIRE(shorter.size() == 4);
    for (SizeType s = 0; s < z.size(); ++s) {
        CAPTURE(s);
        REQUIRE_THAT(shorter[s], WithinAbs(z[s], 1e-6));
    }
    const auto two = detail::resample_zscores(z, 2);
    REQUIRE(two == std::vector<float>{2.0F, 3.0F});
    // Nothing to carry over: no start
    REQUIRE(detail::resample_zscores({}, 5).empty());
    REQUIRE(detail::resample_zscores(std::vector<float>{1.0F}, 5).empty());
    REQUIRE(detail::resample_zscores(z, 1).empty());
}
