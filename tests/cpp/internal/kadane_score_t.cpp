#include "lib/detection/kadane_score.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "loki/common/types.hpp"

using Catch::Matchers::WithinRel;

namespace loki {
namespace {

using detection::detail::kadane_snr;
using detection::detail::make_kadane_plan;

/// The largest S/N over every circular window of 1 to @p cap bins.
double dense_snr(const std::vector<float>& x, SizeType cap) {
    const SizeType n = x.size();
    double mean      = 0.0;
    for (const float v : x) {
        mean += static_cast<double>(v) / static_cast<double>(n);
    }
    double best = 0.0;
    for (SizeType i = 0; i < n; ++i) {
        double sum = 0.0;
        for (SizeType w = 1; w <= cap; ++w) {
            sum += static_cast<double>(x[(i + w - 1) % n]) - mean;
            best = std::max(best,
                            sum * std::sqrt(static_cast<double>(n) /
                                            static_cast<double>(w * (n - w))));
        }
    }
    return best;
}

} // namespace

TEST_CASE("Kadane passes the profiles that a boxcar of every width passes",
          "[kadane]") {
    constexpr double kThreshold = 5.0;
    const SizeType nbins = GENERATE(SizeType{16}, SizeType{64}, SizeType{256});
    const double ducy    = GENERATE(0.3, 0.45, 0.8);
    const auto cap = static_cast<SizeType>(ducy * static_cast<double>(nbins));
    CAPTURE(nbins, cap);
    auto plan = make_kadane_plan(nbins, cap, kThreshold);
    for (auto& scan : plan.scans) { // the guarantee is without a width limit
        scan.w_min = 1;
        scan.w_max = static_cast<uint32_t>(nbins - 1);
    }
    // The S/N that a window needs, in thresholds: at most 4 scans, u from
    // 1 bin to the widest or to half of the profile.
    const auto n        = static_cast<double>(nbins);
    const double widest = std::min(static_cast<double>(cap), n / 2.0);
    const double needed =
        std::cosh(0.5 * std::log(widest * (n - 1.0) / (n - widest)) / 8.0);
    std::mt19937 rng(3);
    std::normal_distribution<float> normal;
    std::uniform_int_distribution<SizeType> width(1, cap);
    std::vector<float> x(nbins);
    int npass = 0;
    for (int trial = 0; trial < 3000; ++trial) {
        const SizeType w = width(rng);
        std::ranges::generate(x, [&] { return normal(rng); });
        for (SizeType k = 0; k < w; ++k) {
            x[(nbins - 1 + k) % nbins] += static_cast<float>(
                kThreshold *
                std::sqrt(n / static_cast<double>(w * (nbins - w))));
        }
        if (dense_snr(x, cap) >= needed * kThreshold * (1.0 + 1e-5)) {
            ++npass;
            REQUIRE(kadane_snr(x.data(), plan, 1.0F) >= kThreshold);
        }
    }
    CHECK(npass > 1000);
}

TEST_CASE("Kadane scores are those of real windows, wrapped and wide ones too",
          "[kadane]") {
    const SizeType nbins = GENERATE(SizeType{16}, SizeType{50}, SizeType{64});
    const double ducy    = GENERATE(0.3, 0.5, 0.8);
    const auto cap = static_cast<SizeType>(ducy * static_cast<double>(nbins));
    CAPTURE(nbins, cap);
    // Noise at the S/N of an early stage.
    auto plan = make_kadane_plan(nbins, cap, 3.0);
    std::mt19937 rng(7);
    std::normal_distribution<float> normal;
    std::vector<float> x(nbins);
    double loss = 0.0;
    for (int trial = 0; trial < 500; ++trial) {
        std::ranges::generate(x, [&] { return normal(rng); });
        const double dense = dense_snr(x, cap);
        const double got   = kadane_snr(x.data(), plan, 1.0F);
        REQUIRE(got <= dense * (1.0 + 1e-5));
        loss += (dense - got) / 500.0;
    }
    CHECK(loss < 0.05);
    // A box of S/N 12 or more across the last bin, at every width.
    plan = make_kadane_plan(nbins, cap, 12.0);
    for (SizeType w = 1; w <= cap; ++w) {
        CAPTURE(w);
        const double height = 12.0 / std::sqrt(static_cast<double>(w));
        std::ranges::fill(x, 0.0F);
        for (SizeType k = 0; k < w; ++k) {
            x[(nbins - 1 + k) % nbins] = static_cast<float>(height);
        }
        CHECK_THAT(static_cast<double>(kadane_snr(x.data(), plan, 1.0F)),
                   WithinRel(dense_snr(x, cap), 1e-5));
    }
}

} // namespace loki
