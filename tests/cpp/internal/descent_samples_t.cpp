#include "lib/detection/descent_samples.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "loki/common/types.hpp"

// The descent's incremental counts against plain recounts of whole schedules.

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
using loki::SizeType;
namespace detail = loki::detection::detail;

namespace {

constexpr SizeType kNstages         = 9;
constexpr float kStep               = 0.25F;
const std::vector<float> kBranching = {2.0F, 3.0F, 1.0F, 1.5F, 2.0F,
                                       1.0F, 1.0F, 2.5F, 1.2F};

std::vector<float> random_scores(SizeType n, float slope, uint32_t seed) {
    std::mt19937 gen(seed);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<float> out(kNstages * n);
    for (SizeType i = 0; i < out.size(); ++i) {
        out[i] = normal(gen) + (slope * static_cast<float>(i / n));
    }
    return out;
}

detail::NoiseGenealogy random_genealogy(SizeType n) {
    detail::NoiseGenealogy out{.ntrials   = n,
                               .scores    = random_scores(n, 0.0F, 11),
                               .parent    = std::vector<uint32_t>(kNstages * n),
                               .pass_rate = {}};
    std::mt19937 gen(12);
    std::uniform_int_distribution<uint32_t> slot(0,
                                                 static_cast<uint32_t>(n - 1));
    std::ranges::generate(out.parent, [&] { return slot(gen); });
    for (SizeType s = 0; s < kNstages; ++s) {
        out.pass_rate.push_back(0.5 + (0.05 * static_cast<double>(s)));
    }
    return out;
}

/// 1 + sum_s B_s n_{s-1} + w n_{M-1}, following every slot to its root.
double brute_cost(const detail::NoiseGenealogy& bank,
                  std::span<const float> g,
                  double w_terminal) {
    const SizeType n = bank.ntrials;
    double cost      = 1.0 + static_cast<double>(kBranching[0]);
    double unit      = 1.0 / static_cast<double>(n);
    for (SizeType s = 0; s < kNstages; ++s) {
        unit *= static_cast<double>(kBranching[s]);
        SizeType alive = 0;
        for (SizeType t = 0; t < n; ++t) {
            SizeType slot = t;
            SizeType k    = s;
            bool ok       = bank.scores[(k * n) + slot] > g[k];
            while (ok && k > 0) {
                --k;
                slot = bank.parent[(k * n) + slot];
                ok   = bank.scores[(k * n) + slot] > g[k];
            }
            alive += ok ? 1 : 0;
        }
        cost += (s + 1 < kNstages ? static_cast<double>(kBranching[s + 1])
                                  : w_terminal) *
                unit * static_cast<double>(alive);
        unit *= bank.pass_rate[s];
    }
    return cost;
}

std::vector<float>
moved(std::span<const float> g, const detail::Block& block, float shift) {
    std::vector<float> out(g.begin(), g.end());
    for (SizeType s = block.a; s < block.b; ++s) {
        out[s] += shift;
    }
    return out;
}

} // namespace

TEST_CASE("NoiseBank counts the cost of a schedule and of its block moves",
          "[thresholds][descent]") {
    // Below, at and off the tile and vector sizes.
    const SizeType n = GENERATE(SizeType{7}, SizeType{256}, SizeType{1003});
    constexpr double kWeight = 0.7;
    const auto genealogy     = random_genealogy(n);
    detail::NoiseBank bank(genealogy, kBranching, kWeight);
    const std::vector<float> down(kNstages, kStep);

    std::vector<float> g = {-0.9F, -0.7F, -1.2F, -0.8F, -0.6F,
                            -1.0F, -0.9F, -0.5F, -0.7F};
    REQUIRE_THAT(bank.evaluate(g, kStep),
                 WithinRel(brute_cost(genealogy, g, kWeight), 1e-12));
    bank.accept(g);
    // A second schedule, and a rejected one that must leave no trace.
    g = moved(g, {2, 5}, 0.15F);
    REQUIRE_THAT(bank.evaluate(g, kStep),
                 WithinRel(brute_cost(genealogy, g, kWeight), 1e-12));
    bank.accept(g);
    bank.evaluate(moved(g, {0, kNstages}, 0.4F), kStep);
    bank.reject();

    const double cost = brute_cost(genealogy, g, kWeight);
    for (const SizeType size :
         {SizeType{1}, SizeType{2}, SizeType{4}, kNstages}) {
        for (const SizeType offset : {SizeType{0}, size / 2}) {
            const auto blocks = detail::make_blocks(kNstages, size, offset);
            std::vector<double> up;
            std::vector<double> dn;
            bank.block_deltas(blocks, kStep, down, up, dn, /*nthreads=*/1);
            REQUIRE(up.size() == blocks.size());
            REQUIRE(dn.size() == blocks.size());
            for (SizeType k = 0; k < blocks.size(); ++k) {
                CAPTURE(n, size, offset, k);
                const auto above = moved(g, blocks[k], kStep);
                const auto below = moved(g, blocks[k], -kStep);
                REQUIRE_THAT(
                    up[k],
                    WithinAbs(brute_cost(genealogy, above, kWeight) - cost,
                              1e-10 * cost));
                REQUIRE_THAT(
                    dn[k],
                    WithinAbs(brute_cost(genealogy, below, kWeight) - cost,
                              1e-10 * cost));
            }
        }
    }
}

TEST_CASE("SignalSample counts the Pd of a schedule and of its block moves",
          "[thresholds][descent]") {
    constexpr SizeType kN = 1003;
    const auto scores     = random_scores(kN, 0.3F, 13);
    detail::SignalSample sample(scores, kNstages, kN);
    const auto brute_pd = [&](std::span<const float> g) {
        SizeType count = 0;
        for (SizeType t = 0; t < kN; ++t) {
            bool ok = true;
            for (SizeType s = 0; s < kNstages; ++s) {
                ok = ok && scores[(s * kN) + t] > g[s];
            }
            count += ok ? 1 : 0;
        }
        return static_cast<double>(count) / static_cast<double>(kN);
    };
    std::vector<float> g(kNstages);
    for (SizeType s = 0; s < kNstages; ++s) {
        g[s] = (0.3F * static_cast<float>(s)) - 1.1F;
    }
    REQUIRE_THAT(sample.pd(g), WithinAbs(brute_pd(g), 1e-12));

    sample.prepare_pass(moved(g, {0, kNstages}, -kStep - 0.05F));
    REQUIRE_THAT(sample.pd_active(g), WithinAbs(brute_pd(g), 1e-12));
    const std::vector<float> down(kNstages, kStep);
    for (const SizeType size : {SizeType{1}, SizeType{3}, kNstages}) {
        const auto blocks = detail::make_blocks(kNstages, size, 0);
        std::vector<double> up;
        std::vector<double> dn;
        sample.block_deltas(g, blocks, kStep, down, up, dn, /*nthreads=*/1);
        for (SizeType k = 0; k < blocks.size(); ++k) {
            CAPTURE(size, k);
            const double pd = brute_pd(g);
            REQUIRE_THAT(
                up[k],
                WithinAbs(brute_pd(moved(g, blocks[k], kStep)) - pd, 1e-12));
            REQUIRE_THAT(
                dn[k],
                WithinAbs(brute_pd(moved(g, blocks[k], -kStep)) - pd, 1e-12));
        }
    }

    // The largest common shift that keeps the target, the last stage fixed: to
    // one trial, because g + shift and score - g round differently.
    constexpr double kOneTrial = 1.001 / static_cast<double>(kN);
    for (const double target : {0.1, 0.3}) {
        CAPTURE(target);
        const float shift = sample.pin_shift(g, target, kNstages - 1);
        const detail::Block free_stages{0, kNstages - 1};
        REQUIRE(brute_pd(moved(g, free_stages, shift)) >= target - kOneTrial);
        REQUIRE(brute_pd(moved(g, free_stages, shift + 1e-3F)) <
                target + (2.0 * kOneTrial));
    }
}
