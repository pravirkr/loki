#include "lib/cpu/lane_scorer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <tuple>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "loki/common/types.hpp"

#include "lib/cpu/boxcar_kernels.hpp"

namespace loki {
namespace {

using namespace detection::detail; // NOLINT(google-build-using-namespace)

using Hits = std::vector<std::tuple<SizeType, SizeType, float>>;

/// 16 profiles in lane layout: noise, every other lane with a pulse of up to
/// @p cap bins, on a baseline of @p base sigma per bin.
struct Group {
    std::vector<float> e;
    std::vector<float> v;

    Group(SizeType nbins, SizeType cap, float base, int pattern, unsigned seed)
        : e(nbins * kLaneGroup),
          v(nbins * kLaneGroup) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> normal;
        for (SizeType l = 0; l < kLaneGroup; ++l) {
            const SizeType first = rng() % nbins;
            const SizeType w     = 1 + (rng() % cap);
            for (SizeType j = 0; j < nbins; ++j) {
                float var = 4.0F;
                if (pattern == 1) {
                    var += 0.4F * normal(rng); // uneven
                } else if (pattern == 2 && j < nbins / 4) {
                    var = 0.0F; // a gap
                }
                const bool on = (l % 2 == 1) && (j + nbins - first) % nbins < w;
                const float pulse =
                    on ? 7.0F / std::sqrt(static_cast<float>(w)) : 0.0F;
                const SizeType i = (j * kLaneGroup) + l;
                v[i]             = var;
                e[i]             = (std::sqrt(var) * normal(rng)) +
                                   (var * ((0.5F * pulse) + (0.5F * base)));
            }
        }
    }
};

} // namespace

TEST_CASE("The lane scorer gives the scores of the boxcar bank bit for bit",
          "[boxcar][kadane]") {
    const SizeType nbins = GENERATE(SizeType{16}, SizeType{64}, SizeType{70});
    const double ducy    = GENERATE(0.3, 0.8);
    const float base     = GENERATE(0.0F, 1.0e3F);
    const int pattern    = GENERATE(0, 1, 2);
    CAPTURE(nbins, ducy, base, pattern);
    const auto widths  = generate_box_width_trials_impl(nbins, ducy, 1.5);
    const SizeType cap = widths.back();
    BoxcarScorer3D bank(nbins, widths.data(), widths.size());
    LaneScorer scorer(nbins, widths);
    for (unsigned seed = 0; seed < 10; ++seed) {
        const Group g(nbins, cap, base, pattern, seed);
        std::array<float, kLaneGroup> best{};
        std::array<float, kLaneGroup> fast{};
        bank.score_lanes_max(g.e.data(), g.v.data(), kLaneGroup, best.data());
        scorer.maxima(g.e.data(), g.v.data(), kLaneGroup, bank, fast.data());
        CHECK(best == fast);
        // Thresholds at the very score of a profile: none may be lost.
        for (const float score : best) {
            const float thresh = std::max(score, 1.0F);
            Hits expected;
            bank.score_lanes(g.e.data(), g.v.data(), kLaneGroup,
                             [&](SizeType l, SizeType iw, float snr) {
                                 if (snr >= thresh) {
                                     expected.emplace_back(l, iw, snr);
                                 }
                             });
            for (const bool gate : {false, true}) {
                Hits hits;
                scorer.hits(g.e.data(), g.v.data(), kLaneGroup, thresh, gate,
                            bank, [&](SizeType l, SizeType iw, float snr) {
                                hits.emplace_back(l, iw, snr);
                            });
                CHECK(hits == expected);
            }
        }
    }
}

} // namespace loki
