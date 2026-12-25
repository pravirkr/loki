#include "loki/detection/thresholds.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "loki/common/backend.hpp"
#include "loki/common/types.hpp"
#include "loki/detection/score.hpp"

using Catch::Matchers::WithinRel;

namespace loki {
namespace {

using detection::DynamicThresholdScheme;
using detection::State;
using detection::ThresholdProblem;

constexpr float kLowest = std::numeric_limits<float>::lowest();

Exec exec_of(std::string_view backend, int nthreads = 2) {
    return backend == "cuda" ? Exec::cuda() : Exec::cpu(nthreads);
}

bool skip_backend(std::string_view backend) {
    return backend == "cuda" && !is_available(Backend::kCUDA);
}

ThresholdProblem small_problem(SizeType nbins = 32) {
    return {.branching_pattern = std::vector<float>(8, 2.0F),
            .ref_ducy          = 0.1F,
            .nbins             = nbins};
}

bool same_bits(float a, float b) {
    return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b);
}

bool same_bits(const State& a, const State& b) {
    return same_bits(a.success_h0, b.success_h0) &&
           same_bits(a.success_h1, b.success_h1) &&
           same_bits(a.complexity, b.complexity) &&
           same_bits(a.complexity_cumul, b.complexity_cumul) &&
           same_bits(a.success_h1_cumul, b.success_h1_cumul) &&
           same_bits(a.cost, b.cost) && same_bits(a.threshold, b.threshold) &&
           a.is_empty == b.is_empty;
}

template <typename T>
bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
    return std::ranges::equal(
        a, b, [](const T& x, const T& y) { return same_bits(x, y); });
}

} // namespace

TEST_CASE("DynamicThresholdScheme rejects a problem without a design",
          "[thresholds]") {
    const auto* backend = GENERATE("cpu", "cuda");
    CAPTURE(backend);
    if (skip_backend(backend)) {
        SKIP("needs a CUDA build");
    }
    // A NaN from its bits: quiet_NaN() folds under -ffast-math.
    const auto nan                = std::bit_cast<float>(0x7FC00000U);
    using Edit                    = std::function<void(ThresholdProblem&)>;
    const std::vector<Edit> edits = {
        [](auto& p) { p.branching_pattern.clear(); },
        [](auto& p) { p.branching_pattern[1] = -1.0F; },
        [nan](auto& p) { p.branching_pattern[1] = nan; },
        [](auto& p) { p.ref_ducy = 0.0F; },
        [](auto& p) { p.nbins = 2048; },
        [nan](auto& p) { p.snr_final = nan; },
        [](auto& p) { p.ducy_max = 1.1F; },
        [](auto& p) { p.wtsp = 0.0F; },
        [](auto& p) { p.min_pd = 0.0F; },
        [](auto& p) { p.min_pd = 1.0F; },
        [](auto& p) { p.w_terminal = -1.0F; },
        [nan](auto& p) { p.w_terminal = nan; },
        [](auto& p) { p.wlse_tau_scale = 0.5F; },
    };
    REQUIRE_NOTHROW(
        DynamicThresholdScheme(small_problem(), {}, 1, exec_of(backend)));
    for (SizeType i = 0; i < edits.size(); ++i) {
        CAPTURE(i);
        auto problem = small_problem();
        edits[i](problem);
        REQUIRE_THROWS_AS(
            DynamicThresholdScheme(problem, {}, 1, exec_of(backend)),
            std::invalid_argument);
    }
}

TEST_CASE("DynamicThresholdScheme getters", "[thresholds]") {
    const auto* backend = GENERATE("cpu", "cuda");
    CAPTURE(backend);
    if (skip_backend(backend)) {
        SKIP("needs a CUDA build");
    }
    // 50 bins: the CUDA profile is padded, the getter returns nbins values.
    const auto problem = small_problem(50);
    const DynamicThresholdScheme scheme(problem, {}, 1, exec_of(backend));
    REQUIRE(scheme.get_nstages() == problem.branching_pattern.size());
    REQUIRE(scheme.get_branching_pattern() == problem.branching_pattern);
    REQUIRE(scheme.get_profile().size() == problem.nbins);
    REQUIRE(scheme.get_box_score_widths() ==
            detection::generate_box_width_trials(
                problem.nbins, problem.ducy_max, problem.wtsp));
    REQUIRE(scheme.solution() == nullptr);
}

TEST_CASE("evaluate_scheme starts from the initial state", "[thresholds]") {
    const std::vector<float> branching_pattern = {2.0F, 3.0F, 4.0F};
    const auto nstages                         = branching_pattern.size();
    const float tol =
        static_cast<float>(nstages) * std::numeric_limits<float>::epsilon();
    constexpr float kRefDucy    = 0.1F;
    constexpr SizeType kNbins   = 32;
    constexpr SizeType kNtrials = 1024;

    // Cumulative fields follow from the per-stage ones, from State::initial()
    const auto check_cumulative = [&](const std::vector<State>& states) {
        REQUIRE(states.size() == nstages);
        float complexity       = 1.0F;
        float complexity_cumul = 1.0F;
        float success_h1_cumul = 1.0F;
        for (SizeType i = 0; i < nstages; ++i) {
            CAPTURE(i);
            REQUIRE_FALSE(states[i].is_empty);
            complexity_cumul += complexity * branching_pattern[i];
            complexity *= branching_pattern[i] * states[i].success_h0;
            success_h1_cumul *= states[i].success_h1;
            REQUIRE_THAT(states[i].complexity, WithinRel(complexity, tol));
            REQUIRE_THAT(states[i].complexity_cumul,
                         WithinRel(complexity_cumul, tol));
            REQUIRE_THAT(states[i].success_h1_cumul,
                         WithinRel(success_h1_cumul, tol));
        }
    };

    SECTION("every trial survives") {
        const std::vector<float> thresholds(nstages, kLowest);
        const auto states = detection::evaluate_scheme(
            thresholds, branching_pattern, kRefDucy, kNbins, kNtrials);
        check_cumulative(states);
        float nleaves = 1.0F;
        for (SizeType i = 0; i < nstages; ++i) {
            nleaves *= branching_pattern[i];
            REQUIRE(states[i].complexity == nleaves);
            REQUIRE(states[i].success_h1_cumul == 1.0F);
        }
    }
    SECTION("pruning path") {
        const std::vector<float> thresholds = {1.0F, 2.0F, 3.0F};
        check_cumulative(detection::evaluate_scheme(
            thresholds, branching_pattern, kRefDucy, kNbins, kNtrials));
    }
    SECTION("stages after a path dies stay empty") {
        const std::vector<float> thresholds = {
            kLowest, std::numeric_limits<float>::max(), kLowest};
        const auto states = detection::evaluate_scheme(
            thresholds, branching_pattern, kRefDucy, kNbins, kNtrials);
        REQUIRE_FALSE(states[1].is_empty);
        REQUIRE(states[1].success_h1_cumul == 0.0F);
        REQUIRE(states[1].cost == std::numeric_limits<float>::max());
        REQUIRE(states[2].is_empty);
    }
}

TEST_CASE("evaluate is deterministic per seed", "[thresholds]") {
    const auto* backend = GENERATE("cpu", "cuda");
    CAPTURE(backend);
    if (skip_backend(backend)) {
        SKIP("needs a CUDA build");
    }
    const auto problem = small_problem();
    std::vector<float> thresholds(problem.branching_pattern.size());
    for (SizeType s = 0; s < thresholds.size(); ++s) {
        thresholds[s] = 0.5F + (0.4F * static_cast<float>(s));
    }
    const DynamicThresholdScheme a(problem, {}, 1, exec_of(backend, 1));
    // Neither the scheme's own seed nor the thread count matters.
    const DynamicThresholdScheme b(problem, {}, 2, exec_of(backend, 8));
    const auto first = a.evaluate(thresholds, 256, 7);
    REQUIRE_FALSE(first.back().is_empty);
    REQUIRE(same_bits(first, a.evaluate(thresholds, 256, 7)));
    REQUIRE(same_bits(first, b.evaluate(thresholds, 256, 7)));
    REQUIRE_FALSE(same_bits(first, a.evaluate(thresholds, 256, 8)));
    if (backend == std::string_view{"cpu"}) {
        const auto free = detection::evaluate_scheme(
            thresholds, problem.branching_pattern, problem.ref_ducy,
            problem.nbins, 256, problem.snr_final, problem.ducy_max,
            problem.wtsp, 7);
        REQUIRE(same_bits(first, free));
    }
    REQUIRE_THROWS_AS(a.evaluate({}, 256, 7), std::invalid_argument);
    REQUIRE_THROWS_AS(a.evaluate(thresholds, 0, 7), std::invalid_argument);
}

TEST_CASE("evaluate keeps a noise trial when none passes", "[thresholds]") {
    const auto* backend = GENERATE("cpu", "cuda");
    CAPTURE(backend);
    if (skip_backend(backend)) {
        SKIP("needs a CUDA build");
    }
    // Stage 1 prunes every noise trial and keeps every signal trial: its
    // threshold is half the signal's S/N there, from 3 of nstages + 1 segments
    constexpr SizeType kNtrials = 1024;
    constexpr SizeType kNstages = 7;
    const ThresholdProblem problem{.branching_pattern =
                                       std::vector<float>(kNstages, 3.0F),
                                   .ref_ducy  = 0.1F,
                                   .nbins     = 32,
                                   .snr_final = 40.0F};
    std::vector<float> thresholds(kNstages, kLowest);
    thresholds[1] = problem.snr_final * std::sqrt(3.0F / (kNstages + 1)) / 2.0F;

    const DynamicThresholdScheme scheme(problem, {}, 17, exec_of(backend));
    const auto states = scheme.evaluate(thresholds, kNtrials, 3);
    REQUIRE(states[1].success_h0 == 1.0F / static_cast<float>(kNtrials));
    REQUIRE(states[1].success_h1 == 1.0F);
    // Later stages keep every trial, so the floored noise branches on
    for (SizeType i = 2; i < kNstages; ++i) {
        CAPTURE(i);
        REQUIRE_FALSE(states[i].is_empty);
        REQUIRE(states[i].complexity ==
                states[i - 1].complexity * problem.branching_pattern[i]);
        REQUIRE(states[i].success_h1_cumul == 1.0F);
    }
}

TEST_CASE("simulate_h1_scores is evaluate's unpruned signal", "[thresholds]") {
    const auto* backend = GENERATE("cpu", "cuda");
    CAPTURE(backend);
    if (skip_backend(backend)) {
        SKIP("needs a CUDA build");
    }
    const DynamicThresholdScheme scheme(small_problem(), {}, 5,
                                        exec_of(backend));
    constexpr SizeType kTrial = 2048;
    const auto nstages        = scheme.get_nstages();
    const auto scores         = scheme.simulate_h1_scores(kTrial, 9);
    REQUIRE(scores.size() == nstages * kTrial);
    REQUIRE(same_bits(scores, scheme.simulate_h1_scores(kTrial, 9)));
    // The signal accumulates: the mean score rises stage by stage
    double mean_prev = kLowest;
    for (SizeType s = 0; s < nstages; ++s) {
        double sum = 0.0;
        for (const float x : std::span(scores).subspan(s * kTrial, kTrial)) {
            sum += x;
        }
        const double mean = sum / static_cast<double>(kTrial);
        REQUIRE(mean > mean_prev);
        mean_prev = mean;
    }
    // With nothing pruned, evaluate() keeps every signal trial
    const std::vector<float> open(nstages, kLowest);
    const auto states = scheme.evaluate(open, kTrial, 9);
    REQUIRE(states.back().success_h1_cumul == 1.0F);
}

TEST_CASE("simulate_h1_scores does not depend on its chunking",
          "[thresholds][slow]") {
    const auto* backend = GENERATE("cpu", "cuda");
    CAPTURE(backend);
    if (skip_backend(backend)) {
        SKIP("needs a CUDA build");
    }
    // At nbins 1024 CUDA simulates 4096 trials per chunk: 5000 trials end
    // with a partial chunk of 904, 8192 are two full ones. Each trial keeps
    // the random streams of its index, so the first 4096 trials of every call
    // are identical at every stage.
    const DynamicThresholdScheme scheme(small_problem(1024), {}, 5,
                                        exec_of(backend));
    constexpr SizeType kChunk = 4096;
    const auto nstages        = scheme.get_nstages();
    const auto one            = scheme.simulate_h1_scores(kChunk, 9);
    REQUIRE(one.size() == nstages * kChunk);
    for (const SizeType n : {SizeType{5000}, 2 * kChunk}) {
        const auto more = scheme.simulate_h1_scores(n, 9);
        REQUIRE(more.size() == nstages * n);
        for (SizeType s = 0; s < nstages; ++s) {
            CAPTURE(n, s);
            REQUIRE(std::ranges::equal(
                std::span(more).subspan(s * n, kChunk),
                std::span(one).subspan(s * kChunk, kChunk),
                [](float x, float y) { return same_bits(x, y); }));
        }
    }
}

} // namespace loki
