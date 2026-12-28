#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "loki/common/backend.hpp"
#include "loki/common/types.hpp"
#include "loki/detection/thresholds.hpp"

// DynamicThresholdScheme::solve() designs the schedule by moving thresholds on
// fixed samples, with Pd held at the target.

namespace loki {
namespace {

using detection::Delivery;
using detection::DescentOptions;
using detection::DynamicThresholdScheme;
using detection::ThresholdProblem;

constexpr float kMinPd = 0.3F;

bool skip_backend(std::string_view backend) {
    return backend == "cuda" && !is_available(Backend::kCUDA);
}

Exec exec_of(std::string_view backend) {
    return backend == "cuda" ? Exec::cuda() : Exec::cpu(1);
}

ThresholdProblem problem() {
    return {.branching_pattern = {2, 3, 1, 2, 1, 1, 2, 1, 3, 1, 1, 2},
            .ref_ducy          = 0.1F,
            .nbins             = 32,
            .wtsp              = 1.5F,
            .min_pd            = kMinPd};
}

DescentOptions options(float final_threshold = 0.0F) {
    DescentOptions out;
    out.final_threshold = final_threshold;
    // Small samples keep the test fast; the defaults are larger.
    out.passes = {
        {1024, 0.4F, 0.2F}, {2048, 0.3F, 0.1F}, {2048, 0.2F, 0.05F, 4, 1}};
    out.nsignal = 8192;
    return out;
}

DynamicThresholdScheme make(std::string_view backend,
                            const DescentOptions& opts) {
    return DynamicThresholdScheme(problem(), opts, 7, exec_of(backend));
}

} // namespace

TEST_CASE("solve delivers the target Pd", "[thresholds][descent][slow]") {
    const auto* backend = GENERATE("cpu", "cuda");
    CAPTURE(backend);
    if (skip_backend(backend)) {
        SKIP("needs a CUDA build");
    }
    auto scheme = make(backend, options());
    REQUIRE(scheme.solution() == nullptr);
    const auto sol = scheme.solve();
    REQUIRE(scheme.solution() != nullptr);
    REQUIRE(sol.thresholds.size() == scheme.get_nstages());
    REQUIRE(sol.delivery != Delivery::kShort);
    REQUIRE(sol.min_pd == kMinPd);
    REQUIRE(sol.w_terminal == 1.0F);
    REQUIRE(sol.pd >= 0.97 * kMinPd);
    REQUIRE(sol.pd <= 1.05 * kMinPd);
    REQUIRE(sol.pd_se > 0.0);
    REQUIRE(sol.pd_trials == (SizeType{1} << 17U));
    REQUIRE(sol.eval_states.size() == scheme.get_nstages());
    REQUIRE_FALSE(sol.search_thresholds.empty());
    // C includes the final survivors (w = 1): more than the scored nodes
    REQUIRE(sol.c == detection::total_cost(sol.eval_states.back(), 1.0));
    REQUIRE(std::abs(sol.cost - (sol.c / sol.pd)) <= 1e-9 * sol.cost);

    // An independent evaluation agrees on the Pd within the Monte Carlo
    // errors of the two samples
    constexpr SizeType kNcheck = 65536;
    const auto check = scheme.evaluate(sol.thresholds, kNcheck, 123456);
    const double se  = std::sqrt(sol.pd * (1.0 - sol.pd) *
                                 ((1.0 / static_cast<double>(sol.pd_trials)) +
                                  (1.0 / static_cast<double>(kNcheck))));
    REQUIRE(std::abs(static_cast<double>(check.back().success_h1_cumul) -
                     sol.pd) <= 5.0 * se);

    // The same schedule again, from the same object and from another one.
    REQUIRE(scheme.solve().thresholds == sol.thresholds);
    const auto again = make(backend, options()).solve();
    REQUIRE(again.thresholds == sol.thresholds);
    REQUIRE(again.pd == sol.pd);
    REQUIRE(again.c == sol.c);
}

TEST_CASE("solve with PdPolicy::kFree minimises C / Pd",
          "[thresholds][descent][slow]") {
    const auto* backend = GENERATE("cpu", "cuda");
    CAPTURE(backend);
    if (skip_backend(backend)) {
        SKIP("needs a CUDA build");
    }
    // It may settle at an interior Pd > min_pd with a lower C / Pd than kPin.
    const auto pinned   = make(backend, options()).solve();
    auto free_opts      = options();
    free_opts.pd_policy = detection::PdPolicy::kFree;
    const auto free_sol = make(backend, free_opts).solve();
    REQUIRE(free_sol.pd >= 0.97 * kMinPd);
    REQUIRE(free_sol.pd <= 1.0);
    REQUIRE(free_sol.cost <= 1.05 * pinned.cost);
    // A warm start at the free optimum is an interior point, not pinned back
    // to min_pd: it gives a schedule no worse than the cold solve.
    auto warm_opts      = free_opts;
    warm_opts.start     = free_sol.thresholds;
    const auto warm_sol = make(backend, warm_opts).solve();
    REQUIRE(warm_sol.pd >= 0.97 * kMinPd);
    REQUIRE(warm_sol.cost <= 1.01 * free_sol.cost);
}

TEST_CASE("solve pins Pd on steep and irregular trees",
          "[thresholds][descent][slow]") {
    const auto* backend = GENERATE("cpu", "cuda");
    CAPTURE(backend);
    if (skip_backend(backend)) {
        SKIP("needs a CUDA build");
    }
    // 24 stages of 3, and accelerated-search trees of 7 and 15 segments
    // whose branching jumps.
    const std::vector<std::vector<float>> patterns = {
        std::vector<float>(24, 3.0F),
        {1.0F, 3.0F, 3.143F, 1.0F, 1.606F, 5.604F, 1.0F},
        {1.0F, 3.0F, 1.0F, 1.0F, 1.0F, 6.075F, 1.482F, 1.0F, 1.0F, 1.0F, 1.921F,
         1.391F, 1.123F, 1.0F, 1.0F},
    };
    for (SizeType i = 0; i < patterns.size(); ++i) {
        for (const float min_pd : {0.1F, 0.9F}) {
            CAPTURE(i, min_pd);
            auto prob              = problem();
            prob.branching_pattern = patterns[i];
            prob.min_pd            = min_pd;
            const auto sol =
                DynamicThresholdScheme(prob, options(), 7, exec_of(backend))
                    .solve();
            REQUIRE(sol.delivery != Delivery::kShort);
            REQUIRE(sol.pd >= 0.97 * min_pd);
            REQUIRE(sol.pd <= 1.05 * min_pd);
        }
    }
}

TEST_CASE("solve keeps the last threshold above its floor",
          "[thresholds][descent][slow]") {
    const auto* backend = GENERATE("cpu", "cuda");
    CAPTURE(backend);
    if (skip_backend(backend)) {
        SKIP("needs a CUDA build");
    }
    const auto free_sol = make(backend, options()).solve();
    // An active floor above the free last threshold holds it at the floor.
    const float active_floor = free_sol.thresholds.back() + 0.4F;
    const auto sol           = make(backend, options(active_floor)).solve();
    REQUIRE(sol.thresholds.back() >= active_floor - 1e-5F);
    REQUIRE(sol.pd >= 0.95 * kMinPd);
    REQUIRE(sol.pd <= 1.05 * kMinPd);

    // A floor below the free last threshold changes nothing.
    REQUIRE(make(backend, options(1.0F)).solve().thresholds ==
            free_sol.thresholds);

    // A cut above what min_pd allows: no schedule, the ceiling is reported.
    const auto none = make(backend, options(9.0F)).solve();
    REQUIRE(none.thresholds.empty());
    REQUIRE(none.delivery == Delivery::kShort);
    REQUIRE(none.pd < kMinPd);
    const auto ceiling = std::ranges::find(
        none.diagnostics, "pd_ceiling",
        [](const auto& entry) { return std::string_view(entry.first); });
    REQUIRE(ceiling != none.diagnostics.end());
    REQUIRE(none.pd == ceiling->second);
}

TEST_CASE("Options that describe no descent raise at construction",
          "[thresholds][descent]") {
    using Edit                    = std::function<void(DescentOptions&)>;
    const std::vector<Edit> edits = {
        [](auto& o) { o.passes = {{0, 0.3F, 0.1F}}; },
        [](auto& o) { o.passes = {{1024, 0.1F, 0.3F}}; },
        [](auto& o) { o.passes = {{1024, 0.3F, 0.1F, 1, 8}}; },
        [](auto& o) { o.passes = {{1024, 0.025F, 0.0125F}}; },
        [](auto& o) { o.nsignal = 0; },
        [](auto& o) { o.start = {1.0F, 2.0F}; },
        [](auto& o) { o.fap = -1.0; },
        [](auto& o) { o.final_threshold = -1.0F; },
    };
    for (SizeType i = 0; i < edits.size(); ++i) {
        CAPTURE(i);
        auto opts = options();
        edits[i](opts);
        REQUIRE_THROWS_AS(make("cpu", opts), std::invalid_argument);
    }
}

} // namespace loki
