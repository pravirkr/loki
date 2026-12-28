#include <bit>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "loki/common/types.hpp"
#include "loki/detection/thresholds.hpp"

#include "lib/detail/utils.hpp"
#include "lib/detection/descent_samples.hpp"
#include "lib/detection/descent_starts.hpp"
#include "lib/detection/scheme.hpp"
#include "lib/detection/thresholds_engine.hpp"

// The descent on an engine whose samples a test can alter.

using loki::SizeType;
using loki::detection::DescentOptions;
using loki::detection::State;
using loki::detection::ThresholdProblem;
namespace detail = loki::detection::detail;

namespace {

constexpr uint64_t kSeed      = 7;
constexpr uint64_t kNoiseProp = 0xDE5C0007ULL; // the challenger's noise sample

ThresholdProblem make_problem() {
    return {.branching_pattern = std::vector<float>(12, 1.5F),
            .ref_ducy          = 0.1F,
            .nbins             = 32};
}

DescentOptions make_options() {
    DescentOptions options;
    options.passes  = {{.ntrials = 1024}};
    options.nsignal = 2048;
    return options;
}

constexpr detail::SolveBudget kBudget{.nbank = 2048, .nnoise = 1024};

/// The CPU engine; evaluate() on the challenger's sample reports a cost that
/// has overflowed.
class OverflowEngine final : public detail::ThresholdsEngine {
public:
    explicit OverflowEngine(const ThresholdProblem& problem)
        : ThresholdsEngine(detail::make_signal_model(problem), kSeed),
          m_cpu(detail::make_thresholds_cpu(problem, kSeed, 1)) {}

    std::vector<State> evaluate(std::span<const float> thresholds,
                                SizeType ntrials,
                                uint64_t seed,
                                bool h0_only) const override {
        auto states = m_cpu->evaluate(thresholds, ntrials, seed, h0_only);
        if (seed == detail::derive_seed(kSeed, kNoiseProp)) {
            ++m_n_overflows;
            const auto overflowed = std::bit_cast<float>(0x7F800000U);
            for (auto& s : states) {
                s.complexity       = overflowed;
                s.complexity_cumul = overflowed;
            }
        }
        return states;
    }
    std::vector<float> simulate_h1_scores(SizeType n,
                                          uint64_t seed) const override {
        return m_cpu->simulate_h1_scores(n, seed);
    }
    detail::NoiseGenealogy
    simulate_h0_genealogy(std::span<const float> thresholds,
                          SizeType ntrials,
                          uint64_t seed) const override {
        return m_cpu->simulate_h0_genealogy(thresholds, ntrials, seed);
    }
    detail::PairedAuditResult paired_union_audit(std::span<const float> base,
                                                 std::span<const float> trial,
                                                 double r,
                                                 double w_terminal,
                                                 SizeType ntrials,
                                                 uint64_t seed) const override {
        return m_cpu->paired_union_audit(base, trial, r, w_terminal, ntrials,
                                         seed);
    }
    std::unique_ptr<detail::SignalBank>
    make_signal_bank(SizeType n, uint64_t seed) const override {
        return m_cpu->make_signal_bank(n, seed);
    }
    std::vector<float> h1_margins_above(std::span<const float> thresholds,
                                        float min_margin,
                                        SizeType n,
                                        uint64_t seed) const override {
        return m_cpu->h1_margins_above(thresholds, min_margin, n, seed);
    }
    SizeType count_h1_survivors(std::span<const float> thresholds,
                                SizeType n,
                                uint64_t seed) const override {
        return m_cpu->count_h1_survivors(thresholds, n, seed);
    }

    [[nodiscard]] int n_overflows() const noexcept { return m_n_overflows; }

private:
    std::unique_ptr<detail::ThresholdsEngine> m_cpu;
    mutable int m_n_overflows{0};
};

double diagnostic(const loki::detection::SchemeSolution& solution,
                  std::string_view name) {
    for (const auto& [key, value] : solution.diagnostics) {
        if (key == name) {
            return value;
        }
    }
    FAIL("no diagnostic " << name);
    return 0.0;
}

} // namespace

TEST_CASE("The descent keeps its schedule when no challenger has a cost",
          "[thresholds][descent]") {
    const auto problem = make_problem();
    const OverflowEngine engine(problem);
    const auto solution =
        detail::descend_scheme(engine, problem, make_options(), kBudget, 1);
    REQUIRE(engine.n_overflows() >= 3);
    CHECK(solution.thresholds.size() == problem.branching_pattern.size());
    CHECK(diagnostic(solution, "audit_ran") == 0.0);
}

TEST_CASE("A start that overflows is rejected", "[thresholds][descent]") {
    const auto problem    = make_problem();
    const auto engine     = detail::make_thresholds_cpu(problem, kSeed, 1);
    auto options          = make_options();
    constexpr float kHuge = 3.0e38F;
    // Shifting the first stage to the target takes the second out of range.
    SECTION("given as thresholds") {
        options.start.assign(problem.branching_pattern.size(), kHuge);
        options.start[1] = -kHuge;
    }
    SECTION("given as z-scores") {
        options.start.assign(problem.branching_pattern.size(), -kHuge);
        options.start[1]      = kHuge;
        options.start_zscores = true;
    }
    CHECK_THROWS_AS(
        detail::descend_scheme(*engine, problem, options, kBudget, 1),
        std::invalid_argument);
}

TEST_CASE("The analytical start holds for extreme signal drifts",
          "[thresholds][descent]") {
    // Two stages whose signal lies far apart put the model's grid cells past
    // the range of an int.
    constexpr SizeType kTrials = 64;
    std::vector<float> scores(3 * kTrials);
    for (SizeType s = 0; s < 3; ++s) {
        for (SizeType t = 0; t < kTrials; ++t) {
            scores[(s * kTrials) + t] =
                (static_cast<float>(s) * 1.0e6F) + static_cast<float>(t % 7);
        }
    }
    const detail::SignalSample signal(scores, 3, kTrials);
    const std::vector<float> branching(3, 2.0F);
    const auto g = detail::analytical_start(signal, branching, 0.5, 1.0);
    for (const float x : g) {
        CHECK(loki::utils::is_finite(x));
    }
}
