#pragma once

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "loki/common/backend.hpp"
#include "loki/common/types.hpp"
#include "loki/detection/score.hpp"

namespace loki::detection {

// Dynamic threshold scheme: one pruning threshold per EP stage. The problem,
// the method and its measured behaviour are described in docs/dts.md; the
// comments here cover the interface only.

/// Populations and costs after one stage of a schedule.
struct State {
    float success_h0{0.0F}; ///< noise survival of this stage
    float success_h1{0.0F}; ///< signal survival of this stage
    float complexity{0.0F}; ///< noise leaves that survive this stage
    float complexity_cumul{
        std::numeric_limits<float>::max()}; ///< leaves
                                            ///< scored up to this stage
    float success_h1_cumul{0.0F}; ///< signal survival up to this stage
    float nbranches{0.0F};
    float threshold{-1.0F};
    /// complexity_cumul / success_h1_cumul, or max() when no signal survives
    float cost{std::numeric_limits<float>::max()};
    bool is_empty{true}; ///< no signal trial reached this stage

    State gen_next(float threshold,
                   float success_h0,
                   float success_h1,
                   float nbranches) const noexcept {
        const auto nleaves_next = this->complexity * nbranches;
        State next;
        next.success_h0       = success_h0;
        next.success_h1       = success_h1;
        next.complexity       = nleaves_next * success_h0;
        next.complexity_cumul = this->complexity_cumul + nleaves_next;
        next.success_h1_cumul = this->success_h1_cumul * success_h1;
        next.nbranches        = nbranches;
        next.threshold        = threshold;
        next.cost     = next.success_h1_cumul > 0.0F
                            ? next.complexity_cumul / next.success_h1_cumul
                            : std::numeric_limits<float>::max();
        next.is_empty = false;
        return next;
    }

    static State initial() noexcept {
        State s;
        s.complexity       = 1.0F;
        s.complexity_cumul = 1.0F;
        s.success_h1_cumul = 1.0F;
        s.is_empty         = false;
        return s;
    }
};

/// Total cost of a schedule whose last state is @p s: every scored node plus
/// @p w_terminal times the survivors of the last stage.
inline double total_cost(const State& s, double w_terminal) noexcept {
    return static_cast<double>(s.complexity_cumul) +
           (w_terminal * static_cast<double>(s.complexity));
}

/// One pass of the descent: a noise sample of @p ntrials trials simulated
/// @p margin (S/N) below the current schedule, on which blocks of
/// min_block..max_block stages move by @p step (S/N).
struct DescentPass {
    SizeType ntrials{SizeType{1} << 14U};
    float margin{0.3F};
    float step{0.1F};
    SizeType max_block{SizeType{1} << 20U};
    SizeType min_block{1};
};

/// How the design treats Pd above min_pd:
/// - kPin (default): minimise C subject to Pd = min_pd (two-sided pin; used
///   by EPRegionPlanner for tight, unimodal Pd).
/// - kFree: minimise L = C / Pd subject to Pd >= min_pd (Dinkelbach
///   fractional programming; may settle at an interior Pd > min_pd on short
///   or low-cost trees).
enum class PdPolicy : uint8_t { kPin, kFree };

inline PdPolicy pd_policy_from_string(std::string_view s) {
    if (s == "pin") {
        return PdPolicy::kPin;
    }
    if (s == "free") {
        return PdPolicy::kFree;
    }
    throw std::invalid_argument(std::string("unknown pd_policy: ").append(s));
}

inline std::string pd_policy_to_string(PdPolicy p) {
    switch (p) {
    case PdPolicy::kPin:
        return "pin";
    case PdPolicy::kFree:
        return "free";
    }
    return "unknown";
}

/// Optional double-Gaussian H1 reference profile for DTS.
struct DoubleProfileSpec {
    float sep{0.5F};       ///< Phase separation between peaks in (0, 1)
    float amp_ratio{1.0F}; ///< Secondary / primary amplitude ratio > 0
    float ducy1{0.05F};    ///< Primary peak FWTM in (0, 1)
    float ducy2{0.05F};    ///< Secondary peak FWTM in (0, 1)
};

/// What a schedule is designed for: the search tree, the signal and its
/// score, the target Pd and the cost. Checked at construction.
struct ThresholdProblem {
    /// Branches per leaf, one finite positive value per stage.
    std::vector<float> branching_pattern{};
    /// The reference pulse's full width at a tenth of maximum (FWTM), in
    /// turns: a Gaussian of rms width ref_ducy / (2 sqrt(2 ln 10)). A pulse
    /// of FWHM duty d needs ref_ducy = sqrt(ln 10 / ln 2) d ~ 1.82 d.
    /// Required, in (0, 1).
    float ref_ducy = 0.0F;
    SizeType nbins = 64; ///< Profile bins, in [4, 1024].
    /// Signal S/N after the last stage.
    float snr_final = 8.0F;
    /// Boxcar bank: widest duty cycle and width spacing.
    float ducy_max = 0.3F;
    float wtsp     = 1.0F;
    /// Target Pd, in (0, 1).
    float min_pd = 0.1F;
    /// Weight of the last stage's survivors in the cost, >= 0.
    float w_terminal = 1.0F;
    /// Scoring statistic of the noise and signal profiles.
    ScoreMode score_mode = ScoreMode::kBoxcarGlrt;
    /// Double-peaked signal profile, instead of the pulse of ref_ducy.
    std::optional<DoubleProfileSpec> double_profile = std::nullopt;
    /// Multiplier on the WLSE stage temperature law (WLSE modes only).
    float wlse_tau_scale = 1.0F;
    /// WLSE prior weights, one per boxcar width (empty: the ScoreMode's
    /// analytic priors; WLSE modes only).
    std::vector<float> wlse_priors{};
};

/// Settings of the descent. Checked at construction.
struct DescentOptions {
    PdPolicy pd_policy = PdPolicy::kPin;
    /// False-alarm probability per final trial, in [0, 1). When > 0 the last
    /// threshold is held at Q^-1(fap / K), K = nbins x boxcar widths, so Pd
    /// includes that cut. 0: the last threshold is free. Needs
    /// ScoreMode::kBoxcarGlrt (the tail is that of a single boxcar).
    double fap = 0.0;
    /// The last threshold is held at least at this S/N (the larger of it and
    /// the fap threshold). 0: unused; must be finite and >= 0.
    float final_threshold = 0.0F;
    /// The passes, each run once (empty: the default levels, each run a second
    /// time if its first pass lowered the cost a lot). A pass needs ntrials in
    /// [1, 2^20], 0 < step < margin and 1 <= min_block <= max_block.
    std::vector<DescentPass> passes{};
    /// Trials of the signal sample the moves count Pd on, in [1, 2^20].
    SizeType nsignal = SizeType{1} << 15U;
    /// The schedule the descent starts from, one finite threshold per stage,
    /// e.g. the solution of a similar pattern (empty: the cheapest of the
    /// built-in candidates, measured on one noise sample). It must be a
    /// plausible schedule: one far below the noise scores sits on a plateau
    /// where no move changes the cost.
    std::vector<float> start{};
    /// start holds signal z-scores (SchemeSolution::zscores of another solve)
    /// instead of thresholds: use it when the bin count, the S/N or the pulse
    /// differ between the two patterns.
    bool start_zscores = false;
};

/// How the Pd of a returned schedule compares with the target.
enum class Delivery : uint8_t {
    kMet,             ///< pd >= min_pd
    kWithinTolerance, ///< 0.9 min_pd <= pd < min_pd
    kShort,           ///< pd < 0.9 min_pd, or no schedule reaches min_pd
};

inline std::string delivery_to_string(Delivery d) {
    switch (d) {
    case Delivery::kMet:
        return "met";
    case Delivery::kWithinTolerance:
        return "within_tolerance";
    case Delivery::kShort:
        return "short";
    }
    return "unknown";
}

/// Result of DynamicThresholdScheme::solve().
struct SchemeSolution {
    /// The schedule to use: one threshold per stage.
    std::vector<float> thresholds;
    /// Pd of exactly these thresholds: a direct count on a fresh sample that
    /// never influenced any choice, with its binomial standard error.
    double pd{0.0};
    double pd_se{0.0};
    SizeType pd_trials{0};
    /// Total cost C (with w_terminal) of these thresholds on a fresh noise
    /// sample (independent of the selection, but a Monte Carlo estimate: on
    /// very large irregular trees it can be off by a large factor), and
    /// C / pd.
    double c{0.0};
    double cost{0.0};
    /// Stage states of that noise evaluation of the region's branching
    /// pattern (the signal side is 1). Not a forecast for another pattern:
    /// evaluate() those.
    std::vector<State> eval_states;
    /// The thresholds in units of the unpruned signal score,
    /// (mean_s - threshold_s) / sd_s per stage. Similar branching patterns
    /// have similar z-scores (see DescentOptions::start_zscores). Empty if
    /// one is not finite.
    std::vector<float> zscores;
    /// The schedule before the final pin, its Pd on the descent's signal
    /// sample and its cost on the last noise genealogy. Both are optimistic.
    std::vector<float> search_thresholds;
    double search_pd{0.0};
    double search_c{0.0};
    /// Named counters and timings of the design (passes, moves, pin shift,
    /// audit, ...).
    std::vector<std::pair<std::string, double>> diagnostics;
    Delivery delivery{Delivery::kShort};
    float min_pd{0.0F};
    float w_terminal{0.0F};
};

/// Designs one pruning threshold per stage: solve() moves a whole schedule, by
/// single stages and blocks of stages, on fixed samples through a fixed plan of
/// passes, then pins its Pd and reports on fresh samples.
///
/// Deterministic per (seed, toolchain): every simulated trial draws from its
/// own stream, so results do not depend on the thread count or on earlier
/// calls. The CPU and CUDA backends agree only statistically.
class DynamicThresholdScheme {
public:
    /// Unset @p seed draws a random one. Throws std::invalid_argument for a
    /// problem or options that describe no design.
    explicit DynamicThresholdScheme(const ThresholdProblem& problem,
                                    const DescentOptions& options = {},
                                    std::optional<uint64_t> seed = std::nullopt,
                                    Exec exec                    = {});
    ~DynamicThresholdScheme();
    DynamicThresholdScheme(DynamicThresholdScheme&&) noexcept;
    DynamicThresholdScheme& operator=(DynamicThresholdScheme&&) noexcept;
    DynamicThresholdScheme(const DynamicThresholdScheme&)            = delete;
    DynamicThresholdScheme& operator=(const DynamicThresholdScheme&) = delete;

    SizeType get_nstages() const;
    std::vector<float> get_branching_pattern() const;
    /// The unit-norm signal profile, nbins values.
    std::vector<float> get_profile() const;
    std::vector<SizeType> get_box_score_widths() const;

    /// The schedule to use, with the Pd and cost of exactly those thresholds
    /// measured on samples that influenced no choice. When final_threshold or
    /// fap is above what min_pd allows it returns no thresholds, delivery
    /// kShort and the Pd ceiling in `pd` (diagnostic "pd_ceiling").
    SchemeSolution solve();
    /// The last solve(), or nullptr.
    const SchemeSolution* solution() const;
    /// Fresh Monte Carlo of one fixed threshold per stage, for reporting or
    /// population forecasts. Unset @p seed draws a random one.
    std::vector<State>
    evaluate(std::span<const float> thresholds,
             SizeType ntrials,
             std::optional<uint64_t> seed = std::nullopt) const;
    /// Unpruned signal scores of every stage: @p ntrials trials, stage-major
    /// (nstages x ntrials). Uses evaluate()'s streams for @p seed.
    std::vector<float> simulate_h1_scores(SizeType ntrials,
                                          uint64_t seed) const;

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

/// Monte Carlo of one fixed threshold per stage, as
/// DynamicThresholdScheme::evaluate(). Unset `seed` draws a random one;
/// deterministic per (seed, thresholds, ntrials).
std::vector<State>
evaluate_scheme(std::span<const float> thresholds,
                std::span<const float> branching_pattern,
                float ref_ducy,
                SizeType nbins               = 64,
                SizeType ntrials             = 1024,
                float snr_final              = 8.0F,
                float ducy_max               = 0.3F,
                float wtsp                   = 1.0F,
                std::optional<uint64_t> seed = std::nullopt,
                ScoreMode score_mode         = ScoreMode::kBoxcarGlrt,
                std::optional<DoubleProfileSpec> double_profile = std::nullopt,
                float wlse_tau_scale                            = 1.0F,
                std::span<const float> wlse_priors              = {});

} // namespace loki::detection
