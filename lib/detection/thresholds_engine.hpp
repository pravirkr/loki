#pragma once

/**
 * @file thresholds_engine.hpp
 * @brief Backend engine interface for DynamicThresholdScheme. Internal.
 */

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "loki/common/backend.hpp"
#include "loki/common/types.hpp"
#include "loki/detection/score.hpp"
#include "loki/detection/thresholds.hpp"

namespace loki::detection::detail {

/// Result of ThresholdsEngine::paired_union_audit(): a 2-bit union-reference
/// paired H0 comparison of two frozen schedules (`base` vs `trial`) with the
/// multi-stage Lee-Whiteley distinct-ancestor variance estimator.
struct PairedAuditResult {
    double delta{0.0};          ///< C(trial) - r * C(base)
    double c_base{0.0};         ///< estimated C(base)
    double c_trial{0.0};        ///< estimated C(trial)
    double v_hat{0.0};          ///< Lee-Whiteley unbiased variance of delta
    double v_root{0.0};         ///< conservative root-clustered variance
    double eff_roots{0.0};      ///< effective number of contributing roots
    double max_root_share{0.0}; ///< largest single-root share of sum |X_r|
    SizeType stages_run{0};     ///< stages executed before extinction or end
    SizeType final_union_k{0};  ///< union survivors at the last stage run
};

/** One noise evaluation of a schedule with its ancestry: per stage, every
 * trial's score and the slot of the previous stage it continues. The descent
 * counts the noise survival of any schedule above the simulated one along the
 * stored ancestry.
 */
struct NoiseGenealogy {
    SizeType ntrials{0};
    /// Stage-major (nstages x ntrials): the score of slot t at stage s.
    std::vector<float> scores;
    /// Stage-major: parent[s][t] is the slot of stage s that slot t of stage
    /// s + 1 continues (the last row is unused).
    std::vector<uint32_t> parent;
    /// Fraction of the trials above the simulated schedule, per stage.
    std::vector<double> pass_rate;
};

/** A fresh unpruned signal sample (simulate_h1_scores), kept where the engine
 * simulated it: the pin needs only per-trial margins, not the stage x trial
 * matrix.
 */
class SignalBank {
public:
    SignalBank()                             = default;
    virtual ~SignalBank()                    = default;
    SignalBank(const SignalBank&)            = delete;
    SignalBank& operator=(const SignalBank&) = delete;
    SignalBank(SignalBank&&)                 = delete;
    SignalBank& operator=(SignalBank&&)      = delete;
    /// Per trial, min over stages of (score - threshold): the trial
    /// survives @p thresholds iff its margin is > 0.
    virtual std::vector<float>
    margins(std::span<const float> thresholds) const = 0;
};

/// SignalBank of a host score matrix (stage-major nstages x n).
class HostSignalBank final : public SignalBank {
public:
    HostSignalBank(std::vector<float> scores, SizeType n);
    std::vector<float>
    margins(std::span<const float> thresholds) const override;

private:
    std::vector<float> m_scores;
    SizeType m_n;
};

/// The simulated signal and its score, the same on every backend.
struct SignalModel {
    std::vector<float> branching_pattern;
    SizeType nstages{0};
    SizeType nbins{0};
    float snr_final{0.0F};
    std::vector<float> profile; ///< unit norm, nbins values
    float bias_snr{0.0F};       ///< profile amplitude added per stage
    std::vector<SizeType> box_score_widths;
    ScoreMode score_mode{ScoreMode::kBoxcarGlrt};
    float double_c2{0.0F}; ///< ScoreMode::kDoubleBoxcarGlrt only
    float wlse_tau_scale{1.0F};
    std::vector<float> wlse_priors; ///< WLSE modes only

    /// WLSE temperature of stage @p istage (0 for the other scores).
    [[nodiscard]] float stage_tau(SizeType istage) const;
};

/// Checks the signal and noise of @p problem (not its Pd target and cost,
/// which a simulation does not use) and builds their model. Throws
/// std::invalid_argument.
SignalModel make_signal_model(const ThresholdProblem& problem);

/// Simulates samples of one SignalModel. Every trial has its own random
/// stream, so a sample depends on its seed and size only.
class ThresholdsEngine {
public:
    virtual ~ThresholdsEngine()                          = default;
    ThresholdsEngine(const ThresholdsEngine&)            = delete;
    ThresholdsEngine& operator=(const ThresholdsEngine&) = delete;
    ThresholdsEngine(ThresholdsEngine&&)                 = delete;
    ThresholdsEngine& operator=(ThresholdsEngine&&)      = delete;

    [[nodiscard]] const SignalModel& model() const noexcept { return m_model; }
    /// The seed every sample of a design is derived from.
    [[nodiscard]] uint64_t get_seed() const noexcept { return m_seed; }

    /// @p h0_only skips the signal branch: success_h1 is 1 in the states and
    /// the noise states are those of the full evaluation (its branches use
    /// independent streams).
    virtual std::vector<State> evaluate(std::span<const float> thresholds,
                                        SizeType ntrials,
                                        uint64_t seed,
                                        bool h0_only) const = 0;
    /// evaluate() with every threshold at lowest(): no trial is pruned or
    /// resampled. Returns the H1 scores, stage-major (nstages x ntrials).
    virtual std::vector<float> simulate_h1_scores(SizeType ntrials,
                                                  uint64_t seed) const = 0;
    /// evaluate()'s noise branch for @p thresholds, keeping the scores and
    /// the ancestry of every trial.
    virtual NoiseGenealogy
    simulate_h0_genealogy(std::span<const float> thresholds,
                          SizeType ntrials,
                          uint64_t seed) const = 0;
    /// Paired 2-bit union-reference H0 audit of @p base vs @p trial for the
    /// contrast C(trial) - @p r * C(base) with terminal weight @p w_terminal,
    /// returning the contrast estimate and its multi-stage Lee-Whiteley
    /// distinct-ancestor variance.
    virtual PairedAuditResult paired_union_audit(std::span<const float> base,
                                                 std::span<const float> trial,
                                                 double r,
                                                 double w_terminal,
                                                 SizeType ntrials,
                                                 uint64_t seed) const = 0;
    /// A signal bank of simulate_h1_scores(n, seed).
    virtual std::unique_ptr<SignalBank>
    make_signal_bank(SizeType n, uint64_t seed) const = 0;
    /// Margins of simulate_h1_scores(n, seed) against @p thresholds for every
    /// trial whose running margin stays above @p min_margin; trials that drop
    /// to or below @p min_margin at an earlier stage stop there and hold a
    /// value <= @p min_margin. Exact for every trial with margin > @p
    /// min_margin.
    virtual std::vector<float>
    h1_margins_above(std::span<const float> thresholds,
                     float min_margin,
                     SizeType n,
                     uint64_t seed) const = 0;
    /// Trials of simulate_h1_scores(n, seed) that survive every stage of
    /// @p thresholds (margin > 0).
    virtual SizeType count_h1_survivors(std::span<const float> thresholds,
                                        SizeType n,
                                        uint64_t seed) const = 0;

protected:
    ThresholdsEngine(SignalModel model, uint64_t seed)
        : m_model(std::move(model)),
          m_seed(seed) {}

private:
    SignalModel m_model;
    uint64_t m_seed;
};

/// Defined in lib/cpu/. Unset @p seed draws a random one.
std::unique_ptr<ThresholdsEngine>
make_thresholds_cpu(const ThresholdProblem& problem,
                    std::optional<uint64_t> seed,
                    int nthreads);

/// Defined in lib/cuda/ (GPU builds only).
std::unique_ptr<ThresholdsEngine>
make_thresholds_gpu(const ThresholdProblem& problem,
                    std::optional<uint64_t> seed,
                    int device_id);

/// The facade's backend dispatch, shared with the EP planner.
std::unique_ptr<ThresholdsEngine> make_thresholds_engine(
    const ThresholdProblem& problem, std::optional<uint64_t> seed, Exec exec);

} // namespace loki::detection::detail
