#pragma once

/**
 * @file scheme.hpp
 * @brief Backend-neutral parts of DynamicThresholdScheme: the descent, the
 * host scorers and the paired-audit accumulator. Internal.
 */

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "loki/common/types.hpp"
#include "loki/detection/thresholds.hpp"

#include "lib/detection/thresholds_engine.hpp"

namespace loki::detection::detail {

/// Largest sample of one simulation.
inline constexpr SizeType kMaxSchemeTrials = SizeType{1} << 20U;

/// The seed of an auxiliary simulation: independent streams for any two
/// different (@p seed, @p salt) pairs, nearby ones included.
uint64_t derive_seed(uint64_t seed, uint64_t salt) noexcept;

/// Throws std::invalid_argument naming @p who unless @p ntrials is in
/// [1, 2^20].
void check_ntrials(SizeType ntrials, std::string_view who);

/// Checks a schedule handed to an engine's simulation: one finite threshold
/// per stage (open bounds are lowest() / max(), never infinite) and
/// check_ntrials(). Throws std::invalid_argument naming @p who.
void check_schedule(std::span<const float> thresholds,
                    SizeType nstages,
                    SizeType ntrials,
                    std::string_view who);

/// Sizes of the fresh samples of a design: the signal bank of the pin and of
/// the report (each uses its own, independent bank), and the noise sample of
/// the paired audit and of the reported cost. Results depend on them.
struct SolveBudget {
    SizeType nbank{SizeType{1} << 17U};
    SizeType nnoise{SizeType{1} << 15U};
};

/// The S/N a noise score exceeds with probability @p fap / @p ntemplates
/// (one-sided Gaussian tail).
float fap_threshold(double fap, double ntemplates);

/// Throws std::invalid_argument for a Pd target, cost or options that describe
/// no design (the ranges are documented in ThresholdProblem and
/// DescentOptions); a pass also needs margin - step above the guard that
/// keeps its downward moves over the genealogy's schedule.
void validate_descent(const ThresholdProblem& problem,
                      const DescentOptions& options);

/// The z-scores of a schedule (SchemeSolution::zscores) at @p nstages stages,
/// as the start of a descent on another pattern: linear in the fractional
/// stage position when the stage counts differ. Empty (no start) when
/// @p zscores is empty or either count is below 2 and they differ.
std::vector<float> resample_zscores(std::span<const float> zscores,
                                    SizeType nstages);

/** The design of DynamicThresholdScheme::solve() on @p engine, which was built
 * for @p problem: moves thresholds (single stages and blocks of stages) on
 * fixed samples. A noise genealogy counts the exact change of C of a move, an
 * unpruned signal sample the exact change of Pd. Under PdPolicy::kPin it
 * minimises C subject to Pd = min_pd and always pins two-sided on a fresh
 * bank; under PdPolicy::kFree it minimises L = C / Pd subject to Pd >= min_pd
 * via a Dinkelbach multiplier (>= C / Pd) and uses one-sided repair when an
 * interior Pd exceeds the target by a scaled margin. Reports on fresh samples.
 * The result does not depend on @p nthreads. See docs/dts.md.
 */
SchemeSolution descend_scheme(const ThresholdsEngine& engine,
                              const ThresholdProblem& problem,
                              const DescentOptions& options,
                              const SolveBudget& budget = {},
                              int nthreads              = 1);

/// Builds an L2-normalized sum of two bin-integrated wrapped Gaussians (erf)
/// at center1 = 0.25 and center2 = fmod(0.25 + spec.sep, 1.0) with peak
/// heights 1.0 and spec.amp_ratio and widths
/// sigma_k = ducy_k / (2 * sqrt(2 * ln(10))).
void generate_double_folded_profile(std::span<float> out,
                                    SizeType nbins,
                                    const DoubleProfileSpec& spec);

/// Homoscedastic CPU double-boxcar GLRT scorer for DTS (H0 and H1).
struct DtsDoubleScorer {
    struct Entry {
        uint32_t k{1};
        float hb{0.0F};
        uint32_t sp{1};
        uint8_t flags{0};
    };

    SizeType nbins{0};
    SizeType max_k{1};
    float c2{0.0F};
    std::vector<Entry> entries;

    DtsDoubleScorer() = default;
    DtsDoubleScorer(SizeType nbins_in,
                    std::span<const SizeType> widths,
                    float double_c2);

    /// Score one homoscedastic profile `x[0..nbins-1]` with noise std
    /// `stdnoise`, using caller scratch `pc` of length >= nbins + max_k + 1.
    [[nodiscard]] float score_one(std::span<const float> x,
                                  float stdnoise,
                                  std::span<float> pc) const noexcept;

    /// Score `nprofiles` contiguous profiles of length `nbins`.
    void score_batch(std::span<const float> folds,
                     std::span<float> scores,
                     SizeType nprofiles,
                     float stdnoise,
                     int nthreads) const;
};

/// Homoscedastic CPU WLSE boxcar scorer for DTS (H0 and H1).
struct DtsWlseScorer {
    struct Entry {
        uint32_t k{1};
        float hb{0.0F};
        float pi_pos{0.0F};
        float pi_neg{0.0F};
        uint8_t flags{0};
    };

    SizeType nbins{0};
    SizeType max_k{1};
    SizeType nwidths{0};
    std::vector<Entry> entries;

    DtsWlseScorer() = default;
    DtsWlseScorer(SizeType nbins_in,
                  std::span<const SizeType> widths,
                  std::span<const float> priors);

    /// Score one homoscedastic profile `x[0..nbins-1]` with noise std
    /// `stdnoise` and stage temperature `wlse_tau`, using caller scratch `pc`
    /// of length >= nbins + max_k + 1.
    [[nodiscard]] float score_one(std::span<const float> x,
                                  float stdnoise,
                                  float wlse_tau,
                                  std::span<float> pc) const noexcept;

    /// Score `nprofiles` contiguous profiles of length `nbins`.
    void score_batch(std::span<const float> folds,
                     std::span<float> scores,
                     SizeType nprofiles,
                     float stdnoise,
                     float wlse_tau,
                     int nthreads) const;
};

/// Backend-neutral online Lee-Whiteley distinct-ancestor variance accumulator
/// for paired_union_audit() under keep-one + refill-iid resampling.
class PairedAuditAccumulator {
public:
    PairedAuditAccumulator(std::span<const float> branching,
                           double r,
                           double w_terminal,
                           SizeType ntrials);

    /// Incorporates stage @p istage (bit 0 of @p alive_bits: base survived;
    /// bit 1: trial survived; @p root: stage-0 ancestor slot in [0, ntrials)).
    /// Returns the union survivor count k at this stage.
    SizeType add_stage(SizeType istage,
                       std::span<const uint8_t> alive_bits,
                       std::span<const uint32_t> root);

    /// Finalizes the paired contrast, variances and root-support diagnostics.
    [[nodiscard]] PairedAuditResult finish() const;

private:
    SizeType m_nstages;
    SizeType m_n;
    double m_n_d;
    double m_r;
    double m_w;
    double m_c0;
    std::vector<double> m_cumul_b;
    std::vector<double> m_x;
    std::vector<double> m_w_acc;
    std::vector<double> m_x_tot;
    double m_u{0.0};
    double m_w_plus{0.0};
    double m_v_hat{0.0};
    double m_c_s{1.0};
    double m_z{1.0};
    double m_c_base{0.0};
    double m_c_trial{0.0};
    SizeType m_stages_run{0};
    SizeType m_final_k{0};
};

} // namespace loki::detection::detail
