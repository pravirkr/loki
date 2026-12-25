#pragma once

/**
 * @file descent_samples.hpp
 * @brief The two samples the descent counts its moves on: a signal sample for
 * Pd and a noise genealogy for the cost. Internal; see docs/dts.md.
 */

#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "loki/common/types.hpp"

#include "lib/detection/thresholds_engine.hpp"

namespace loki::detection::detail {

/// Stages [a, b) whose thresholds move together.
struct Block {
    SizeType a;
    SizeType b;
};

/// Disjoint blocks of @p size stages over [0, nstages), the first one starting
/// at -offset (clipped).
std::vector<Block>
make_blocks(SizeType nstages, SizeType size, SizeType offset);

/// The trials that must survive for Pd >= @p target of @p n: at least one.
SizeType required_trials(double target, SizeType n);

/// The largest shift of a schedule that keeps required_trials() of the
/// trials with these @p margins (min over stages of score - threshold).
/// Reorders @p margins.
float shift_to_target(std::vector<float>& margins, double target);

/// Unpruned signal scores on the host: Pd of any schedule is a count.
class SignalSample {
public:
    /// @p stage_major holds nstages x @p n scores.
    SignalSample(const std::vector<float>& stage_major,
                 SizeType nstages,
                 SizeType n);

    SizeType size() const { return m_n; }
    SizeType nstages() const { return m_nstages; }
    /// Mean and standard deviation of every stage's scores.
    const std::vector<float>& mean() const { return m_mean; }
    const std::vector<float>& sd() const { return m_sd; }
    float score(SizeType trial, SizeType stage) const {
        return m_scores[(trial * m_nstages) + stage];
    }

    /// Fraction of the first @p ntrials trials above every threshold.
    double pd(std::span<const float> g, SizeType ntrials) const;
    double pd(std::span<const float> g) const { return pd(g, m_n); }
    /// Fraction of the trials whose last score exceeds @p threshold.
    double ceiling(float threshold) const;

    /// Shifts @p g by a common number of signal standard deviations to
    /// Pd = @p target.
    void pin_sd(std::vector<float>& g, double target) const;
    /// The common shift (either sign) of stages [0, nfree) to Pd = @p target;
    /// the later stages stay as they are. 0 when too few trials pass those.
    float
    pin_shift(std::span<const float> g, double target, SizeType nfree) const;

    /// Starts a pass whose schedules all stay above @p g_ref: indexes the
    /// trials above it, the only ones that can survive such a schedule.
    void prepare_pass(std::span<const float> g_ref);
    /// pd() of a schedule above prepare_pass()'s.
    double pd_active(std::span<const float> g) const;
    /// Exact change of Pd when the thresholds of one block move by +d
    /// (@p up, <= 0) or down by @p down per stage (@p dn, >= 0), every
    /// other threshold fixed.
    void block_deltas(std::span<const float> g,
                      std::span<const Block> blocks,
                      float d,
                      std::span<const float> down,
                      std::vector<double>& up,
                      std::vector<double>& dn,
                      int nthreads) const;

private:
    /// Margin of trial @p row over stages [0, nfree), or lowest() when it
    /// fails a later stage.
    float
    margin(const float* row, std::span<const float> g, SizeType nfree) const;

    SizeType m_nstages;
    SizeType m_n;
    std::vector<float> m_scores; ///< trial-major
    std::vector<float> m_mean;
    std::vector<float> m_sd;
    std::vector<float> m_g_ref;
    std::vector<SizeType> m_active; ///< trials above m_g_ref
    mutable std::vector<float> m_margin;
};

/// A noise genealogy: the cost of any schedule above the one it was simulated
/// under is a count along the stored ancestry.
class NoiseBank {
public:
    NoiseBank(NoiseGenealogy genealogy,
              std::span<const float> branching,
              double w_terminal);

    /// Total cost of @p g: 1 + sum_s B_s n_{s-1} + w n_{M-1}. Follow it with
    /// accept(g) to make @p g the schedule of block_deltas(), or reject().
    /// @p d is the largest downward move block_deltas() will be asked for.
    double evaluate(std::span<const float> g, float d);
    void accept(std::span<const float> g);
    void reject() { std::swap(m_cur, m_spare); }

    /// Exact change of the cost when the thresholds of one block move by +d
    /// (@p up, <= 0) or down by @p down per stage (@p dn, >= 0, each at most
    /// the d of evaluate()), every other threshold as accepted.
    void block_deltas(std::span<const Block> blocks,
                      float d,
                      std::span<const float> down,
                      std::vector<double>& up,
                      std::vector<double>& dn,
                      int nthreads);

private:
    /// What evaluate() leaves for block_deltas(); stage-major, one slot per
    /// trial.
    struct Caches {
        std::vector<uint8_t> pre;   ///< alive before the stage
        std::vector<uint8_t> alive; ///< bits: see evaluate(), block_deltas()
        /// Slots above their threshold whose ancestry passes g - d.
        std::vector<uint32_t> list;
        std::vector<SizeType> list_size;
    };

    /// Parents of the slots of stage @p s >= 1: slots of stage s - 1.
    const uint32_t* parents_of(SizeType s) const {
        return m_g.parent.data() + ((s - 1) * m_n);
    }

    NoiseGenealogy m_g;
    SizeType m_nstages;
    SizeType m_n;
    double m_w;
    std::vector<double> m_bp;
    std::vector<double> m_unit; ///< population per trial alive after a stage
    std::vector<float> m_schedule;
    /// Cost a trial adds by passing its stage: the scoring of its children
    /// and their subtrees.
    std::vector<double> m_subtree;
    Caches m_cur;
    Caches m_spare;
};

} // namespace loki::detection::detail
