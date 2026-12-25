#pragma once

/**
 * @file descent_starts.hpp
 * @brief The schedules a descent can start from. Internal; see docs/dts.md.
 */

#include <span>
#include <vector>

#include "loki/common/types.hpp"

#include "lib/detection/descent_samples.hpp"

namespace loki::detection::detail {

/// The same signal z-score at every stage, with Pd near @p target.
std::vector<float> flat_start(const SignalSample& signal, double target);

/// The shape the solutions of long branching patterns share (measured:
/// docs/performance.md), in z-scores against the fraction of the stages done:
/// loose at the very first stages, at the mean signal score soon after, then
/// rising steadily to the end.
std::vector<float> smooth_start(const SignalSample& signal);

/// The optimum of a one-dimensional model of the search for @p branching
/// (one template with the signal's drift), transferred to the maximum over
/// an effective number of templates and shifted to Pd = @p target. Empty for
/// a single stage or when the model has no finite solution.
std::vector<float> analytical_start(const SignalSample& signal,
                                    std::span<const float> branching,
                                    double target,
                                    double w_terminal);

} // namespace loki::detection::detail
