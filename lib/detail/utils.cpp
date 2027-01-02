#include "lib/detail/utils.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <fmt/format.h>

#include "loki/common/types.hpp"

namespace loki::utils {

std::string format_pow2(SizeType n) {
    if (n == 0) {
        return "0";
    }
    return fmt::format("2^{:.1f}", std::log2(static_cast<double>(n)));
}

float diff_max(const float* __restrict__ x,
               const float* __restrict__ y,
               SizeType size) noexcept {
    float max_diff = std::numeric_limits<float>::lowest();
#pragma omp simd simdlen(16) reduction(max : max_diff)
    for (SizeType i = 0; i < size; ++i) {
        max_diff = std::max(max_diff, x[i] - y[i]);
    }
    return max_diff;
}

void circular_prefix_sum(const float* __restrict__ x,
                         float* __restrict__ out,
                         SizeType nbins,
                         SizeType nsum) noexcept {
    if (nbins == 0 || nsum == 0) {
        return;
    }
    // Initial prefix sum over the base cycle (as nbins < nsum)
    const SizeType first_pass = std::min(nbins, nsum);
    out[0]                    = x[0];
    for (SizeType i = 1; i < first_pass; ++i) {
        out[i] = out[i - 1] + x[i];
    }
    if (nsum <= nbins) [[unlikely]] {
        return;
    }

    // Wrap around - optimized for the common case where wmax < nbins
    const float last_sum = out[nbins - 1];

    // First wrap (wrap_count = 1): most common case
    const SizeType first_wrap_end = std::min(2 * nbins, nsum);
    for (SizeType i = nbins; i < first_wrap_end; ++i) {
        out[i] = out[i - nbins] + last_sum;
    }

    // Additional wraps if needed (rare)
    if (nsum > 2 * nbins) [[unlikely]] {
        for (SizeType i = 2 * nbins; i < nsum; ++i) {
            const auto wrap_count   = i / nbins;
            const auto pos_in_cycle = i % nbins;
            out[i] =
                out[pos_in_cycle] + (static_cast<float>(wrap_count) * last_sum);
        }
    }
}

// NOLINTNEXTLINE(bugprone-exception-escape) -- noexcept; OOM is not recovered.
std::vector<double> linspace(double start,
                             double stop,
                             SizeType num_samples,
                             bool endpoint) noexcept {
    std::vector<double> result(num_samples);

    if (num_samples == 0) {
        return result;
    }
    if (num_samples == 1) {
        result[0] = start;
        return result;
    }
    const auto divisor = endpoint ? (num_samples - 1) : num_samples;
    const auto step    = (stop - start) / static_cast<double>(divisor);
    for (SizeType i = 0; i < num_samples; ++i) {
        result[i] = start + (step * static_cast<double>(i));
    }
    // Correct the last element to be exactly stop if endpoint is true
    if (endpoint && num_samples > 1) {
        result[num_samples - 1] = stop;
    }

    return result;
}

namespace {

void validate_ref_segs(SizeType nsegments,
                       const std::optional<SizeType>& n_runs,
                       const std::optional<std::vector<SizeType>>& ref_segs) {
    if (n_runs.has_value() && ref_segs.has_value()) {
        throw std::invalid_argument("pass either n_runs or ref_segs, not both");
    }
    if (!ref_segs.has_value()) {
        return;
    }
    if (ref_segs->empty()) {
        throw std::invalid_argument("ref_segs must be non-empty");
    }
    std::vector<SizeType> seen;
    seen.reserve(ref_segs->size());
    for (const SizeType seg : *ref_segs) {
        if (seg >= nsegments) {
            throw std::invalid_argument(fmt::format(
                "ref_segs entry {} is outside [0, {})", seg, nsegments));
        }
        if (std::ranges::find(seen, seg) != seen.end()) {
            throw std::invalid_argument(
                fmt::format("ref_segs entry {} is duplicated", seg));
        }
        seen.push_back(seg);
    }
}

} // namespace

std::vector<SizeType>
determine_ref_segs(SizeType nsegments,
                   std::optional<SizeType> n_runs,
                   std::optional<std::vector<SizeType>> ref_segs) {
    validate_ref_segs(nsegments, n_runs, ref_segs);
    if (n_runs.has_value()) {
        const auto n_runs_val = n_runs.value();
        if (n_runs_val < 1 || n_runs_val > nsegments) {
            throw std::runtime_error(
                fmt::format("n_runs must be between 1 and {}, got {}",
                            nsegments, n_runs_val));
        }
        std::vector<SizeType> ref_segs_val(n_runs_val);
        if (n_runs_val == 1) {
            ref_segs_val[0] = 0;
        } else {
            const SizeType max   = nsegments - 1;
            const SizeType denom = n_runs_val - 1;
            for (SizeType i = 0; i < n_runs_val; ++i) {
                ref_segs_val[i] = (i * max) / denom; // integer division
            }
        }
        return ref_segs_val;
    }
    if (ref_segs.has_value()) {
        return ref_segs.value();
    }
    throw std::runtime_error("Either n_runs or ref_segs must be provided");
}

} // namespace loki::utils
