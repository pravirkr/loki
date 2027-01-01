#include "lib/algorithms/ffa_windows.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include "loki/common/plans.hpp"
#include "loki/common/types.hpp"

#include "lib/algorithms/planner_memory.hpp"
#include "lib/core/ffa_merge.hpp"
#include "lib/detail/error_check.hpp"
#include "lib/detail/psr_utils.hpp"
#include "lib/detail/utils.hpp"

namespace loki::algorithms::detail {

template <SupportedFoldType FoldType>
FinalColumns final_columns(const plans::FFAPlan<FoldType>& plan,
                           ParamLimit band) {
    error_check::check_equal(plan.get_n_params(), SizeType{2},
                             "final_columns: accel plans only");
    const ParamLimit freq = plan.get_config().get_param_limits()[1];
    const SizeType cols   = plan.get_param_counts().back()[1];
    const double cell     = (freq.max - freq.min) / static_cast<double>(cols);
    const auto column     = [&](double f) {
        return static_cast<SizeType>(
            std::clamp(std::floor((f - freq.min) / cell), 0.0,
                       static_cast<double>(cols - 1)));
    };
    const SizeType first = column(band.min);
    return {.first = first, .count = column(band.max) - first + 1};
}

template <SupportedFoldType FoldType>
LevelWindows plan_level_windows(const plans::FFAPlan<FoldType>& plan,
                                ParamLimit band) {
    error_check::check_equal(plan.get_n_params(), SizeType{2},
                             "plan_level_windows: accel plans only");
    const auto& counts    = plan.get_param_counts();
    const auto nsegments  = plan.get_nsegments();
    const auto tsegments  = plan.get_tsegments();
    const auto limits     = plan.get_config().get_param_limits();
    const ParamLimit freq = limits[1];
    const SizeType last   = plan.get_n_levels() - 1;

    LevelWindows out;
    out.levels.resize(last + 1);
    out.final = final_columns(plan, band);

    using Span    = core::FFAColumnSpan;
    const auto lo = static_cast<std::uint32_t>(out.final.first);
    const auto hi = static_cast<std::uint32_t>(lo + out.final.count - 1);
    std::vector<Span> cur(nsegments[last] * counts[last][0], Span{lo, hi});
    const auto stored = sweep_levels(plan);
    for (SizeType i = 0; i + 1 < stored.size() && counts[stored[i + 1]][0] > 1;
         ++i) {
        const SizeType level     = stored[i];
        const SizeType below     = stored[i + 1];
        const SizeType ways      = SizeType{1} << (level - below);
        const SizeType rows      = counts[level][0];
        const SizeType prev_rows = counts[below][0];
        const SizeType prev_cols = counts[below][1];
        std::vector<Span> prev(nsegments[below] * prev_rows);
        for (SizeType row = 0; row < rows; ++row) {
            const double accel =
                psr_utils::get_param_val_at_idx(limits[0], rows, row);
            const SizeType parent = psr_utils::get_nearest_idx_analytical(
                accel, limits[0], prev_rows);
            for (SizeType seg = 0; seg < nsegments[level]; ++seg) {
                const Span s = cur[(seg * rows) + row];
                if (s.lo > s.hi) {
                    continue;
                }
                const double f_lo = psr_utils::get_param_val_at_idx(
                    freq, counts[level][1], s.lo);
                const double f_hi = psr_utils::get_param_val_at_idx(
                    freq, counts[level][1], s.hi);
                for (SizeType q = 0; q < ways; ++q) {
                    // Doppler factor at the middle of part q.
                    const double dt    = (static_cast<double>(q) -
                                          (static_cast<double>(ways - 1) / 2)) *
                                         tsegments[below];
                    const double scale = 1.0 - (accel * dt * utils::kInvCval);
                    // One column to spare: the backends may round otherwise.
                    const auto a = psr_utils::get_nearest_idx_analytical(
                        f_lo * scale, freq, prev_cols);
                    const auto b = psr_utils::get_nearest_idx_analytical(
                        f_hi * scale, freq, prev_cols);
                    Span& p = prev[(((ways * seg) + q) * prev_rows) + parent];
                    p.lo    = std::min(p.lo, static_cast<std::uint32_t>(
                                                 a - std::min<SizeType>(a, 1)));
                    p.hi = std::max(p.hi, static_cast<std::uint32_t>(
                                              std::min(b + 1, prev_cols - 1)));
                }
            }
        }
        SizeType width = 0;
        for (const Span& s : prev) {
            if (s.lo <= s.hi) {
                width = std::max<SizeType>(width, s.hi - s.lo + 1);
            }
        }
        out.levels[below] = {.offset = out.first.size(), .width = width};
        for (const Span& s : prev) {
            out.first.push_back(s.lo > s.hi
                                    ? LevelWindows::kUnused
                                    : std::min(s.lo, static_cast<std::uint32_t>(
                                                         prev_cols - width)));
        }
        out.wanted.insert(out.wanted.end(), prev.begin(), prev.end());
        cur = std::move(prev);
    }
    return out;
}

std::vector<SweepMerge> sweep_merges(const plans::FFAPlan<ComplexType>& plan) {
    const auto& counts    = plan.get_param_counts();
    const auto tsegments  = plan.get_tsegments();
    const auto limits     = plan.get_config().get_param_limits();
    const ParamLimit freq = limits[1];
    const auto levels     = sweep_levels(plan);
    std::vector<SweepMerge> merges;
    for (SizeType i = levels.size() - 1; i > 2; --i) {
        SweepMerge merge{.level = levels[i - 1],
                         .below = levels[i],
                         .ways  = SizeType{1} << (levels[i - 1] - levels[i]),
                         .rows  = {}};
        const SizeType rows = counts[merge.level][0];
        const double cell =
            (freq.max - freq.min) / static_cast<double>(counts[merge.level][1]);
        for (SizeType r = 0; r < rows; ++r) {
            const double a =
                psr_utils::get_param_val_at_idx(limits[0], rows, r);
            core::FFAMergeRow row{};
            row.parent = static_cast<std::uint32_t>(
                psr_utils::get_nearest_idx_analytical(a, limits[0],
                                                      counts[merge.below][0]));
            for (SizeType q = 0; q < merge.ways; ++q) {
                const double t = (static_cast<double>(q) -
                                  (static_cast<double>(merge.ways - 1) / 2)) *
                                 tsegments[merge.below];
                row.w[q]       = 1.0 - (a * t * utils::kInvCval);
                row.u[q]       = t - (0.5 * a * t * t * utils::kInvCval);
                const double turns = row.u[q] * cell;
                row.step[q] =
                    static_cast<std::uint32_t>(static_cast<std::uint64_t>(
                        (turns - std::floor(turns)) * 0x1p32));
            }
            merge.rows.push_back(row);
        }
        merges.push_back(std::move(merge));
    }
    return merges;
}

template FinalColumns final_columns(const plans::FFAPlan<float>&, ParamLimit);
template FinalColumns final_columns(const plans::FFAPlan<ComplexType>&,
                                    ParamLimit);
template LevelWindows plan_level_windows(const plans::FFAPlan<float>&,
                                         ParamLimit);
template LevelWindows plan_level_windows(const plans::FFAPlan<ComplexType>&,
                                         ParamLimit);

} // namespace loki::algorithms::detail
