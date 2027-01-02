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
                                ParamLimit band,
                                bool estimate) {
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

    using Span        = core::FFAColumnSpan;
    const auto stored = sweep_levels(plan);
    // The estimate leaves out the last level, the largest and never stored.
    const SizeType top   = estimate && last >= 2 ? 1 : 0;
    const auto& top_grid = counts[stored[top]];
    const auto scaled    = [&](SizeType column) {
        return static_cast<std::uint32_t>(column * top_grid[1] /
                                          counts[last][1]);
    };
    const auto segments = [&](SizeType level) {
        return estimate ? SizeType{1} : nsegments[level];
    };
    std::vector<Span> cur(segments(stored[top]) * top_grid[0],
                          Span{scaled(out.final.first),
                               scaled(out.final.first + out.final.count - 1)});
    for (SizeType i = top;
         i + 1 < stored.size() && counts[stored[i + 1]][0] > 1; ++i) {
        const SizeType level     = stored[i];
        const SizeType below     = stored[i + 1];
        const SizeType ways      = SizeType{1} << (level - below);
        const SizeType rows      = counts[level][0];
        const SizeType prev_rows = counts[below][0];
        const SizeType prev_cols = counts[below][1];
        std::vector<Span> prev(segments(below) * prev_rows);
        const auto last_col = static_cast<std::int64_t>(prev_cols) - 1;
        for (SizeType row = 0; row < rows; ++row) {
            const double accel =
                psr_utils::get_param_val_at_idx(limits[0], rows, row);
            const SizeType parent = psr_utils::get_nearest_idx_analytical(
                accel, limits[0], prev_rows);
            for (SizeType q = 0; q < (estimate ? 1 : ways); ++q) {
                // Column i of the level lies at column at0 + (i * step) below:
                // the Doppler factor at the middle of part q.
                const double dt    = (static_cast<double>(q) -
                                      (static_cast<double>(ways - 1) / 2)) *
                                     tsegments[below];
                const double scale = 1.0 - (accel * dt * utils::kInvCval);
                const double step  = scale * static_cast<double>(prev_cols) /
                                     static_cast<double>(counts[level][1]);
                const double at0 =
                    (static_cast<double>(prev_cols) * (scale - 1.0) * freq.min /
                     (freq.max - freq.min)) +
                    (0.5 * step);
                const Span* s = cur.data() + row;
                Span* p       = prev.data() + (q * prev_rows) + parent;
                for (SizeType seg = 0; seg < segments(level);
                     ++seg, s += rows, p += ways * prev_rows) {
                    if (s->lo > s->hi) {
                        continue;
                    }
                    // One column to spare: the backends may round otherwise.
                    const auto a =
                        static_cast<std::int64_t>(
                            at0 + (static_cast<double>(s->lo) * step)) -
                        1;
                    const auto b =
                        static_cast<std::int64_t>(
                            at0 + (static_cast<double>(s->hi) * step)) +
                        1;
                    p->lo = std::min(p->lo, static_cast<std::uint32_t>(
                                                std::clamp(a, {}, last_col)));
                    p->hi = std::max(p->hi, static_cast<std::uint32_t>(
                                                std::clamp(b, {}, last_col)));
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

template <SupportedFoldType FoldType>
SizeType sweep_buffer_size(const plans::FFAPlan<FoldType>& plan,
                           const LevelWindows& windows) {
    const auto& counts   = plan.get_param_counts();
    const auto& shapes   = plan.get_fold_shapes();
    const auto nsegments = plan.get_nsegments();
    const auto stored    = sweep_levels(plan);
    SizeType size        = 0;
    for (SizeType i = 2; i < stored.size(); ++i) {
        const SizeType level = stored[i];
        const SizeType cols  = windows.levels[level].width > 0
                                   ? windows.levels[level].width
                                   : counts[level][1];
        size = std::max(size, nsegments[level] * counts[level][0] * cols * 2 *
                                  shapes[level].back());
    }
    return size;
}

template <SupportedFoldType FoldType>
std::vector<SweepMerge> sweep_merges(const plans::FFAPlan<FoldType>& plan) {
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

template SizeType sweep_buffer_size(const plans::FFAPlan<float>&,
                                    const LevelWindows&);
template SizeType sweep_buffer_size(const plans::FFAPlan<ComplexType>&,
                                    const LevelWindows&);
template FinalColumns final_columns(const plans::FFAPlan<float>&, ParamLimit);
template FinalColumns final_columns(const plans::FFAPlan<ComplexType>&,
                                    ParamLimit);
template LevelWindows
plan_level_windows(const plans::FFAPlan<float>&, ParamLimit, bool);
template LevelWindows
plan_level_windows(const plans::FFAPlan<ComplexType>&, ParamLimit, bool);
template std::vector<SweepMerge> sweep_merges(const plans::FFAPlan<float>&);
template std::vector<SweepMerge>
sweep_merges(const plans::FFAPlan<ComplexType>&);

} // namespace loki::algorithms::detail
