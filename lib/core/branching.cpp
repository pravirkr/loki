#include "lib/core/branching.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include "lib/core/chebyshev.hpp"
#include "lib/core/taylor.hpp"
#include "lib/core/transforms.hpp"
#include "lib/detail/error_check.hpp"
#include "lib/detail/psr_utils.hpp"
#include "lib/detail/utils.hpp"
#include "lib/utils/workspace_impl.hpp"

namespace loki::core {

namespace {

constexpr SizeType kMaxParams = 5;
/// Doubles hold integers exactly below 2^53.
constexpr double kExactLimit = 9007199254740992.0;
/// A width over its step at which a parameter splits: the kernels ask for a
/// shift of eta * (1 - kBranchShiftRelTol) bins, and the shift is eta *
/// (width / step - 1) for every parameter of both bases.
constexpr double kSplitRatio = 2.0 - utils::kBranchShiftRelTol;
/// Relative distance to a step of the branching factor below which rounding
/// could decide it. The widths of the two simulations differ by a few units
/// in the last place per stage.
constexpr double kRoundingGuard = 1.0e-11;

using Counts = std::array<SizeType, kMaxParams>;

/**
 * Runs of cells with one branching history. A leaf's width of parameter j at
 * frequency f is hypot(fixed, per_f / f): the starting widths are constant
 * except the velocity's, which is C / f times the frequency step, and splits
 * and transforms keep that form.
 */
struct Runs {
    std::vector<SizeType> edges; ///< n_runs + 1 cell indices.
    std::vector<double> leaves;  ///< Leaves per seed.
    std::vector<int> twos;       ///< Factors of two in `leaves`.
    std::vector<double> fixed;   ///< n_runs * n_params.
    std::vector<double> per_f;   ///< n_runs * n_params.

    [[nodiscard]] SizeType size() const noexcept { return leaves.size(); }
    void clear() noexcept {
        edges.clear();
        leaves.clear();
        twos.clear();
        fixed.clear();
        per_f.clear();
    }
};

/// Buffers of branch_stage, kept from stage to stage.
struct Scratch {
    Runs next;
    std::vector<double> parents; ///< Leaves per seed before the stage.
    std::vector<double> factors; ///< Counted branching factor of the stage.
    std::vector<double> cell_parents;
    std::vector<double> cell_factors;
};

/// Branching factors of one stage.
class StageCounts {
public:
    /// @p steps are the parameter steps times the frequency.
    StageCounts(std::span<const double> f0_batch, std::span<const double> steps)
        : m_f0(f0_batch),
          m_n_params(steps.size()) {
        for (SizeType j = 0; j < m_n_params; ++j) {
            m_inv_step2[j] = 1.0 / (steps[j] * steps[j]);
        }
    }

    /// The factors of run @p r at frequency cell @p cell.
    [[nodiscard]] Counts at(const Runs& runs, SizeType r, SizeType cell) {
        constexpr double kNoSplit2 =
            kSplitRatio * kSplitRatio * (1.0 - (4.0 * kRoundingGuard));
        Counts counts;
        counts.fill(1);
        const double f2 = m_f0[cell] * m_f0[cell];
        for (SizeType j = 0; j < m_n_params; ++j) {
            const double fixed = runs.fixed[(r * m_n_params) + j];
            const double per_f = runs.per_f[(r * m_n_params) + j];
            const double ratio2 =
                ((fixed * fixed * f2) + (per_f * per_f)) * m_inv_step2[j];
            if (ratio2 < kNoSplit2) {
                continue;
            }
            const double ratio = std::sqrt(ratio2);
            const double count = std::ceil(ratio - utils::kFloatEps);
            const double below = count - (ratio - utils::kFloatEps);
            const double guard = kRoundingGuard * ratio;
            if (ratio < kSplitRatio * (1.0 + kRoundingGuard) || below < guard ||
                below > 1.0 - guard || ratio > kExactLimit) {
                m_ambiguous = true;
                return counts;
            }
            counts[j] = static_cast<SizeType>(count);
        }
        return counts;
    }

    [[nodiscard]] bool ambiguous() const noexcept { return m_ambiguous; }

private:
    std::span<const double> m_f0;
    SizeType m_n_params;
    std::array<double, kMaxParams> m_inv_step2{};
    bool m_ambiguous{false};
};

/// Totals of one stage over the cells.
struct StageTotals {
    double parents{0.0};
    double children{0.0};
    SizeType max_children{0};
    bool certain{true}; ///< No factor was too close to its next step.
};

/// Sums a stage cell by cell, for sums too large to be exact: they then
/// depend on the order of the terms, so this is the loop of the cell-by-cell
/// simulations.
void sum_cells(Scratch& scratch, StageTotals& totals) {
    const auto& edges      = scratch.next.edges;
    const SizeType n_cells = edges.back();
    auto& weights          = scratch.cell_parents;
    auto& n_branches       = scratch.cell_factors;
    weights.resize(n_cells);
    n_branches.resize(n_cells);
    for (SizeType r = 0; r < scratch.parents.size(); ++r) {
        const auto begin = static_cast<IndexType>(edges[r]);
        const auto end   = static_cast<IndexType>(edges[r + 1]);
        std::fill(weights.begin() + begin, weights.begin() + end,
                  scratch.parents[r]);
        std::fill(n_branches.begin() + begin, n_branches.begin() + end,
                  scratch.factors[r]);
    }
    double children = 0.0;
    double parents  = 0.0;
    for (SizeType i = 0; i < n_cells; ++i) {
        children += weights[i] * n_branches[i];
        parents += weights[i];
        weights[i] *= n_branches[i];
    }
    totals.children = children;
    totals.parents  = parents;
}

/// Splits @p runs where the branching factors of the stage change with
/// frequency and applies them. The first @p n_uncounted parameters count in
/// `max_children` only.
StageTotals branch_stage(Runs& runs,
                         StageCounts& stage,
                         SizeType n_params,
                         SizeType n_uncounted,
                         Scratch& scratch) {
    StageTotals totals;
    auto& next = scratch.next;
    next.clear();
    scratch.parents.clear();
    scratch.factors.clear();
    int parent_twos = std::numeric_limits<int>::max();
    int child_twos  = parent_twos;
    // Cells [begin, end) of run r with the factors `counts`.
    const auto append = [&](SizeType r, SizeType begin, SizeType end,
                            const Counts& counts) {
        double counted   = 1.0;
        double uncounted = 1.0;
        int twos         = runs.twos[r];
        for (SizeType j = 0; j < n_params; ++j) {
            const auto n = static_cast<double>(counts[j]);
            if (j < n_uncounted) {
                uncounted *= n;
            } else {
                counted *= n;
                twos += std::countr_zero(counts[j]);
            }
            next.fixed.push_back(runs.fixed[(r * n_params) + j] / n);
            next.per_f.push_back(runs.per_f[(r * n_params) + j] / n);
        }
        const auto n_cells = static_cast<double>(end - begin);
        const double child = runs.leaves[r] * counted;
        totals.parents += n_cells * runs.leaves[r];
        totals.children += n_cells * child;
        if (counted * uncounted >= kExactLimit) {
            totals.certain = false;
            return;
        }
        totals.max_children = std::max(
            totals.max_children, static_cast<SizeType>(counted * uncounted));
        parent_twos = std::min(parent_twos, runs.twos[r]);
        child_twos  = std::min(child_twos, twos);
        scratch.parents.push_back(runs.leaves[r]);
        scratch.factors.push_back(counted);
        next.edges.push_back(end);
        next.leaves.push_back(child);
        next.twos.push_back(twos);
    };

    next.edges.push_back(0);
    for (SizeType r = 0; r < runs.size(); ++r) {
        SizeType begin     = runs.edges[r];
        const SizeType end = runs.edges[r + 1];
        const auto last    = stage.at(runs, r, end - 1);
        auto counts        = stage.at(runs, r, begin);
        while (counts != last && !stage.ambiguous()) {
            // The last cell with the factors of `begin`.
            SizeType same  = begin;
            SizeType other = end - 1;
            while (other - same > 1) {
                const SizeType mid = std::midpoint(same, other);
                (stage.at(runs, r, mid) == counts ? same : other) = mid;
            }
            append(r, begin, other, counts);
            begin  = other;
            counts = stage.at(runs, r, begin);
        }
        append(r, begin, end, counts);
    }
    totals.certain = totals.certain && !stage.ambiguous();
    // Every term of a sum is a multiple of 2^twos, so partial sums below
    // 2^(53 + twos) are exact in any order.
    if (totals.certain &&
        (totals.parents >= std::ldexp(kExactLimit, parent_twos) ||
         totals.children >= std::ldexp(kExactLimit, child_twos))) {
        sum_cells(scratch, totals);
    }
    std::swap(runs, next);
    return totals;
}

} // namespace

plans::BranchingForecast
simulate_branching_cells(BranchingBasis basis,
                         std::span<const double> f0_batch,
                         std::span<const double> dparams,
                         double tseg_ffa,
                         SizeType nsegments,
                         SizeType nbins,
                         double eta,
                         SizeType ref_seg,
                         bool use_conservative_tile,
                         const BranchingStageFn& on_stage) {
    const bool chebyshev = basis == BranchingBasis::kPolyChebyshev;
    // The mean follows d4..d1 only: crackle splits only in the hole, a
    // negligible share of the tree. The workspace bound needs crackle too.
    // The kernels give every child the refined widths of all five parameters,
    // crackle included, in the hole or not, and the transform moves widths
    // independently of the leaf's values. So a leaf's widths depend only on
    // its frequency and the level, the loop carries them all as the kernels
    // do, and max_children is exact: a parent with significant jerk and
    // insignificant snap or accel puts every child in the hole.
    // n_branches is intentionally not halved on the first snap split:
    // validation only removes unphysical snap once |snap| > k * dsnap
    // (typically ~10 levels after the first split), so halving early
    // undercounts the tree peak by ~2x on pure noise.
    const SizeType n_uncounted = basis == BranchingBasis::kCircTaylor ? 1 : 0;
    const auto n_params        = dparams.size();
    const auto n_freqs         = f0_batch.size();
    const psr_utils::MiddleOutScheme scheme(nsegments, ref_seg, tseg_ffa);

    std::vector<double> dparam_cur(n_freqs * n_params);
    for (SizeType i = 0; i < n_freqs; ++i) {
        std::ranges::copy(dparams, dparam_cur.begin() +
                                       static_cast<IndexType>(i * n_params));
        // f = f0(1 - v / C) => dv = -(C/f0) * df
        dparam_cur[(i * n_params) + n_params - 1] *= utils::kCval / f0_batch[i];
    }
    if (chebyshev) {
        taylor_to_cheby_errors_batch(dparam_cur, scheme.get_coord(0).second,
                                     n_freqs, n_params);
    }

    std::vector<double> dparam_new(n_freqs * n_params);
    std::vector<double> shift_bins(n_freqs * n_params);
    std::vector<double> weights(n_freqs, 1.0);
    plans::BranchingForecast out;
    out.mean.resize(nsegments - 1);
    for (SizeType level = 1; level < nsegments; ++level) {
        const auto coord_next = scheme.get_coord(level);
        const auto coord_cur  = scheme.get_current_coord(level);
        // Wanted widths, and the drift in bins the present ones allow
        if (chebyshev) {
            shift_cheb_errors_batch(dparam_cur, coord_cur.second,
                                    scheme.get_coord(level - 1).second, n_freqs,
                                    n_params);
            psr_utils::poly_cheb_step_vec(n_params, nbins, eta, f0_batch,
                                          dparam_new);
            psr_utils::poly_cheb_shift_vec(dparam_cur, dparam_new, nbins,
                                           f0_batch, shift_bins, n_freqs,
                                           n_params);
        } else {
            psr_utils::poly_taylor_step_d_vec(n_params, coord_cur.second, nbins,
                                              eta, f0_batch, dparam_new, 0);
            psr_utils::poly_taylor_shift_d_vec(
                dparam_cur, dparam_new, coord_cur.second, nbins, f0_batch, 0,
                shift_bins, n_freqs, n_params);
        }

        double children = 0.0;
        double parents  = 0.0;
        for (SizeType i = 0; i < n_freqs; ++i) {
            double n_branches    = 1.0;
            SizeType n_expansion = 1;
            for (SizeType j = 0; j < n_params; ++j) {
                const auto idx = (i * n_params) + j;
                if (shift_bins[idx] <
                    (eta * (1.0 - utils::kBranchShiftRelTol))) {
                    continue;
                }
                const auto ratio = dparam_cur[idx] / dparam_new[idx];
                const auto n     = std::max(
                    SizeType{1},
                    static_cast<SizeType>(std::ceil(ratio - utils::kFloatEps)));
                dparam_cur[idx] /= static_cast<double>(n);
                if (j < n_uncounted) {
                    n_expansion *= n;
                } else {
                    n_branches *= static_cast<double>(n);
                }
            }
            const auto product =
                static_cast<SizeType>(std::llround(n_branches));
            constexpr auto kMax = std::numeric_limits<SizeType>::max();
            out.max_children    = std::max(
                out.max_children,
                product > kMax / n_expansion ? kMax : product * n_expansion);
            // Average branching factor of the stage, and the new weights
            children += weights[i] * n_branches;
            parents += weights[i];
            weights[i] *= n_branches;
        }
        out.mean[level - 1] = children / parents;
        if (on_stage) {
            on_stage(level - 1, weights);
        }

        // Move the widths to the next segment
        if (chebyshev) {
            shift_cheb_errors_batch(dparam_cur, coord_next.second,
                                    coord_cur.second, n_freqs, n_params);
        } else {
            dparam_cur = shift_taylor_errors_batch(
                dparam_cur, coord_next.first - coord_cur.first,
                use_conservative_tile, n_freqs, n_params);
        }
    }
    return out;
}

std::vector<double>
branching_pattern_of_leaf(BranchingBasis basis,
                          std::span<const SizeType> param_grid_count_init,
                          std::span<const double> dparams_init,
                          std::span<const ParamLimit> param_limits,
                          double tseg_ffa,
                          SizeType nsegments,
                          SizeType nbins,
                          double eta,
                          SizeType ref_seg,
                          IndexType isuggest,
                          bool use_conservative_tile) {
    constexpr SizeType kBranchMax = 256;
    const bool chebyshev          = basis == BranchingBasis::kPolyChebyshev;
    const auto n_params           = param_grid_count_init.size();
    const auto leaves_stride      = (n_params + 2) * 2;
    const psr_utils::MiddleOutScheme scheme(nsegments, ref_seg, tseg_ffa);

    const auto n_leaves =
        std::reduce(param_grid_count_init.begin(), param_grid_count_init.end(),
                    SizeType{1}, std::multiplies<>());
    std::vector<double> seed_leaves(n_leaves * leaves_stride);
    poly_taylor_seed(param_grid_count_init, dparams_init, param_limits,
                     seed_leaves, scheme.get_coord(0), n_params);
    if (chebyshev) {
        poly_taylor_to_cheby_batch(seed_leaves, scheme.get_coord(0), n_leaves,
                                   n_params);
    }
    if (isuggest < 0) { // counts from the end
        isuggest += static_cast<IndexType>(n_leaves);
    }
    error_check::check_greater_equal(isuggest, 0,
                                     "isuggest must be non-negative");
    error_check::check_less(isuggest, static_cast<IndexType>(n_leaves),
                            "isuggest must be less than n_leaves");
    const auto seed =
        std::span(seed_leaves).subspan(leaves_stride * isuggest, leaves_stride);
    std::vector<double> leaf(seed.begin(), seed.end());

    std::vector<double> children(kBranchMax * leaves_stride);
    std::vector<SizeType> indices(kBranchMax);
    memory::BranchingWorkspace branch_ws(1, kBranchMax, n_params);
    std::vector<double> pattern(nsegments - 1);
    for (SizeType level = 1; level < nsegments; ++level) {
        const auto coord_next = scheme.get_coord(level);
        const auto coord_cur  = scheme.get_current_coord(level);
        const auto n_children =
            chebyshev
                ? poly_chebyshev_branch_batch(
                      leaf, children, indices, coord_cur,
                      scheme.get_coord(level - 1), nbins, eta, kBranchMax, 1,
                      n_params, branch_ws)
                : poly_taylor_branch_batch(leaf, children, indices, coord_cur,
                                           nbins, eta, kBranchMax, 1, n_params,
                                           branch_ws);
        pattern[level - 1] = static_cast<double>(n_children);
        // Follow the first child.
        std::copy_n(children.begin(), leaves_stride, leaf.begin());
        indices[0] = 0;
        if (chebyshev) {
            poly_chebyshev_transform_batch(leaf, indices, coord_next, coord_cur,
                                           1, n_params);
        } else {
            poly_taylor_transform_batch(leaf, indices, coord_next, coord_cur, 1,
                                        n_params, use_conservative_tile);
        }
    }
    if (std::ranges::find(pattern, static_cast<double>(kBranchMax)) !=
        pattern.end()) {
        throw std::runtime_error("Branching pattern is truncated due to "
                                 "branch_max. Increase branch_max.");
    }
    return pattern;
}

std::optional<plans::BranchingForecast>
simulate_branching_runs(BranchingBasis basis,
                        std::span<const double> f0_batch,
                        std::span<const double> dparams,
                        double tseg_ffa,
                        SizeType nsegments,
                        SizeType nbins,
                        double eta,
                        SizeType ref_seg,
                        bool use_conservative_tile,
                        const BranchingRunFn& on_stage) {
    const auto n_params = dparams.size();
    error_check::check(n_params > 0 && n_params <= kMaxParams,
                       "simulate_branching_runs: needs 1 to 5 parameters");
    error_check::check(basis != BranchingBasis::kPolyChebyshev ||
                           !use_conservative_tile,
                       "simulate_branching_runs: Chebyshev has no "
                       "conservative tile");
    error_check::check(!f0_batch.empty(),
                       "simulate_branching_runs: needs a frequency cell");
    const bool chebyshev       = basis == BranchingBasis::kPolyChebyshev;
    const SizeType n_uncounted = basis == BranchingBasis::kCircTaylor ? 1 : 0;
    const psr_utils::MiddleOutScheme scheme(nsegments, ref_seg, tseg_ffa);

    Runs runs{.edges  = {0, f0_batch.size()},
              .leaves = {1.0},
              .twos   = {0},
              .fixed  = {dparams.begin(), dparams.end()},
              .per_f  = std::vector<double>(n_params, 0.0)};
    // f = f0(1 - v / C) => dv = -(C/f0) * df
    runs.fixed.back() = 0.0;
    runs.per_f.back() = dparams.back() * utils::kCval;
    auto coord_prev   = scheme.get_coord(0);
    if (chebyshev) {
        const auto scale = coord_prev.second;
        taylor_to_cheby_errors_batch(runs.fixed, scale, 1, n_params);
        taylor_to_cheby_errors_batch(runs.per_f, scale, 1, n_params);
    }

    plans::BranchingForecast out;
    out.mean.resize(nsegments - 1);
    std::vector<std::pair<std::vector<SizeType>, std::vector<double>>> stages;
    Scratch scratch;
    for (SizeType level = 1; level < nsegments; ++level) {
        // The stage branches at the span of `level` about the reference of
        // the level before it, then moves to its own reference.
        const auto [ref_prev, scale_prev] = coord_prev;
        const auto [ref_cur, scale_cur]   = scheme.get_coord(level);
        coord_prev                        = {ref_cur, scale_cur};
        std::vector<double> steps;
        if (chebyshev) {
            shift_cheb_errors_batch(runs.fixed, scale_cur, scale_prev,
                                    runs.size(), n_params);
            shift_cheb_errors_batch(runs.per_f, scale_cur, scale_prev,
                                    runs.size(), n_params);
            steps.assign(n_params, eta / static_cast<double>(nbins));
        } else {
            steps = psr_utils::poly_taylor_step_f(n_params, scale_cur, nbins,
                                                  eta, 0.0);
        }
        for (auto& step : steps) {
            step *= utils::kCval;
        }
        StageCounts stage(f0_batch, steps);
        const auto totals =
            branch_stage(runs, stage, n_params, n_uncounted, scratch);
        if (!totals.certain) {
            return std::nullopt;
        }
        out.max_children    = std::max(out.max_children, totals.max_children);
        out.mean[level - 1] = totals.children / totals.parents;
        if (on_stage) {
            stages.emplace_back(runs.edges, runs.leaves);
        }
        // The span does not change with the reference, so neither do
        // Chebyshev widths.
        if (use_conservative_tile) {
            const double delta_t = ref_cur - ref_prev;
            runs.fixed = shift_taylor_errors_batch(runs.fixed, delta_t, true,
                                                   runs.size(), n_params);
            runs.per_f = shift_taylor_errors_batch(runs.per_f, delta_t, true,
                                                   runs.size(), n_params);
        }
    }
    // Later stages only split runs: hand every stage over on the final ones.
    std::vector<double> leaves(runs.size());
    for (SizeType s = 0; s < stages.size(); ++s) {
        const auto& [edges, stage_leaves] = stages[s];
        for (SizeType r = 0, from = 0; r < runs.size(); ++r) {
            while (edges[from + 1] <= runs.edges[r]) {
                ++from;
            }
            leaves[r] = stage_leaves[from];
        }
        on_stage(s, runs.edges, leaves);
    }
    return out;
}

} // namespace loki::core
