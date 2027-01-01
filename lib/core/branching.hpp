#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

#include "loki/common/plans.hpp"
#include "loki/common/types.hpp"

namespace loki::core {

/**
 * @brief Observer of a branching simulation, called once per pruning stage.
 *
 * @details `stage` is the pruning level minus one. `leaves_per_seed[i]` is
 * the number of leaves that one seed at frequency cell `i` of the simulated
 * grid has after that stage, before any pruning: the product of the cell's
 * branching factors so far. The
 * branching pattern's mean of a stage is the ratio of the cell sums of two
 * consecutive stages. The span is valid only during the call.
 */
using BranchingStageFn = std::function<void(
    SizeType stage, std::span<const double> leaves_per_seed)>;

/**
 * @brief The same observer over runs of neighbouring frequency cells that
 * branch alike in every stage: run `r` holds the cells
 * `[edges[r], edges[r + 1])`, each with `leaves_per_seed[r]` leaves per seed.
 * The edges are the same in every call.
 */
using BranchingRunFn =
    std::function<void(SizeType stage,
                       std::span<const SizeType> edges,
                       std::span<const double> leaves_per_seed)>;

/// Leaf basis of a branching simulation.
enum class BranchingBasis : std::uint8_t {
    kPolyTaylor,
    kCircTaylor, ///< Five parameters; crackle counts in `max_children` only.
    kPolyChebyshev,
};

/**
 * @brief Branching factors of every pruning stage, simulated for a leaf at each
 * frequency cell.
 *
 * @details `mean` is the average over the leaves of all cells. `max_children`
 * is the largest child count of any parent: every width is carried as the
 * kernels refine it, and for circular orbits each level's d4..d1 product is
 * multiplied by the crackle split that hole expansion can apply to every child.
 * With the conservative tile the carried crackle width also widens the others,
 * and so the mean.
 */
[[nodiscard]] plans::BranchingForecast
simulate_branching_cells(BranchingBasis basis,
                         std::span<const double> f0_batch,
                         std::span<const double> dparams,
                         double tseg_ffa,
                         SizeType nsegments,
                         SizeType nbins,
                         double eta,
                         SizeType ref_seg,
                         bool use_conservative_tile,
                         const BranchingStageFn& on_stage = {});

/**
 * @brief Children per stage of one leaf, from the branching kernels: starts at
 * seed @p isuggest (negative: from the last) and follows the first child.
 */
[[nodiscard]] std::vector<double>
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
                          bool use_conservative_tile);

/**
 * @brief simulate_branching_cells(), computed for runs of equal cells instead
 * of cell by cell.
 *
 * @details Every branching factor is a non-decreasing step function of the
 * cell's frequency, so all cells between two cells of equal factors share
 * them and only the steps are searched for. The leaf counts are integers whose
 * sums are exact, and a stage whose sums are not is added cell by cell, so the
 * result is the one of the cell-by-cell simulation to the last bit.
 *
 * @param f0_batch Frequencies of the cells, ascending.
 * @return std::nullopt, without a call of @p on_stage, if a factor lies within
 * rounding of its next step. The caller then simulates every cell.
 */
[[nodiscard]] std::optional<plans::BranchingForecast>
simulate_branching_runs(BranchingBasis basis,
                        std::span<const double> f0_batch,
                        std::span<const double> dparams,
                        double tseg_ffa,
                        SizeType nsegments,
                        SizeType nbins,
                        double eta,
                        SizeType ref_seg,
                        bool use_conservative_tile,
                        const BranchingRunFn& on_stage = {});

} // namespace loki::core
