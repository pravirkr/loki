#pragma once

#include <span>

#include "loki/common/plans.hpp"
#include "loki/common/types.hpp"

#include "lib/core/branching.hpp"
#include "lib/utils/workspace_impl.hpp"

namespace loki::core {

void poly_taylor_to_cheby_batch(std::span<double> seed_leaves,
                                std::pair<double, double> coord_init,
                                SizeType n_leaves,
                                SizeType n_params);

SizeType poly_chebyshev_branch_batch(std::span<double> leaves_tree,
                                     std::span<double> leaves_branch,
                                     std::span<SizeType> leaves_origins,
                                     std::pair<double, double> coord_cur,
                                     std::pair<double, double> coord_prev,
                                     SizeType nbins,
                                     double eta,
                                     SizeType branch_max,
                                     SizeType n_leaves,
                                     SizeType n_params,
                                     memory::BranchingWorkspace& branch_ws);

void poly_chebyshev_resolve_batch(std::span<const double> leaves_branch,
                                  std::span<SizeType> param_indices,
                                  std::span<float> phase_shift,
                                  std::span<const ParamLimit> param_limits,
                                  std::pair<double, double> coord_add,
                                  std::pair<double, double> coord_cur,
                                  std::pair<double, double> coord_init,
                                  SizeType n_accel_init,
                                  SizeType n_freq_init,
                                  SizeType nbins,
                                  SizeType n_leaves,
                                  SizeType n_params);

/// Resolves every segment visited so far, to refold the leaves. The phases are
/// relative to the first one, the anchor, as in poly_chebyshev_resolve_batch():
/// segments added after a mid-run ascend stay aligned with the refolded
/// profile.
void poly_chebyshev_ascend_resolve_batch(
    std::span<const double> leaves_branch,
    std::span<SizeType> param_indices,
    std::span<float> phase_shift,
    std::span<const ParamLimit> param_limits,
    std::span<const std::pair<double, double>> coord_segments,
    std::pair<double, double> coord_cur,
    SizeType n_accel_init,
    SizeType n_freq_init,
    SizeType nbins,
    SizeType n_leaves,
    SizeType n_params,
    SizeType n_segments);

void poly_chebyshev_transform_batch(std::span<double> leaves_tree,
                                    std::span<SizeType> indices_tree,
                                    std::pair<double, double> coord_next,
                                    std::pair<double, double> coord_cur,
                                    SizeType n_leaves,
                                    SizeType n_params);

void poly_cheby_to_taylor_batch(std::span<double> leaves_tree,
                                std::pair<double, double> coord_report,
                                SizeType n_leaves,
                                SizeType n_params);

// Generate an approximate branching pattern for the pruning Chebyshev search.
std::vector<double> generate_bp_poly_chebyshev_approx(
    std::span<const SizeType> param_grid_count_init,
    std::span<const double> dparams_init,
    std::span<const ParamLimit> param_limits,
    double tseg_ffa,
    SizeType nsegments,
    SizeType nbins,
    double eta,
    SizeType ref_seg,
    IndexType isuggest  = 0,
    SizeType branch_max = 256);

// Generate an exact branching pattern for the pruning Chebyshev search.
// mean is the weighted average; max_children is the worst frequency.
plans::BranchingForecast
generate_bp_poly_chebyshev(std::span<const std::vector<double>> param_arr,
                           std::span<const double> dparams,
                           double tseg_ffa,
                           SizeType nsegments,
                           SizeType nbins,
                           double eta,
                           SizeType ref_seg,
                           const BranchingStageFn& on_stage = {});

} // namespace loki::core
