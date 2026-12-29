#pragma once

#include <array>
#include <numbers>
#include <optional>
#include <span>
#include <tuple>
#include <vector>

#include "loki/common/plans.hpp"
#include "loki/common/types.hpp"

#include "lib/core/branching.hpp"
#include "lib/utils/workspace_impl.hpp"

namespace loki::core {

/**
 * @brief Generate robust masks to identify circular orbit candidates.
 *
 * Returns three vector of indices
 *   - idx_circular_snap: stable, significant, and physical (high-quality
 * circular orbits)
 *   - idx_circular_crackle: unstable snap/accel but stable crackle/jerk
 * (secondary circular candidates)
 *   - idx_taylor: everything else (not circular)
 *
 * @param leaves_batch   Flat span of leaves (size:> n_leaves * (n_params + 2) *
 * 2)
 * @param indices_batch  Flat span of indices (size: n_leaves)
 * @param n_leaves      Number of leaves (batches)
 * @param n_params      Number of Taylor parameters
 * @param propagator_significance Minimum significance level for the propagator.
 Gatekeeping the circular classification. Ideally should be greater than 2.
 * @return std::tuple<std::vector<SizeType>, std::vector<SizeType>,
 * std::vector<SizeType>> (idx_circular_snap, idx_circular_crackle, idx_taylor)
 */
std::tuple<std::vector<SizeType>, std::vector<SizeType>, std::vector<SizeType>>
get_circ_taylor_mask_scattered(std::span<const double> leaves_batch,
                               std::span<SizeType> indices_batch,
                               SizeType n_leaves,
                               SizeType n_params,
                               double propagator_significance);

std::tuple<std::vector<SizeType>, std::vector<SizeType>, std::vector<SizeType>>
get_circ_taylor_mask(std::span<const double> leaves_batch,
                     SizeType n_leaves,
                     SizeType n_params,
                     double propagator_significance);

SizeType circ_taylor_branch_batch(std::span<const double> leaves_tree,
                                  std::span<double> leaves_branch,
                                  std::span<SizeType> leaves_origins,
                                  std::pair<double, double> coord_cur,
                                  SizeType nbins,
                                  double eta,
                                  SizeType branch_max,
                                  SizeType n_leaves,
                                  double propagator_significance,
                                  memory::BranchingWorkspace& branch_ws);

/// Kills the leaves that cannot be a circular orbit within the limits, at
/// validation_significance (k) cell widths: unbound (snap and acceleration
/// of one sign, both significant), or, once both are significant, a cell
/// that is wholly faster than p_orb_min (|snap| - k dsnap > omega_max^2
/// (|accel| + k daccel)) or wholly beyond the mass limit (|accel| - k daccel
/// > x_mass ((|snap| + k dsnap) / (|accel| - k daccel))^(2/3)). With
/// omega_min_sq > 0 (ep.p_orb_max) it also kills a leaf whose
/// acceleration is significant and whose whole cell is a slower orbit:
/// |snap| + k dsnap < omega_min_sq (|accel| - k daccel). 0 skips that test.
SizeType circ_taylor_validate_batch(std::span<double> leaves_branch,
                                    std::span<SizeType> leaves_origins,
                                    SizeType n_leaves,
                                    double p_orb_min,
                                    double omega_min_sq,
                                    double x_mass_const,
                                    double validation_significance,
                                    double propagator_significance = 2.0);

/// omega_min^2 = (2 pi / p_orb_max)^2 of the validation, 0 without a limit.
[[nodiscard]] inline double
circ_omega_min_sq(std::optional<double> p_orb_max) noexcept {
    if (!p_orb_max.has_value()) {
        return 0.0;
    }
    const double omega_min = 2.0 * std::numbers::pi / *p_orb_max;
    return omega_min * omega_min;
}

void circ_taylor_resolve_batch(std::span<const double> leaves_tree,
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
                               double propagator_significance);

/// Resolves every segment visited so far, to refold the leaves. The phases are
/// relative to the first one, the anchor, as in circ_taylor_resolve_batch():
/// segments added after a mid-run ascend stay aligned with the refolded
/// profile.
void circ_taylor_ascend_resolve_batch(
    std::span<const double> leaves_tree,
    std::span<SizeType> param_indices,
    std::span<float> phase_shift,
    std::span<const ParamLimit> param_limits,
    std::span<const std::pair<double, double>> coord_segments,
    std::pair<double, double> coord_cur,
    SizeType n_accel_init,
    SizeType n_freq_init,
    SizeType nbins,
    SizeType n_leaves,
    SizeType n_segments,
    double propagator_significance);

/// Transforms the leaves to @p coord_next and writes each one's basis code
/// (search::LeafBasis) into its basis slot. When @p basis_counts is set, adds
/// the leaves propagated as snap- and as crackle-resolved orbits to
/// (*basis_counts)[0] and [1].
void circ_taylor_transform_batch(
    std::span<double> leaves_tree,
    std::span<SizeType> indices_tree,
    std::pair<double, double> coord_next,
    std::pair<double, double> coord_cur,
    SizeType n_leaves,
    bool use_conservative_tile,
    double propagator_significance,
    std::array<SizeType, 2>* basis_counts = nullptr);

// mean is the weighted average of the d4..d1 products (including the
// snap-occupancy factor). max_children is the largest child count of any
// parent: every width, crackle included, is carried as the kernels refine
// it, and each level's d4..d1 product is multiplied by the crackle split that
// hole expansion can apply to every child. With the conservative tile the
// carried crackle width also widens the others, and so the mean.
plans::BranchingForecast
generate_bp_circ_taylor(std::span<const std::vector<double>> param_arr,
                        std::span<const double> dparams,
                        double tseg_ffa,
                        SizeType nsegments,
                        SizeType nbins,
                        double eta,
                        SizeType ref_seg,
                        bool use_conservative_tile       = false,
                        const BranchingStageFn& on_stage = {});

} // namespace loki::core
