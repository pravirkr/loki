#include "lib/core/taylor.hpp"

#include <cmath>
#include <span>
#include <stdexcept>
#include <utility>

#include "loki/common/types.hpp"

#include "lib/cpu/branch_leaves.hpp"
#include "lib/detail/error_check.hpp"
#include "lib/detail/psr_utils.hpp"
#include "lib/detail/utils.hpp"
#include "lib/utils/workspace_impl.hpp"

namespace loki::core {

namespace {

void poly_taylor_resolve_accel_batch(std::span<const double> leaves_tree,
                                     std::span<SizeType> param_indices,
                                     std::span<float> phase_shift,
                                     std::span<const ParamLimit> param_limits,
                                     std::pair<double, double> coord_add,
                                     std::pair<double, double> coord_cur,
                                     std::pair<double, double> coord_init,
                                     SizeType n_accel_init,
                                     SizeType n_freq_init,
                                     SizeType nbins,
                                     SizeType n_leaves) {
    constexpr SizeType kParams       = 2;
    constexpr SizeType kParamStride  = 2;
    constexpr SizeType kLeavesStride = (kParams + 2) * kParamStride;

    error_check::check_greater_equal(leaves_tree.size(),
                                     n_leaves * kLeavesStride,
                                     "leaves_tree size mismatch");
    error_check::check_greater_equal(param_indices.size(), n_leaves,
                                     "param_indices size mismatch");
    error_check::check_greater_equal(phase_shift.size(), n_leaves,
                                     "phase_shift size mismatch");
    error_check::check_equal(param_limits.size(), kParams,
                             "param_limits size mismatch");

    const auto [t0_cur, scale_cur]   = coord_cur;
    const auto [t0_init, scale_init] = coord_init;
    const auto [t0_add, scale_add]   = coord_add;

    const auto& lim_accel = param_limits[0];
    const auto& lim_freq  = param_limits[1];

    // Pre-compute constants to avoid repeated calculations
    const auto dt_add   = t0_add - t0_cur;
    const auto dt_init  = t0_init - t0_cur;
    const auto dt       = dt_add - dt_init;
    const auto half_dt2 = 0.5 * ((dt_add * dt_add) - (dt_init * dt_init));

    for (SizeType i = 0; i < n_leaves; ++i) {
        const auto lo      = i * kLeavesStride;
        const auto a_cur   = leaves_tree[lo + 0];
        const auto v_cur   = leaves_tree[lo + 2];
        const auto f0      = leaves_tree[lo + 6];
        const auto a_new   = a_cur;
        const auto v_add   = v_cur + (a_cur * dt_add);
        const auto delta_d = (v_cur * dt) + (a_cur * half_dt2);
        // Calculates new frequency based on the first-order Doppler
        // approximation:
        const auto f_new     = f0 * (1.0 - (v_add * utils::kInvCval));
        const auto delay_rel = delta_d * utils::kInvCval;

        // Find nearest grid indices
        const auto idx_a = psr_utils::get_nearest_idx_analytical(
            a_new, lim_accel, n_accel_init);
        const auto idx_f =
            psr_utils::get_nearest_idx_analytical(f_new, lim_freq, n_freq_init);
        param_indices[i] = (idx_a * n_freq_init) + idx_f;
        phase_shift[i]   = psr_utils::get_phase_idx(dt, f0, nbins, delay_rel);
    }
}

void poly_taylor_resolve_jerk_batch(std::span<const double> leaves_tree,
                                    std::span<SizeType> param_indices,
                                    std::span<float> phase_shift,
                                    std::span<const ParamLimit> param_limits,
                                    std::pair<double, double> coord_add,
                                    std::pair<double, double> coord_cur,
                                    std::pair<double, double> coord_init,
                                    SizeType n_accel_init,
                                    SizeType n_freq_init,
                                    SizeType nbins,
                                    SizeType n_leaves) {
    constexpr SizeType kParams       = 3;
    constexpr SizeType kParamStride  = 2;
    constexpr SizeType kLeavesStride = (kParams + 2) * kParamStride;

    error_check::check_greater_equal(leaves_tree.size(),
                                     n_leaves * kLeavesStride,
                                     "leaves_tree size mismatch");
    error_check::check_greater_equal(param_indices.size(), n_leaves,
                                     "param_indices size mismatch");
    error_check::check_greater_equal(phase_shift.size(), n_leaves,
                                     "phase_shift size mismatch");
    error_check::check_equal(param_limits.size(), kParams,
                             "param_limits size mismatch");

    const auto [t0_cur, scale_cur]   = coord_cur;
    const auto [t0_init, scale_init] = coord_init;
    const auto [t0_add, scale_add]   = coord_add;

    const auto& lim_accel = param_limits[1];
    const auto& lim_freq  = param_limits[2];

    // Pre-compute constants to avoid repeated calculations
    const auto dt_add        = t0_add - t0_cur;
    const auto dt_init       = t0_init - t0_cur;
    const auto half_dt2_add  = 0.5 * (dt_add * dt_add);
    const auto half_dt2_init = 0.5 * (dt_init * dt_init);
    const auto dt            = dt_add - dt_init;
    const auto half_dt2      = half_dt2_add - half_dt2_init;
    const auto sixth_dt3 =
        ((half_dt2_add * dt_add) - (half_dt2_init * dt_init)) / 3.0;

    for (SizeType i = 0; i < n_leaves; ++i) {
        const auto lo    = i * kLeavesStride;
        const auto j_cur = leaves_tree[lo + 0];
        const auto a_cur = leaves_tree[lo + 2];
        const auto v_cur = leaves_tree[lo + 4];
        const auto f0    = leaves_tree[lo + 8];
        const auto a_new = a_cur + (j_cur * dt_add);
        const auto v_add = v_cur + (a_cur * dt_add) + (j_cur * half_dt2_add);
        const auto delta_d =
            (v_cur * dt) + (a_cur * half_dt2) + (j_cur * sixth_dt3);
        // Calculates new frequency based on the first-order Doppler
        // approximation:
        const auto f_new     = f0 * (1.0 - (v_add * utils::kInvCval));
        const auto delay_rel = delta_d * utils::kInvCval;

        // Calculate relative phase
        phase_shift[i] = psr_utils::get_phase_idx(dt, f0, nbins, delay_rel);
        // Find nearest grid indices
        const auto idx_a = psr_utils::get_nearest_idx_analytical(
            a_new, lim_accel, n_accel_init);
        const auto idx_f =
            psr_utils::get_nearest_idx_analytical(f_new, lim_freq, n_freq_init);
        param_indices[i] = (idx_a * n_freq_init) + idx_f;
    }
}

void poly_taylor_resolve_snap_batch(std::span<const double> leaves_tree,
                                    std::span<SizeType> param_indices,
                                    std::span<float> phase_shift,
                                    std::span<const ParamLimit> param_limits,
                                    std::pair<double, double> coord_add,
                                    std::pair<double, double> coord_cur,
                                    std::pair<double, double> coord_init,
                                    SizeType n_accel_init,
                                    SizeType n_freq_init,
                                    SizeType nbins,
                                    SizeType n_leaves) {
    constexpr SizeType kParams       = 4;
    constexpr SizeType kParamStride  = 2;
    constexpr SizeType kLeavesStride = (kParams + 2) * kParamStride;

    error_check::check_greater_equal(leaves_tree.size(),
                                     n_leaves * kLeavesStride,
                                     "leaves_tree size mismatch");
    error_check::check_greater_equal(param_indices.size(), n_leaves,
                                     "param_indices size mismatch");
    error_check::check_greater_equal(phase_shift.size(), n_leaves,
                                     "phase_shift size mismatch");
    error_check::check_equal(param_limits.size(), kParams,
                             "param_limits size mismatch");

    const auto [t0_cur, scale_cur]   = coord_cur;
    const auto [t0_init, scale_init] = coord_init;
    const auto [t0_add, scale_add]   = coord_add;

    const auto& lim_accel = param_limits[2];
    const auto& lim_freq  = param_limits[3];

    // Pre-compute constants to avoid repeated calculations
    const auto dt_add        = t0_add - t0_cur;
    const auto dt_init       = t0_init - t0_cur;
    const auto half_dt2_add  = 0.5 * (dt_add * dt_add);
    const auto half_dt2_init = 0.5 * (dt_init * dt_init);
    const auto dt            = dt_add - dt_init;
    const auto half_dt2      = half_dt2_add - half_dt2_init;
    const auto sixth_dt3 =
        ((half_dt2_add * dt_add) - (half_dt2_init * dt_init)) / 3.0;
    const auto twenty_fourth_dt4 =
        ((half_dt2_add * half_dt2_add) - (half_dt2_init * half_dt2_init)) / 6.0;

    for (SizeType i = 0; i < n_leaves; ++i) {
        const auto lo      = i * kLeavesStride;
        const auto s_cur   = leaves_tree[lo + 0];
        const auto j_cur   = leaves_tree[lo + 2];
        const auto a_cur   = leaves_tree[lo + 4];
        const auto v_cur   = leaves_tree[lo + 6];
        const auto f0      = leaves_tree[lo + 10];
        const auto a_new   = a_cur + (j_cur * dt_add) + (s_cur * half_dt2_add);
        const auto v_add   = v_cur + (a_cur * dt_add) + (j_cur * half_dt2_add) +
                             (s_cur * half_dt2_add * dt_add / 3.0);
        const auto delta_d = (v_cur * dt) + (a_cur * half_dt2) +
                             (j_cur * sixth_dt3) + (s_cur * twenty_fourth_dt4);
        // Calculates new frequency based on the first-order Doppler
        // approximation:
        const auto f_new     = f0 * (1.0 - (v_add * utils::kInvCval));
        const auto delay_rel = delta_d * utils::kInvCval;

        // Calculate relative phase
        phase_shift[i] = psr_utils::get_phase_idx(dt, f0, nbins, delay_rel);
        // Find nearest grid indices
        const auto idx_a = psr_utils::get_nearest_idx_analytical(
            a_new, lim_accel, n_accel_init);
        const auto idx_f =
            psr_utils::get_nearest_idx_analytical(f_new, lim_freq, n_freq_init);
        param_indices[i] = (idx_a * n_freq_init) + idx_f;
    }
}

template <bool UseConservativeTile>
void poly_taylor_transform_accel_batch(std::span<double> leaves_tree,
                                       std::span<SizeType> indices_tree,
                                       std::pair<double, double> coord_next,
                                       std::pair<double, double> coord_cur,
                                       SizeType n_leaves) {
    constexpr SizeType kParams       = 2;
    constexpr SizeType kParamStride  = 2;
    constexpr SizeType kLeavesStride = (kParams + 2) * kParamStride;

    error_check::check_greater_equal(leaves_tree.size(),
                                     n_leaves * kLeavesStride,
                                     "batch_leaves size mismatch");
    error_check::check_greater_equal(indices_tree.size(), n_leaves,
                                     "indices_tree size mismatch");

    const auto [t0_next, scale_next] = coord_next;
    const auto [t0_cur, scale_cur]   = coord_cur;
    // Pre-compute constants to avoid repeated calculations
    const auto dt       = t0_next - t0_cur;
    const auto half_dt2 = 0.5 * (dt * dt);
    for (SizeType i = 0; i < n_leaves; ++i) {
        const auto lo       = indices_tree[i] * kLeavesStride;
        const auto d2_val_i = leaves_tree[lo + 0];
        const auto d2_err_i = leaves_tree[lo + 1];
        const auto d1_val_i = leaves_tree[lo + 2];
        const auto d1_err_i = leaves_tree[lo + 3];
        const auto d0_val_i = leaves_tree[lo + 4];
        const auto d0_err_i = leaves_tree[lo + 5];

        const auto d2_val_j = d2_val_i;
        const auto d1_val_j = d1_val_i + (d2_val_i * dt);
        const auto d0_val_j =
            d0_val_i + (d1_val_i * dt) + (d2_val_i * half_dt2);

        double d2_err_j, d1_err_j;
        if constexpr (UseConservativeTile) {
            // Conservative: sqrt(errors^2 @ T^2.T)
            d2_err_j = d2_err_i;
            d1_err_j = std::sqrt((d1_err_i * d1_err_i) +
                                 (d2_err_i * d2_err_i * dt * dt));
        } else {
            // Non-conservative: errors * |diag(T)| = errors * 1
            d2_err_j = d2_err_i;
            d1_err_j = d1_err_i;
        }

        // Write back transformed values
        leaves_tree[lo + 0] = d2_val_j;
        leaves_tree[lo + 1] = d2_err_j;
        leaves_tree[lo + 2] = d1_val_j;
        leaves_tree[lo + 3] = d1_err_j;
        leaves_tree[lo + 4] = d0_val_j;
        leaves_tree[lo + 5] = d0_err_i;
    }
}

template <bool UseConservativeTile>
void poly_taylor_transform_jerk_batch(std::span<double> leaves_tree,
                                      std::span<SizeType> indices_tree,
                                      std::pair<double, double> coord_next,
                                      std::pair<double, double> coord_cur,
                                      SizeType n_leaves) {
    constexpr SizeType kParams       = 3;
    constexpr SizeType kParamStride  = 2;
    constexpr SizeType kLeavesStride = (kParams + 2) * kParamStride;

    error_check::check_greater_equal(leaves_tree.size(),
                                     n_leaves * kLeavesStride,
                                     "batch_leaves size mismatch");
    error_check::check_greater_equal(indices_tree.size(), n_leaves,
                                     "indices_tree size mismatch");

    const auto [t0_next, scale_next] = coord_next;
    const auto [t0_cur, scale_cur]   = coord_cur;
    // Pre-compute constants to avoid repeated calculations
    const auto dt        = t0_next - t0_cur;
    const auto dt2       = dt * dt;
    const auto half_dt2  = 0.5 * dt2;
    const auto sixth_dt3 = dt2 * dt / 6.0;
    for (SizeType i = 0; i < n_leaves; ++i) {
        const auto lo       = indices_tree[i] * kLeavesStride;
        const auto d3_val_i = leaves_tree[lo + 0];
        const auto d3_err_i = leaves_tree[lo + 1];
        const auto d2_val_i = leaves_tree[lo + 2];
        const auto d2_err_i = leaves_tree[lo + 3];
        const auto d1_val_i = leaves_tree[lo + 4];
        const auto d1_err_i = leaves_tree[lo + 5];
        const auto d0_val_i = leaves_tree[lo + 6];
        const auto d0_err_i = leaves_tree[lo + 7];

        const auto d3_val_j = d3_val_i;
        const auto d2_val_j = d2_val_i + (d3_val_i * dt);
        const auto d1_val_j =
            d1_val_i + (d2_val_i * dt) + (d3_val_i * half_dt2);
        const auto d0_val_j = d0_val_i + (d1_val_i * dt) +
                              (d2_val_i * half_dt2) + (d3_val_i * sixth_dt3);

        double d3_err_j, d2_err_j, d1_err_j;
        if constexpr (UseConservativeTile) {
            // Conservative: sqrt(errors^2 @ T^2.T)
            d3_err_j = d3_err_i;
            d2_err_j =
                std::sqrt((d2_err_i * d2_err_i) + (d3_err_i * d3_err_i * dt2));
            d1_err_j =
                std::sqrt((d1_err_i * d1_err_i) + (d2_err_i * d2_err_i * dt2) +
                          (d3_err_i * d3_err_i * half_dt2 * half_dt2));
        } else {
            // Non-conservative: errors * |diag(T)| = errors * 1
            d3_err_j = d3_err_i;
            d2_err_j = d2_err_i;
            d1_err_j = d1_err_i;
        }

        // Write back transformed values
        leaves_tree[lo + 0] = d3_val_j;
        leaves_tree[lo + 1] = d3_err_j;
        leaves_tree[lo + 2] = d2_val_j;
        leaves_tree[lo + 3] = d2_err_j;
        leaves_tree[lo + 4] = d1_val_j;
        leaves_tree[lo + 5] = d1_err_j;
        leaves_tree[lo + 6] = d0_val_j;
        leaves_tree[lo + 7] = d0_err_i;
    }
}

template <bool UseConservativeTile>
void poly_taylor_transform_snap_batch(std::span<double> leaves_tree,
                                      std::span<SizeType> indices_tree,
                                      std::pair<double, double> coord_next,
                                      std::pair<double, double> coord_cur,
                                      SizeType n_leaves) {
    constexpr SizeType kParams       = 4;
    constexpr SizeType kParamStride  = 2;
    constexpr SizeType kLeavesStride = (kParams + 2) * kParamStride;

    error_check::check_greater_equal(leaves_tree.size(),
                                     n_leaves * kLeavesStride,
                                     "batch_leaves size mismatch");
    error_check::check_greater_equal(indices_tree.size(), n_leaves,
                                     "indices_tree size mismatch");

    const auto [t0_next, scale_next] = coord_next;
    const auto [t0_cur, scale_cur]   = coord_cur;
    // Pre-compute constants to avoid repeated calculations
    const auto dt                = t0_next - t0_cur;
    const auto dt2               = dt * dt;
    const auto half_dt2          = 0.5 * dt2;
    const auto sixth_dt3         = dt2 * dt / 6.0;
    const auto twenty_fourth_dt4 = dt2 * dt2 / 24.0;

    for (SizeType i = 0; i < n_leaves; ++i) {
        const auto lo       = indices_tree[i] * kLeavesStride;
        const auto d4_val_i = leaves_tree[lo + 0];
        const auto d4_err_i = leaves_tree[lo + 1];
        const auto d3_val_i = leaves_tree[lo + 2];
        const auto d3_err_i = leaves_tree[lo + 3];
        const auto d2_val_i = leaves_tree[lo + 4];
        const auto d2_err_i = leaves_tree[lo + 5];
        const auto d1_val_i = leaves_tree[lo + 6];
        const auto d1_err_i = leaves_tree[lo + 7];
        const auto d0_val_i = leaves_tree[lo + 8];
        const auto d0_err_i = leaves_tree[lo + 9];

        const auto d4_val_j = d4_val_i;
        const auto d3_val_j = d3_val_i + (d4_val_i * dt);
        const auto d2_val_j =
            d2_val_i + (d3_val_i * dt) + (d4_val_i * half_dt2);
        const auto d1_val_j = d1_val_i + (d2_val_i * dt) +
                              (d3_val_i * half_dt2) + (d4_val_i * sixth_dt3);
        const auto d0_val_j = d0_val_i + (d1_val_i * dt) +
                              (d2_val_i * half_dt2) + (d3_val_i * sixth_dt3) +
                              (d4_val_i * twenty_fourth_dt4);

        double d4_err_j, d3_err_j, d2_err_j, d1_err_j;
        if constexpr (UseConservativeTile) {
            // Conservative: sqrt(errors^2 @ T^2.T)
            d4_err_j = d4_err_i;
            d3_err_j =
                std::sqrt((d3_err_i * d3_err_i) + (d4_err_i * d4_err_i * dt2));
            d2_err_j =
                std::sqrt((d2_err_i * d2_err_i) + (d3_err_i * d3_err_i * dt2) +
                          (d4_err_i * d4_err_i * half_dt2 * half_dt2));
            d1_err_j =
                std::sqrt((d1_err_i * d1_err_i) + (d2_err_i * d2_err_i * dt2) +
                          (d3_err_i * d3_err_i * half_dt2 * half_dt2) +
                          (d4_err_i * d4_err_i * sixth_dt3 * sixth_dt3));
        } else {
            // Non-conservative: errors * |diag(T)| = errors * 1
            d4_err_j = d4_err_i;
            d3_err_j = d3_err_i;
            d2_err_j = d2_err_i;
            d1_err_j = d1_err_i;
        }

        // Write back transformed values
        leaves_tree[lo + 0] = d4_val_j;
        leaves_tree[lo + 1] = d4_err_j;
        leaves_tree[lo + 2] = d3_val_j;
        leaves_tree[lo + 3] = d3_err_j;
        leaves_tree[lo + 4] = d2_val_j;
        leaves_tree[lo + 5] = d2_err_j;
        leaves_tree[lo + 6] = d1_val_j;
        leaves_tree[lo + 7] = d1_err_j;
        leaves_tree[lo + 8] = d0_val_j;
        leaves_tree[lo + 9] = d0_err_i;
    }
}

} // namespace

SizeType poly_taylor_seed(std::span<const SizeType> param_grid_count_init,
                          std::span<const double> dparams_init,
                          std::span<const ParamLimit> param_limits,
                          std::span<double> seed_leaves,
                          std::pair<double, double> /*coord_init*/,
                          SizeType n_params) {
    constexpr SizeType kParamStride = 2U;
    error_check::check_equal(param_grid_count_init.size(), n_params,
                             "param_grid_count_init size mismatch");
    error_check::check_equal(dparams_init.size(), n_params,
                             "dparams_init size mismatch");
    error_check::check_equal(param_limits.size(), n_params,
                             "param_limits size mismatch");
    const SizeType leaves_stride = (n_params + 2) * kParamStride;
    SizeType n_leaves            = 1;
    for (const auto count : param_grid_count_init) {
        n_leaves *= count;
    }
    const auto n_accel_init = param_grid_count_init[n_params - 2];
    const auto n_freq_init  = param_grid_count_init[n_params - 1];
    const auto& lim_accel   = param_limits[n_params - 2];
    const auto& lim_freq    = param_limits[n_params - 1];
    const auto d_freq_cur   = dparams_init[n_params - 1];
    error_check::check_equal(n_leaves, n_accel_init * n_freq_init,
                             "n_leaves mismatch");

    // Create parameter sets tensor: (n_param_sets, poly_order + 2, 2)
    error_check::check_greater_equal(seed_leaves.size(),
                                     n_leaves * leaves_stride,
                                     "seed_leaves size mismatch");
    SizeType leaf_idx = 0;
    for (SizeType accel_idx = 0; accel_idx < n_accel_init; ++accel_idx) {
        const auto accel_cur =
            psr_utils::get_param_val_at_idx(lim_accel, n_accel_init, accel_idx);
        for (SizeType freq_idx = 0; freq_idx < n_freq_init; ++freq_idx) {
            const auto freq_cur = psr_utils::get_param_val_at_idx(
                lim_freq, n_freq_init, freq_idx);
            const auto lo = leaf_idx * leaves_stride;
            // Copy till d2 (acceleration)
            for (SizeType j = 0; j < n_params - 1; ++j) {
                seed_leaves[lo + (j * kParamStride) + 0] = 0;
                seed_leaves[lo + (j * kParamStride) + 1] = dparams_init[j];
            }
            seed_leaves[lo + ((n_params - 2) * kParamStride) + 0] = accel_cur;
            // Update frequency to velocity
            // f = f0(1 - v / C) => dv = -(C/f0) * df
            seed_leaves[lo + ((n_params - 1) * kParamStride) + 0] = 0;
            seed_leaves[lo + ((n_params - 1) * kParamStride) + 1] =
                d_freq_cur * (utils::kCval / freq_cur);
            // intialize d0 (measure from t=t_init) and store f0
            seed_leaves[lo + ((n_params + 0) * kParamStride) + 0] = 0;
            seed_leaves[lo + ((n_params + 0) * kParamStride) + 1] = 0;
            seed_leaves[lo + ((n_params + 1) * kParamStride) + 0] = freq_cur;
            // Store basis flag (0: Polynomial, 1: Physical)
            seed_leaves[lo + ((n_params + 1) * kParamStride) + 1] = 0;
            ++leaf_idx;
        }
    }
    error_check::check_equal(leaf_idx, n_leaves, "n_leaves mismatch");
    return n_leaves;
}

SizeType poly_taylor_branch_batch(std::span<const double> leaves_tree,
                                  std::span<double> leaves_branch,
                                  std::span<SizeType> leaves_origins,
                                  std::pair<double, double> coord_cur,
                                  SizeType nbins,
                                  double eta,
                                  SizeType branch_max,
                                  SizeType n_leaves,
                                  SizeType n_params,
                                  memory::BranchingWorkspace& branch_ws) {
    const auto run = [&]<SizeType N> {
        return detail::branch_taylor_leaves<N>(
            leaves_tree, leaves_branch, leaves_origins, coord_cur.second, nbins,
            eta, branch_max, n_leaves, branch_ws);
    };
    switch (n_params) {
    case 2:
        return run.template operator()<2>();
    case 3:
        return run.template operator()<3>();
    case 4:
        return run.template operator()<4>();
    default:
        throw std::invalid_argument("Unsupported Taylor order");
    }
}

void poly_taylor_resolve_batch(std::span<const double> leaves_branch,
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
                               SizeType n_params) {
    const auto run = [&](const auto& kernel) {
        kernel(leaves_branch, param_indices, phase_shift, param_limits,
               coord_add, coord_cur, coord_init, n_accel_init, n_freq_init,
               nbins, n_leaves);
    };
    switch (n_params) {
    case 2:
        run(poly_taylor_resolve_accel_batch);
        break;
    case 3:
        run(poly_taylor_resolve_jerk_batch);
        break;
    case 4:
        run(poly_taylor_resolve_snap_batch);
        break;
    default:
        throw std::invalid_argument("Unsupported Taylor order");
    }
}

void poly_taylor_ascend_resolve_batch(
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
    SizeType n_segments) {
    error_check::check_greater_equal(param_indices.size(),
                                     n_leaves * n_segments,
                                     "param_indices size mismatch");
    error_check::check_greater_equal(phase_shift.size(), n_leaves * n_segments,
                                     "phase_shift size mismatch");
    error_check::check_equal(coord_segments.size(), n_segments,
                             "coord_segments size mismatch");
    for (SizeType iseg = 0; iseg < n_segments; ++iseg) {
        const SizeType offset = iseg * n_leaves;
        poly_taylor_resolve_batch(
            leaves_branch, param_indices.subspan(offset, n_leaves),
            phase_shift.subspan(offset, n_leaves), param_limits,
            coord_segments[iseg], coord_cur, coord_segments[0], n_accel_init,
            n_freq_init, nbins, n_leaves, n_params);
    }
}

void poly_taylor_transform_batch(std::span<double> leaves_tree,
                                 std::span<SizeType> indices_tree,
                                 std::pair<double, double> coord_next,
                                 std::pair<double, double> coord_cur,
                                 SizeType n_leaves,
                                 SizeType n_params,
                                 bool use_conservative_tile) {
    const auto run = [&](const auto& flat, const auto& conservative) {
        (use_conservative_tile ? conservative : flat)(
            leaves_tree, indices_tree, coord_next, coord_cur, n_leaves);
    };
    switch (n_params) {
    case 2:
        run(poly_taylor_transform_accel_batch<false>,
            poly_taylor_transform_accel_batch<true>);
        break;
    case 3:
        run(poly_taylor_transform_jerk_batch<false>,
            poly_taylor_transform_jerk_batch<true>);
        break;
    case 4:
        run(poly_taylor_transform_snap_batch<false>,
            poly_taylor_transform_snap_batch<true>);
        break;
    default:
        throw std::invalid_argument("Unsupported Taylor order");
    }
}

void poly_taylor_report_batch(std::span<double> leaves_tree,
                              std::pair<double, double> /*coord_report*/,
                              SizeType n_leaves,
                              SizeType n_params) {
    constexpr SizeType kParamStride = 2U;
    const SizeType leaves_stride    = (n_params + 2) * kParamStride;
    error_check::check_greater_equal(leaves_tree.size(),
                                     n_leaves * leaves_stride,
                                     "leaves_tree size not enough");
    for (SizeType i = 0; i < n_leaves; ++i) {
        const auto leaf_offset = i * leaves_stride;
        const auto v_final =
            leaves_tree[leaf_offset + ((n_params - 1) * kParamStride) + 0];
        const auto dv_final =
            leaves_tree[leaf_offset + ((n_params - 1) * kParamStride) + 1];
        const auto f0_batch =
            leaves_tree[leaf_offset + ((n_params + 1) * kParamStride) + 0];
        const auto s_factor = 1.0 - (v_final * utils::kInvCval);
        // Gauge transform + error propagation
        for (SizeType j = 0; j < n_params - 1; ++j) {
            const auto param_offset       = leaf_offset + (j * kParamStride);
            const auto param_val          = leaves_tree[param_offset + 0];
            const auto param_err          = leaves_tree[param_offset + 1];
            leaves_tree[param_offset + 0] = param_val / s_factor;
            leaves_tree[param_offset + 1] = std::sqrt(
                ((param_err / s_factor) * (param_err / s_factor)) +
                ((param_val * utils::kInvCval / (s_factor * s_factor)) *
                 (param_val * utils::kInvCval / (s_factor * s_factor)) *
                 (dv_final * dv_final)));
        }
        leaves_tree[leaf_offset + ((n_params - 1) * kParamStride) + 0] =
            f0_batch * s_factor;
        leaves_tree[leaf_offset + ((n_params - 1) * kParamStride) + 1] =
            f0_batch * dv_final * utils::kInvCval;
    }
}

} // namespace loki::core
