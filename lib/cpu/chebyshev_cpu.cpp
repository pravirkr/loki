#include "lib/core/chebyshev.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>

#include "loki/common/types.hpp"

#include "lib/core/taylor.hpp"
#include "lib/cpu/branch_leaves.hpp"
#include "lib/detail/error_check.hpp"
#include "lib/detail/psr_utils.hpp"
#include "lib/detail/utils.hpp"
#include "lib/utils/workspace_impl.hpp"

namespace loki::core {

namespace {

void poly_cheby_to_taylor_accel_batch(double* __restrict__ leaves_tree,
                                      SizeType n_leaves,
                                      std::pair<double, double> coord_report) {
    constexpr SizeType kParams       = 2;
    constexpr SizeType kParamStride  = 2;
    constexpr SizeType kLeavesStride = (kParams + 2) * kParamStride;

    const double ts      = coord_report.second;
    const double inv_ts  = 1.0 / ts;
    const double inv_ts2 = inv_ts * inv_ts;

    // Precompute invariant matrix weights.
    const double w2_2 = 4.0 * inv_ts2;
    const double w1_1 = inv_ts;

    for (SizeType i = 0; i < n_leaves; ++i) {
        const auto lo          = i * kLeavesStride;
        const auto alpha_2_val = leaves_tree[lo + 0];
        const auto alpha_2_err = leaves_tree[lo + 1];
        const auto alpha_1_val = leaves_tree[lo + 2];
        const auto alpha_1_err = leaves_tree[lo + 3];
        const auto alpha_0_val = leaves_tree[lo + 4];
        const auto alpha_0_err = leaves_tree[lo + 5];

        // Write Values
        leaves_tree[lo + 0] = alpha_2_val * w2_2;
        leaves_tree[lo + 2] = alpha_1_val * w1_1;
        leaves_tree[lo + 4] = alpha_0_val - alpha_2_val;

        // Write Errors
        leaves_tree[lo + 1] = alpha_2_err * w2_2;
        leaves_tree[lo + 3] = alpha_1_err * w1_1;
        leaves_tree[lo + 5] = std::sqrt((alpha_0_err * alpha_0_err) +
                                        (alpha_2_err * alpha_2_err));
    }
}

void poly_taylor_to_cheby_accel_batch(double* __restrict__ leaves_tree,
                                      SizeType n_leaves,
                                      std::pair<double, double> coord_init) {
    constexpr SizeType kParams       = 2;
    constexpr SizeType kParamStride  = 2;
    constexpr SizeType kLeavesStride = (kParams + 2) * kParamStride;

    const double ts  = coord_init.second;
    const double ts2 = ts * ts;

    // Precompute all invariant matrix weights.
    const double w2_2 = (ts2 / 2.0) * 0.5;

    for (SizeType i = 0; i < n_leaves; ++i) {
        const auto lo     = i * kLeavesStride;
        const auto d2_val = leaves_tree[lo + 0];
        const auto d2_err = leaves_tree[lo + 1];
        const auto d1_val = leaves_tree[lo + 2];
        const auto d1_err = leaves_tree[lo + 3];
        const auto d0_val = leaves_tree[lo + 4];
        const auto d0_err = leaves_tree[lo + 5];

        // Write Values
        leaves_tree[lo + 0] = d2_val * w2_2;
        leaves_tree[lo + 2] = d1_val * ts;
        leaves_tree[lo + 4] = d0_val + (d2_val * w2_2);

        const double e2    = d2_err * w2_2;
        const double e1_ts = d1_err * ts;

        // Write Errors
        leaves_tree[lo + 1] = e2;
        leaves_tree[lo + 3] = e1_ts;
        leaves_tree[lo + 5] = std::sqrt((d0_err * d0_err) + (e2 * e2));
    }
}

void poly_cheby_to_taylor_jerk_batch(double* __restrict__ leaves_tree,
                                     SizeType n_leaves,
                                     std::pair<double, double> coord_report) {
    constexpr SizeType kParams       = 3;
    constexpr SizeType kParamStride  = 2;
    constexpr SizeType kLeavesStride = (kParams + 2) * kParamStride;

    const double ts      = coord_report.second;
    const double inv_ts  = 1.0 / ts;
    const double inv_ts2 = inv_ts * inv_ts;
    const double inv_ts3 = inv_ts2 * inv_ts;

    // Precompute invariant matrix weights.
    const double w3_3 = 24.0 * inv_ts3;
    const double w2_2 = 4.0 * inv_ts2;
    const double w1_1 = inv_ts;
    const double w3_1 = 3.0 * inv_ts;

    for (SizeType i = 0; i < n_leaves; ++i) {
        const auto lo          = i * kLeavesStride;
        const auto alpha_3_val = leaves_tree[lo + 0];
        const auto alpha_3_err = leaves_tree[lo + 1];
        const auto alpha_2_val = leaves_tree[lo + 2];
        const auto alpha_2_err = leaves_tree[lo + 3];
        const auto alpha_1_val = leaves_tree[lo + 4];
        const auto alpha_1_err = leaves_tree[lo + 5];
        const auto alpha_0_val = leaves_tree[lo + 6];
        const auto alpha_0_err = leaves_tree[lo + 7];

        // Write Values
        leaves_tree[lo + 0] = alpha_3_val * w3_3;
        leaves_tree[lo + 2] = alpha_2_val * w2_2;
        leaves_tree[lo + 4] = (alpha_1_val * w1_1) - (alpha_3_val * w3_1);
        leaves_tree[lo + 6] = alpha_0_val - alpha_2_val;

        // Pre-scale errors for variances
        const double e3_3 = alpha_3_err * w3_3;
        const double e2_2 = alpha_2_err * w2_2;
        const double e1_1 = alpha_1_err * w1_1;
        const double e3_1 = alpha_3_err * w3_1;

        // Write Errors
        leaves_tree[lo + 1] = e3_3;
        leaves_tree[lo + 3] = e2_2;
        leaves_tree[lo + 5] = std::sqrt((e1_1 * e1_1) + (e3_1 * e3_1));
        leaves_tree[lo + 7] = std::sqrt((alpha_0_err * alpha_0_err) +
                                        (alpha_2_err * alpha_2_err));
    }
}

void poly_taylor_to_cheby_jerk_batch(double* __restrict__ leaves_tree,
                                     SizeType n_leaves,
                                     std::pair<double, double> coord_init) {
    constexpr SizeType kParams       = 3;
    constexpr SizeType kParamStride  = 2;
    constexpr SizeType kLeavesStride = (kParams + 2) * kParamStride;

    const double ts  = coord_init.second;
    const double ts2 = ts * ts;
    const double ts3 = ts2 * ts;

    // Precompute all invariant matrix weights.
    const double w3_3 = (ts3 / 6.0) * 0.25;
    const double w2_2 = (ts2 / 2.0) * 0.5;
    const double w3_1 = (ts3 / 6.0) * 0.75;

    for (SizeType i = 0; i < n_leaves; ++i) {
        const auto lo     = i * kLeavesStride;
        const auto d3_val = leaves_tree[lo + 0];
        const auto d3_err = leaves_tree[lo + 1];
        const auto d2_val = leaves_tree[lo + 2];
        const auto d2_err = leaves_tree[lo + 3];
        const auto d1_val = leaves_tree[lo + 4];
        const auto d1_err = leaves_tree[lo + 5];
        const auto d0_val = leaves_tree[lo + 6];
        const auto d0_err = leaves_tree[lo + 7];

        // Write Values
        leaves_tree[lo + 0] = d3_val * w3_3;
        leaves_tree[lo + 2] = d2_val * w2_2;
        leaves_tree[lo + 4] = (d1_val * ts) + (d3_val * w3_1);
        leaves_tree[lo + 6] = d0_val + (d2_val * w2_2);

        const double e3_3  = d3_err * w3_3;
        const double e2_2  = d2_err * w2_2;
        const double e3_1  = d3_err * w3_1;
        const double e1_ts = d1_err * ts;

        // Write Errors
        leaves_tree[lo + 1] = e3_3;
        leaves_tree[lo + 3] = e2_2;
        leaves_tree[lo + 5] = std::sqrt((e1_ts * e1_ts) + (e3_1 * e3_1));
        leaves_tree[lo + 7] = std::sqrt((d0_err * d0_err) + (e2_2 * e2_2));
    }
}

void poly_cheby_to_taylor_snap_batch(double* __restrict__ leaves_tree,
                                     SizeType n_leaves,
                                     std::pair<double, double> coord_report) {
    constexpr SizeType kParams       = 4;
    constexpr SizeType kParamStride  = 2;
    constexpr SizeType kLeavesStride = (kParams + 2) * kParamStride;

    const double ts      = coord_report.second;
    const double inv_ts  = 1.0 / ts;
    const double inv_ts2 = inv_ts * inv_ts;
    const double inv_ts3 = inv_ts2 * inv_ts;
    const double inv_ts4 = inv_ts2 * inv_ts2;

    // Precompute invariant matrix weights.
    const double w4_4 = 192.0 * inv_ts4;
    const double w3_3 = 24.0 * inv_ts3;
    const double w2_2 = 4.0 * inv_ts2;
    const double w4_2 = 16.0 * inv_ts2;
    const double w1_1 = inv_ts;
    const double w3_1 = 3.0 * inv_ts;

    for (SizeType i = 0; i < n_leaves; ++i) {
        const auto lo          = i * kLeavesStride;
        const auto alpha_4_val = leaves_tree[lo + 0];
        const auto alpha_4_err = leaves_tree[lo + 1];
        const auto alpha_3_val = leaves_tree[lo + 2];
        const auto alpha_3_err = leaves_tree[lo + 3];
        const auto alpha_2_val = leaves_tree[lo + 4];
        const auto alpha_2_err = leaves_tree[lo + 5];
        const auto alpha_1_val = leaves_tree[lo + 6];
        const auto alpha_1_err = leaves_tree[lo + 7];
        const auto alpha_0_val = leaves_tree[lo + 8];
        const auto alpha_0_err = leaves_tree[lo + 9];

        // CSE for Values
        const double term4_2_val = alpha_4_val * w4_2;
        const double term3_1_val = alpha_3_val * w3_1;

        // Write Values
        leaves_tree[lo + 0] = alpha_4_val * w4_4;
        leaves_tree[lo + 2] = alpha_3_val * w3_3;
        leaves_tree[lo + 4] = (alpha_2_val * w2_2) - term4_2_val;
        leaves_tree[lo + 6] = (alpha_1_val * w1_1) - term3_1_val;
        leaves_tree[lo + 8] = alpha_0_val - alpha_2_val + alpha_4_val;

        // Pre-scale errors for variances
        const double e4_4 = alpha_4_err * w4_4;
        const double e3_3 = alpha_3_err * w3_3;
        const double e2_2 = alpha_2_err * w2_2;
        const double e4_2 = alpha_4_err * w4_2;
        const double e1_1 = alpha_1_err * w1_1;
        const double e3_1 = alpha_3_err * w3_1;

        // Write Errors
        leaves_tree[lo + 1] = e4_4;
        leaves_tree[lo + 3] = e3_3;
        leaves_tree[lo + 5] = std::sqrt((e2_2 * e2_2) + (e4_2 * e4_2));
        leaves_tree[lo + 7] = std::sqrt((e1_1 * e1_1) + (e3_1 * e3_1));
        leaves_tree[lo + 9] = std::sqrt((alpha_0_err * alpha_0_err) +
                                        (alpha_2_err * alpha_2_err) +
                                        (alpha_4_err * alpha_4_err));
    }
}

void poly_taylor_to_cheby_snap_batch(double* __restrict__ leaves_tree,
                                     SizeType n_leaves,
                                     std::pair<double, double> coord_init) {
    constexpr SizeType kParams       = 4;
    constexpr SizeType kParamStride  = 2;
    constexpr SizeType kLeavesStride = (kParams + 2) * kParamStride;

    const double ts  = coord_init.second;
    const double ts2 = ts * ts;
    const double ts3 = ts2 * ts;
    const double ts4 = ts2 * ts2;

    // Precompute all invariant matrix weights.
    const double w2_2 = (ts2 / 2.0) * 0.5;
    const double w4_4 = (ts4 / 24.0) * 0.125;
    const double w3_3 = (ts3 / 6.0) * 0.25;
    const double w4_2 = (ts4 / 24.0) * 0.5;
    const double w3_1 = (ts3 / 6.0) * 0.75;
    const double w4_0 = (ts4 / 24.0) * 0.375;

    for (SizeType i = 0; i < n_leaves; ++i) {
        const auto lo     = i * kLeavesStride;
        const auto d4_val = leaves_tree[lo + 0];
        const auto d4_err = leaves_tree[lo + 1];
        const auto d3_val = leaves_tree[lo + 2];
        const auto d3_err = leaves_tree[lo + 3];
        const auto d2_val = leaves_tree[lo + 4];
        const auto d2_err = leaves_tree[lo + 5];
        const auto d1_val = leaves_tree[lo + 6];
        const auto d1_err = leaves_tree[lo + 7];
        const auto d0_val = leaves_tree[lo + 8];
        const auto d0_err = leaves_tree[lo + 9];

        const double term2_2_val = d2_val * w2_2;
        const double term4_2_val = d4_val * w4_2;

        // Write Values
        leaves_tree[lo + 0] = d4_val * w4_4;
        leaves_tree[lo + 2] = d3_val * w3_3;
        leaves_tree[lo + 4] = term2_2_val + term4_2_val;
        leaves_tree[lo + 6] = (d1_val * ts) + (d3_val * w3_1);
        leaves_tree[lo + 8] = d0_val + term2_2_val + (d4_val * w4_0);

        const double e4_4  = d4_err * w4_4;
        const double e3_3  = d3_err * w3_3;
        const double e4_2  = d4_err * w4_2;
        const double e2_2  = d2_err * w2_2;
        const double e3_1  = d3_err * w3_1;
        const double e4_0  = d4_err * w4_0;
        const double e1_ts = d1_err * ts;

        // Write Errors
        leaves_tree[lo + 1] = e4_4;
        leaves_tree[lo + 3] = e3_3;
        leaves_tree[lo + 5] = std::sqrt((e2_2 * e2_2) + (e4_2 * e4_2));
        leaves_tree[lo + 7] = std::sqrt((e1_ts * e1_ts) + (e3_1 * e3_1));
        leaves_tree[lo + 9] =
            std::sqrt((d0_err * d0_err) + (e2_2 * e2_2) + (e4_0 * e4_0));
    }
}

void poly_chebyshev_transform_accel_batch(std::span<double> leaves_tree,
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
    const auto dt = t0_next - t0_cur;
    const auto p  = scale_next / scale_cur;
    const auto q  = dt / scale_cur;
    const auto p2 = p * p;
    const auto q2 = q * q;
    const auto pq = p * q;
    for (SizeType i = 0; i < n_leaves; ++i) {
        const auto lo            = indices_tree[i] * kLeavesStride;
        const auto alpha_2_val_i = leaves_tree[lo + 0];
        const auto alpha_2_err_i = leaves_tree[lo + 1];
        const auto alpha_1_val_i = leaves_tree[lo + 2];
        const auto alpha_1_err_i = leaves_tree[lo + 3];
        const auto alpha_0_val_i = leaves_tree[lo + 4];

        leaves_tree[lo + 0] = p2 * alpha_2_val_i;
        leaves_tree[lo + 2] = (p * alpha_1_val_i) + (4.0 * pq * alpha_2_val_i);
        leaves_tree[lo + 4] = alpha_0_val_i + (q * alpha_1_val_i) +
                              ((p2 + (2.0 * q2) - 1.0) * alpha_2_val_i);

        // Non-conservative: errors * |diag(T)|
        leaves_tree[lo + 1] = p2 * alpha_2_err_i;
        leaves_tree[lo + 3] = p * alpha_1_err_i;
    }
}

void poly_chebyshev_transform_jerk_batch(std::span<double> leaves_tree,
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
    const auto dt = t0_next - t0_cur;
    const auto p  = scale_next / scale_cur;
    const auto q  = dt / scale_cur;
    const auto p2 = p * p;
    const auto p3 = p2 * p;
    const auto q2 = q * q;
    for (SizeType i = 0; i < n_leaves; ++i) {
        const auto lo            = indices_tree[i] * kLeavesStride;
        const auto alpha_3_val_i = leaves_tree[lo + 0];
        const auto alpha_3_err_i = leaves_tree[lo + 1];
        const auto alpha_2_val_i = leaves_tree[lo + 2];
        const auto alpha_2_err_i = leaves_tree[lo + 3];
        const auto alpha_1_val_i = leaves_tree[lo + 4];
        const auto alpha_1_err_i = leaves_tree[lo + 5];
        const auto alpha_0_val_i = leaves_tree[lo + 6];

        leaves_tree[lo + 0] = p3 * alpha_3_val_i;
        leaves_tree[lo + 2] =
            (6.0 * p2 * q * alpha_3_val_i) + (p2 * alpha_2_val_i);
        leaves_tree[lo + 4] =
            (3.0 * p * (p2 + (4.0 * q2) - 1.0) * alpha_3_val_i) +
            (4.0 * p * q * alpha_2_val_i) + (p * alpha_1_val_i);
        leaves_tree[lo + 6] =
            (q * ((6.0 * p2) + (4.0 * q2) - 3.0) * alpha_3_val_i) +
            ((p2 + (2.0 * q2) - 1.0) * alpha_2_val_i) + (q * alpha_1_val_i) +
            alpha_0_val_i;

        // Non-conservative: errors * |diag(T)|
        leaves_tree[lo + 1] = p3 * alpha_3_err_i;
        leaves_tree[lo + 3] = p2 * alpha_2_err_i;
        leaves_tree[lo + 5] = p * alpha_1_err_i;
    }
}

void poly_chebyshev_transform_snap_batch(std::span<double> leaves_tree,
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
    const auto dt = t0_next - t0_cur;
    const auto p  = scale_next / scale_cur;
    const auto q  = dt / scale_cur;
    const auto p2 = p * p;
    const auto p3 = p2 * p;
    const auto p4 = p2 * p2;
    const auto q2 = q * q;
    const auto q4 = q2 * q2;
    for (SizeType i = 0; i < n_leaves; ++i) {
        const auto lo            = indices_tree[i] * kLeavesStride;
        const auto alpha_4_val_i = leaves_tree[lo + 0];
        const auto alpha_4_err_i = leaves_tree[lo + 1];
        const auto alpha_3_val_i = leaves_tree[lo + 2];
        const auto alpha_3_err_i = leaves_tree[lo + 3];
        const auto alpha_2_val_i = leaves_tree[lo + 4];
        const auto alpha_2_err_i = leaves_tree[lo + 5];
        const auto alpha_1_val_i = leaves_tree[lo + 6];
        const auto alpha_1_err_i = leaves_tree[lo + 7];
        const auto alpha_0_val_i = leaves_tree[lo + 8];

        leaves_tree[lo + 0] = p4 * alpha_4_val_i;
        leaves_tree[lo + 2] =
            ((8.0 * p3 * q) * alpha_4_val_i) + (p3 * alpha_3_val_i);
        leaves_tree[lo + 4] =
            (((4.0 * p4) + (24.0 * p2 * q2) - (4.0 * p2)) * alpha_4_val_i) +
            (6.0 * p2 * q * alpha_3_val_i) + (p2 * alpha_2_val_i);
        leaves_tree[lo + 6] =
            (8.0 * p * q * ((3.0 * p2) + (4.0 * q2) - 2.0) * alpha_4_val_i) +
            (3.0 * p * (p2 + (4.0 * q2) - 1.0) * alpha_3_val_i) +
            (4.0 * p * q * alpha_2_val_i) + (p * alpha_1_val_i);
        leaves_tree[lo + 8] =
            (((3.0 * p4) + (24.0 * p2 * q2) - (4.0 * p2) + (8.0 * q4) -
              (8.0 * q2) + 1.0) *
             alpha_4_val_i) +
            (q * ((6.0 * p2) + (4.0 * q2) - 3.0) * alpha_3_val_i) +
            ((p2 + (2.0 * q2) - 1.0) * alpha_2_val_i) + (q * alpha_1_val_i) +
            alpha_0_val_i;

        // Non-conservative: errors * |diag(T)|
        leaves_tree[lo + 1] = p4 * alpha_4_err_i;
        leaves_tree[lo + 3] = p3 * alpha_3_err_i;
        leaves_tree[lo + 5] = p2 * alpha_2_err_i;
        leaves_tree[lo + 7] = p * alpha_1_err_i;
    }
}

void poly_chebyshev_resolve_accel_batch(
    std::span<const double> leaves_tree,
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

    // Pre-compute constants
    const auto dt_add  = t0_add - t0_cur;
    const auto dt_init = t0_init - t0_cur;
    const auto dt      = dt_add - dt_init;
    const auto dt2     = ((dt_add * dt_add) - (dt_init * dt_init));
    const auto inv_ts  = 1.0 / scale_cur;
    const auto inv_ts2 = inv_ts * inv_ts;

    for (SizeType i = 0; i < n_leaves; ++i) {
        const auto lo      = i * kLeavesStride;
        const auto alpha_2 = leaves_tree[lo + 0];
        const auto alpha_1 = leaves_tree[lo + 2];
        const auto f0      = leaves_tree[lo + 6];
        const auto a_new   = 4.0 * alpha_2 * inv_ts2;
        const auto v_add =
            (alpha_1 * inv_ts) + (4.0 * alpha_2 * inv_ts2 * dt_add);
        const auto delta_d =
            (alpha_1 * inv_ts * dt) + (2.0 * alpha_2 * inv_ts2 * dt2);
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

void poly_chebyshev_resolve_jerk_batch(std::span<const double> leaves_tree,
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
    const auto dt_add   = t0_add - t0_cur;
    const auto dt_init  = t0_init - t0_cur;
    const auto dt2_add  = dt_add * dt_add;
    const auto dt2_init = dt_init * dt_init;
    const auto dt       = dt_add - dt_init;
    const auto dt2      = dt2_add - dt2_init;
    const auto dt3      = (dt2_add * dt_add) - (dt2_init * dt_init);
    const auto inv_ts   = 1.0 / scale_cur;
    const auto inv_ts2  = inv_ts * inv_ts;
    const auto inv_ts3  = inv_ts2 * inv_ts;

    for (SizeType i = 0; i < n_leaves; ++i) {
        const auto lo      = i * kLeavesStride;
        const auto alpha_3 = leaves_tree[lo + 0];
        const auto alpha_2 = leaves_tree[lo + 2];
        const auto alpha_1 = leaves_tree[lo + 4];
        const auto f0      = leaves_tree[lo + 8];
        const auto a_new =
            (4.0 * alpha_2 * inv_ts2) + (24.0 * alpha_3 * dt_add * inv_ts3);
        const auto v_add   = ((alpha_1 - (3.0 * alpha_3)) * inv_ts) +
                             ((4.0 * alpha_2 * inv_ts2) * dt_add) +
                             ((12.0 * alpha_3 * inv_ts3) * dt_add * dt_add);
        const auto delta_d = ((alpha_1 - (3.0 * alpha_3)) * inv_ts * dt) +
                             ((2.0 * alpha_2 * inv_ts2) * dt2) +
                             ((4.0 * alpha_3 * inv_ts3) * dt3);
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

void poly_chebyshev_resolve_snap_batch(std::span<const double> leaves_tree,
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
    const auto dt_add   = t0_add - t0_cur;
    const auto dt_init  = t0_init - t0_cur;
    const auto dt2_add  = dt_add * dt_add;
    const auto dt2_init = dt_init * dt_init;
    const auto dt       = dt_add - dt_init;
    const auto dt2      = dt2_add - dt2_init;
    const auto dt3      = ((dt2_add * dt_add) - (dt2_init * dt_init));
    const auto dt4      = ((dt2_add * dt2_add) - (dt2_init * dt2_init));
    const auto inv_ts   = 1.0 / scale_cur;
    const auto inv_ts2  = inv_ts * inv_ts;
    const auto inv_ts3  = inv_ts2 * inv_ts;
    const auto inv_ts4  = inv_ts3 * inv_ts;

    for (SizeType i = 0; i < n_leaves; ++i) {
        const auto lo      = i * kLeavesStride;
        const auto alpha_4 = leaves_tree[lo + 0];
        const auto alpha_3 = leaves_tree[lo + 2];
        const auto alpha_2 = leaves_tree[lo + 4];
        const auto alpha_1 = leaves_tree[lo + 6];
        const auto f0      = leaves_tree[lo + 10];
        const auto a_new   = (((4.0 * alpha_2) - (16.0 * alpha_4)) * inv_ts2) +
                             (24.0 * alpha_3 * dt_add * inv_ts3) +
                             (96.0 * alpha_4 * dt2_add * inv_ts4);
        const auto v_add =
            ((alpha_1 - (3.0 * alpha_3)) * inv_ts) +
            (((4.0 * alpha_2) - (16.0 * alpha_4)) * inv_ts2 * dt_add) +
            ((12.0 * alpha_3 * inv_ts3) * dt_add * dt_add) +
            ((32.0 * alpha_4 * inv_ts4) * dt_add * dt_add * dt_add);

        const auto delta_d =
            ((alpha_1 - (3.0 * alpha_3)) * inv_ts * dt) +
            (((2.0 * alpha_2) - (8.0 * alpha_4)) * inv_ts2 * dt2) +
            ((4.0 * alpha_3 * inv_ts3) * dt3) +
            ((8.0 * alpha_4 * inv_ts4) * dt4);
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

} // namespace

void poly_taylor_to_cheby_batch(std::span<double> seed_leaves,
                                std::pair<double, double> coord_init,
                                SizeType n_leaves,
                                SizeType n_params) {
    switch (n_params) {
    case 2:
        poly_taylor_to_cheby_accel_batch(seed_leaves.data(), n_leaves,
                                         coord_init);
        break;
    case 3:
        poly_taylor_to_cheby_jerk_batch(seed_leaves.data(), n_leaves,
                                        coord_init);
        break;
    case 4:
        poly_taylor_to_cheby_snap_batch(seed_leaves.data(), n_leaves,
                                        coord_init);
        break;
    default:
        throw std::invalid_argument("Unsupported polynomial order");
    }
}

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
                                     memory::BranchingWorkspace& branch_ws) {
    // Move the leaves to the coord_cur domain first.
    const auto indices_tree = leaves_origins.first(n_leaves);
    std::iota(indices_tree.begin(), indices_tree.end(), SizeType{0});
    poly_chebyshev_transform_batch(leaves_tree, indices_tree, coord_cur,
                                   coord_prev, n_leaves, n_params);

    const auto nbins_d = static_cast<double>(nbins);
    const double dphi  = eta / nbins_d;
    const auto run     = [&]<SizeType N> {
        return detail::branch_leaves<N>(
            leaves_tree, leaves_branch, leaves_origins, eta, branch_max,
            n_leaves, branch_ws,
            [=](const double* leaf, double dfactor, double* step,
                double* shift) {
                // The same step dphi * C / f0 for every alpha_k
                const double base_step = dphi * dfactor;
                const double inv_base  = nbins_d / dfactor;
                for (SizeType p = 0; p < N; ++p) {
                    step[p]  = base_step;
                    shift[p] = (leaf[(2 * p) + 1] - base_step) * inv_base;
                }
            });
    };
    switch (n_params) {
    case 2:
        return run.template operator()<2>();
    case 3:
        return run.template operator()<3>();
    case 4:
        return run.template operator()<4>();
    default:
        throw std::invalid_argument("Unsupported polynomial order");
    }
}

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
                                  SizeType n_params) {
    const auto run = [&](const auto& kernel) {
        kernel(leaves_branch, param_indices, phase_shift, param_limits,
               coord_add, coord_cur, coord_init, n_accel_init, n_freq_init,
               nbins, n_leaves);
    };
    switch (n_params) {
    case 2:
        run(poly_chebyshev_resolve_accel_batch);
        break;
    case 3:
        run(poly_chebyshev_resolve_jerk_batch);
        break;
    case 4:
        run(poly_chebyshev_resolve_snap_batch);
        break;
    default:
        throw std::invalid_argument("Unsupported polynomial order");
    }
}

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
        poly_chebyshev_resolve_batch(
            leaves_branch, param_indices.subspan(offset, n_leaves),
            phase_shift.subspan(offset, n_leaves), param_limits,
            coord_segments[iseg], coord_cur, coord_segments[0], n_accel_init,
            n_freq_init, nbins, n_leaves, n_params);
    }
}

void poly_chebyshev_transform_batch(std::span<double> leaves_tree,
                                    std::span<SizeType> indices_tree,
                                    std::pair<double, double> coord_next,
                                    std::pair<double, double> coord_cur,
                                    SizeType n_leaves,
                                    SizeType n_params) {
    switch (n_params) {
    case 2:
        poly_chebyshev_transform_accel_batch(leaves_tree, indices_tree,
                                             coord_next, coord_cur, n_leaves);
        break;
    case 3:
        poly_chebyshev_transform_jerk_batch(leaves_tree, indices_tree,
                                            coord_next, coord_cur, n_leaves);
        break;
    case 4:
        poly_chebyshev_transform_snap_batch(leaves_tree, indices_tree,
                                            coord_next, coord_cur, n_leaves);
        break;
    default:
        throw std::invalid_argument("Unsupported Chebyshev order");
    }
}

void poly_cheby_to_taylor_batch(std::span<double> leaves_tree,
                                std::pair<double, double> coord_report,
                                SizeType n_leaves,
                                SizeType n_params) {
    switch (n_params) {
    case 2:
        poly_cheby_to_taylor_accel_batch(leaves_tree.data(), n_leaves,
                                         coord_report);
        break;
    case 3:
        poly_cheby_to_taylor_jerk_batch(leaves_tree.data(), n_leaves,
                                        coord_report);
        break;
    case 4:
        poly_cheby_to_taylor_snap_batch(leaves_tree.data(), n_leaves,
                                        coord_report);
        break;
    default:
        throw std::invalid_argument("Unsupported Chebyshev order");
    }
}

} // namespace loki::core
