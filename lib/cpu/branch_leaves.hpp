#pragma once

#include <algorithm>
#include <array>
#include <cstring>
#include <span>
#include <utility>

#include "loki/common/types.hpp"

#include "lib/detail/error_check.hpp"
#include "lib/detail/psr_utils.hpp"
#include "lib/detail/utils.hpp"
#include "lib/utils/workspace_impl.hpp"

namespace loki::core::detail {

/**
 * @brief Splits every leaf into the Cartesian product of its branched
 * parameters.
 *
 * A leaf holds kParams + 2 rows of (value, width); the last two rows (d0 and
 * f0) are copied to the children. Parameters before kFirst are not split: the
 * children keep the parent's value and take the width of the split.
 *
 * @param step_shift Called once per leaf as step_shift(leaf, dfactor, step,
 * shift) with dfactor = c / f0. Writes the wanted width of each parameter and
 * the drift in bins that the present width still allows over it.
 * @return The number of children. branch_ws.scratch_shifts,
 * branch_ws.scratch_dparams and branch_ws.scratch_counts keep the drift, the
 * actual width and the number of values per parameter of every leaf (the last
 * two only if any leaf was split).
 */
template <SizeType kParams, SizeType kFirst = 0, typename StepShift>
SizeType branch_leaves(std::span<const double> leaves_tree,
                       std::span<double> leaves_branch,
                       std::span<SizeType> leaves_origins,
                       double eta,
                       SizeType branch_max,
                       SizeType n_leaves,
                       memory::BranchingWorkspace& branch_ws,
                       const StepShift& step_shift) {
    constexpr SizeType kParamStride  = 2;
    constexpr SizeType kLeavesStride = (kParams + 2) * kParamStride;

    error_check::check_equal(leaves_tree.size(), n_leaves * kLeavesStride,
                             "leaves_tree size mismatch");
    error_check::check_greater_equal(leaves_branch.size(),
                                     n_leaves * branch_max * kLeavesStride,
                                     "leaves_branch size mismatch");
    error_check::check_greater_equal(leaves_origins.size(),
                                     n_leaves * branch_max,
                                     "leaves_origins size mismatch");
    error_check::check_greater_equal(branch_ws.scratch_params.size(),
                                     n_leaves * kParams * branch_max,
                                     "Workspace scratch_params too small");
    error_check::check_greater_equal(branch_ws.scratch_shifts.size(),
                                     n_leaves * kParams,
                                     "Workspace scratch_shifts too small");

    const double* __restrict__ tree = leaves_tree.data();
    double* __restrict__ branch     = leaves_branch.data();
    SizeType* __restrict__ origins  = leaves_origins.data();
    double* __restrict__ params     = branch_ws.scratch_params.data();
    double* __restrict__ dparams    = branch_ws.scratch_dparams.data();
    SizeType* __restrict__ counts   = branch_ws.scratch_counts.data();
    double* __restrict__ shifts     = branch_ws.scratch_shifts.data();
    // The wanted widths sit in the output until the children are written.
    double* steps = branch;

    for (SizeType i = 0; i < n_leaves; ++i) {
        const double* leaf = tree + (i * kLeavesStride);
        const auto dfactor = utils::kCval / leaf[(kParams + 1) * kParamStride];
        step_shift(leaf, dfactor, steps + (i * kParams),
                   shifts + (i * kParams));
    }

    // Fast path: no leaf is split.
    if (std::none_of(shifts, shifts + (n_leaves * kParams), [eta](double s) {
            return s >= (eta * (1.0 - utils::kBranchShiftRelTol));
        })) {
        std::memcpy(branch, tree, n_leaves * kLeavesStride * sizeof(double));
        for (SizeType i = 0; i < n_leaves; ++i) {
            origins[i] = i;
        }
        return n_leaves;
    }

    for (SizeType i = 0; i < n_leaves; ++i) {
        const double* leaf = tree + (i * kLeavesStride);
        for (SizeType p = 0; p < kParams; ++p) {
            const double value = leaf[p * kParamStride];
            const double width = leaf[(p * kParamStride) + 1];
            if (p < kFirst) {
                psr_utils::branch_one_param_padded_crackle(
                    p, value, width, eta, shifts, steps, params, dparams,
                    counts, i * kParams, branch_max);
            } else {
                psr_utils::branch_one_param_padded(
                    p, value, width, eta, shifts, steps, params, dparams,
                    counts, i * kParams, branch_max);
            }
        }
    }

    SizeType n_out = 0;
    const SizeType capacity =
        std::min(leaves_branch.size() / kLeavesStride, leaves_origins.size());
    for (SizeType i = 0; i < n_leaves; ++i) {
        const SizeType fb = i * kParams;
        SizeType product  = 1;
        for (SizeType p = kFirst; p < kParams; ++p) {
            product *= counts[fb + p];
        }
        error_check::check_branch_product_fits(n_out, product, capacity);

        const double* leaf = tree + (i * kLeavesStride);
        std::array<double, kParams> width;
        std::copy_n(dparams + fb, kParams, width.begin());
        // Loops over the values of each parameter, the last one fastest.
        const auto write = [&](const auto& self, auto... value) -> void {
            constexpr SizeType kP = kFirst + sizeof...(value);
            if constexpr (kP == kParams) {
                double* out = branch + (n_out * kLeavesStride);
                for (SizeType p = 0; p < kFirst; ++p) {
                    out[p * kParamStride] = leaf[p * kParamStride];
                }
                SizeType q = kFirst;
                ((out[kParamStride * q++] = value), ...);
                for (SizeType p = 0; p < kParams; ++p) {
                    out[(p * kParamStride) + 1] = width[p];
                }
                std::memcpy(out + (kParams * kParamStride),
                            leaf + (kParams * kParamStride),
                            2 * kParamStride * sizeof(double));
                origins[n_out++] = i;
            } else {
                const double* values = params + ((fb + kP) * branch_max);
                const SizeType count = counts[fb + kP];
                for (SizeType k = 0; k < count; ++k) {
                    self(self, value..., values[k]);
                }
            }
        };
        write(write);
    }
    return n_out;
}

/// branch_leaves() for Taylor coefficients (highest derivative first).
template <SizeType kParams, SizeType kFirst = 0>
SizeType branch_taylor_leaves(std::span<const double> leaves_tree,
                              std::span<double> leaves_branch,
                              std::span<SizeType> leaves_origins,
                              double dt, // t_obs - t_ref
                              SizeType nbins,
                              double eta,
                              SizeType branch_max,
                              SizeType n_leaves,
                              memory::BranchingWorkspace& branch_ws) {
    // 2^(k - 1) k! for the derivative of order k = 1, 2, ...
    constexpr std::array<double, 5> kScale = {1.0, 4.0, 24.0, 192.0, 1920.0};
    static_assert(kParams <= kScale.size());
    const double dt2     = dt * dt;
    const double inv_dt  = 1.0 / dt;
    const double inv_dt2 = inv_dt * inv_dt;
    const std::array<double, 5> pow{dt, dt2, dt2 * dt, dt2 * dt2,
                                    dt2 * dt2 * dt};
    const std::array<double, 5> inv_pow{inv_dt, inv_dt2, inv_dt2 * inv_dt,
                                        inv_dt2 * inv_dt2,
                                        inv_dt2 * inv_dt2 * inv_dt};
    const auto nbins_d = static_cast<double>(nbins);
    const double dphi  = eta / nbins_d;
    return branch_leaves<kParams, kFirst>(
        leaves_tree, leaves_branch, leaves_origins, eta, branch_max, n_leaves,
        branch_ws,
        [=](const double* leaf, double dfactor, double* step, double* shift) {
            [&]<SizeType... P>(std::index_sequence<P...>) {
                const std::array<double, kParams> wanted{
                    (dphi * dfactor * kScale[kParams - 1 - P] *
                     inv_pow[kParams - 1 - P])...};
                const std::array<double, kParams> drift{
                    ((leaf[(2 * P) + 1] - wanted[P]) * pow[kParams - 1 - P] *
                     nbins_d / (kScale[kParams - 1 - P] * dfactor))...};
                ((step[P] = wanted[P]), ...);
                ((shift[P] = drift[P]), ...);
            }(std::make_index_sequence<kParams>{});
        });
}

} // namespace loki::core::detail
