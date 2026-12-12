#include "lib/detail/psr_utils.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "loki/common/types.hpp"
#include "loki/utils/psr_utils.hpp"

#include "lib/core/circular.hpp"
#include "lib/core/transforms.hpp"
#include "lib/detail/error_check.hpp"
#include "lib/detail/math.hpp"
#include "lib/detail/utils.hpp"

namespace loki::psr_utils {

std::vector<double> poly_taylor_step_f(SizeType nparams,
                                       double tobs,
                                       SizeType fold_bins,
                                       double tol_bins,
                                       double t_ref) {
    const auto dphi = tol_bins / static_cast<double>(fold_bins);
    const auto dt   = tobs - t_ref;
    std::vector<double> dparams_f(nparams);
    for (SizeType i = 0; i < nparams; ++i) {
        const auto orth_factor = std::pow(2.0, i);
        dparams_f[nparams - 1 - i] =
            dphi * orth_factor * math::factorial(static_cast<double>(i + 1)) /
            std::pow(dt, i + 1);
    }
    return dparams_f;
}

std::vector<double> poly_taylor_step_d_f(SizeType nparams,
                                         double tobs,
                                         SizeType fold_bins,
                                         double tol_bins,
                                         double f_max,
                                         double t_ref) {
    const auto dparams_f =
        poly_taylor_step_f(nparams, tobs, fold_bins, tol_bins, t_ref);
    std::vector<double> dparams_d(nparams);
    for (SizeType i = 0; i < nparams - 1; ++i) {
        dparams_d[i] = dparams_f[i] * utils::kCval / f_max;
    }
    dparams_d[nparams - 1] = dparams_f[nparams - 1];
    return dparams_d;
}

std::vector<double> poly_taylor_step_d(SizeType nparams,
                                       double tobs,
                                       SizeType fold_bins,
                                       double tol_bins,
                                       double f_max,
                                       double t_ref) {
    const auto dparams_f =
        poly_taylor_step_f(nparams, tobs, fold_bins, tol_bins, t_ref);
    std::vector<double> dparams_d(nparams);
    for (SizeType i = 0; i < nparams; ++i) {
        dparams_d[i] = dparams_f[i] * utils::kCval / f_max;
    }
    return dparams_d;
}

void poly_taylor_step_d_vec(SizeType nparams,
                            double tobs,
                            SizeType nbins,
                            double eta,
                            std::span<const double> f_max,
                            std::span<double> dparams_batch,
                            double t_ref) {

    const auto dparams_f = poly_taylor_step_f(nparams, tobs, nbins, eta, t_ref);
    const auto n_batch   = f_max.size();
    error_check::check_equal(dparams_batch.size(), n_batch * nparams,
                             "dparams_batch must be of size nbatch * nparams");
    for (SizeType i = 0; i < n_batch; ++i) {
        const auto factor = utils::kCval / f_max[i];
        for (SizeType j = 0; j < nparams; ++j) {
            dparams_batch[(i * nparams) + j] = dparams_f[j] * factor;
        }
    }
}

bool split_f(double df_old,
             double df_new,
             double tobs_new,
             SizeType k,
             double nbins,
             double eta,
             double t_ref) {
    const auto dt         = tobs_new - t_ref;
    const auto factor     = std::pow(dt, k + 1) * nbins /
                            math::factorial(static_cast<double>(k + 1));
    const auto factor_opt = factor / std::pow(2.0, k);
    return (df_old - df_new) * factor_opt >
           (eta * (1.0 - utils::kBranchShiftRelTol));
}

std::vector<double> poly_taylor_shift_d(std::span<const double> dparam_old,
                                        std::span<const double> dparam_new,
                                        double tobs_new,
                                        SizeType nbins,
                                        double f_cur,
                                        double t_ref) {
    const auto n_params = dparam_old.size();
    const auto dt       = tobs_new - t_ref;
    std::vector<double> shift(n_params);
    for (SizeType i = 0; i < n_params; ++i) {
        const auto orth_factor = std::pow(2.0, i);
        const auto factor =
            std::pow(dt, i + 1) * static_cast<double>(nbins) /
            (math::factorial(static_cast<double>(i + 1)) * orth_factor);
        shift[n_params - 1 - i] =
            (dparam_old[i] - dparam_new[i]) * factor * (f_cur / utils::kCval);
    }
    return shift;
}

void poly_taylor_shift_d_vec(std::span<const double> dparam_old,
                             std::span<const double> dparam_new,
                             double tobs_new,
                             SizeType nbins,
                             std::span<const double> f_cur,
                             double t_ref,
                             std::span<double> shift_bins_batch,
                             SizeType nbatch,
                             SizeType nparams) {

    const auto dt      = tobs_new - t_ref;
    const auto nbins_d = static_cast<double>(nbins);
    error_check::check_equal(
        shift_bins_batch.size(), nbatch * nparams,
        "shift_bins_batch must be of size nbatch * nparams");

    // Pre-compute dt powers and factorials
    std::vector<double> dt_powers(nparams);
    std::vector<double> factorials(nparams);

    double dt_power = dt;
    for (SizeType i = 0; i < nparams; ++i) {
        dt_powers[i]  = dt_power;
        factorials[i] = math::factorial(static_cast<double>(i + 1));
        dt_power *= dt;
    }

    // Optimized computation
    for (SizeType i = 0; i < nparams; ++i) {
        const auto k            = nparams - 1 - i;
        const auto factor_base  = dt_powers[k] * nbins_d / factorials[k];
        const auto factor_opt   = factor_base / std::pow(2.0, k);
        const auto scale_factor = factor_opt / utils::kCval;
        for (SizeType batch_idx = 0; batch_idx < nbatch; ++batch_idx) {
            const SizeType idx    = (batch_idx * nparams) + i;
            const double diff     = dparam_old[idx] - dparam_new[idx];
            shift_bins_batch[idx] = diff * scale_factor * f_cur[batch_idx];
        }
    }
}

void poly_cheb_step_vec(SizeType n_params,
                        SizeType nbins,
                        double eta,
                        std::span<const double> f0_batch,
                        std::span<double> dparams_batch) {
    const auto n_batch = f0_batch.size();
    const auto dphi    = eta / static_cast<double>(nbins);
    error_check::check_equal(
        dparams_batch.size(), n_batch * n_params,
        "dparams_batch must be of size n_batch * n_params");
    for (SizeType i = 0; i < n_batch; ++i) {
        const double factor = utils::kCval / f0_batch[i];
        for (SizeType j = 0; j < n_params; ++j) {
            dparams_batch[((i * n_params) + j)] = dphi * factor;
        }
    }
}

void poly_cheb_shift_vec(std::span<const double> dparam_old,
                         std::span<const double> dparam_new,
                         SizeType nbins,
                         std::span<const double> f_cur,
                         std::span<double> shift_bins_batch,
                         SizeType nbatch,
                         SizeType nparams) {
    const auto nbins_d = static_cast<double>(nbins);
    error_check::check_equal(
        shift_bins_batch.size(), nbatch * nparams,
        "shift_bins_batch must be of size nbatch * nparams");
    for (SizeType i = 0; i < nparams; ++i) {
        const auto scale_factor = nbins_d / utils::kCval;
        for (SizeType batch_idx = 0; batch_idx < nbatch; ++batch_idx) {
            const SizeType idx    = (batch_idx * nparams) + i;
            const double diff     = dparam_old[idx] - dparam_new[idx];
            shift_bins_batch[idx] = diff * scale_factor * f_cur[batch_idx];
        }
    }
}

std::tuple<std::vector<double>, double>
branch_param(double param_cur, double dparam_cur, double dparam_new) {
    if (dparam_cur <= 0.0 || dparam_new <= 0.0) {
        throw std::invalid_argument(
            fmt::format("Both dparam_cur and dparam_new must be positive (got "
                        "{}, {})",
                        dparam_cur, dparam_new));
    }
    // How many target spans fit inside the parent span?
    // If dparam_new >= dparam_cur, then num_points = 1
    const double ratio        = dparam_cur / dparam_new;
    const SizeType num_points = std::max(
        1UL, static_cast<SizeType>(std::ceil(ratio - utils::kFloatEps)));
    if (num_points == 1) {
        return {{param_cur}, dparam_cur};
    }
    // Exact physical span of the newly created child cells
    const double dparam_new_actual =
        dparam_cur / static_cast<double>(num_points);

    // Find the absolute minimum boundary of the parent cell
    const double parent_min = param_cur - (dparam_cur / 2.0);
    // Place the center of the first child cell exactly half a sub-span inward
    const double first_center = parent_min + (dparam_new_actual / 2.0);
    // Generate all child centers
    std::vector<double> out_values(num_points, 0.0);
    for (SizeType i = 0; i < num_points; ++i) {
        out_values[i] =
            first_center + (static_cast<double>(i) * dparam_new_actual);
    }
    return {out_values, dparam_new_actual};
}

std::pair<double, SizeType> branch_param_padded(std::span<double> out_values,
                                                double param_cur,
                                                double dparam_cur,
                                                double dparam_new,
                                                SizeType branch_max) {
    if (dparam_cur <= 0.0 || dparam_new <= 0.0) {
        throw std::invalid_argument(
            fmt::format("Both dparam_cur and dparam_new must be positive (got "
                        "{}, {})",
                        dparam_cur, dparam_new));
    }
    // How many target spans fit inside the parent span?
    // If dparam_new >= dparam_cur, then num_points = 1
    const double ratio        = dparam_cur / dparam_new;
    const SizeType num_points = std::max(
        1UL, static_cast<SizeType>(std::ceil(ratio - utils::kFloatEps)));
    error_check::check_less_equal(num_points, branch_max,
                                  "num_points must be less than or equal to "
                                  "branch_max");
    if (num_points == 1) {
        out_values[0] = param_cur;
        return {dparam_cur, 1};
    }
    // Exact physical span of the newly created child cells
    const double dparam_new_actual =
        dparam_cur / static_cast<double>(num_points);

    // Find the absolute minimum boundary of the parent cell
    const double parent_min = param_cur - (dparam_cur / 2.0);
    // Place the center of the first child cell exactly half a sub-span inward
    const double first_center = parent_min + (dparam_new_actual / 2.0);
    // Generate all child centers
    for (SizeType i = 0; i < num_points; ++i) {
        out_values[i] =
            first_center + (static_cast<double>(i) * dparam_new_actual);
    }
    return {dparam_new_actual, num_points};
}

std::pair<double, SizeType> branch_dparam_crackle(double dparam_cur,
                                                  double dparam_new,
                                                  SizeType branch_max) {
    if (dparam_cur <= 0.0 || dparam_new <= 0.0) {
        throw std::invalid_argument(
            fmt::format("Both dparam_cur and dparam_new must be positive (got "
                        "{}, {})",
                        dparam_cur, dparam_new));
    }
    const double ratio        = dparam_cur / dparam_new;
    const SizeType num_points = std::max(
        1UL, static_cast<SizeType>(std::ceil(ratio - utils::kFloatEps)));
    error_check::check_less_equal(num_points, branch_max,
                                  "num_points must be less than or equal to "
                                  "branch_max");
    // Calculate actual dparam based on generated points
    const double dparam_new_actual =
        dparam_cur / static_cast<double>(num_points);
    return {dparam_new_actual, num_points};
}

void branch_crackle_padded(std::span<double> out_values,
                           double param_cur,
                           double dparam_cur,
                           SizeType num_points) {
    // Exact physical span of the newly created child cells
    const double dparam_new_actual =
        dparam_cur / static_cast<double>(num_points);

    // Find the absolute minimum boundary of the parent cell
    const double parent_min = param_cur - (dparam_cur / 2.0);
    // Place the center of the first child cell exactly half a sub-span inward
    const double first_center = parent_min + (dparam_new_actual / 2.0);
    // Generate all child centers

    // Generate points and fill the start of the padded array
    for (SizeType i = 0; i < num_points; ++i) {
        out_values[i] =
            first_center + (static_cast<double>(i) * dparam_new_actual);
    }
}

// --- Public out-of-line helpers (loki/utils/psr_utils.hpp) ---

float phase_index(double proper_time,
                  double freq,
                  SizeType nbins,
                  double delay) {
    return get_phase_idx(proper_time, freq, nbins, delay);
}

std::tuple<std::vector<double>, double>
shift_taylor_params_d_f(std::span<const double> param_vec, double delta_t) {
    return core::shift_taylor_params_d_f(param_vec, delta_t);
}

LeafModel leaf_phase(std::span<const double> leaf,
                     SizeType n_params,
                     std::span<const double> times,
                     double t_ref,
                     std::span<double> phase,
                     double propagator_significance) {
    constexpr SizeType kParamStride = 2U;
    constexpr SizeType kCircParams  = 5U;
    constexpr SizeType kMaxDerivs   = kCircParams - 1U;
    error_check::check(n_params >= 1 && n_params <= kCircParams,
                       "leaf_phase: n_params must be 1 to 5");
    error_check::check_equal(leaf.size(), (n_params + 2) * kParamStride,
                             "leaf_phase: leaf must hold (n_params + 2) rows "
                             "of (value, error)");
    error_check::check_equal(phase.size(), times.size(),
                             "leaf_phase: phase and times sizes differ");
    const double freq = leaf[(n_params - 1) * kParamStride];
    // The derivatives from the acceleration (m/s^2) upward; the leaf stores
    // them highest first.
    std::array<double, kMaxDerivs> deriv{};
    for (SizeType k = 0; k + 1 < n_params; ++k) {
        deriv[k] = leaf[(n_params - 2 - k) * kParamStride];
    }
    const double accel = deriv[0];
    const double jerk  = deriv[1];

    // A five-parameter search propagates each leaf as a circular orbit or as
    // a polynomial; decide as it does.
    auto model      = LeafModel::kTaylor;
    double omega_sq = 0.0;
    if (n_params == kCircParams) {
        const auto [idx_snap, idx_crackle, idx_taylor] =
            core::get_circ_taylor_mask(leaf, 1, n_params,
                                       propagator_significance);
        if (!idx_snap.empty()) {
            model    = LeafModel::kCircularSnap;
            omega_sq = -deriv[2] / accel;
        } else if (!idx_crackle.empty()) {
            model    = LeafModel::kCircularCrackle;
            omega_sq = -deriv[3] / jerk;
        }
    }

    if (model == LeafModel::kTaylor) {
        // D = sum_k p_k dt^k / k!, k >= 2, by Horner's rule.
        for (SizeType i = 0; i < times.size(); ++i) {
            const double dt = times[i] - t_ref;
            double delay    = 0.0;
            for (SizeType k = n_params - 1; k-- > 0;) {
                delay = (delay + deriv[k]) * dt / static_cast<double>(k + 2);
            }
            delay *= dt;
            phase[i] = freq * (dt - (delay * utils::kInvCval));
        }
        return model;
    }
    // The search's circular propagation with the velocity gauged to zero:
    // a(dt) = a cos(w dt) + (j / w) sin(w dt) and
    // D(dt) = -(a(dt) - a) / w^2 + (j / w^2) dt.
    const double omega = std::sqrt(omega_sq);
    for (SizeType i = 0; i < times.size(); ++i) {
        const double dt    = times[i] - t_ref;
        const double a_new = (accel * std::cos(omega * dt)) +
                             (jerk * std::sin(omega * dt) / omega);
        const double delay =
            (-(a_new - accel) / omega_sq) + ((jerk / omega_sq) * dt);
        phase[i] = freq * (dt - (delay * utils::kInvCval));
    }
    return model;
}

} // namespace loki::psr_utils
