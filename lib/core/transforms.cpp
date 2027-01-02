#include "lib/core/transforms.hpp"

#include <algorithm>
#include <cmath>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "loki/common/types.hpp"

#include "lib/detail/math.hpp"
#include "lib/detail/utils.hpp"

namespace loki::core {

std::vector<double> shift_taylor_params(std::span<const double> param_vec,
                                        double delta_t,
                                        SizeType n_out) {
    const auto nparams      = param_vec.size();
    const auto n_out_actual = (n_out == 0) ? nparams : std::min(n_out, nparams);
    std::vector<double> result(n_out_actual, 0.0);

    // We want the last n_out_min rows of the transformation matrix
    const auto start_row = nparams - n_out_actual;

    // Compute result = param_vec @ t_mat.T (for the last n_out_actual rows)
    for (SizeType i = 0; i < n_out_actual; ++i) {
        const auto row = start_row + i;
        double sum     = 0.0;
        for (SizeType j = 0; j <= row; ++j) {
            const auto k = row - j;
            const auto t_elem =
                std::pow(delta_t, k) / static_cast<double>(math::factorial(k));
            sum += param_vec[j] * t_elem;
        }
        result[i] = sum;
    }
    return result;
}

std::vector<double>
shift_taylor_errors_batch(std::span<const double> taylor_error_vec,
                          double delta_t,
                          bool use_conservative_tile,
                          SizeType n_batch,
                          SizeType n_params) {
    std::vector<double> result(n_batch * n_params, 0.0);

    if (!use_conservative_tile) {
        // Non-conservative: taylor_error_vec * abs(diag(t_mat))
        std::ranges::copy(taylor_error_vec, result.begin());
        return result;
    }

    // Conservative: sqrt((taylor_error_vec^2) @ (t_mat^2).T)
    // Only compute lower triangular part since t_mat[i,j] = 0 for j > i
    std::vector<double> t_coeffs_sq(n_params * n_params, 0.0);

    for (SizeType i = 0; i < n_params; ++i) {
        for (SizeType j = 0; j <= i; ++j) {
            const auto k = i - j;
            const auto t_elem =
                std::pow(delta_t, k) / static_cast<double>(math::factorial(k));
            t_coeffs_sq[(i * n_params) + j] = t_elem * t_elem;
        }
    }
    // Apply transformation to all batches
    for (SizeType i_batch = 0; i_batch < n_batch; ++i_batch) {
        const SizeType batch_offset = i_batch * n_params;

        for (SizeType i = 0; i < n_params; ++i) {
            double sum_squared = 0.0;

            for (SizeType j = 0; j <= i; ++j) {
                const auto error_j = taylor_error_vec[batch_offset + j];
                const auto t_sq    = t_coeffs_sq[(i * n_params) + j];
                sum_squared += error_j * error_j * t_sq;
            }

            result[batch_offset + i] = std::sqrt(sum_squared);
        }
    }

    return result;
}

std::tuple<std::vector<double>, double>
shift_taylor_params_d_f(std::span<const double> param_vec, double delta_t) {
    const auto n_params = param_vec.size();
    // Create extended taylor parameter vector (n_params + 1)
    std::vector<double> taylor_param_vec(n_params + 1, 0.0);
    // Copy till acceleration (all except last parameter which is frequency)
    std::copy(param_vec.begin(), param_vec.end() - 1, taylor_param_vec.begin());
    // Shift parameters (requesting n_params + 1 outputs)
    std::vector<double> taylor_param_vec_new =
        shift_taylor_params(taylor_param_vec, delta_t, n_params + 1);
    std::vector<double> param_vec_new(param_vec.begin(), param_vec.end());
    // Update kinematic parameters (all except frequency)
    std::copy(taylor_param_vec_new.begin(),
              taylor_param_vec_new.begin() +
                  static_cast<IndexType>(n_params - 1),
              param_vec_new.begin());
    const double v_over_c = taylor_param_vec_new[n_params - 1] / utils::kCval;
    param_vec_new[n_params - 1] = param_vec[n_params - 1] * (1.0 - v_over_c);
    const auto delay_rel        = taylor_param_vec_new[n_params] / utils::kCval;
    return {std::move(param_vec_new), delay_rel};
}

void shift_cheb_errors_batch(std::span<double> cheb_error_batch,
                             double scale_next,
                             double scale_cur,
                             SizeType n_batch,
                             SizeType n_params) {
    const auto p = scale_next / scale_cur;
    for (SizeType i_batch = 0; i_batch < n_batch; ++i_batch) {
        const SizeType batch_offset = i_batch * n_params;
        for (SizeType i = 0; i < n_params; ++i) {
            const auto k = n_params - i;
            cheb_error_batch[batch_offset + i] =
                cheb_error_batch[batch_offset + i] * std::pow(p, k);
        }
    }
}

void taylor_to_cheby_errors_batch(std::span<double> taylor_error_batch,
                                  double ts,
                                  SizeType n_batch,
                                  SizeType n_params) {
    const double ts2  = ts * ts;
    const double ts3  = ts2 * ts;
    const double ts4  = ts3 * ts;
    const double w2_2 = (ts2 / 2.0) * 0.5;
    const double w4_4 = (ts4 / 24.0) * 0.125;
    const double w3_3 = (ts3 / 6.0) * 0.25;
    const double w4_2 = (ts4 / 24.0) * 0.5;
    const double w3_1 = (ts3 / 6.0) * 0.75;

    if (n_params == 2) {
        for (SizeType i = 0; i < n_batch; ++i) {
            const double d2_err = taylor_error_batch[(i * n_params) + 0];
            const double d1_err = taylor_error_batch[(i * n_params) + 1];
            taylor_error_batch[(i * n_params) + 0] = d2_err * w2_2;
            taylor_error_batch[(i * n_params) + 1] = d1_err * ts;
        }
        return;
    }
    if (n_params == 3) {
        for (SizeType i = 0; i < n_batch; ++i) {
            const double d3_err = taylor_error_batch[(i * n_params) + 0];
            const double d2_err = taylor_error_batch[(i * n_params) + 1];
            const double d1_err = taylor_error_batch[(i * n_params) + 2];
            const double e3_1   = d3_err * w3_1;
            const double e1_ts  = d1_err * ts;
            taylor_error_batch[(i * n_params) + 0] = d3_err * w3_3;
            taylor_error_batch[(i * n_params) + 1] = d2_err * w2_2;
            taylor_error_batch[(i * n_params) + 2] =
                std::sqrt((e1_ts * e1_ts) + (e3_1 * e3_1));
        }
        return;
    }
    if (n_params == 4) {
        for (SizeType i = 0; i < n_batch; ++i) {
            const double d4_err = taylor_error_batch[(i * n_params) + 0];
            const double d3_err = taylor_error_batch[(i * n_params) + 1];
            const double d2_err = taylor_error_batch[(i * n_params) + 2];
            const double d1_err = taylor_error_batch[(i * n_params) + 3];
            const double e4_2   = d4_err * w4_2;
            const double e2_2   = d2_err * w2_2;
            const double e3_1   = d3_err * w3_1;
            const double e1_ts  = d1_err * ts;
            taylor_error_batch[(i * n_params) + 0] = d4_err * w4_4;
            taylor_error_batch[(i * n_params) + 1] = d3_err * w3_3;
            taylor_error_batch[(i * n_params) + 2] =
                std::sqrt((e2_2 * e2_2) + (e4_2 * e4_2));
            taylor_error_batch[(i * n_params) + 3] =
                std::sqrt((e1_ts * e1_ts) + (e3_1 * e3_1));
        }
        return;
    }
    throw std::invalid_argument("n_params > 4 not supported");
}

} // namespace loki::core
