#pragma once

#include <span>

#include "loki/common/coord.hpp"
#include "loki/common/types.hpp"

namespace loki::core {

void ffa_taylor_resolve_freq_batch(SizeType n_freqs_cur,
                                   SizeType n_freqs_prev,
                                   const ParamLimit& lim_freq,
                                   std::span<coord::FFACoordFreq> coords,
                                   SizeType ffa_level,
                                   double tseg_brute,
                                   SizeType nbins,
                                   int nthreads);

/**
 * @brief Resolve both tail and head coordinates of one polynomial FFA level
 * (2 <= n_params <= 5) in a single parallel pass.
 */
void ffa_taylor_resolve_poly_batch(
    std::span<const SizeType> param_grid_count_cur,
    std::span<const SizeType> param_grid_count_prev,
    std::span<const ParamLimit> param_limits,
    std::span<coord::FFACoord> coords,
    SizeType ffa_level,
    double tseg_brute,
    SizeType nbins,
    SizeType n_params,
    int nthreads);

/// Part of an accel level: the accel trials (rows) and, of each, the
/// frequencies (columns).
struct AccelBlock {
    SizeType row_begin;
    SizeType row_end;
    SizeType col_begin;
    SizeType col_end;
    /// The row of the level before that the parent indices count from.
    SizeType parent_row{0};
};

/**
 * @brief Accel (n_params = 2) coordinates, both halves, of @p block of FFA
 * level `ffa_level`, which is all that `coords` holds. Bit-identical to those
 * of ffa_taylor_resolve_poly_batch; rows are resolved in parallel.
 */
void ffa_taylor_resolve_accel_rows(
    std::span<const SizeType> param_grid_count_cur,
    std::span<const SizeType> param_grid_count_prev,
    std::span<const ParamLimit> param_limits,
    std::span<coord::FFACoord> coords,
    SizeType ffa_level,
    double tseg_brute,
    SizeType nbins,
    const AccelBlock& block,
    int nthreads);

} // namespace loki::core
