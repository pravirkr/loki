#include "lib/core/taylor_ffa.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>

#include "loki/common/coord.hpp"
#include "loki/common/types.hpp"

#include "lib/detail/error_check.hpp"
#include "lib/detail/psr_utils.hpp"
#include "lib/detail/utils.hpp"

namespace loki::core {

namespace {

// Accel resolve of both halves (tail and head) for a block of a level,
// parallelized across rows (or frequencies when fewer rows than threads).
// coords holds the block only.
void ffa_taylor_resolve_accel_rows_both(
    std::span<const SizeType> param_grid_count_cur,
    std::span<const SizeType> param_grid_count_prev,
    std::span<const ParamLimit> param_limits,
    std::span<coord::FFACoord> coords,
    SizeType ffa_level,
    double tseg_brute,
    SizeType nbins,
    const AccelBlock& block,
    int nthreads) {
    nthreads                    = std::max(nthreads, 1);
    const SizeType n_accel_cur  = param_grid_count_cur[0];
    const SizeType n_freq_cur   = param_grid_count_cur[1];
    const SizeType n_accel_prev = param_grid_count_prev[0];
    const SizeType n_freq_prev  = param_grid_count_prev[1];
    const ParamLimit lim_accel  = param_limits[0];
    const ParamLimit lim_freq   = param_limits[1];

    const double tsegment =
        std::ldexp(tseg_brute, static_cast<int>(ffa_level - 1));
    const double delta_t_tail    = -0.5 * tsegment;
    const double delta_t_head    = 0.5 * tsegment;
    const double half_delta_t_sq = 0.5 * delta_t_tail * delta_t_tail;
    const SizeType row_begin     = block.row_begin;
    const SizeType col_begin     = block.col_begin;
    const SizeType ncols         = block.col_end - block.col_begin;
    const SizeType from_row      = block.parent_row;
    const auto nrows  = static_cast<std::int64_t>(block.row_end - row_begin);
    const auto nfreqs = static_cast<std::int64_t>(ncols);

    if (nrows >= static_cast<std::int64_t>(nthreads)) {
#pragma omp parallel for schedule(static) num_threads(nthreads) default(none)  \
    shared(coords)                                                             \
    firstprivate(nrows, row_begin, col_begin, ncols, from_row, n_accel_cur,    \
                     n_freq_cur, n_accel_prev, n_freq_prev, lim_accel,         \
                     lim_freq, delta_t_tail, delta_t_head, half_delta_t_sq,    \
                     nbins)
        for (std::int64_t r = 0; r < nrows; ++r) {
            const auto accel_idx = row_begin + static_cast<SizeType>(r);
            const auto a_cur     = psr_utils::get_param_val_at_idx(
                lim_accel, n_accel_cur, accel_idx);
            const auto v_new_tail = a_cur * delta_t_tail;
            const auto v_new_head = a_cur * delta_t_head;
            const auto d_new      = a_cur * half_delta_t_sq;
            const auto idx_a      = psr_utils::get_nearest_idx_analytical(
                a_cur, lim_accel, n_accel_prev);
            const auto coord_a_offset = static_cast<SizeType>(r) * ncols;
            const auto idx_a_offset   = (idx_a - from_row) * n_freq_prev;

            for (SizeType col = 0; col < ncols; ++col) {
                const auto f_cur = psr_utils::get_param_val_at_idx(
                    lim_freq, n_freq_cur, col_begin + col);
                const auto f_new_tail =
                    f_cur * (1.0 - (v_new_tail * utils::kInvCval));
                const auto f_new_head =
                    f_cur * (1.0 - (v_new_head * utils::kInvCval));
                const auto delay_rel = d_new * utils::kInvCval;

                const auto phase_tail = psr_utils::get_phase_idx(
                    delta_t_tail, f_cur, nbins, delay_rel);
                const auto phase_head = psr_utils::get_phase_idx(
                    delta_t_head, f_cur, nbins, delay_rel);
                const auto idx_f_tail = psr_utils::get_nearest_idx_analytical(
                    f_new_tail, lim_freq, n_freq_prev);
                const auto idx_f_head = psr_utils::get_nearest_idx_analytical(
                    f_new_head, lim_freq, n_freq_prev);

                const auto coord_idx = coord_a_offset + col;
                coords[coord_idx].i_tail =
                    static_cast<uint32_t>(idx_a_offset + idx_f_tail);
                coords[coord_idx].shift_tail = phase_tail;
                coords[coord_idx].i_head =
                    static_cast<uint32_t>(idx_a_offset + idx_f_head);
                coords[coord_idx].shift_head = phase_head;
            }
        }
    } else {
#pragma omp parallel num_threads(nthreads) default(none) shared(coords)        \
    firstprivate(nrows, nfreqs, row_begin, col_begin, ncols, from_row,         \
                     n_accel_cur, n_freq_cur, n_accel_prev, n_freq_prev,       \
                     lim_accel, lim_freq, delta_t_tail, delta_t_head,          \
                     half_delta_t_sq, nbins)
        {
            for (std::int64_t r = 0; r < nrows; ++r) {
                const auto accel_idx = row_begin + static_cast<SizeType>(r);
                const auto a_cur     = psr_utils::get_param_val_at_idx(
                    lim_accel, n_accel_cur, accel_idx);
                const auto v_new_tail = a_cur * delta_t_tail;
                const auto v_new_head = a_cur * delta_t_head;
                const auto d_new      = a_cur * half_delta_t_sq;
                const auto idx_a      = psr_utils::get_nearest_idx_analytical(
                    a_cur, lim_accel, n_accel_prev);
                const auto coord_a_offset = static_cast<SizeType>(r) * ncols;
                const auto idx_a_offset   = (idx_a - from_row) * n_freq_prev;

#pragma omp for schedule(static)
                for (std::int64_t f = 0; f < nfreqs; ++f) {
                    const auto col   = static_cast<SizeType>(f);
                    const auto f_cur = psr_utils::get_param_val_at_idx(
                        lim_freq, n_freq_cur, col_begin + col);
                    const auto f_new_tail =
                        f_cur * (1.0 - (v_new_tail * utils::kInvCval));
                    const auto f_new_head =
                        f_cur * (1.0 - (v_new_head * utils::kInvCval));
                    const auto delay_rel = d_new * utils::kInvCval;

                    const auto phase_tail = psr_utils::get_phase_idx(
                        delta_t_tail, f_cur, nbins, delay_rel);
                    const auto phase_head = psr_utils::get_phase_idx(
                        delta_t_head, f_cur, nbins, delay_rel);
                    const auto idx_f_tail =
                        psr_utils::get_nearest_idx_analytical(
                            f_new_tail, lim_freq, n_freq_prev);
                    const auto idx_f_head =
                        psr_utils::get_nearest_idx_analytical(
                            f_new_head, lim_freq, n_freq_prev);

                    const auto coord_idx = coord_a_offset + col;
                    coords[coord_idx].i_tail =
                        static_cast<uint32_t>(idx_a_offset + idx_f_tail);
                    coords[coord_idx].shift_tail = phase_tail;
                    coords[coord_idx].i_head =
                        static_cast<uint32_t>(idx_a_offset + idx_f_head);
                    coords[coord_idx].shift_head = phase_head;
                }
            }
        }
    }
}

void ffa_taylor_resolve_jerk_batch_both(
    std::span<const SizeType> param_grid_count_cur,
    std::span<const SizeType> param_grid_count_prev,
    std::span<const ParamLimit> param_limits,
    std::span<coord::FFACoord> coords,
    SizeType ffa_level,
    double tseg_brute,
    SizeType nbins,
    SizeType param_stride,
    int nthreads) {
    constexpr SizeType kParams = 3;
    error_check::check_greater_equal(
        param_stride, kParams,
        "param_stride should be greater than or equal to 3");
    error_check::check_greater_equal(
        param_grid_count_cur.size(), param_stride,
        "param_grid_count_cur should have param_stride elements");
    error_check::check_greater_equal(
        param_grid_count_prev.size(), param_stride,
        "param_grid_count_prev should have param_stride elements");
    error_check::check_greater_equal(
        param_limits.size(), param_stride,
        "param_limits should have param_stride elements");

    nthreads                    = std::max(nthreads, 1);
    const SizeType po           = param_stride - kParams;
    const SizeType n_jerk_cur   = param_grid_count_cur[po + 0];
    const SizeType n_accel_cur  = param_grid_count_cur[po + 1];
    const SizeType n_freq_cur   = param_grid_count_cur[po + 2];
    const SizeType n_jerk_prev  = param_grid_count_prev[po + 0];
    const SizeType n_accel_prev = param_grid_count_prev[po + 1];
    const SizeType n_freq_prev  = param_grid_count_prev[po + 2];
    const ParamLimit lim_jerk   = param_limits[po + 0];
    const ParamLimit lim_accel  = param_limits[po + 1];
    const ParamLimit lim_freq   = param_limits[po + 2];
    const auto ncoords          = n_jerk_cur * n_accel_cur * n_freq_cur;
    error_check::check_equal(coords.size(), ncoords, "coords size mismatch");

    const double tsegment =
        std::ldexp(tseg_brute, static_cast<int>(ffa_level - 1));
    const double delta_t_tail        = -0.5 * tsegment;
    const double delta_t_head        = 0.5 * tsegment;
    const double delta_t_sq          = delta_t_tail * delta_t_tail;
    const double half_delta_t_sq     = 0.5 * delta_t_sq;
    const double sixth_dt_cubed_tail = (delta_t_sq * delta_t_tail) / 6.0;
    const double sixth_dt_cubed_head = (delta_t_sq * delta_t_head) / 6.0;
    const auto njerks                = static_cast<std::int64_t>(n_jerk_cur);
    const auto naccels               = static_cast<std::int64_t>(n_accel_cur);

#pragma omp parallel for collapse(2) schedule(static)                          \
    num_threads(nthreads) default(none) shared(coords)                         \
    firstprivate(njerks, naccels, n_jerk_cur, n_accel_cur, n_freq_cur,         \
                     n_jerk_prev, n_accel_prev, n_freq_prev, lim_jerk,         \
                     lim_accel, lim_freq, delta_t_tail, delta_t_head,          \
                     delta_t_sq, half_delta_t_sq, sixth_dt_cubed_tail,         \
                     sixth_dt_cubed_head, nbins)
    for (std::int64_t j = 0; j < njerks; ++j) {
        for (std::int64_t a = 0; a < naccels; ++a) {
            const auto jerk_idx  = static_cast<SizeType>(j);
            const auto accel_idx = static_cast<SizeType>(a);
            const auto j_cur =
                psr_utils::get_param_val_at_idx(lim_jerk, n_jerk_cur, jerk_idx);
            const auto j_dt_tail    = j_cur * delta_t_tail;
            const auto j_dt_head    = j_cur * delta_t_head;
            const auto half_j_dt_sq = 0.5 * j_cur * delta_t_sq;
            const auto j_sixth_tail = j_cur * sixth_dt_cubed_tail;
            const auto j_sixth_head = j_cur * sixth_dt_cubed_head;
            const auto idx_j        = psr_utils::get_nearest_idx_analytical(
                j_cur, lim_jerk, n_jerk_prev);
            const auto coord_j_offset = jerk_idx * n_accel_cur * n_freq_cur;
            const auto idx_j_offset   = idx_j * n_accel_prev * n_freq_prev;

            const auto a_cur = psr_utils::get_param_val_at_idx(
                lim_accel, n_accel_cur, accel_idx);
            const auto a_new_tail = a_cur + j_dt_tail;
            const auto a_new_head = a_cur + j_dt_head;
            const auto v_new_tail = (a_cur * delta_t_tail) + half_j_dt_sq;
            const auto v_new_head = (a_cur * delta_t_head) + half_j_dt_sq;
            const auto d_new_tail = (a_cur * half_delta_t_sq) + j_sixth_tail;
            const auto d_new_head = (a_cur * half_delta_t_sq) + j_sixth_head;

            const auto idx_a_tail = psr_utils::get_nearest_idx_analytical(
                a_new_tail, lim_accel, n_accel_prev);
            const auto idx_a_head = psr_utils::get_nearest_idx_analytical(
                a_new_head, lim_accel, n_accel_prev);
            const auto coord_a_offset =
                coord_j_offset + (accel_idx * n_freq_cur);
            const auto idx_a_off_tail =
                idx_j_offset + (idx_a_tail * n_freq_prev);
            const auto idx_a_off_head =
                idx_j_offset + (idx_a_head * n_freq_prev);

            for (SizeType freq_idx = 0; freq_idx < n_freq_cur; ++freq_idx) {
                const auto f_cur = psr_utils::get_param_val_at_idx(
                    lim_freq, n_freq_cur, freq_idx);
                const auto f_new_tail =
                    f_cur * (1.0 - (v_new_tail * utils::kInvCval));
                const auto f_new_head =
                    f_cur * (1.0 - (v_new_head * utils::kInvCval));
                const auto delay_tail = d_new_tail * utils::kInvCval;
                const auto delay_head = d_new_head * utils::kInvCval;

                const auto phase_tail = psr_utils::get_phase_idx(
                    delta_t_tail, f_cur, nbins, delay_tail);
                const auto phase_head = psr_utils::get_phase_idx(
                    delta_t_head, f_cur, nbins, delay_head);
                const auto idx_f_tail = psr_utils::get_nearest_idx_analytical(
                    f_new_tail, lim_freq, n_freq_prev);
                const auto idx_f_head = psr_utils::get_nearest_idx_analytical(
                    f_new_head, lim_freq, n_freq_prev);

                const auto coord_idx = coord_a_offset + freq_idx;
                coords[coord_idx].i_tail =
                    static_cast<uint32_t>(idx_a_off_tail + idx_f_tail);
                coords[coord_idx].shift_tail = phase_tail;
                coords[coord_idx].i_head =
                    static_cast<uint32_t>(idx_a_off_head + idx_f_head);
                coords[coord_idx].shift_head = phase_head;
            }
        }
    }
}

} // namespace

void ffa_taylor_resolve_freq_batch(SizeType n_freqs_cur,
                                   SizeType n_freqs_prev,
                                   const ParamLimit& lim_freq,
                                   std::span<coord::FFACoordFreq> coords,
                                   SizeType ffa_level,
                                   double tseg_brute,
                                   SizeType nbins,
                                   int nthreads) {
    nthreads = std::max(nthreads, 1);
    error_check::check_equal(coords.size(), n_freqs_cur,
                             "coords size mismatch");

    const double delta_t =
        std::ldexp(tseg_brute, static_cast<int>(ffa_level - 1));

    // Calculate relative phases and flattened parameter indices
#pragma omp parallel for schedule(static) num_threads(nthreads) default(none)  \
    shared(coords, lim_freq)                                                   \
    firstprivate(n_freqs_cur, n_freqs_prev, delta_t, nbins)
    for (SizeType i = 0; i < n_freqs_cur; ++i) {
        const double f_cur =
            psr_utils::get_param_val_at_idx(lim_freq, n_freqs_cur, i);
        const SizeType idx_f = psr_utils::get_nearest_idx_analytical(
            f_cur, lim_freq, n_freqs_prev);
        coords[i].idx   = static_cast<uint32_t>(idx_f);
        coords[i].shift = psr_utils::get_phase_idx(delta_t, f_cur, nbins, 0.0);
    }
}

void ffa_taylor_resolve_poly_batch(
    std::span<const SizeType> param_grid_count_cur,
    std::span<const SizeType> param_grid_count_prev,
    std::span<const ParamLimit> param_limits,
    std::span<coord::FFACoord> coords,
    SizeType ffa_level,
    double tseg_brute,
    SizeType nbins,
    SizeType n_params,
    int nthreads) {
    switch (n_params) {
    case 2: {
        constexpr SizeType kParams = 2;
        error_check::check_equal(param_grid_count_cur.size(), kParams,
                                 "param_grid_count_cur should have 2 elements");
        error_check::check_equal(
            param_grid_count_prev.size(), kParams,
            "param_grid_count_prev should have 2 elements");
        error_check::check_equal(param_limits.size(), kParams,
                                 "param_limits should have 2 elements");
        const auto ncoords = param_grid_count_cur[0] * param_grid_count_cur[1];
        error_check::check_equal(coords.size(), ncoords,
                                 "coords size mismatch");
        ffa_taylor_resolve_accel_rows_both(param_grid_count_cur,
                                           param_grid_count_prev, param_limits,
                                           coords, ffa_level, tseg_brute, nbins,
                                           {.row_begin = 0,
                                            .row_end = param_grid_count_cur[0],
                                            .col_begin = 0,
                                            .col_end = param_grid_count_cur[1]},
                                           nthreads);
        break;
    }
    case 3:
    case 4:
    case 5:
        ffa_taylor_resolve_jerk_batch_both(
            param_grid_count_cur, param_grid_count_prev, param_limits, coords,
            ffa_level, tseg_brute, nbins, n_params, nthreads);
        break;
    default:
        throw std::invalid_argument("Unsupported Taylor order");
    }
}

void ffa_taylor_resolve_accel_rows(
    std::span<const SizeType> param_grid_count_cur,
    std::span<const SizeType> param_grid_count_prev,
    std::span<const ParamLimit> param_limits,
    std::span<coord::FFACoord> coords,
    SizeType ffa_level,
    double tseg_brute,
    SizeType nbins,
    const AccelBlock& block,
    int nthreads) {
    error_check::check_equal(param_grid_count_cur.size(), SizeType{2},
                             "ffa_taylor_resolve_accel_rows: accel plans only");
    error_check::check_equal(param_grid_count_prev.size(), SizeType{2},
                             "ffa_taylor_resolve_accel_rows: accel plans only");
    error_check::check_equal(param_limits.size(), SizeType{2},
                             "ffa_taylor_resolve_accel_rows: accel plans only");
    error_check::check(block.row_begin <= block.row_end &&
                           block.row_end <= param_grid_count_cur[0] &&
                           block.col_begin <= block.col_end &&
                           block.col_end <= param_grid_count_cur[1],
                       "ffa_taylor_resolve_accel_rows: block out of bounds");
    error_check::check_greater_equal(
        coords.size(),
        (block.row_end - block.row_begin) * (block.col_end - block.col_begin),
        "ffa_taylor_resolve_accel_rows: coords too small for the rows");
    ffa_taylor_resolve_accel_rows_both(
        param_grid_count_cur, param_grid_count_prev, param_limits, coords,
        ffa_level, tseg_brute, nbins, block, nthreads);
}

} // namespace loki::core
