#include "lib/cuda/taylor_cuda.cuh"

#include <cstdint>

#include <cuda/std/span>
#include <cuda_runtime.h>

#include "loki/common/types.hpp"

#include "lib/cuda/branch_cuda.cuh"
#include "lib/cuda/cuda_utils.cuh"
#include "lib/cuda/kernel_utils.cuh"
#include "lib/detail/utils.hpp"

namespace loki::core {

namespace {

__global__ void
kernel_poly_taylor_seed(const SizeType* __restrict__ param_grid_count_init,
                        const double* __restrict__ dparams_init,
                        const ParamLimit* __restrict__ param_limits,
                        double* __restrict__ seed_leaves,
                        uint32_t n_leaves,
                        uint32_t n_params) {
    constexpr uint32_t kParamStride = 2;

    const uint32_t ileaf = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (ileaf >= n_leaves) {
        return;
    }

    const auto n_accel_init  = param_grid_count_init[n_params - 2];
    const auto n_freq_init   = param_grid_count_init[n_params - 1];
    const auto d_freq_cur    = dparams_init[n_params - 1];
    const uint32_t accel_idx = ileaf / n_freq_init;
    const uint32_t freq_idx  = ileaf % n_freq_init;

    const double a_cur = utils::get_param_val_at_idx_device(
        param_limits[n_params - 2].min, param_limits[n_params - 2].max,
        n_accel_init, accel_idx);
    const double f_cur = utils::get_param_val_at_idx_device(
        param_limits[n_params - 1].min, param_limits[n_params - 1].max,
        n_freq_init, freq_idx);

    const uint32_t lo = (n_params + 2) * kParamStride * ileaf;
    // Copy till d2 (acceleration)
    for (uint32_t j = 0; j < n_params - 1; ++j) {
        seed_leaves[lo + (j * kParamStride) + 0] = 0.0;
        seed_leaves[lo + (j * kParamStride) + 1] = dparams_init[j];
    }
    seed_leaves[lo + ((n_params - 2) * kParamStride) + 0] = a_cur;
    // Update frequency to velocity
    // f = f0(1 - v / C) => dv = -(C/f0) * df
    seed_leaves[lo + ((n_params - 1) * kParamStride) + 0] = 0;
    seed_leaves[lo + ((n_params - 1) * kParamStride) + 1] =
        d_freq_cur * (utils::kCval / f_cur);
    // intialize d0 (measure from t=t_init) and store f0
    seed_leaves[lo + ((n_params + 0) * kParamStride) + 0] = 0;
    seed_leaves[lo + ((n_params + 0) * kParamStride) + 1] = 0;
    seed_leaves[lo + ((n_params + 1) * kParamStride) + 0] = f_cur;
    // Store basis flag (0: Polynomial, 1: Physical)
    seed_leaves[lo + ((n_params + 1) * kParamStride) + 1] = 0;
}

__global__ void
kernel_analyze_and_branch_accel(const double* __restrict__ leaves_tree,
                                uint32_t n_leaves,
                                double dt,
                                double nbins,
                                double eta,
                                uint32_t branch_max,
                                memory::BranchingWorkspaceCUDAView branch_ws,
                                uint32_t* __restrict__ branch_flags) {
    constexpr SizeType kParams       = 2;
    constexpr SizeType kParamStride  = 2;
    constexpr SizeType kLeavesStride = (kParams + 2) * kParamStride;

    const uint32_t ileaf = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (ileaf >= n_leaves) {
        return;
    }

    const uint32_t lo = ileaf * kLeavesStride;
    const uint32_t fb = ileaf * kParams;

    const double dt2     = dt * dt;
    const double inv_dt  = 1.0 / dt;
    const double inv_dt2 = inv_dt * inv_dt;
    const double dphi    = eta / nbins;

    const double d2_cur     = leaves_tree[lo + 0];
    const double d2_sig_cur = leaves_tree[lo + 1];
    const double d1_cur     = leaves_tree[lo + 2];
    const double d1_sig_cur = leaves_tree[lo + 3];
    const double f0         = leaves_tree[lo + 6];

    const double dfactor    = utils::kCval / f0;
    const double d2_sig_new = dphi * dfactor * 4.0 * inv_dt2;
    const double d1_sig_new = dphi * dfactor * 1.0 * inv_dt;
    const double shift_d2 =
        (d2_sig_cur - d2_sig_new) * dt2 * nbins / (4.0 * dfactor);
    const double shift_d1 =
        (d1_sig_cur - d1_sig_new) * dt * nbins / (1.0 * dfactor);

    utils::branch_one_param_padded_device(
        0, d2_cur, d2_sig_cur, d2_sig_new, eta, shift_d2,
        branch_ws.scratch_params, branch_ws.scratch_dparams,
        branch_ws.scratch_counts, fb, branch_max);
    utils::branch_one_param_padded_device(
        1, d1_cur, d1_sig_cur, d1_sig_new, eta, shift_d1,
        branch_ws.scratch_params, branch_ws.scratch_dparams,
        branch_ws.scratch_counts, fb, branch_max);

    const uint32_t c0 = branch_ws.scratch_counts[fb + 0];
    const uint32_t c1 = branch_ws.scratch_counts[fb + 1];

    utils::flag_branch_overflow_device(branch_ws.scratch_counts, fb, kParams,
                                       branch_max, branch_flags);
    branch_ws.leaf_branch_count[ileaf] = c0 * c1;
}

// One lane per (leaf, parameter), four lanes per leaf (lane 3 idle): the
// three FP64 branch decisions of a leaf are independent, so spreading them
// over lanes hides their latency. Each lane evaluates the same expressions
// as a whole-leaf thread would, so the output is unchanged.
constexpr uint32_t kJerkBranchLanes = 4;

__global__ void
kernel_analyze_and_branch_jerk(const double* __restrict__ leaves_tree,
                               uint32_t n_leaves,
                               double dt,
                               double nbins,
                               double eta,
                               uint32_t branch_max,
                               memory::BranchingWorkspaceCUDAView branch_ws,
                               uint32_t* __restrict__ branch_flags) {
    constexpr SizeType kParams       = 3;
    constexpr SizeType kParamStride  = 2;
    constexpr SizeType kLeavesStride = (kParams + 2) * kParamStride;

    const uint32_t gtid  = (blockIdx.x * blockDim.x) + threadIdx.x;
    const uint32_t ileaf = gtid / kJerkBranchLanes;
    const uint32_t p     = gtid % kJerkBranchLanes;
    const bool active    = ileaf < n_leaves && p < kParams;

    uint32_t count = 1;
    if (active) {
        const uint32_t lo = ileaf * kLeavesStride;
        const uint32_t fb = ileaf * kParams;

        const double dt2     = dt * dt;
        const double dt3     = dt2 * dt;
        const double inv_dt  = 1.0 / dt;
        const double inv_dt2 = inv_dt * inv_dt;
        const double inv_dt3 = inv_dt2 * inv_dt;
        const double dphi    = eta / nbins;

        const double cur     = leaves_tree[lo + (2 * p)];
        const double sig_cur = leaves_tree[lo + (2 * p) + 1];
        const double f0      = leaves_tree[lo + 8];
        const double dfactor = utils::kCval / f0;
        double sig_new;
        double shift;
        if (p == 0) {
            sig_new = dphi * dfactor * 24.0 * inv_dt3;
            shift   = (sig_cur - sig_new) * dt3 * nbins / (24.0 * dfactor);
        } else if (p == 1) {
            sig_new = dphi * dfactor * 4.0 * inv_dt2;
            shift   = (sig_cur - sig_new) * dt2 * nbins / (4.0 * dfactor);
        } else {
            sig_new = dphi * dfactor * 1.0 * inv_dt;
            shift   = (sig_cur - sig_new) * dt * nbins / (1.0 * dfactor);
        }
        utils::branch_one_param_padded_device(
            p, cur, sig_cur, sig_new, eta, shift, branch_ws.scratch_params,
            branch_ws.scratch_dparams, branch_ws.scratch_counts, fb,
            branch_max);
        count = branch_ws.scratch_counts[fb + p];
        if (count > branch_max) {
            atomicOr(branch_flags, utils::kBranchFlagOverflow);
        }
    }
    // The lanes of a leaf are consecutive within a warp.
    constexpr unsigned int kFullMask = 0xFFFFFFFF;
    const uint32_t c1                = __shfl_down_sync(kFullMask, count, 1);
    const uint32_t c2                = __shfl_down_sync(kFullMask, count, 2);
    if (active && p == 0) {
        branch_ws.leaf_branch_count[ileaf] = count * c1 * c2;
    }
}

__global__ void
kernel_analyze_and_branch_snap(const double* __restrict__ leaves_tree,
                               uint32_t n_leaves,
                               double dt,
                               double nbins,
                               double eta,
                               uint32_t branch_max,
                               memory::BranchingWorkspaceCUDAView branch_ws,
                               uint32_t* __restrict__ branch_flags) {
    constexpr SizeType kParams       = 4;
    constexpr SizeType kParamStride  = 2;
    constexpr SizeType kLeavesStride = (kParams + 2) * kParamStride;

    const uint32_t ileaf = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (ileaf >= n_leaves) {
        return;
    }

    const uint32_t lo = ileaf * kLeavesStride;
    const uint32_t fb = ileaf * kParams;

    const double dt2     = dt * dt;
    const double dt3     = dt2 * dt;
    const double dt4     = dt2 * dt2;
    const double inv_dt  = 1.0 / dt;
    const double inv_dt2 = inv_dt * inv_dt;
    const double inv_dt3 = inv_dt2 * inv_dt;
    const double inv_dt4 = inv_dt2 * inv_dt2;
    const double dphi    = eta / nbins;

    const double d4_cur     = leaves_tree[lo + 0];
    const double d4_sig_cur = leaves_tree[lo + 1];
    const double d3_cur     = leaves_tree[lo + 2];
    const double d3_sig_cur = leaves_tree[lo + 3];
    const double d2_cur     = leaves_tree[lo + 4];
    const double d2_sig_cur = leaves_tree[lo + 5];
    const double d1_cur     = leaves_tree[lo + 6];
    const double d1_sig_cur = leaves_tree[lo + 7];
    const double f0         = leaves_tree[lo + 10];

    const double dfactor    = utils::kCval / f0;
    const double d4_sig_new = dphi * dfactor * 192.0 * inv_dt4;
    const double d3_sig_new = dphi * dfactor * 24.0 * inv_dt3;
    const double d2_sig_new = dphi * dfactor * 4.0 * inv_dt2;
    const double d1_sig_new = dphi * dfactor * 1.0 * inv_dt;
    const double shift_d4 =
        (d4_sig_cur - d4_sig_new) * dt4 * nbins / (192.0 * dfactor);
    const double shift_d3 =
        (d3_sig_cur - d3_sig_new) * dt3 * nbins / (24.0 * dfactor);
    const double shift_d2 =
        (d2_sig_cur - d2_sig_new) * dt2 * nbins / (4.0 * dfactor);
    const double shift_d1 =
        (d1_sig_cur - d1_sig_new) * dt * nbins / (1.0 * dfactor);

    utils::branch_one_param_padded_device(
        0, d4_cur, d4_sig_cur, d4_sig_new, eta, shift_d4,
        branch_ws.scratch_params, branch_ws.scratch_dparams,
        branch_ws.scratch_counts, fb, branch_max);
    utils::branch_one_param_padded_device(
        1, d3_cur, d3_sig_cur, d3_sig_new, eta, shift_d3,
        branch_ws.scratch_params, branch_ws.scratch_dparams,
        branch_ws.scratch_counts, fb, branch_max);
    utils::branch_one_param_padded_device(
        2, d2_cur, d2_sig_cur, d2_sig_new, eta, shift_d2,
        branch_ws.scratch_params, branch_ws.scratch_dparams,
        branch_ws.scratch_counts, fb, branch_max);
    utils::branch_one_param_padded_device(
        3, d1_cur, d1_sig_cur, d1_sig_new, eta, shift_d1,
        branch_ws.scratch_params, branch_ws.scratch_dparams,
        branch_ws.scratch_counts, fb, branch_max);

    const uint32_t c0 = branch_ws.scratch_counts[fb + 0];
    const uint32_t c1 = branch_ws.scratch_counts[fb + 1];
    const uint32_t c2 = branch_ws.scratch_counts[fb + 2];
    const uint32_t c3 = branch_ws.scratch_counts[fb + 3];

    utils::flag_branch_overflow_device(branch_ws.scratch_counts, fb, kParams,
                                       branch_max, branch_flags);
    branch_ws.leaf_branch_count[ileaf] = c0 * c1 * c2 * c3;
}

__device__ __forceinline__ void
resolve_taylor_accel(const double* __restrict__ leaves_tree,
                     const uint8_t* __restrict__ validation_mask,
                     uint32_t* __restrict__ param_indices,
                     float* __restrict__ phase_shift,
                     const ParamLimit* __restrict__ param_limits,
                     cuda::std::pair<double, double> coord_add,
                     cuda::std::pair<double, double> coord_cur,
                     cuda::std::pair<double, double> coord_init,
                     uint32_t n_accel_init,
                     uint32_t n_freq_init,
                     uint32_t nbins,
                     uint32_t n_leaves) {
    constexpr uint32_t kLeavesStride = 8;

    // Compute locally
    const double dt_add   = coord_add.first - coord_cur.first;
    const double dt_init  = coord_init.first - coord_cur.first;
    const double dt       = dt_add - dt_init;
    const double half_dt2 = 0.5 * ((dt_add * dt_add) - (dt_init * dt_init));

    const uint32_t tid = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (tid >= n_leaves) {
        return;
    }
    if (validation_mask != nullptr && validation_mask[tid] == 0) {
        return;
    }

    const uint32_t lo  = tid * kLeavesStride;
    const double a_cur = leaves_tree[lo + 0];
    const double v_cur = leaves_tree[lo + 2];
    const double f0    = leaves_tree[lo + 6];

    const double v_add     = v_cur + (a_cur * dt_add);
    const double delta_d   = (v_cur * dt) + (a_cur * half_dt2);
    const double f_new     = f0 * (1.0 - (v_add * utils::kInvCval));
    const double delay_rel = delta_d * utils::kInvCval;

    const uint32_t idx_a = utils::get_nearest_idx_analytical_device(
        a_cur, param_limits[0].min, param_limits[0].max, n_accel_init);
    const uint32_t idx_f = utils::get_nearest_idx_analytical_device(
        f_new, param_limits[1].min, param_limits[1].max, n_freq_init);
    param_indices[tid] = (idx_a * n_freq_init) + idx_f;
    phase_shift[tid]   = utils::get_phase_idx_device(dt, f0, nbins, delay_rel);
}

__device__ __forceinline__ void
resolve_taylor_jerk(const double* __restrict__ leaves_tree,
                    const uint8_t* __restrict__ validation_mask,
                    uint32_t* __restrict__ param_indices,
                    float* __restrict__ phase_shift,
                    const ParamLimit* __restrict__ param_limits,
                    cuda::std::pair<double, double> coord_add,
                    cuda::std::pair<double, double> coord_cur,
                    cuda::std::pair<double, double> coord_init,
                    uint32_t n_accel_init,
                    uint32_t n_freq_init,
                    uint32_t nbins,
                    uint32_t n_leaves) {
    constexpr uint32_t kLeavesStride = 10;

    // Compute locally
    const double dt_add        = coord_add.first - coord_cur.first;
    const double dt_init       = coord_init.first - coord_cur.first;
    const double half_dt2_add  = 0.5 * (dt_add * dt_add);
    const double half_dt2_init = 0.5 * (dt_init * dt_init);
    const double dt            = dt_add - dt_init;
    const double half_dt2      = half_dt2_add - half_dt2_init;
    const double sixth_dt3 =
        ((half_dt2_add * dt_add) - (half_dt2_init * dt_init)) / 3.0;

    const uint32_t tid = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (tid >= n_leaves) {
        return;
    }
    if (validation_mask != nullptr && validation_mask[tid] == 0) {
        return;
    }

    const uint32_t lo  = tid * kLeavesStride;
    const double j_cur = leaves_tree[lo + 0];
    const double a_cur = leaves_tree[lo + 2];
    const double v_cur = leaves_tree[lo + 4];
    const double f0    = leaves_tree[lo + 8];

    const double a_new = a_cur + (j_cur * dt_add);
    const double v_add =
        v_cur + (a_cur * dt_add) + (j_cur * 0.5 * dt_add * dt_add);
    const double delta_d =
        (v_cur * dt) + (a_cur * half_dt2) + (j_cur * sixth_dt3);
    const double f_new     = f0 * (1.0 - (v_add * utils::kInvCval));
    const double delay_rel = delta_d * utils::kInvCval;

    const uint32_t idx_a = utils::get_nearest_idx_analytical_device(
        a_new, param_limits[1].min, param_limits[1].max, n_accel_init);
    const uint32_t idx_f = utils::get_nearest_idx_analytical_device(
        f_new, param_limits[2].min, param_limits[2].max, n_freq_init);
    param_indices[tid] = (idx_a * n_freq_init) + idx_f;
    phase_shift[tid]   = utils::get_phase_idx_device(dt, f0, nbins, delay_rel);
}

__device__ __forceinline__ void
resolve_taylor_snap(const double* __restrict__ leaves_tree,
                    const uint8_t* __restrict__ validation_mask,
                    uint32_t* __restrict__ param_indices,
                    float* __restrict__ phase_shift,
                    const ParamLimit* __restrict__ param_limits,
                    cuda::std::pair<double, double> coord_add,
                    cuda::std::pair<double, double> coord_cur,
                    cuda::std::pair<double, double> coord_init,
                    uint32_t n_accel_init,
                    uint32_t n_freq_init,
                    uint32_t nbins,
                    uint32_t n_leaves) {
    constexpr uint32_t kLeavesStride = 12;

    // Compute locally
    const double dt_add        = coord_add.first - coord_cur.first;
    const double dt_init       = coord_init.first - coord_cur.first;
    const double half_dt2_add  = 0.5 * (dt_add * dt_add);
    const double half_dt2_init = 0.5 * (dt_init * dt_init);
    const double dt            = dt_add - dt_init;
    const double half_dt2      = half_dt2_add - half_dt2_init;
    const double sixth_dt3 =
        ((half_dt2_add * dt_add) - (half_dt2_init * dt_init)) / 3.0;
    const double twenty_fourth_dt4 =
        ((half_dt2_add * half_dt2_add) - (half_dt2_init * half_dt2_init)) / 6.0;

    const uint32_t tid = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (tid >= n_leaves) {
        return;
    }
    if (validation_mask != nullptr && validation_mask[tid] == 0) {
        return;
    }

    const uint32_t lo  = tid * kLeavesStride;
    const double s_cur = leaves_tree[lo + 0];
    const double j_cur = leaves_tree[lo + 2];
    const double a_cur = leaves_tree[lo + 4];
    const double v_cur = leaves_tree[lo + 6];
    const double f0    = leaves_tree[lo + 10];

    const double a_new     = a_cur + (j_cur * dt_add) + (s_cur * half_dt2_add);
    const double v_add     = v_cur + (a_cur * dt_add) + (j_cur * half_dt2_add) +
                             (s_cur * half_dt2_add * dt_add / 3.0);
    const double delta_d   = (v_cur * dt) + (a_cur * half_dt2) +
                             (j_cur * sixth_dt3) + (s_cur * twenty_fourth_dt4);
    const double f_new     = f0 * (1.0 - (v_add * utils::kInvCval));
    const double delay_rel = delta_d * utils::kInvCval;

    const uint32_t idx_a = utils::get_nearest_idx_analytical_device(
        a_new, param_limits[2].min, param_limits[2].max, n_accel_init);
    const uint32_t idx_f = utils::get_nearest_idx_analytical_device(
        f_new, param_limits[3].min, param_limits[3].max, n_freq_init);
    param_indices[tid] = (idx_a * n_freq_init) + idx_f;
    phase_shift[tid]   = utils::get_phase_idx_device(dt, f0, nbins, delay_rel);
}

template <bool UseConservativeTile>
__device__ __forceinline__ void
transform_taylor_accel(double* __restrict__ leaves_tree,
                       const uint8_t* __restrict__ validation_mask,
                       uint32_t n_leaves,
                       cuda::std::pair<double, double> coord_next,
                       cuda::std::pair<double, double> coord_cur) {
    constexpr SizeType kLeavesStride = 8;

    const uint32_t tid = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (tid >= n_leaves) {
        return;
    }
    if (validation_mask != nullptr && validation_mask[tid] == 0) {
        return;
    }

    const double dt       = coord_next.first - coord_cur.first;
    const double half_dt2 = 0.5 * dt * dt;

    const uint32_t lo     = tid * kLeavesStride;
    const double d2_val_i = leaves_tree[lo + 0];
    const double d2_err_i = leaves_tree[lo + 1];
    const double d1_val_i = leaves_tree[lo + 2];
    const double d1_err_i = leaves_tree[lo + 3];
    const double d0_val_i = leaves_tree[lo + 4];
    const double d0_err_i = leaves_tree[lo + 5];
    const double d2_val_j = d2_val_i;
    const double d1_val_j = d1_val_i + (d2_val_i * dt);
    const double d0_val_j = d0_val_i + (d1_val_i * dt) + (d2_val_i * half_dt2);

    double d2_err_j, d1_err_j;
    if constexpr (UseConservativeTile) {
        d2_err_j = d2_err_i;
        d1_err_j =
            sqrt((d1_err_i * d1_err_i) + (d2_err_i * d2_err_i * dt * dt));
    } else {
        d2_err_j = d2_err_i;
        d1_err_j = d1_err_i;
    }
    // Write back values
    leaves_tree[lo + 0] = d2_val_j;
    leaves_tree[lo + 1] = d2_err_j;
    leaves_tree[lo + 2] = d1_val_j;
    leaves_tree[lo + 3] = d1_err_j;
    leaves_tree[lo + 4] = d0_val_j;
    leaves_tree[lo + 5] = d0_err_i;
}

template <bool UseConservativeTile>
__device__ __forceinline__ void
transform_taylor_jerk(double* __restrict__ leaves_tree,
                      const uint8_t* __restrict__ validation_mask,
                      uint32_t n_leaves,
                      cuda::std::pair<double, double> coord_next,
                      cuda::std::pair<double, double> coord_cur) {
    constexpr SizeType kLeavesStride = 10;

    const uint32_t tid = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (tid >= n_leaves) {
        return;
    }
    if (validation_mask != nullptr && validation_mask[tid] == 0) {
        return;
    }

    const double dt        = coord_next.first - coord_cur.first;
    const double dt2       = dt * dt;
    const double half_dt2  = 0.5 * dt2;
    const double sixth_dt3 = (dt2 * dt) / 6.0;

    const uint32_t lo     = tid * kLeavesStride;
    const double d3_val_i = leaves_tree[lo + 0];
    const double d3_err_i = leaves_tree[lo + 1];
    const double d2_val_i = leaves_tree[lo + 2];
    const double d2_err_i = leaves_tree[lo + 3];
    const double d1_val_i = leaves_tree[lo + 4];
    const double d1_err_i = leaves_tree[lo + 5];
    const double d0_val_i = leaves_tree[lo + 6];
    const double d0_err_i = leaves_tree[lo + 7];
    const double d3_val_j = d3_val_i;
    const double d2_val_j = d2_val_i + (d3_val_i * dt);
    const double d1_val_j = d1_val_i + (d2_val_i * dt) + (d3_val_i * half_dt2);
    const double d0_val_j = d0_val_i + (d1_val_i * dt) + (d2_val_i * half_dt2) +
                            (d3_val_i * sixth_dt3);

    double d3_err_j, d2_err_j, d1_err_j;
    if constexpr (UseConservativeTile) {
        d3_err_j = d3_err_i;
        d2_err_j = sqrt((d2_err_i * d2_err_i) + (d3_err_i * d3_err_i * dt2));
        d1_err_j = sqrt((d1_err_i * d1_err_i) + (d2_err_i * d2_err_i * dt2) +
                        (d3_err_i * d3_err_i * half_dt2 * half_dt2));
    } else {
        d3_err_j = d3_err_i;
        d2_err_j = d2_err_i;
        d1_err_j = d1_err_i;
    }
    // Write back values
    leaves_tree[lo + 0] = d3_val_j;
    leaves_tree[lo + 1] = d3_err_j;
    leaves_tree[lo + 2] = d2_val_j;
    leaves_tree[lo + 3] = d2_err_j;
    leaves_tree[lo + 4] = d1_val_j;
    leaves_tree[lo + 5] = d1_err_j;
    leaves_tree[lo + 6] = d0_val_j;
    leaves_tree[lo + 7] = d0_err_i;
}

template <bool UseConservativeTile>
__device__ __forceinline__ void
transform_taylor_snap(double* __restrict__ leaves_tree,
                      const uint8_t* __restrict__ validation_mask,
                      uint32_t n_leaves,
                      cuda::std::pair<double, double> coord_next,
                      cuda::std::pair<double, double> coord_cur) {
    constexpr SizeType kLeavesStride = 12;

    const uint32_t tid = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (tid >= n_leaves) {
        return;
    }
    if (validation_mask != nullptr && validation_mask[tid] == 0) {
        return;
    }

    const double dt                = coord_next.first - coord_cur.first;
    const double dt2               = dt * dt;
    const double half_dt2          = 0.5 * dt2;
    const double sixth_dt3         = (dt2 * dt) / 6.0;
    const double twenty_fourth_dt4 = (dt2 * dt2) / 24.0;

    const uint32_t lo     = tid * kLeavesStride;
    const double d4_val_i = leaves_tree[lo + 0];
    const double d4_err_i = leaves_tree[lo + 1];
    const double d3_val_i = leaves_tree[lo + 2];
    const double d3_err_i = leaves_tree[lo + 3];
    const double d2_val_i = leaves_tree[lo + 4];
    const double d2_err_i = leaves_tree[lo + 5];
    const double d1_val_i = leaves_tree[lo + 6];
    const double d1_err_i = leaves_tree[lo + 7];
    const double d0_val_i = leaves_tree[lo + 8];
    const double d0_err_i = leaves_tree[lo + 9];
    const double d4_val_j = d4_val_i;
    const double d3_val_j = d3_val_i + (d4_val_i * dt);
    const double d2_val_j = d2_val_i + (d3_val_i * dt) + (d4_val_i * half_dt2);
    const double d1_val_j = d1_val_i + (d2_val_i * dt) + (d3_val_i * half_dt2) +
                            (d4_val_i * sixth_dt3);
    const double d0_val_j = d0_val_i + (d1_val_i * dt) + (d2_val_i * half_dt2) +
                            (d3_val_i * sixth_dt3) +
                            (d4_val_i * twenty_fourth_dt4);

    double d4_err_j, d3_err_j, d2_err_j, d1_err_j;
    if constexpr (UseConservativeTile) {
        d4_err_j = d4_err_i;
        d3_err_j = sqrt((d3_err_i * d3_err_i) + (d4_err_i * d4_err_i * dt2));
        d2_err_j = sqrt((d2_err_i * d2_err_i) + (d3_err_i * d3_err_i * dt2) +
                        (d4_err_i * d4_err_i * half_dt2 * half_dt2));
        d1_err_j = sqrt((d1_err_i * d1_err_i) + (d2_err_i * d2_err_i * dt2) +
                        (d3_err_i * d3_err_i * half_dt2 * half_dt2) +
                        (d4_err_i * d4_err_i * sixth_dt3 * sixth_dt3));
    } else {
        d4_err_j = d4_err_i;
        d3_err_j = d3_err_i;
        d2_err_j = d2_err_i;
        d1_err_j = d1_err_i;
    }
    // Write back values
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

// Resolve Kernel
template <int NPARAMS>
__global__ void
kernel_poly_taylor_resolve_batch(const double* __restrict__ leaves_tree,
                                 const uint8_t* __restrict__ validation_mask,
                                 uint32_t* __restrict__ param_indices,
                                 float* __restrict__ phase_shift,
                                 const ParamLimit* __restrict__ param_limits,
                                 cuda::std::pair<double, double> coord_add,
                                 cuda::std::pair<double, double> coord_cur,
                                 cuda::std::pair<double, double> coord_init,
                                 SizeType n_accel_init,
                                 SizeType n_freq_init,
                                 SizeType nbins,
                                 uint32_t n_leaves) {
    if constexpr (NPARAMS == 2) {
        resolve_taylor_accel(leaves_tree, validation_mask, param_indices,
                             phase_shift, param_limits, coord_add, coord_cur,
                             coord_init, n_accel_init, n_freq_init, nbins,
                             n_leaves);
    } else if constexpr (NPARAMS == 3) {
        resolve_taylor_jerk(leaves_tree, validation_mask, param_indices,
                            phase_shift, param_limits, coord_add, coord_cur,
                            coord_init, n_accel_init, n_freq_init, nbins,
                            n_leaves);
    } else if constexpr (NPARAMS == 4) {
        resolve_taylor_snap(leaves_tree, validation_mask, param_indices,
                            phase_shift, param_limits, coord_add, coord_cur,
                            coord_init, n_accel_init, n_freq_init, nbins,
                            n_leaves);
    } else {
        static_assert(NPARAMS <= 4, "Unsupported Taylor order");
    }
}

// Ascend-Resolve Kernel. Grid 2D: x dimension covers n_leaves, y dimension
// covers n_segments. Each (leaf, segment) thread writes its own output slot
// at index (iseg * n_leaves + tid).
template <int NPARAMS>
__global__ void kernel_poly_taylor_ascend_resolve_batch(
    const double* __restrict__ leaves_branch,
    uint32_t* __restrict__ param_indices,
    float* __restrict__ phase_shift,
    const ParamLimit* __restrict__ param_limits,
    const cuda::std::pair<double, double>* __restrict__ coord_segments,
    cuda::std::pair<double, double> coord_cur,
    SizeType n_accel_init,
    SizeType n_freq_init,
    SizeType nbins,
    uint32_t n_leaves,
    uint32_t n_segments) {
    const uint32_t iseg = blockIdx.y;
    if (iseg >= n_segments) {
        return;
    }

    // The resolve kernel's phases, relative to the first segment (the anchor).
    const SizeType offset       = static_cast<SizeType>(iseg) * n_leaves;
    uint32_t* param_indices_seg = param_indices + offset;
    float* phase_shift_seg      = phase_shift + offset;
    if constexpr (NPARAMS == 2) {
        resolve_taylor_accel(leaves_branch, nullptr, param_indices_seg,
                             phase_shift_seg, param_limits,
                             coord_segments[iseg], coord_cur, coord_segments[0],
                             n_accel_init, n_freq_init, nbins, n_leaves);
    } else if constexpr (NPARAMS == 3) {
        resolve_taylor_jerk(leaves_branch, nullptr, param_indices_seg,
                            phase_shift_seg, param_limits, coord_segments[iseg],
                            coord_cur, coord_segments[0], n_accel_init,
                            n_freq_init, nbins, n_leaves);
    } else if constexpr (NPARAMS == 4) {
        resolve_taylor_snap(leaves_branch, nullptr, param_indices_seg,
                            phase_shift_seg, param_limits, coord_segments[iseg],
                            coord_cur, coord_segments[0], n_accel_init,
                            n_freq_init, nbins, n_leaves);
    } else {
        static_assert(NPARAMS >= 2 && NPARAMS <= 4, "Unsupported Taylor order");
    }
}

// Transform Kernel
template <int NPARAMS, bool UseConservativeTile>
__global__ void
kernel_poly_taylor_transform_batch(double* __restrict__ leaves_tree,
                                   const uint8_t* __restrict__ validation_mask,
                                   uint32_t n_leaves,
                                   cuda::std::pair<double, double> coord_next,
                                   cuda::std::pair<double, double> coord_cur) {
    if constexpr (NPARAMS == 2) {
        transform_taylor_accel<UseConservativeTile>(
            leaves_tree, validation_mask, n_leaves, coord_next, coord_cur);
    } else if constexpr (NPARAMS == 3) {
        transform_taylor_jerk<UseConservativeTile>(
            leaves_tree, validation_mask, n_leaves, coord_next, coord_cur);
    } else if constexpr (NPARAMS == 4) {
        transform_taylor_snap<UseConservativeTile>(
            leaves_tree, validation_mask, n_leaves, coord_next, coord_cur);
    } else {
        static_assert(NPARAMS <= 4, "Unsupported Taylor order");
    }
}

__global__ void kernel_poly_taylor_report_batch(
    double* __restrict__ leaves_tree, uint32_t n_leaves, uint32_t n_params) {
    const uint32_t tid = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (tid >= n_leaves) {
        return;
    }
    constexpr SizeType kParamStride = 2U;
    const uint32_t leaves_stride    = (n_params + 2) * kParamStride;
    const uint32_t leaf_offset      = tid * leaves_stride;
    const double v_final =
        leaves_tree[leaf_offset + ((n_params - 1) * kParamStride) + 0];
    const double dv_final =
        leaves_tree[leaf_offset + ((n_params - 1) * kParamStride) + 1];
    const double f0_batch =
        leaves_tree[leaf_offset + ((n_params + 1) * kParamStride) + 0];
    const double s_factor = 1.0 - (v_final * utils::kInvCval);
    // Gauge transform + error propagation
    for (uint32_t j = 0; j < n_params - 1; ++j) {
        const uint32_t param_offset   = leaf_offset + (j * kParamStride);
        const double param_val        = leaves_tree[param_offset + 0];
        const double param_err        = leaves_tree[param_offset + 1];
        leaves_tree[param_offset + 0] = param_val / s_factor;
        leaves_tree[param_offset + 1] =
            sqrt(((param_err / s_factor) * (param_err / s_factor)) +
                 ((param_val * utils::kInvCval / (s_factor * s_factor)) *
                  (param_val * utils::kInvCval / (s_factor * s_factor)) *
                  (dv_final * dv_final)));
    }
    leaves_tree[leaf_offset + ((n_params - 1) * kParamStride) + 0] =
        f0_batch * s_factor;
    leaves_tree[leaf_offset + ((n_params - 1) * kParamStride) + 1] =
        f0_batch * dv_final * utils::kInvCval;
}

} // namespace

void poly_taylor_seed_cuda(
    cuda::std::span<const SizeType> param_grid_count_init,
    cuda::std::span<const double> dparams_init,
    cuda::std::span<const ParamLimit> param_limits,
    cuda::std::span<double> seed_leaves,
    std::pair<double, double> /*coord_init*/,
    SizeType n_leaves,
    SizeType n_params,
    cudaStream_t stream) {
    constexpr SizeType kThreadPerBlock = 256;
    const auto blocks_per_grid =
        (n_leaves + kThreadPerBlock - 1) / kThreadPerBlock;

    const dim3 block_dim(kThreadPerBlock);
    const dim3 grid_dim(blocks_per_grid);
    cuda_utils::check_kernel_launch_params(grid_dim, block_dim);
    kernel_poly_taylor_seed<<<grid_dim, block_dim, 0, stream>>>(
        param_grid_count_init.data(), dparams_init.data(), param_limits.data(),
        seed_leaves.data(), n_leaves, n_params);
    cuda_utils::check_last_cuda_error("Taylor seed kernel launch failed");
    // No need to sync, the next kernel will do it
}

SizeType
poly_taylor_branch_batch_cuda(cuda::std::span<const double> leaves_tree,
                              cuda::std::span<double> leaves_branch,
                              cuda::std::span<uint32_t> leaves_origins,
                              cuda::std::span<uint8_t> validation_mask,
                              std::pair<double, double> coord_cur,
                              SizeType nbins,
                              double eta,
                              SizeType branch_max,
                              SizeType n_leaves,
                              SizeType n_params,
                              memory::BranchingWorkspaceCUDAView branch_ws,
                              memory::CUBScratchArena& scratch_ws,
                              cudaStream_t stream) {
    constexpr SizeType kThreadsPerBlock = 256;
    const dim3 block_dim(kThreadsPerBlock);
    return detail::dispatch_poly_order(n_params, [&]<int N>() {
        const auto analyze = [&](uint32_t* branch_flags) {
            const SizeType n_threads =
                n_leaves * (N == 3 ? kJerkBranchLanes : 1U);
            const dim3 grid_dim((n_threads + kThreadsPerBlock - 1) /
                                kThreadsPerBlock);
            cuda_utils::check_kernel_launch_params(grid_dim, block_dim);
            const auto kernel = [] {
                if constexpr (N == 2) {
                    return kernel_analyze_and_branch_accel;
                } else if constexpr (N == 3) {
                    return kernel_analyze_and_branch_jerk;
                } else {
                    return kernel_analyze_and_branch_snap;
                }
            }();
            kernel<<<grid_dim, block_dim, 0, stream>>>(
                leaves_tree.data(), n_leaves, coord_cur.second,
                static_cast<double>(nbins), eta, branch_max, branch_ws,
                branch_flags);
        };
        return detail::branch_batch_cuda<N>(
            leaves_tree, leaves_branch, leaves_origins, validation_mask,
            branch_max, n_leaves, branch_ws, scratch_ws, stream, analyze);
    });
}

void poly_taylor_resolve_batch_cuda(
    cuda::std::span<const double> leaves_branch,
    cuda::std::span<const uint8_t> validation_mask,
    cuda::std::span<uint32_t> param_indices,
    cuda::std::span<float> phase_shift,
    cuda::std::span<const ParamLimit> param_limits,
    std::pair<double, double> coord_add,
    std::pair<double, double> coord_cur,
    std::pair<double, double> coord_init,
    SizeType n_accel_init,
    SizeType n_freq_init,
    SizeType nbins,
    SizeType n_leaves,
    SizeType n_params,
    cudaStream_t stream) {
    constexpr SizeType kThreadsPerBlock = 256;
    const auto blocks_per_grid =
        (n_leaves + kThreadsPerBlock - 1) / kThreadsPerBlock;
    const dim3 block_dim(kThreadsPerBlock);
    const dim3 grid_dim(blocks_per_grid);
    cuda_utils::check_kernel_launch_params(grid_dim, block_dim);

    detail::dispatch_poly_order(n_params, [&]<int N>() {
        kernel_poly_taylor_resolve_batch<N><<<grid_dim, block_dim, 0, stream>>>(
            leaves_branch.data(), validation_mask.data(), param_indices.data(),
            phase_shift.data(), param_limits.data(), coord_add, coord_cur,
            coord_init, n_accel_init, n_freq_init, nbins, n_leaves);
    });

    cuda_utils::check_last_cuda_error("Taylor resolve kernel launch failed");
    // No need to sync, the next kernel will do it
}

void poly_taylor_ascend_resolve_batch_cuda(
    cuda::std::span<const double> leaves_branch,
    cuda::std::span<uint32_t> param_indices,
    cuda::std::span<float> phase_shift,
    cuda::std::span<const ParamLimit> param_limits,
    cuda::std::span<const cuda::std::pair<double, double>> coord_segments,
    std::pair<double, double> coord_cur,
    SizeType n_accel_init,
    SizeType n_freq_init,
    SizeType nbins,
    SizeType n_leaves,
    SizeType n_params,
    SizeType n_segments,
    cudaStream_t stream) {
    if (n_leaves == 0 || n_segments == 0) {
        return;
    }
    constexpr SizeType kThreadsPerBlock = 256;
    const auto blocks_per_grid =
        (n_leaves + kThreadsPerBlock - 1) / kThreadsPerBlock;
    const dim3 block_dim(kThreadsPerBlock);
    const dim3 grid_dim(static_cast<uint32_t>(blocks_per_grid),
                        static_cast<uint32_t>(n_segments));
    cuda_utils::check_kernel_launch_params(grid_dim, block_dim);

    detail::dispatch_poly_order(n_params, [&]<int N>() {
        kernel_poly_taylor_ascend_resolve_batch<N>
            <<<grid_dim, block_dim, 0, stream>>>(
                leaves_branch.data(), param_indices.data(), phase_shift.data(),
                param_limits.data(), coord_segments.data(), coord_cur,
                n_accel_init, n_freq_init, nbins,
                static_cast<uint32_t>(n_leaves),
                static_cast<uint32_t>(n_segments));
    });

    cuda_utils::check_last_cuda_error(
        "Taylor ascend resolve kernel launch failed");
    // No need to sync, the next kernel will do it
}

void poly_taylor_transform_batch_cuda(
    cuda::std::span<double> leaves_tree,
    cuda::std::span<const uint8_t> validation_mask,
    std::pair<double, double> coord_next,
    std::pair<double, double> coord_cur,
    SizeType n_leaves,
    SizeType n_params,
    bool use_conservative_tile,
    cudaStream_t stream) {
    constexpr SizeType kThreadsPerBlock = 256;
    const SizeType blocks_per_grid =
        (n_leaves + kThreadsPerBlock - 1) / kThreadsPerBlock;
    const dim3 block_dim(kThreadsPerBlock);
    const dim3 grid_dim(blocks_per_grid);
    cuda_utils::check_kernel_launch_params(grid_dim, block_dim);

    auto dispatch = [&]<int N, bool C>() {
        kernel_poly_taylor_transform_batch<N, C>
            <<<grid_dim, block_dim, 0, stream>>>(
                leaves_tree.data(), validation_mask.data(), n_leaves,
                coord_next, coord_cur);
    };

    detail::dispatch_poly_order(n_params, [&]<int N>() {
        use_conservative_tile ? dispatch.template operator()<N, true>()
                              : dispatch.template operator()<N, false>();
    });
    cuda_utils::check_last_cuda_error("Taylor transform kernel launch failed");
    // No need to sync, the next kernel will do it
}

void poly_taylor_report_batch_cuda(cuda::std::span<double> leaves_tree,
                                   std::pair<double, double> /*coord_report*/,
                                   SizeType n_leaves,
                                   SizeType n_params,
                                   cudaStream_t stream) {
    if (n_leaves == 0) {
        return;
    }
    // Better occupancy than 512 for many kernels
    constexpr int kBlockSize = 256;
    const dim3 block(kBlockSize);
    const dim3 grid((n_leaves + kBlockSize - 1) / kBlockSize);
    cuda_utils::check_kernel_launch_params(grid, block);
    kernel_poly_taylor_report_batch<<<grid, block, 0, stream>>>(
        leaves_tree.data(), n_leaves, n_params);
    cuda_utils::check_last_cuda_error("Taylor report kernel launch failed");
    // No need to sync, the next kernel will do it
}

} // namespace loki::core
