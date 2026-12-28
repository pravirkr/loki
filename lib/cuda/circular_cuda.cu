#include "lib/cuda/circular_cuda.cuh"

#include <cstdint>

#include <cub/cub.cuh>
#include <cuda/std/span>
#include <cuda_runtime.h>
#include <thrust/iterator/transform_iterator.h>

#include "loki/common/types.hpp"
#include "loki/search/leaf_basis.hpp"

#include "lib/cuda/cub_helpers.cuh"
#include "lib/cuda/cuda_utils.cuh"
#include "lib/cuda/kernel_utils.cuh"
#include "lib/detail/utils.hpp"

namespace loki::core {

namespace {

// The leaf basis codes (search::LeafBasis) as the masks return them.
constexpr uint32_t kMaskTaylor =
    static_cast<uint32_t>(search::LeafBasis::kPolynomial);
constexpr uint32_t kMaskSnap =
    static_cast<uint32_t>(search::LeafBasis::kCircularSnap);
constexpr uint32_t kMaskCrackle =
    static_cast<uint32_t>(search::LeafBasis::kCircularCrackle);

// kMaskTaylor, kMaskSnap or kMaskCrackle
__device__ __forceinline__ uint32_t
get_circ_taylor_mask_device(double crackle,
                            double dcrackle,
                            double snap,
                            double dsnap,
                            double jerk,
                            double djerk,
                            double accel,
                            double daccel,
                            double propagator_significance) {
    const bool is_sig_snap  = fabs(snap) > (propagator_significance * dsnap);
    const bool is_sig_accel = fabs(accel) > (propagator_significance * daccel);
    const bool is_physical_snap = (-snap * accel) > 0.0;
    if (is_sig_snap && is_sig_accel && is_physical_snap) {
        return kMaskSnap;
    }
    const bool is_sig_jerk = fabs(jerk) > (propagator_significance * djerk);
    const bool is_physical_crackle = (-crackle * jerk) > 0.0;
    // A crackle within round-off of zero on the scale of its step is the
    // Taylor case, as in get_circ_taylor_mask_scattered.
    const bool is_zero_crackle = fabs(crackle) <= (utils::kFloatEps * dcrackle);
    if (is_sig_jerk && is_physical_crackle && !is_zero_crackle) {
        return kMaskCrackle;
    }
    return kMaskTaylor;
}

__device__ __forceinline__ bool
is_in_hole_device(double snap,
                  double dsnap,
                  double jerk,
                  double djerk,
                  double accel,
                  double daccel,
                  double propagator_significance) noexcept {
    const bool is_sig_snap  = fabs(snap) > (propagator_significance * dsnap);
    const bool is_sig_accel = fabs(accel) > (propagator_significance * daccel);
    const bool is_physical_snap = (-snap * accel) > 0.0;
    const bool is_sig_jerk = fabs(jerk) > (propagator_significance * djerk);
    const bool mask_circular_snap =
        is_sig_snap && is_sig_accel && is_physical_snap;
    return (!mask_circular_snap) && is_sig_jerk;
}

__global__ void
kernel_analyze_and_branch_circular(const double* __restrict__ leaves_tree,
                                   uint32_t n_leaves,
                                   double dt,
                                   double nbins,
                                   double eta,
                                   uint32_t branch_max,
                                   memory::BranchingWorkspaceCUDAView branch_ws,
                                   uint32_t* d_reduce_out) {
    constexpr SizeType kParams       = 5;
    constexpr SizeType kParamStride  = 2;
    constexpr SizeType kLeavesStride = (kParams + 2) * kParamStride;

    const uint32_t ileaf = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (ileaf >= n_leaves) {
        return;
    }

    const SizeType lo = ileaf * kLeavesStride;
    const SizeType fb = static_cast<SizeType>(ileaf) * kParams;

    const double dt2     = dt * dt;
    const double dt3     = dt2 * dt;
    const double dt4     = dt2 * dt2;
    const double dt5     = dt4 * dt;
    const double inv_dt  = 1.0 / dt;
    const double inv_dt2 = inv_dt * inv_dt;
    const double inv_dt3 = inv_dt2 * inv_dt;
    const double inv_dt4 = inv_dt2 * inv_dt2;
    const double inv_dt5 = inv_dt4 * inv_dt;
    const double dphi    = eta / nbins;

    const double d5_cur     = leaves_tree[lo + 0];
    const double d5_sig_cur = leaves_tree[lo + 1];
    const double d4_cur     = leaves_tree[lo + 2];
    const double d4_sig_cur = leaves_tree[lo + 3];
    const double d3_cur     = leaves_tree[lo + 4];
    const double d3_sig_cur = leaves_tree[lo + 5];
    const double d2_cur     = leaves_tree[lo + 6];
    const double d2_sig_cur = leaves_tree[lo + 7];
    const double d1_cur     = leaves_tree[lo + 8];
    const double d1_sig_cur = leaves_tree[lo + 9];
    const double f0         = leaves_tree[lo + 12];

    const double dfactor    = utils::kCval / f0;
    const double d5_sig_new = dphi * dfactor * 1920.0 * inv_dt5;
    const double d4_sig_new = dphi * dfactor * 192.0 * inv_dt4;
    const double d3_sig_new = dphi * dfactor * 24.0 * inv_dt3;
    const double d2_sig_new = dphi * dfactor * 4.0 * inv_dt2;
    const double d1_sig_new = dphi * dfactor * 1.0 * inv_dt;
    const double shift_d5 =
        (d5_sig_cur - d5_sig_new) * dt5 * nbins / (1920.0 * dfactor);
    const double shift_d4 =
        (d4_sig_cur - d4_sig_new) * dt4 * nbins / (192.0 * dfactor);
    const double shift_d3 =
        (d3_sig_cur - d3_sig_new) * dt3 * nbins / (24.0 * dfactor);
    const double shift_d2 =
        (d2_sig_cur - d2_sig_new) * dt2 * nbins / (4.0 * dfactor);
    const double shift_d1 =
        (d1_sig_cur - d1_sig_new) * dt * nbins / (1.0 * dfactor);

    // Store d5 as single entry in scratch
    utils::branch_one_param_padded_crackle_device(
        0, d5_cur, d5_sig_cur, d5_sig_new, eta, shift_d5,
        branch_ws.scratch_params, branch_ws.scratch_dparams,
        branch_ws.scratch_counts, fb, branch_max);

    // Branch d4–d1 into scratch workspace
    utils::branch_one_param_padded_device(
        1, d4_cur, d4_sig_cur, d4_sig_new, eta, shift_d4,
        branch_ws.scratch_params, branch_ws.scratch_dparams,
        branch_ws.scratch_counts, fb, branch_max);
    utils::branch_one_param_padded_device(
        2, d3_cur, d3_sig_cur, d3_sig_new, eta, shift_d3,
        branch_ws.scratch_params, branch_ws.scratch_dparams,
        branch_ws.scratch_counts, fb, branch_max);
    utils::branch_one_param_padded_device(
        3, d2_cur, d2_sig_cur, d2_sig_new, eta, shift_d2,
        branch_ws.scratch_params, branch_ws.scratch_dparams,
        branch_ws.scratch_counts, fb, branch_max);
    utils::branch_one_param_padded_device(
        4, d1_cur, d1_sig_cur, d1_sig_new, eta, shift_d1,
        branch_ws.scratch_params, branch_ws.scratch_dparams,
        branch_ws.scratch_counts, fb, branch_max);

    const uint32_t c1 = branch_ws.scratch_counts[fb + 1];
    const uint32_t c2 = branch_ws.scratch_counts[fb + 2];
    const uint32_t c3 = branch_ws.scratch_counts[fb + 3];
    const uint32_t c4 = branch_ws.scratch_counts[fb + 4];

    utils::flag_branch_overflow_device(branch_ws.scratch_counts, fb, kParams,
                                       branch_max, d_reduce_out);
    branch_ws.leaf_branch_count[ileaf] = c1 * c2 * c3 * c4;
    if (shift_d5 >= (eta * (1.0 - utils::kBranchShiftRelTol))) {
        atomicOr(d_reduce_out, utils::kBranchFlagCrackle);
    }
}

template <uint32_t KThreadsPerBlock>
__global__ void kernel_materialize_branches_circular(
    const double* __restrict__ leaves_tree,
    double* __restrict__ leaves_branch,
    uint32_t* __restrict__ leaves_origins,
    uint32_t n_leaves,
    uint32_t n_leaves_branched,
    SizeType branch_max,
    memory::BranchingWorkspaceCUDAView branch_ws) {
    constexpr uint32_t kParams       = 5;
    constexpr uint32_t kParamStride  = 2;
    constexpr uint32_t kLeavesStride = (kParams + 2) * kParamStride;

    // Strategy: Block-Cooperative Search
    __shared__ uint32_t smem_offsets[KThreadsPerBlock + 2];
    __shared__ uint32_t base_leaf_idx;

    utils::load_block_cooperative_map_device<KThreadsPerBlock>(
        smem_offsets, base_leaf_idx, branch_ws.leaf_output_offset, n_leaves);

    const uint32_t tid          = threadIdx.x;
    const uint32_t branch_ileaf = (blockIdx.x * blockDim.x) + tid;

    if (branch_ileaf >= n_leaves_branched) {
        return;
    }

    // Phase 3: SMEM Search
    const uint32_t search_len =
        min(KThreadsPerBlock + 1, n_leaves - base_leaf_idx);
    const uint32_t local_leaf_idx =
        utils::binary_search_cartesian(smem_offsets, search_len, branch_ileaf);

    // Resolve actual leaf index
    const uint32_t tree_ileaf        = base_leaf_idx + local_leaf_idx;
    const uint32_t leaf_start_offset = smem_offsets[local_leaf_idx];
    const SizeType flat_base = static_cast<SizeType>(tree_ileaf) * kParams;

    const uint32_t n_d3 = branch_ws.scratch_counts[flat_base + 2];
    const uint32_t n_d2 = branch_ws.scratch_counts[flat_base + 3];
    const uint32_t n_d1 = branch_ws.scratch_counts[flat_base + 4];

    // Inverse Mapping (Div/Mod)
    uint32_t rem     = branch_ileaf - leaf_start_offset;
    const uint32_t e = rem % n_d1;
    rem /= n_d1; // d1
    const uint32_t d = rem % n_d2;
    rem /= n_d2; // d2
    const uint32_t c = rem % n_d3;
    rem /= n_d3;            // d3
    const uint32_t b = rem; // d4 (rem < n_d4 by construction)

    const SizeType bo = static_cast<SizeType>(branch_ileaf) * kLeavesStride;
    const SizeType lo = static_cast<SizeType>(tree_ileaf) * kLeavesStride;

    // Write d5 as single value (count=1, no branching yet)
    leaves_branch[bo + 0] =
        branch_ws.scratch_params[(flat_base + 0) * branch_max];
    leaves_branch[bo + 1] =
        branch_ws.scratch_dparams[flat_base + 0]; // d5_sig_cur
    leaves_branch[bo + 2] =
        branch_ws.scratch_params[((flat_base + 1) * branch_max) + b];
    leaves_branch[bo + 3] = branch_ws.scratch_dparams[flat_base + 1];
    leaves_branch[bo + 4] =
        branch_ws.scratch_params[((flat_base + 2) * branch_max) + c];
    leaves_branch[bo + 5] = branch_ws.scratch_dparams[flat_base + 2];
    leaves_branch[bo + 6] =
        branch_ws.scratch_params[((flat_base + 3) * branch_max) + d];
    leaves_branch[bo + 7] = branch_ws.scratch_dparams[flat_base + 3];
    leaves_branch[bo + 8] =
        branch_ws.scratch_params[((flat_base + 4) * branch_max) + e];
    leaves_branch[bo + 9] = branch_ws.scratch_dparams[flat_base + 4];

// copy d0 + f0 + flag (4 doubles) from parent tree
#pragma unroll
    for (uint32_t k = 0; k < 4; ++k) {
        leaves_branch[bo + 10 + k] = leaves_tree[lo + 10 + k];
    }
    leaves_origins[branch_ileaf] = tree_ileaf;
}

__global__ void
kernel_expand_crackle_holes(const double* __restrict__ leaves_tree,
                            double* __restrict__ leaves_branch,
                            uint32_t* __restrict__ leaves_origins,
                            uint32_t n_leaves_branched,
                            double dt,
                            double nbins,
                            double eta,
                            double propagator_significance,
                            uint32_t capacity,
                            uint32_t* __restrict__ out_count,
                            memory::BranchingWorkspaceCUDAView branch_ws) {
    constexpr uint32_t kParams       = 5;
    constexpr uint32_t kParamStride  = 2;
    constexpr uint32_t kLeavesStride = (kParams + 2) * kParamStride;

    const uint32_t i = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (i >= n_leaves_branched) {
        return;
    }

    const SizeType bo         = static_cast<SizeType>(i) * kLeavesStride;
    double* __restrict__ leaf = leaves_branch + bo;
    const uint32_t origin     = leaves_origins[i];
    const SizeType origin_lo  = static_cast<SizeType>(origin) * kLeavesStride;
    const SizeType fb         = static_cast<SizeType>(origin) * kParams;
    const uint32_t n_d5       = branch_ws.scratch_counts[fb + 0];

    const bool in_hole =
        is_in_hole_device(leaf[2], leaf[3], leaf[4], leaf[5], leaf[6], leaf[7],
                          propagator_significance);

    if (!in_hole || n_d5 == 1) {
        return;
    }
    const double d5_val_parent = leaves_tree[origin_lo + 0];
    const double d5_sig_parent = leaves_tree[origin_lo + 1];
    const double f0            = leaves_tree[origin_lo + 12];
    // Recompute shift_d5 from parent
    const double inv_dt     = 1.0 / dt;
    const double dt5        = dt * dt * dt * dt * dt;
    const double inv_dt5    = inv_dt * inv_dt * inv_dt * inv_dt * inv_dt;
    const double dphi       = eta / nbins;
    const double dfactor    = utils::kCval / f0;
    const double d5_sig_new = dphi * dfactor * 1920.0 * inv_dt5;
    const double shift_d5 =
        (d5_sig_parent - d5_sig_new) * dt5 * nbins / (1920.0 * dfactor);

    if (shift_d5 < (eta * (1.0 - utils::kBranchShiftRelTol))) {
        return;
    }

    // Exact physical span of the newly created child cells
    const double d5_sig_actual = branch_ws.scratch_dparams[fb + 0];
    // Find the absolute minimum boundary of the parent cell
    const double parent_min = d5_val_parent - (d5_sig_parent / 2.0);
    // Place the center of the first child cell exactly half a sub-span inward
    const double first_center = parent_min + (d5_sig_actual / 2.0);

    // Overwrite slot i in-place with first crackle child
    leaf[0]                   = fma(0.0, d5_sig_actual, first_center);
    const uint32_t extra      = n_d5 - 1;
    const uint32_t tail_start = atomicAdd(out_count, extra);

    for (uint32_t a = 1; a < n_d5; ++a) {
        const uint32_t write_idx = tail_start + a - 1;
        if (write_idx >= capacity) {
            // Counted, not written: the host rejects the batch.
            break;
        }
        double* __restrict__ tout =
            leaves_branch + (static_cast<SizeType>(write_idx) * kLeavesStride);
#pragma unroll
        for (uint32_t k = 0; k < kLeavesStride; ++k) {
            tout[k] = leaf[k];
        }
        // Patch d5
        tout[0] = fma(static_cast<double>(a), d5_sig_actual, first_center);
        leaves_origins[write_idx] = origin;
    }
}

__global__ void
kernel_validate_branches_circular(const double* __restrict__ leaves_branch,
                                  uint8_t* __restrict__ validation_mask,
                                  uint32_t n_leaves,
                                  double p_orb_min,
                                  double omega_min_sq,
                                  double x_mass_const,
                                  double validation_significance,
                                  double propagator_significance) {
    constexpr uint32_t kLeavesStride = 14;

    const uint32_t tid = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (tid >= n_leaves) {
        return;
    }

    const SizeType lo     = static_cast<SizeType>(tid) * kLeavesStride;
    const double crackle  = leaves_branch[lo + 0];
    const double dcrackle = leaves_branch[lo + 1];
    const double snap     = leaves_branch[lo + 2];
    const double dsnap    = leaves_branch[lo + 3];
    const double jerk     = leaves_branch[lo + 4];
    const double djerk    = leaves_branch[lo + 5];
    const double accel    = leaves_branch[lo + 6];
    const double daccel   = leaves_branch[lo + 7];

    const double omega_max_sq = pow(2.0 * M_PI / p_orb_min, 2);
    const double k            = validation_significance;

    // Snap / accel pair (mirrors CPU circ_taylor_validate_batch).
    const bool is_sig_snap      = fabs(snap) > (k * dsnap);
    const bool is_sig_accel     = fabs(accel) > (k * daccel);
    const bool is_physical_snap = (-snap * accel) > 0.0;
    const bool snap_unphysical =
        is_sig_snap && is_sig_accel && !is_physical_snap;
    const bool snap_region = is_sig_snap && is_sig_accel && is_physical_snap;
    if (snap_unphysical) {
        validation_mask[tid] = 0U; // kill outright
        return;
    }
    if (omega_min_sq > 0.0 && is_sig_accel) {
        const double snap_hi  = fabs(snap) + (k * dsnap);
        const double accel_lo = fabs(accel) - (k * daccel);
        if (snap_hi < omega_min_sq * accel_lo) {
            validation_mask[tid] = 0U;
            return;
        }
    }
    if (snap_region) {
        const double snap_lo  = fabs(snap) - (k * dsnap);
        const double snap_hi  = fabs(snap) + (k * dsnap);
        const double accel_lo = fabs(accel) - (k * daccel);
        const double accel_hi = fabs(accel) + (k * daccel);
        const bool too_fast   = snap_lo > omega_max_sq * accel_hi;
        const bool too_heavy =
            accel_lo > x_mass_const * pow(snap_hi / accel_lo, 2.0 / 3.0);
        if (too_fast || too_heavy) {
            validation_mask[tid] = 0U;
            return;
        }
    }

    // Crackle / jerk pair: only active in the hole (mirrors CPU
    // circ_taylor_validate_batch).
    const bool in_hole_snap =
        (fabs(snap) > (propagator_significance * dsnap)) &&
        (fabs(accel) > (propagator_significance * daccel)) && is_physical_snap;
    const bool in_hole =
        (!in_hole_snap) && (fabs(jerk) > (propagator_significance * djerk));
    if (in_hole) {
        const bool is_sig_crackle      = fabs(crackle) > (k * dcrackle);
        const bool is_sig_jerk         = fabs(jerk) > (k * djerk);
        const bool is_physical_crackle = (-crackle * jerk) > 0.0;
        if (is_sig_crackle && is_sig_jerk && !is_physical_crackle) {
            validation_mask[tid] = 0U;
            return;
        }
        if (omega_min_sq > 0.0 && is_sig_jerk) {
            const double crackle_hi = fabs(crackle) + (k * dcrackle);
            const double jerk_lo    = fabs(jerk) - (k * djerk);
            if (crackle_hi < omega_min_sq * jerk_lo) {
                validation_mask[tid] = 0U;
                return;
            }
        }
        if (is_sig_crackle && is_sig_jerk && is_physical_crackle) {
            const double crackle_lo = fabs(crackle) - (k * dcrackle);
            const double crackle_hi = fabs(crackle) + (k * dcrackle);
            const double jerk_lo    = fabs(jerk) - (k * djerk);
            const double jerk_hi    = fabs(jerk) + (k * djerk);
            const bool too_fast     = crackle_lo > omega_max_sq * jerk_hi;
            const bool too_heavy =
                jerk_lo > x_mass_const * pow(crackle_hi / jerk_lo, 7.0 / 6.0);
            if (too_fast || too_heavy) {
                validation_mask[tid] = 0U;
                return;
            }
        }
    }
    validation_mask[tid] = 1U;
}

__global__ void
kernel_circ_taylor_resolve_batch(const double* __restrict__ leaves_tree,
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
                                 uint32_t n_leaves,
                                 double propagator_significance) {
    constexpr uint32_t kLeavesStride = 14;

    // Compute locally
    const double dt_add         = coord_add.first - coord_cur.first;
    const double dt_init        = coord_init.first - coord_cur.first;
    const double half_dt2_add   = 0.5 * (dt_add * dt_add);
    const double half_dt2_init  = 0.5 * (dt_init * dt_init);
    const double dt             = dt_add - dt_init;
    const double sixth_dt3_add  = half_dt2_add * dt_add / 3.0;
    const double sixth_dt3_init = half_dt2_init * dt_init / 3.0;
    const double half_dt2       = half_dt2_add - half_dt2_init;
    const double sixth_dt3      = sixth_dt3_add - sixth_dt3_init;
    const double twenty_fourth_dt4 =
        ((sixth_dt3_add * dt_add) - (sixth_dt3_init * dt_init)) / 4.0;
    const double onehundred_twenty_dt5 =
        ((sixth_dt3_add * half_dt2_add) - (sixth_dt3_init * half_dt2_init)) /
        10.0;

    const uint32_t tid = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (tid >= n_leaves) {
        return;
    }
    if (validation_mask[tid] == 0) {
        return;
    }

    const SizeType lo     = static_cast<SizeType>(tid) * kLeavesStride;
    const double c_t_cur  = leaves_tree[lo + 0];
    const double dc_t_cur = leaves_tree[lo + 1];
    const double s_t_cur  = leaves_tree[lo + 2];
    const double ds_t_cur = leaves_tree[lo + 3];
    const double j_t_cur  = leaves_tree[lo + 4];
    const double dj_t_cur = leaves_tree[lo + 5];
    const double a_t_cur  = leaves_tree[lo + 6];
    const double da_t_cur = leaves_tree[lo + 7];
    const double v_t_cur  = leaves_tree[lo + 8];
    const double f0       = leaves_tree[lo + 12];

    double a_new, v_add, delta_d;
    const uint32_t mask_circular = get_circ_taylor_mask_device(
        c_t_cur, dc_t_cur, s_t_cur, ds_t_cur, j_t_cur, dj_t_cur, a_t_cur,
        da_t_cur, propagator_significance);
    if (mask_circular == kMaskTaylor) {
        a_new   = a_t_cur + (j_t_cur * dt_add) + (s_t_cur * half_dt2_add) +
                  (c_t_cur * sixth_dt3_add);
        v_add   = v_t_cur + (a_t_cur * dt_add) + (j_t_cur * half_dt2_add) +
                  (s_t_cur * sixth_dt3_add) +
                  (c_t_cur * sixth_dt3_add * dt_add / 4.0);
        delta_d = (v_t_cur * dt) + (a_t_cur * half_dt2) +
                  (j_t_cur * sixth_dt3) + (s_t_cur * twenty_fourth_dt4) +
                  (c_t_cur * onehundred_twenty_dt5);
    } else {
        const double omega_orb_sq = mask_circular == kMaskSnap
                                        ? -s_t_cur / a_t_cur
                                        : -c_t_cur / j_t_cur;
        const double omega_orb    = std::sqrt(omega_orb_sq);
        // Evolve the phase to the new time t_j = t_i + delta_t
        const double omega_dt_add = omega_orb * dt_add;
        const double cos_odt_add  = std::cos(omega_dt_add);
        const double sin_odt_add  = std::sin(omega_dt_add);
        const double a_t_add =
            (a_t_cur * cos_odt_add) + ((j_t_cur / omega_orb) * sin_odt_add);
        const double j_t_add =
            (j_t_cur * cos_odt_add) - ((a_t_cur * omega_orb) * sin_odt_add);

        const double omega_dt_init = omega_orb * dt_init;
        const double cos_odt_init  = std::cos(omega_dt_init);
        const double sin_odt_init  = std::sin(omega_dt_init);
        const double a_t_init =
            (a_t_cur * cos_odt_init) + ((j_t_cur / omega_orb) * sin_odt_init);
        a_new = a_t_add;
        // The added segment's absolute velocity (see the CPU resolver).
        v_add   = v_t_cur + ((j_t_cur - j_t_add) / omega_orb_sq);
        delta_d = (-a_t_add / omega_orb_sq) - (-a_t_init / omega_orb_sq) +
                  ((v_t_cur + (j_t_cur / omega_orb_sq)) * dt);
    }
    const double f_new     = f0 * (1.0 - (v_add * utils::kInvCval));
    const double delay_rel = delta_d * utils::kInvCval;

    const uint32_t idx_a = utils::get_nearest_idx_analytical_device(
        a_new, param_limits[3].min, param_limits[3].max, n_accel_init);
    const uint32_t idx_f = utils::get_nearest_idx_analytical_device(
        f_new, param_limits[4].min, param_limits[4].max, n_freq_init);
    param_indices[tid] = (idx_a * n_freq_init) + idx_f;
    phase_shift[tid]   = utils::get_phase_idx_device(dt, f0, nbins, delay_rel);
}

__global__ void kernel_circ_taylor_ascend_resolve_batch(
    const double* __restrict__ leaves_tree,
    uint32_t* __restrict__ param_indices,
    float* __restrict__ phase_shift,
    const ParamLimit* __restrict__ param_limits,
    const cuda::std::pair<double, double>* __restrict__ coord_segments,
    cuda::std::pair<double, double> coord_cur,
    uint32_t n_accel_init,
    uint32_t n_freq_init,
    uint32_t nbins,
    uint32_t n_leaves,
    uint32_t n_segments,
    double propagator_significance) {
    constexpr uint32_t kLeavesStride = 14;

    const uint32_t iseg = blockIdx.y;
    if (iseg >= n_segments) {
        return;
    }
    const uint32_t tid = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (tid >= n_leaves) {
        return;
    }

    // Compute locally
    const double dt        = coord_segments[iseg].first - coord_cur.first;
    const double dt2       = dt * dt;
    const double half_dt2  = 0.5 * dt2;
    const double sixth_dt3 = dt2 * dt / 6.0;
    const double twenty_fourth_dt4     = dt2 * dt2 / 24.0;
    const double onehundred_twenty_dt5 = (dt2 * dt2 * dt) / 120.0;

    const SizeType lo   = static_cast<SizeType>(tid) * kLeavesStride;
    const double c_cur  = leaves_tree[lo + 0];
    const double dc_cur = leaves_tree[lo + 1];
    const double s_cur  = leaves_tree[lo + 2];
    const double ds_cur = leaves_tree[lo + 3];
    const double j_cur  = leaves_tree[lo + 4];
    const double dj_cur = leaves_tree[lo + 5];
    const double a_cur  = leaves_tree[lo + 6];
    const double da_cur = leaves_tree[lo + 7];
    const double v_cur  = leaves_tree[lo + 8];
    const double d_cur  = leaves_tree[lo + 10];
    const double f0     = leaves_tree[lo + 12];

    double a_new, v_new, d_new;
    const uint32_t mask_circular =
        get_circ_taylor_mask_device(c_cur, dc_cur, s_cur, ds_cur, j_cur, dj_cur,
                                    a_cur, da_cur, propagator_significance);
    if (mask_circular == kMaskTaylor) {
        a_new = a_cur + (j_cur * dt) + (s_cur * half_dt2) + (c_cur * sixth_dt3);
        v_new = v_cur + (a_cur * dt) + (j_cur * half_dt2) +
                (s_cur * sixth_dt3) + (c_cur * twenty_fourth_dt4);
        d_new = d_cur + (v_cur * dt) + (a_cur * half_dt2) +
                (j_cur * sixth_dt3) + (s_cur * twenty_fourth_dt4) +
                (c_cur * onehundred_twenty_dt5);
    } else {
        const double omega_orb_sq =
            mask_circular == kMaskSnap ? -s_cur / a_cur : -c_cur / j_cur;
        const double omega_orb = std::sqrt(omega_orb_sq);
        // Evolve the phase to the new time t_j = t_i + delta_t
        const double omega_dt = omega_orb * dt;
        const double cos_odt  = std::cos(omega_dt);
        const double sin_odt  = std::sin(omega_dt);
        a_new = (a_cur * cos_odt) + ((j_cur / omega_orb) * sin_odt);
        const double j_new =
            (j_cur * cos_odt) - ((a_cur * omega_orb) * sin_odt);
        const double v_circ_cur = -j_cur / omega_orb_sq;
        const double v_circ_new = -j_new / omega_orb_sq;
        const double d_circ_new = -a_new / omega_orb_sq;
        const double d_circ_cur = -a_cur / omega_orb_sq;
        v_new                   = v_circ_new + (v_cur - v_circ_cur);
        d_new = d_circ_new + (d_cur - d_circ_cur) + ((v_cur - v_circ_cur) * dt);
    }
    const double f_new     = f0 * (1.0 - (v_new * utils::kInvCval));
    const double delay_rel = d_new * utils::kInvCval;

    const uint32_t idx_a = utils::get_nearest_idx_analytical_device(
        a_new, param_limits[3].min, param_limits[3].max, n_accel_init);
    const uint32_t idx_f = utils::get_nearest_idx_analytical_device(
        f_new, param_limits[4].min, param_limits[4].max, n_freq_init);

    const SizeType out_idx = (static_cast<SizeType>(iseg) * n_leaves) + tid;
    param_indices[out_idx] = (idx_a * n_freq_init) + idx_f;
    phase_shift[out_idx] =
        utils::get_phase_idx_device(dt, f0, nbins, delay_rel);
}

template <bool UseConservativeTile>
__global__ void kernel_circ_taylor_transform_batch(
    double* __restrict__ leaves_tree,
    const uint8_t* __restrict__ validation_mask,
    uint32_t n_leaves,
    cuda::std::pair<double, double> coord_next,
    cuda::std::pair<double, double> coord_cur,
    double propagator_significance,
    unsigned long long* __restrict__ basis_counts) {
    constexpr uint32_t kLeavesStride = 14;

    const uint32_t tid = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (tid >= n_leaves) {
        return;
    }
    if (validation_mask != nullptr && validation_mask[tid] == 0) {
        return;
    }

    const double dt                    = coord_next.first - coord_cur.first;
    const double dt2                   = dt * dt;
    const double half_dt2              = 0.5 * dt2;
    const double sixth_dt3             = dt2 * dt / 6.0;
    const double twenty_fourth_dt4     = dt2 * dt2 / 24.0;
    const double onehundred_twenty_dt5 = (dt2 * dt2 * dt) / 120.0;

    const SizeType lo     = static_cast<SizeType>(tid) * kLeavesStride;
    const double d5_val_i = leaves_tree[lo + 0];
    const double d5_err_i = leaves_tree[lo + 1];
    const double d4_val_i = leaves_tree[lo + 2];
    const double d4_err_i = leaves_tree[lo + 3];
    const double d3_val_i = leaves_tree[lo + 4];
    const double d3_err_i = leaves_tree[lo + 5];
    const double d2_val_i = leaves_tree[lo + 6];
    const double d2_err_i = leaves_tree[lo + 7];
    const double d1_val_i = leaves_tree[lo + 8];
    const double d1_err_i = leaves_tree[lo + 9];
    const double d0_val_i = leaves_tree[lo + 10];
    const double d0_err_i = leaves_tree[lo + 11];

    const uint32_t mask_circular = get_circ_taylor_mask_device(
        d5_val_i, d5_err_i, d4_val_i, d4_err_i, d3_val_i, d3_err_i, d2_val_i,
        d2_err_i, propagator_significance);
    // Record the basis this stage propagates the leaf in (its basis slot).
    leaves_tree[lo + 13] = static_cast<double>(mask_circular);
    if (basis_counts != nullptr) {
        // Count the leaves propagated as orbits: one atomic per warp group.
        const unsigned int active = __activemask();
        const unsigned int n_snap =
            __popc(__ballot_sync(active, mask_circular == kMaskSnap));
        const unsigned int n_crackle =
            __popc(__ballot_sync(active, mask_circular == kMaskCrackle));
        if ((threadIdx.x % 32U) ==
            static_cast<unsigned int>(__ffs(static_cast<int>(active)) - 1)) {
            if (n_snap != 0U) {
                atomicAdd(&basis_counts[0],
                          static_cast<unsigned long long>(n_snap));
            }
            if (n_crackle != 0U) {
                atomicAdd(&basis_counts[1],
                          static_cast<unsigned long long>(n_crackle));
            }
        }
    }

    if (mask_circular == kMaskTaylor) {
        leaves_tree[lo + 0] = d5_val_i;
        leaves_tree[lo + 2] = d4_val_i + (d5_val_i * dt);
        leaves_tree[lo + 4] =
            d3_val_i + (d4_val_i * dt) + (d5_val_i * half_dt2);
        leaves_tree[lo + 6]  = d2_val_i + (d3_val_i * dt) +
                               (d4_val_i * half_dt2) + (d5_val_i * sixth_dt3);
        leaves_tree[lo + 8]  = d1_val_i + (d2_val_i * dt) +
                               (d3_val_i * half_dt2) + (d4_val_i * sixth_dt3) +
                               (d5_val_i * twenty_fourth_dt4);
        leaves_tree[lo + 10] = d0_val_i + (d1_val_i * dt) +
                               (d2_val_i * half_dt2) + (d3_val_i * sixth_dt3) +
                               (d4_val_i * twenty_fourth_dt4) +
                               (d5_val_i * onehundred_twenty_dt5);
    } else {
        const double omega_orb_sq = mask_circular == kMaskSnap
                                        ? -d4_val_i / d2_val_i
                                        : -d5_val_i / d3_val_i;
        const double omega_orb    = std::sqrt(omega_orb_sq);
        const double omega_dt     = omega_orb * dt;
        const double cos_odt      = std::cos(omega_dt);
        const double sin_odt      = std::sin(omega_dt);
        // Pin-down {s, j, a}
        const double d2_j =
            (d2_val_i * cos_odt) + (d3_val_i * sin_odt / omega_orb);
        const double d3_j =
            (d3_val_i * cos_odt) - (d2_val_i * sin_odt * omega_orb);
        const double d4_j = -omega_orb_sq * d2_j;
        const double d5_j = -omega_orb_sq * d3_j;
        // Integrate to get {v, d}
        const double v_circ_i = -d3_val_i / omega_orb_sq;
        const double v_circ_j = -d3_j / omega_orb_sq;
        const double d1_diff  = d1_val_i - v_circ_i;
        const double d1_j     = v_circ_j + d1_diff;
        const double d_circ_j = -d2_j / omega_orb_sq;
        const double d_circ_i = -d2_val_i / omega_orb_sq;
        const double d0_j   = d_circ_j + (d0_val_i - d_circ_i) + (d1_diff * dt);
        leaves_tree[lo + 0] = d5_j;
        leaves_tree[lo + 2] = d4_j;
        leaves_tree[lo + 4] = d3_j;
        leaves_tree[lo + 6] = d2_j;
        leaves_tree[lo + 8] = d1_j;
        leaves_tree[lo + 10] = d0_j;
    }

    // Process error leaves
    double d5_err_j, d4_err_j, d3_err_j, d2_err_j, d1_err_j;
    if constexpr (UseConservativeTile) {
        d5_err_j = d5_err_i;
        d4_err_j =
            std::sqrt((d4_err_i * d4_err_i) + (d5_err_i * d5_err_i * dt2));
        d3_err_j =
            std::sqrt((d3_err_i * d3_err_i) + (d4_err_i * d4_err_i * dt2) +
                      (d5_err_i * d5_err_i * half_dt2 * half_dt2));
        d2_err_j =
            std::sqrt((d2_err_i * d2_err_i) + (d3_err_i * d3_err_i * dt2) +
                      (d4_err_i * d4_err_i * half_dt2 * half_dt2) +
                      (d5_err_i * d5_err_i * sixth_dt3 * sixth_dt3));
        d1_err_j = std::sqrt(
            (d1_err_i * d1_err_i) + (d2_err_i * d2_err_i * dt2) +
            (d3_err_i * d3_err_i * half_dt2 * half_dt2) +
            (d4_err_i * d4_err_i * sixth_dt3 * sixth_dt3) +
            (d5_err_i * d5_err_i * twenty_fourth_dt4 * twenty_fourth_dt4));
    } else {
        d5_err_j = d5_err_i;
        d4_err_j = d4_err_i;
        d3_err_j = d3_err_i;
        d2_err_j = d2_err_i;
        d1_err_j = d1_err_i;
    }
    leaves_tree[lo + 1]  = d5_err_j;
    leaves_tree[lo + 3]  = d4_err_j;
    leaves_tree[lo + 5]  = d3_err_j;
    leaves_tree[lo + 7]  = d2_err_j;
    leaves_tree[lo + 9]  = d1_err_j;
    leaves_tree[lo + 11] = d0_err_i;
}

} // namespace

SizeType
circ_taylor_branch_batch_cuda(cuda::std::span<const double> leaves_tree,
                              cuda::std::span<double> leaves_branch,
                              cuda::std::span<uint32_t> leaves_origins,
                              cuda::std::span<uint8_t> validation_mask,
                              std::pair<double, double> coord_cur,
                              SizeType nbins,
                              double eta,
                              SizeType branch_max,
                              SizeType n_leaves,
                              double propagator_significance,
                              memory::BranchingWorkspaceCUDAView branch_ws,
                              memory::CUBScratchArena& scratch_ws,
                              cudaStream_t stream) {
    constexpr SizeType kLeavesStride = 14;
    if (n_leaves == 0) {
        return 0;
    }

    // Pack [n_leaves_branched, branch_flags] into the 8-byte d_minmax_out
    // scratch slot (unused during branch) for a single 8-byte D2H copy.
    auto* const d_branch_out =
        reinterpret_cast<uint32_t*>(scratch_ws.d_minmax_out);
    cuda_utils::check_cuda_call(
        cudaMemsetAsync(d_branch_out + 1, 0, sizeof(uint32_t), stream),
        "cudaMemsetAsync failed");

    // ---- Kernel 1: analyze + branch enumeration ----
    constexpr SizeType kThreadsPerBlock = 256;
    const auto blocks_per_grid =
        (n_leaves + kThreadsPerBlock - 1) / kThreadsPerBlock;
    const dim3 block_dim(kThreadsPerBlock);
    const dim3 grid_dim(blocks_per_grid);
    cuda_utils::check_kernel_launch_params(grid_dim, block_dim);

    kernel_analyze_and_branch_circular<<<grid_dim, block_dim, 0, stream>>>(
        leaves_tree.data(), n_leaves, coord_cur.second,
        static_cast<double>(nbins), eta, branch_max, branch_ws,
        d_branch_out + 1);
    cuda_utils::check_last_cuda_error("Kernel 1 launch failed");

    // compute output size and offsets (leaf_output_offset)
    const utils::BranchOffsetOutIter offset_out{
        branch_ws.leaf_output_offset, branch_ws.leaf_branch_count, d_branch_out,
        0U, static_cast<uint32_t>(n_leaves - 1)};
    cuda_utils::check_cuda_call(
        cub::DeviceScan::ExclusiveSum(
            scratch_ws.cub_temp_storage, scratch_ws.cub_temp_bytes,
            branch_ws.leaf_branch_count, offset_out, n_leaves, stream),
        "cub::DeviceScan::ExclusiveSum failed");
    cuda_utils::check_cuda_call(
        cudaMemcpyAsync(scratch_ws.h_scalars, d_branch_out,
                        2 * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
        "cudaMemcpyAsync failed");
    // Unavoidable sync
    cuda_utils::check_cuda_call(cudaStreamSynchronize(stream),
                                "cudaStreamSynchronize branch kernel failed");
    const SizeType n_leaves_branched = scratch_ws.h_scalars[0];
    const uint32_t branch_flags      = scratch_ws.h_scalars[1];
    // Nothing below writes a child past the workspace: reject the batch here.
    // The hole expansion appends past n_leaves_branched; its kernel stops at
    // capacity and the count it returns is checked below.
    const SizeType capacity = utils::branch_capacity(
        leaves_branch, leaves_origins, validation_mask, kLeavesStride);
    utils::check_branch_fits(branch_flags, n_leaves_branched, capacity,
                             branch_max);
    const bool has_crackle = (branch_flags & utils::kBranchFlagCrackle) != 0U;
    if (n_leaves_branched == 0) {
        return n_leaves_branched;
    }

    if (n_leaves_branched == n_leaves && !has_crackle) {
        // FAST PATH: no branching. Copy, identity origins, all valid.
        const dim3 grid_copy(
            (std::max<SizeType>(n_leaves * kLeavesStride / 4, n_leaves) +
             kThreadsPerBlock - 1) /
            kThreadsPerBlock);
        cuda_utils::check_kernel_launch_params(grid_copy, block_dim);
        utils::kernel_copy_unbranched<double>
            <<<grid_copy, block_dim, 0, stream>>>(
                leaves_tree.data(), leaves_branch.data(), leaves_origins.data(),
                validation_mask.data(), static_cast<uint32_t>(n_leaves),
                static_cast<uint32_t>(kLeavesStride));
        cuda_utils::check_last_cuda_error("kernel_copy_unbranched failed");
        return n_leaves_branched;
    }

    // ---- Kernel 2: materialize ----
    const auto blocks_per_grid_out =
        (n_leaves_branched + kThreadsPerBlock - 1) / kThreadsPerBlock;
    const dim3 grid_dim_out(blocks_per_grid_out);
    cuda_utils::check_kernel_launch_params(grid_dim_out, block_dim);
    kernel_materialize_branches_circular<kThreadsPerBlock>
        <<<grid_dim_out, block_dim, 0, stream>>>(
            leaves_tree.data(), leaves_branch.data(), leaves_origins.data(),
            n_leaves, n_leaves_branched, branch_max, branch_ws);
    cuda_utils::check_last_cuda_error("Kernel 2 launch failed");

    // ---- Kernel 3: expand crackle holes ----
    if (!has_crackle) {
        // Set validation mask for produced outputs
        cuda_utils::check_cuda_call(
            cudaMemsetAsync(validation_mask.data(), 1,
                            n_leaves_branched * sizeof(uint8_t), stream),
            "cudaMemsetAsync failed");
        return n_leaves_branched;
    }
    // Init out_count = n_leaves_branched
    uint32_t* const final_count_h =
        scratch_ws.h_scalars + memory::CUBScratchArena::kReduceOut;
    *final_count_h = static_cast<uint32_t>(n_leaves_branched);
    cuda_utils::check_cuda_call(cudaMemcpyAsync(scratch_ws.d_reduce_out,
                                                final_count_h, sizeof(uint32_t),
                                                cudaMemcpyHostToDevice, stream),
                                "cudaMemcpyAsync failed");

    const SizeType blocks_per_grid_3 =
        (n_leaves_branched + kThreadsPerBlock - 1) / kThreadsPerBlock;
    const dim3 grid_dim_3(blocks_per_grid_3);
    cuda_utils::check_kernel_launch_params(grid_dim_3, block_dim);
    kernel_expand_crackle_holes<<<grid_dim_3, block_dim, 0, stream>>>(
        leaves_tree.data(), leaves_branch.data(), leaves_origins.data(),
        n_leaves_branched, coord_cur.second, static_cast<double>(nbins), eta,
        propagator_significance, static_cast<uint32_t>(capacity),
        scratch_ws.d_reduce_out, branch_ws);
    cuda_utils::check_last_cuda_error("Kernel 3 launch failed");

    // Sync + read back final count
    cuda_utils::check_cuda_call(
        cudaMemcpyAsync(final_count_h, scratch_ws.d_reduce_out,
                        sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
        "cudaMemcpyAsync failed");

    // Unavoidable sync
    cuda_utils::check_cuda_call(cudaStreamSynchronize(stream),
                                "cudaStreamSynchronize kernel 3 failed");
    const uint32_t final_count = *final_count_h;
    // Children past capacity were counted but not written.
    utils::check_branch_fits(0U, final_count, capacity, branch_max);

    // Set validation mask for produced outputs
    cuda_utils::check_cuda_call(cudaMemsetAsync(validation_mask.data(), 1,
                                                final_count * sizeof(uint8_t),
                                                stream),
                                "cudaMemsetAsync failed");
    return final_count;
}

void circ_taylor_validate_async_cuda(
    cuda::std::span<const double> leaves_branch,
    cuda::std::span<uint8_t> validation_mask,
    SizeType n_leaves,
    double p_orb_min,
    double omega_min_sq,
    double x_mass_const,
    double validation_significance,
    cudaStream_t stream,
    double propagator_significance) {
    if (n_leaves == 0) {
        return;
    }
    constexpr SizeType kThreadsPerBlock = 256;
    const auto blocks_per_grid =
        (n_leaves + kThreadsPerBlock - 1) / kThreadsPerBlock;
    const dim3 block_dim(kThreadsPerBlock);
    const dim3 grid_dim(blocks_per_grid);
    cuda_utils::check_kernel_launch_params(grid_dim, block_dim);
    kernel_validate_branches_circular<<<grid_dim, block_dim, 0, stream>>>(
        leaves_branch.data(), validation_mask.data(), n_leaves, p_orb_min,
        omega_min_sq, x_mass_const, validation_significance,
        propagator_significance);
    cuda_utils::check_last_cuda_error(
        "kernel_validate_branches_circular launch failed");
}

SizeType
circ_taylor_validate_batch_cuda(cuda::std::span<const double> leaves_branch,
                                cuda::std::span<uint8_t> validation_mask,
                                SizeType n_leaves,
                                double p_orb_min,
                                double omega_min_sq,
                                double x_mass_const,
                                double validation_significance,
                                memory::CUBScratchArena& scratch_ws,
                                cudaStream_t stream,
                                double propagator_significance) {
    circ_taylor_validate_async_cuda(
        leaves_branch, validation_mask, n_leaves, p_orb_min, omega_min_sq,
        x_mass_const, validation_significance, stream, propagator_significance);
    if (n_leaves == 0) {
        return 0;
    }

    // Count number of passing profiles
    auto transform_it = thrust::make_transform_iterator(
        validation_mask.data(), cub_helpers::Uint8ToUint32{});

    cuda_utils::check_cuda_call(
        cub::DeviceReduce::Sum(scratch_ws.cub_temp_storage,
                               scratch_ws.cub_temp_bytes, transform_it,
                               scratch_ws.d_reduce_out, n_leaves, stream),
        "cub::DeviceReduce::Sum failed");

    // Copy result back
    uint32_t* const n_leaves_passing =
        scratch_ws.h_scalars + memory::CUBScratchArena::kReduceOut;
    cuda_utils::check_cuda_call(
        cudaMemcpyAsync(n_leaves_passing, scratch_ws.d_reduce_out,
                        sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
        "cudaMemcpyAsync failed");

    // The host needs the count to size the next step.
    cuda_utils::check_cuda_call(cudaStreamSynchronize(stream),
                                "stream sync failed");
    return *n_leaves_passing;
}

void circ_taylor_resolve_batch_cuda(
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
    double propagator_significance,
    cudaStream_t stream) {
    if (n_leaves == 0) {
        return;
    }
    constexpr SizeType kThreadsPerBlock = 256;
    const auto blocks_per_grid =
        (n_leaves + kThreadsPerBlock - 1) / kThreadsPerBlock;
    const dim3 block_dim(kThreadsPerBlock);
    const dim3 grid_dim(blocks_per_grid);
    cuda_utils::check_kernel_launch_params(grid_dim, block_dim);

    kernel_circ_taylor_resolve_batch<<<grid_dim, block_dim, 0, stream>>>(
        leaves_branch.data(), validation_mask.data(), param_indices.data(),
        phase_shift.data(), param_limits.data(), coord_add, coord_cur,
        coord_init, n_accel_init, n_freq_init, nbins, n_leaves,
        propagator_significance);
    cuda_utils::check_last_cuda_error(
        "Circular Taylor resolve kernel launch failed");
    // No need to sync, the next kernel will do it
}

void circ_taylor_ascend_resolve_batch_cuda(
    cuda::std::span<const double> leaves_tree,
    cuda::std::span<uint32_t> param_indices,
    cuda::std::span<float> phase_shift,
    cuda::std::span<const ParamLimit> param_limits,
    cuda::std::span<const cuda::std::pair<double, double>> coord_segments,
    std::pair<double, double> coord_cur,
    SizeType n_accel_init,
    SizeType n_freq_init,
    SizeType nbins,
    SizeType n_leaves,
    SizeType n_segments,
    double propagator_significance,
    cudaStream_t stream) {
    if (n_leaves == 0) {
        return;
    }
    constexpr SizeType kThreadsPerBlock = 256;
    const auto blocks_per_grid =
        (n_leaves + kThreadsPerBlock - 1) / kThreadsPerBlock;
    const dim3 block_dim(kThreadsPerBlock);
    const dim3 grid_dim(static_cast<uint32_t>(blocks_per_grid),
                        static_cast<uint32_t>(n_segments));
    cuda_utils::check_kernel_launch_params(grid_dim, block_dim);

    kernel_circ_taylor_ascend_resolve_batch<<<grid_dim, block_dim, 0, stream>>>(
        leaves_tree.data(), param_indices.data(), phase_shift.data(),
        param_limits.data(), coord_segments.data(), coord_cur, n_accel_init,
        n_freq_init, nbins, n_leaves, n_segments, propagator_significance);
    cuda_utils::check_last_cuda_error(
        "Circular Taylor ascend resolve kernel launch failed");
    // No need to sync, the next kernel will do it
}

void circ_taylor_transform_batch_cuda(
    cuda::std::span<double> leaves_tree,
    cuda::std::span<const uint8_t> validation_mask,
    std::pair<double, double> coord_next,
    std::pair<double, double> coord_cur,
    SizeType n_leaves,
    bool use_conservative_tile,
    double propagator_significance,
    cudaStream_t stream,
    unsigned long long* basis_counts) {
    constexpr SizeType kThreadsPerBlock = 256;
    const SizeType blocks_per_grid =
        (n_leaves + kThreadsPerBlock - 1) / kThreadsPerBlock;
    const dim3 block_dim(kThreadsPerBlock);
    const dim3 grid_dim(blocks_per_grid);
    cuda_utils::check_kernel_launch_params(grid_dim, block_dim);

    if (use_conservative_tile) {
        kernel_circ_taylor_transform_batch<true>
            <<<grid_dim, block_dim, 0, stream>>>(
                leaves_tree.data(), validation_mask.data(), n_leaves,
                coord_next, coord_cur, propagator_significance, basis_counts);
    } else {
        kernel_circ_taylor_transform_batch<false>
            <<<grid_dim, block_dim, 0, stream>>>(
                leaves_tree.data(), validation_mask.data(), n_leaves,
                coord_next, coord_cur, propagator_significance, basis_counts);
    }
    cuda_utils::check_last_cuda_error(
        "Circular Taylor transform kernel launch failed");
    // No need to sync, the next kernel will do it
}

} // namespace loki::core
