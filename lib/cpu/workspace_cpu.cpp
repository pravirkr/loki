#include <algorithm>

#include "loki/common/plans.hpp"
#include "loki/common/types.hpp"

#include "lib/detail/error_check.hpp"
#include "lib/detail/utils.hpp"
#include "lib/utils/workspace_impl.hpp"

namespace loki::memory {

// --- FFAWorkspaceCPU implementation ---
template <SupportedFoldType FoldType>
FFAWorkspaceCPU<FoldType>::FFAWorkspaceCPU(
    const plans::FFAPlan<FoldType>& ffa_plan) {
    const auto buffer_size  = ffa_plan.get_buffer_size();
    const auto coord_size   = ffa_plan.get_coord_size();
    const bool is_freq_only = ffa_plan.get_n_params() == 1;
    fold_internal.resize(buffer_size);
    if (is_freq_only) {
        coords_freq.resize(coord_size);
    } else {
        coords.resize(coord_size);
    }
}

template <SupportedFoldType FoldType>
FFAWorkspaceCPU<FoldType>::FFAWorkspaceCPU(SizeType buffer_size,
                                           SizeType coord_size,
                                           SizeType n_params) {
    const bool is_freq_only = n_params == 1;
    fold_internal.resize(buffer_size);
    if (is_freq_only) {
        coords_freq.resize(coord_size);
    } else {
        coords.resize(coord_size);
    }
}

template <SupportedFoldType FoldType>
void FFAWorkspaceCPU<FoldType>::validate(
    const plans::FFAPlan<FoldType>& ffa_plan) const {
    validate_coords(ffa_plan);
    validate_buffer(ffa_plan.get_buffer_size());
}

template <SupportedFoldType FoldType>
void FFAWorkspaceCPU<FoldType>::validate_buffer(SizeType buffer_size) const {
    error_check::check_greater_equal(
        fold_internal.size(), buffer_size,
        "FFAWorkspaceCPU: fold_internal buffer too small");
}

template <SupportedFoldType FoldType>
void FFAWorkspaceCPU<FoldType>::ensure_phase_steps(SizeType bytes) {
    if (phase_steps.size() < bytes) {
        phase_steps.resize(bytes);
    }
}

template <SupportedFoldType FoldType>
void FFAWorkspaceCPU<FoldType>::validate_coords(
    const plans::FFAPlan<FoldType>& ffa_plan) const {
    validate_coords(ffa_plan, ffa_plan.get_coord_size());
}

template <SupportedFoldType FoldType>
void FFAWorkspaceCPU<FoldType>::validate_coords(
    const plans::FFAPlan<FoldType>& ffa_plan, SizeType coord_size) const {
    const bool is_freq_only = ffa_plan.get_n_params() == 1;
    if (is_freq_only) {
        error_check::check_greater_equal(
            coords_freq.size(), coord_size,
            "FFAWorkspaceCPU: coordinates not allocated for enough levels");
    } else {
        error_check::check_greater_equal(
            coords.size(), coord_size,
            "FFAWorkspaceCPU: coordinates not allocated for enough levels");
    }
}

// --- BranchingWorkspace implementation ---
BranchingWorkspace::BranchingWorkspace(SizeType batch_size,
                                       SizeType branch_max,
                                       SizeType n_params)
    : scratch_params(batch_size * n_params * branch_max),
      scratch_dparams(batch_size * n_params),
      scratch_counts(batch_size * n_params),
      scratch_shifts(batch_size * n_params) {}

[[nodiscard]] float BranchingWorkspace::get_memory_usage_gib() const noexcept {
    const auto total_memory = (scratch_params.size() * sizeof(double)) +
                              (scratch_dparams.size() * sizeof(double)) +
                              (scratch_counts.size() * sizeof(SizeType)) +
                              (scratch_shifts.size() * sizeof(double));
    return static_cast<float>(total_memory) /
           static_cast<float>(utils::kBytesPerGB);
}

void BranchingWorkspace::validate(SizeType batch_size,
                                  SizeType branch_max,
                                  SizeType nparams) const {
    error_check::check_greater_equal(
        scratch_params.size(), batch_size * nparams * branch_max,
        "BranchingWorkspace: scratch_params size is too small");
    error_check::check_greater_equal(
        scratch_dparams.size(), batch_size * nparams,
        "BranchingWorkspace: scratch_dparams size is too small");
    error_check::check_greater_equal(
        scratch_counts.size(), batch_size * nparams,
        "BranchingWorkspace: scratch_counts size is too small");
    error_check::check_greater_equal(
        scratch_shifts.size(), batch_size * nparams,
        "BranchingWorkspace: scratch_shifts size is too small");
}

// --- PruneWorkspace implementation ---
template <SupportedFoldType FoldType>
PruneWorkspace<FoldType>::PruneWorkspace(SizeType batch_size,
                                         SizeType branch_max,
                                         SizeType nparams,
                                         SizeType nbins,
                                         SizeType nsegments)
    : batch_size(batch_size),
      branch_max(branch_max),
      nparams(nparams),
      nbins(nbins),
      nsegments(nsegments),
      max_branched_leaves(batch_size * branch_max),
      max_branched_param_idx(
          std::max(max_branched_leaves, nsegments * batch_size)),
      leaves_stride((nparams + 2) * kLeavesParamStride),
      folds_stride(2 * nbins),
      branched_leaves(max_branched_leaves * leaves_stride),
      branched_folds(max_branched_leaves * folds_stride),
      branched_scores(max_branched_leaves),
      branched_indices(max_branched_leaves),
      branched_param_idx(max_branched_param_idx),
      branched_phase_shift(max_branched_param_idx),
      branched_parent_scores(max_branched_leaves) {}

template <SupportedFoldType FoldType>
float PruneWorkspace<FoldType>::get_memory_usage_gib() const noexcept {
    const auto total_memory = (branched_leaves.size() * sizeof(double)) +
                              (branched_folds.size() * sizeof(FoldType)) +
                              (branched_scores.size() * sizeof(float)) +
                              (branched_indices.size() * sizeof(SizeType)) +
                              (branched_param_idx.size() * sizeof(SizeType)) +
                              (branched_phase_shift.size() * sizeof(float)) +
                              (branched_parent_scores.size() * sizeof(float));
    return static_cast<float>(total_memory) /
           static_cast<float>(utils::kBytesPerGB);
}

template <SupportedFoldType FoldType>
void PruneWorkspace<FoldType>::validate(SizeType batch_size,
                                        SizeType branch_max,
                                        SizeType nsegments) const {
    const auto max_branched_param_idx =
        std::max(batch_size * branch_max, nsegments * batch_size);
    error_check::check_greater_equal(
        branched_leaves.size(), batch_size * branch_max * leaves_stride,
        "PruneWorkspace: branched_leaves size is too small");
    error_check::check_greater_equal(
        branched_folds.size(), batch_size * branch_max * folds_stride,
        "PruneWorkspace: branched_folds size is too small");
    error_check::check_greater_equal(
        branched_scores.size(), batch_size * branch_max,
        "PruneWorkspace: branched_scores size is too small");
    error_check::check_greater_equal(
        branched_indices.size(), batch_size * branch_max,
        "PruneWorkspace: branched_indices size is too small");
    error_check::check_greater_equal(
        branched_param_idx.size(), max_branched_param_idx,
        "PruneWorkspace: branched_param_idx size is too small");
    error_check::check_greater_equal(
        branched_phase_shift.size(), max_branched_param_idx,
        "PruneWorkspace: branched_phase_shift size is too small");
    error_check::check_greater_equal(
        branched_parent_scores.size(), batch_size * branch_max,
        "PruneWorkspace: branched_parent_scores size is too small");
}

// --- EPWorkspaceCPU implementation ---
template <SupportedFoldType FoldType>
EPWorkspaceCPU<FoldType>::EPWorkspaceCPU(SizeType batch_size,
                                         SizeType branch_max,
                                         SizeType max_sugg,
                                         SizeType ncoords_ffa,
                                         SizeType nparams,
                                         SizeType nbins,
                                         SizeType nsegments,
                                         std::span<FoldType> shared_folds)
    : world_tree(
          max_sugg, nparams, nbins, batch_size * branch_max, shared_folds),
      prune(batch_size, branch_max, nparams, nbins, nsegments),
      branch(batch_size, branch_max, nparams) {
    seed_leaves.resize(ncoords_ffa * world_tree.get_leaves_stride());
    seed_scores.resize(ncoords_ffa);
    seed_keep_indices.resize(ncoords_ffa);
}

template <SupportedFoldType FoldType>
float EPWorkspaceCPU<FoldType>::get_seed_memory_usage_gib() const noexcept {
    const auto bytes = (seed_leaves.size() * sizeof(double)) +
                       (seed_scores.size() * sizeof(float)) +
                       (seed_keep_indices.size() * sizeof(SizeType));
    return static_cast<float>(bytes) / static_cast<float>(utils::kBytesPerGB);
}

template <SupportedFoldType FoldType>
float EPWorkspaceCPU<FoldType>::get_memory_usage_gib() const noexcept {
    return world_tree.get_memory_usage_gib() + prune.get_memory_usage_gib() +
           branch.get_memory_usage_gib() + get_seed_memory_usage_gib();
}

template <SupportedFoldType FoldType>
void EPWorkspaceCPU<FoldType>::validate(SizeType batch_size,
                                        SizeType branch_max,
                                        SizeType max_sugg,
                                        SizeType ncoords_ffa,
                                        SizeType nparams,
                                        SizeType nbins,
                                        SizeType nsegments) const {
    const auto leaves_stride = (nparams + 2) * 2;
    error_check::check_greater_equal(
        seed_scores.size(), ncoords_ffa,
        "EPWorkspaceCPU: seed_scores size is too small");
    error_check::check_greater_equal(
        seed_leaves.size(), ncoords_ffa * leaves_stride,
        "EPWorkspaceCPU: seed_leaves size is too small");
    error_check::check_greater_equal(
        seed_keep_indices.size(), ncoords_ffa,
        "EPWorkspaceCPU: seed_keep_indices size is too small");
    world_tree.validate(max_sugg, nparams, nbins, batch_size * branch_max);
    prune.validate(batch_size, branch_max, nsegments);
    branch.validate(batch_size, branch_max, nparams);
}

// --- Explicit template instantiations ---
template struct FFAWorkspaceCPU<float>;
template struct FFAWorkspaceCPU<ComplexType>;
template struct PruneWorkspace<float>;
template struct PruneWorkspace<ComplexType>;
template struct EPWorkspaceCPU<float>;
template struct EPWorkspaceCPU<ComplexType>;

} // namespace loki::memory
