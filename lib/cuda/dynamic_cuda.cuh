#pragma once

/**
 * @file dynamic_cuda.cuh
 * @brief Device implementations declared alongside core/dynamic.hpp (CUDA
 * only).
 */

#include <memory>

#include <cuda/std/span>
#include <cuda_runtime.h>
#include <thrust/device_vector.h>

#include "lib/core/dynamic.hpp"
#include "lib/cuda/ffa_mixed_fft.cuh"
#include "lib/cuda/fft_cuda.cuh"
#include "lib/cuda/types_cuda.cuh"
#include "lib/cuda/workspace_cuda.cuh"
#include "lib/detection/kadane_score.hpp"

namespace loki::core {

/// Where shift_add_score writes the passing leaves of a batch straight into
/// the world tree's write region (see WorldTreeCUDA::get_direct_write):
/// rows of @p leaves_batch, merged folds and scores, in leaf order.
template <SupportedFoldTypeCUDA FoldTypeCUDA> struct EPDirectWriteCUDA {
    cuda::std::span<const double> leaves_batch;
    SizeType leaves_stride{0};
    double* leaves{nullptr};
    FoldTypeCUDA* folds{nullptr};
    float* scores{nullptr};
    SizeType write_head{0};
};

/**
 * @brief The operations of one pruning run in one parameter basis. The folds
 * and the scores are the same for every basis; the classes below give the
 * parts that depend on it.
 */
template <SupportedFoldTypeCUDA FoldTypeCUDA> class PruneDPFunctsCUDA {
public:
    PruneDPFunctsCUDA(std::span<const SizeType> param_grid_count_init,
                      std::span<const double> dparams_init,
                      search::PulsarSearchConfig cfg,
                      SizeType batch_size,
                      SizeType branch_max,
                      cudaStream_t stream);
    virtual ~PruneDPFunctsCUDA() = default;

    PruneDPFunctsCUDA(const PruneDPFunctsCUDA&)                = delete;
    PruneDPFunctsCUDA& operator=(const PruneDPFunctsCUDA&)     = delete;
    PruneDPFunctsCUDA(PruneDPFunctsCUDA&&) noexcept            = delete;
    PruneDPFunctsCUDA& operator=(PruneDPFunctsCUDA&&) noexcept = delete;

    [[nodiscard]] cuda::std::span<const FoldTypeCUDA>
    load_segment(cuda::std::span<const FoldTypeCUDA> ffa_fold,
                 SizeType seg_idx) const;

    void seed(cuda::std::span<const FoldTypeCUDA> fold_segment,
              cuda::std::span<double> seed_leaves,
              cuda::std::span<float> seed_scores,
              std::pair<double, double> coord_init,
              cudaStream_t stream);

    virtual SizeType branch(cuda::std::span<double> leaves_tree,
                            cuda::std::span<double> leaves_branch,
                            cuda::std::span<uint32_t> leaves_origins,
                            cuda::std::span<uint8_t> validation_mask,
                            std::pair<double, double> coord_cur,
                            std::pair<double, double> coord_prev,
                            SizeType n_leaves,
                            memory::BranchingWorkspaceCUDAView branch_ws,
                            memory::CUBScratchArena& scratch_ws,
                            cudaStream_t stream) = 0;

    /// Clear the mask of the leaves that are no physical orbit and return the
    /// number left. Only the circular basis rejects any.
    virtual SizeType validate(cuda::std::span<double> /*leaves_branch*/,
                              cuda::std::span<uint8_t> /*validation_mask*/,
                              SizeType n_leaves,
                              memory::CUBScratchArena& /*scratch_ws*/,
                              cudaStream_t /*stream*/) const noexcept {
        return n_leaves;
    }

    /// validate() without the count: only enqueues the work.
    virtual void validate_async(cuda::std::span<double> /*leaves_branch*/,
                                cuda::std::span<uint8_t> /*validation_mask*/,
                                SizeType /*n_leaves*/,
                                cudaStream_t /*stream*/) const noexcept {}

    virtual void resolve(cuda::std::span<const double> leaves_branch,
                         cuda::std::span<const uint8_t> validation_mask,
                         cuda::std::span<uint32_t> param_indices,
                         cuda::std::span<float> phase_shift,
                         std::pair<double, double> coord_add,
                         std::pair<double, double> coord_cur,
                         std::pair<double, double> coord_init,
                         SizeType n_leaves,
                         cudaStream_t stream) const = 0;

    void shift_add(cuda::std::span<const FoldTypeCUDA> folds_tree,
                   cuda::std::span<const uint32_t> indices_tree,
                   cuda::std::span<const uint8_t> validation_mask,
                   cuda::std::span<const FoldTypeCUDA> folds_ffa,
                   cuda::std::span<const uint32_t> indices_ffa,
                   cuda::std::span<const float> phase_shift,
                   cuda::std::span<FoldTypeCUDA> folds_out,
                   SizeType n_leaves,
                   SizeType physical_start_idx,
                   SizeType capacity,
                   cudaStream_t stream) const noexcept;

    /// Fused shift-add and scoring of one batch; returns the number of passing
    /// leaves. The fused kernel also gives the min/max score of the valid
    /// leaves (@p minmax; the identity {max, lowest} when there are none). With
    /// @p direct the passing leaves go into the tree instead of folds_out, and
    /// the call only enqueues the work and returns 0: collect_shift_add_score()
    /// gives its results later, so the host can enqueue the next batch
    /// meanwhile.
    SizeType
    shift_add_score(cuda::std::span<const FoldTypeCUDA> folds_tree,
                    cuda::std::span<const uint32_t> indices_tree,
                    cuda::std::span<const uint8_t> validation_mask,
                    cuda::std::span<const FoldTypeCUDA> folds_ffa,
                    cuda::std::span<const uint32_t> indices_ffa,
                    cuda::std::span<const float> phase_shift,
                    cuda::std::span<FoldTypeCUDA> folds_out,
                    cuda::std::span<float> scores,
                    cuda::std::span<uint8_t> filtered_mask,
                    float threshold,
                    SizeType n_leaves,
                    SizeType physical_start_idx,
                    SizeType capacity,
                    memory::CUBScratchArena& scratch_ws,
                    cudaStream_t stream,
                    const EPDirectWriteCUDA<FoldTypeCUDA>* direct = nullptr,
                    MinMaxFloat* minmax                           = nullptr,
                    SizeType* n_valid_out                         = nullptr,
                    float wlse_tau                                = 0.0F,
                    cuda::std::span<float> report_scores          = {},
                    float* report_max_out                         = nullptr);

    /// Results of the last direct-mode shift_add_score (waits for it):
    /// the number of passing leaves, and their min/max in @p minmax.
    SizeType collect_shift_add_score(MinMaxFloat& minmax,
                                     SizeType* n_valid_out = nullptr,
                                     float* report_max_out = nullptr);

    /// Stage-tempered WLSE score of @p n_rows folds (for terminal rescued
    /// archive filtering in WLSE mode).
    void score_folds_wlse(cuda::std::span<const FoldTypeCUDA> folds,
                          SizeType n_rows,
                          cuda::std::span<float> scores,
                          float wlse_tau,
                          cudaStream_t stream);

    /// Transform the first @p n_leaves leaves to @p coord_next. An empty
    /// @p validation_mask means every leaf is valid (all three bases honour
    /// this: the direct-write path transforms passing leaves only).
    virtual void transform(cuda::std::span<double> leaves_tree,
                           cuda::std::span<const uint8_t> validation_mask,
                           std::pair<double, double> coord_next,
                           std::pair<double, double> coord_cur,
                           SizeType n_leaves,
                           cudaStream_t stream) const = 0;

    /// Circular-orbit bases: device counters (two) to which every later
    /// transform adds the leaves it propagates as snap- and as
    /// crackle-resolved orbits; nullptr stops counting. Other bases ignore it.
    virtual void set_basis_counts(unsigned long long* /*counts_d*/) noexcept {}

    /// Kadane scans of the batches scored next (none: the boxcar bank).
    void set_kadane_plan(const detection::detail::KadanePlan& plan) noexcept {
        m_kadane_plan = plan;
    }

    void ascend(
        cuda::std::span<const FoldTypeCUDA> folds_ffa,
        cuda::std::span<const double> leaves_tree,
        cuda::std::span<FoldTypeCUDA> folds_tree,
        cuda::std::span<float> scores_tree,
        cuda::std::span<float> scores_ep_tree,
        cuda::std::span<const uint32_t> idx_segments,
        cuda::std::span<const cuda::std::pair<double, double>> coord_segments,
        std::pair<double, double> coord_cur,
        cuda::std::span<uint32_t> scratch_param_indices,
        cuda::std::span<float> scratch_phase_shift,
        SizeType n_leaves,
        cudaStream_t stream);

    /// Turn leaves at @p coord_report into the reported Taylor parameters.
    virtual void report(cuda::std::span<double> leaves_tree,
                        std::pair<double, double> coord_report,
                        SizeType n_leaves,
                        cudaStream_t stream) const;

    void final_widths(cuda::std::span<const FoldTypeCUDA> folds,
                      cuda::std::span<uint32_t> widths,
                      cuda::std::span<float> scores,
                      cudaStream_t stream);

    /** Fused scorer statistics and tile states. */
    [[nodiscard]] float get_scorer_scratch_memory_gib() const noexcept;

protected:
    /// Turn the Taylor seeds into leaves of the basis.
    virtual void seeds_to_basis(cuda::std::span<double> /*seed_leaves*/,
                                std::pair<double, double> /*coord_init*/,
                                cudaStream_t /*stream*/) const {}

    /// resolve() of every leaf in each of @p coord_segments, all relative to
    /// the first of them.
    virtual void ascend_resolve(
        cuda::std::span<const double> leaves_tree,
        cuda::std::span<uint32_t> param_indices,
        cuda::std::span<float> phase_shift,
        cuda::std::span<const cuda::std::pair<double, double>> coord_segments,
        std::pair<double, double> coord_cur,
        SizeType n_leaves,
        cudaStream_t stream) const = 0;

    search::PulsarSearchConfig m_cfg;
    SizeType m_batch_size;
    SizeType m_branch_max;
    SizeType m_n_coords_init{};
    // Host copies of the last two grid counts: reading the device vector
    // element by element blocks on the stream.
    SizeType m_n_accel_init{};
    SizeType m_n_freq_init{};
    thrust::device_vector<SizeType> m_param_grid_count_init_d;
    thrust::device_vector<double> m_dparams_init_d;
    thrust::device_vector<ParamLimit> m_param_limits_d;
    thrust::device_vector<uint32_t> m_boxcar_widths_d;
    detection::detail::KadanePlan m_kadane_plan{};
    thrust::device_vector<float> m_wlse_priors_d;
    thrust::device_vector<uint32_t> m_report_max_key_d;
    std::unique_ptr<uint32_t, void (*)(uint32_t*)> m_report_max_key_h{nullptr,
                                                                      nullptr};

    // The on-chip inverse FFT and its table (Fourier folds).
    detail::MixedFFT m_fft{};
    thrust::device_vector<ComplexTypeCUDA> m_fft_table_d;
    // The fused kernel's batch statistics (kStatsWords words), then the
    // tile states of its ordered compaction (direct writes; at most one per
    // leaf), zeroed by one memset; and the pinned host copy of the
    // statistics. Counted as the scorer scratch.
    static constexpr SizeType kStatsWords = 2;
    cuda_utils::DeviceVectorNoInit<unsigned long long> m_tile_state_d;
    std::unique_ptr<uint32_t, void (*)(uint32_t*)> m_stats_h{nullptr, nullptr};
    // Recorded after the statistics copy of a direct-mode batch.
    cuda_utils::UniqueEvent m_stats_ready;

    /// Passing count, valid count, and min/max from the pinned statistics.
    SizeType decode_stats(MinMaxFloat* minmax,
                          SizeType* n_valid_out = nullptr,
                          float* report_max_out = nullptr) const;

private:
    /// Max boxcar S/N of @p n_rows folds (the seeds and the ascend).
    void score_rows(cuda::std::span<const FoldTypeCUDA> folds,
                    SizeType n_rows,
                    cuda::std::span<float> scores,
                    cudaStream_t stream,
                    uint32_t* winning_widths = nullptr);
};

/// Polynomial searches in the Taylor basis.
template <SupportedFoldTypeCUDA FoldTypeCUDA>
class PrunePolyTaylorDPFunctsCUDA final
    : public PruneDPFunctsCUDA<FoldTypeCUDA> {
public:
    using PruneDPFunctsCUDA<FoldTypeCUDA>::PruneDPFunctsCUDA;

    SizeType branch(cuda::std::span<double> leaves_tree,
                    cuda::std::span<double> leaves_branch,
                    cuda::std::span<uint32_t> leaves_origins,
                    cuda::std::span<uint8_t> validation_mask,
                    std::pair<double, double> coord_cur,
                    std::pair<double, double> coord_prev,
                    SizeType n_leaves,
                    memory::BranchingWorkspaceCUDAView branch_ws,
                    memory::CUBScratchArena& scratch_ws,
                    cudaStream_t stream) override;

    void resolve(cuda::std::span<const double> leaves_branch,
                 cuda::std::span<const uint8_t> validation_mask,
                 cuda::std::span<uint32_t> param_indices,
                 cuda::std::span<float> phase_shift,
                 std::pair<double, double> coord_add,
                 std::pair<double, double> coord_cur,
                 std::pair<double, double> coord_init,
                 SizeType n_leaves,
                 cudaStream_t stream) const override;

    void transform(cuda::std::span<double> leaves_tree,
                   cuda::std::span<const uint8_t> validation_mask,
                   std::pair<double, double> coord_next,
                   std::pair<double, double> coord_cur,
                   SizeType n_leaves,
                   cudaStream_t stream) const override;

protected:
    void ascend_resolve(
        cuda::std::span<const double> leaves_tree,
        cuda::std::span<uint32_t> param_indices,
        cuda::std::span<float> phase_shift,
        cuda::std::span<const cuda::std::pair<double, double>> coord_segments,
        std::pair<double, double> coord_cur,
        SizeType n_leaves,
        cudaStream_t stream) const override;
};

/// Polynomial searches in the Chebyshev basis.
template <SupportedFoldTypeCUDA FoldTypeCUDA>
class PrunePolyChebyshevDPFunctsCUDA final
    : public PruneDPFunctsCUDA<FoldTypeCUDA> {
public:
    using PruneDPFunctsCUDA<FoldTypeCUDA>::PruneDPFunctsCUDA;

    SizeType branch(cuda::std::span<double> leaves_tree,
                    cuda::std::span<double> leaves_branch,
                    cuda::std::span<uint32_t> leaves_origins,
                    cuda::std::span<uint8_t> validation_mask,
                    std::pair<double, double> coord_cur,
                    std::pair<double, double> coord_prev,
                    SizeType n_leaves,
                    memory::BranchingWorkspaceCUDAView branch_ws,
                    memory::CUBScratchArena& scratch_ws,
                    cudaStream_t stream) override;

    void resolve(cuda::std::span<const double> leaves_branch,
                 cuda::std::span<const uint8_t> validation_mask,
                 cuda::std::span<uint32_t> param_indices,
                 cuda::std::span<float> phase_shift,
                 std::pair<double, double> coord_add,
                 std::pair<double, double> coord_cur,
                 std::pair<double, double> coord_init,
                 SizeType n_leaves,
                 cudaStream_t stream) const override;

    void transform(cuda::std::span<double> leaves_tree,
                   cuda::std::span<const uint8_t> validation_mask,
                   std::pair<double, double> coord_next,
                   std::pair<double, double> coord_cur,
                   SizeType n_leaves,
                   cudaStream_t stream) const override;

    void report(cuda::std::span<double> leaves_tree,
                std::pair<double, double> coord_report,
                SizeType n_leaves,
                cudaStream_t stream) const override;

protected:
    void seeds_to_basis(cuda::std::span<double> seed_leaves,
                        std::pair<double, double> coord_init,
                        cudaStream_t stream) const override;

    void ascend_resolve(
        cuda::std::span<const double> leaves_tree,
        cuda::std::span<uint32_t> param_indices,
        cuda::std::span<float> phase_shift,
        cuda::std::span<const cuda::std::pair<double, double>> coord_segments,
        std::pair<double, double> coord_cur,
        SizeType n_leaves,
        cudaStream_t stream) const override;
};

/// Circular-orbit searches in the Taylor basis (five parameters).
template <SupportedFoldTypeCUDA FoldTypeCUDA>
class PruneCircTaylorDPFunctsCUDA final
    : public PruneDPFunctsCUDA<FoldTypeCUDA> {
public:
    using PruneDPFunctsCUDA<FoldTypeCUDA>::PruneDPFunctsCUDA;

    SizeType branch(cuda::std::span<double> leaves_tree,
                    cuda::std::span<double> leaves_branch,
                    cuda::std::span<uint32_t> leaves_origins,
                    cuda::std::span<uint8_t> validation_mask,
                    std::pair<double, double> coord_cur,
                    std::pair<double, double> coord_prev,
                    SizeType n_leaves,
                    memory::BranchingWorkspaceCUDAView branch_ws,
                    memory::CUBScratchArena& scratch_ws,
                    cudaStream_t stream) override;

    void resolve(cuda::std::span<const double> leaves_branch,
                 cuda::std::span<const uint8_t> validation_mask,
                 cuda::std::span<uint32_t> param_indices,
                 cuda::std::span<float> phase_shift,
                 std::pair<double, double> coord_add,
                 std::pair<double, double> coord_cur,
                 std::pair<double, double> coord_init,
                 SizeType n_leaves,
                 cudaStream_t stream) const override;

    void transform(cuda::std::span<double> leaves_tree,
                   cuda::std::span<const uint8_t> validation_mask,
                   std::pair<double, double> coord_next,
                   std::pair<double, double> coord_cur,
                   SizeType n_leaves,
                   cudaStream_t stream) const override;

    void set_basis_counts(unsigned long long* counts_d) noexcept override {
        m_basis_counts_d = counts_d;
    }

    SizeType validate(cuda::std::span<double> leaves_branch,
                      cuda::std::span<uint8_t> validation_mask,
                      SizeType n_leaves,
                      memory::CUBScratchArena& scratch_ws,
                      cudaStream_t stream) const noexcept override;

    void validate_async(cuda::std::span<double> leaves_branch,
                        cuda::std::span<uint8_t> validation_mask,
                        SizeType n_leaves,
                        cudaStream_t stream) const noexcept override;

protected:
    void ascend_resolve(
        cuda::std::span<const double> leaves_tree,
        cuda::std::span<uint32_t> param_indices,
        cuda::std::span<float> phase_shift,
        cuda::std::span<const cuda::std::pair<double, double>> coord_segments,
        std::pair<double, double> coord_cur,
        SizeType n_leaves,
        cudaStream_t stream) const override;

private:
    unsigned long long* m_basis_counts_d{nullptr};
};

// Factory function to create the correct implementation based on the kind
template <SupportedFoldTypeCUDA FoldTypeCUDA>
std::unique_ptr<PruneDPFunctsCUDA<FoldTypeCUDA>>
create_prune_dp_functs_cuda(std::string_view poly_basis,
                            std::span<const SizeType> param_grid_count_init,
                            std::span<const double> dparams_init,
                            SizeType nseg_ffa,
                            double tseg_ffa,
                            search::PulsarSearchConfig cfg,
                            SizeType batch_size,
                            SizeType branch_max,
                            int device_id       = 0,
                            cudaStream_t stream = nullptr);

} // namespace loki::core
