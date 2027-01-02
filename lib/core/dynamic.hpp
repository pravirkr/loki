#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "loki/common/types.hpp"
#include "loki/search/configs.hpp"

#include "lib/core/branching.hpp"
#include "lib/utils/workspace_impl.hpp"

namespace loki::core {

/// Where shift_add_score writes the folds of passing leaves: leaf i at slot
/// i (ring_capacity == 0), or the k-th passing leaf at slot
/// (ring_start + k) mod ring_capacity (straight into free world-tree slots).
template <SupportedFoldType FoldType> struct PassingFolds {
    FoldType* data{nullptr};
    SizeType ring_start{0};
    SizeType ring_capacity{0};
};

namespace detail {
/// Scorer state of the CPU prune functions (lib/cpu/dynamic_cpu.cpp).
template <SupportedFoldType FoldType> class EPScorer;
} // namespace detail

/// The steps of one pruning stage on the CPU, for the leaf basis of a search:
/// "taylor" (a circular orbit when five parameters are searched) or
/// "chebyshev".
template <SupportedFoldType FoldType> class PruneDPFuncts {
public:
    PruneDPFuncts(std::string_view poly_basis,
                  std::span<const SizeType> param_grid_count_init,
                  std::span<const double> dparams_init,
                  search::PulsarSearchConfig cfg,
                  SizeType branch_max);
    ~PruneDPFuncts();
    PruneDPFuncts(const PruneDPFuncts&)            = delete;
    PruneDPFuncts& operator=(const PruneDPFuncts&) = delete;
    PruneDPFuncts(PruneDPFuncts&&)                 = delete;
    PruneDPFuncts& operator=(PruneDPFuncts&&)      = delete;

    std::span<const FoldType> load_segment(std::span<const FoldType> ffa_fold,
                                           SizeType seg_idx) const;

    void seed(std::span<const FoldType> fold_segment,
              std::span<double> seed_leaves,
              std::span<float> seed_scores,
              std::pair<double, double> coord_init);

    SizeType branch(std::span<double> leaves_tree,
                    std::span<double> leaves_branch,
                    std::span<SizeType> leaves_origins,
                    std::pair<double, double> coord_cur,
                    std::pair<double, double> coord_prev,
                    SizeType n_leaves,
                    memory::BranchingWorkspace& branch_ws) const;

    SizeType validate(std::span<double> leaves_branch,
                      std::span<SizeType> leaves_origins,
                      std::pair<double, double> coord_cur,
                      SizeType n_leaves) const;

    void resolve(std::span<const double> leaves_branch,
                 std::span<SizeType> param_indices,
                 std::span<float> phase_shift,
                 std::pair<double, double> coord_add,
                 std::pair<double, double> coord_cur,
                 std::pair<double, double> coord_init,
                 SizeType n_leaves) const;

    void shift_add(std::span<const FoldType> folds_tree,
                   std::span<const SizeType> indices_tree,
                   std::span<const FoldType> folds_ffa,
                   std::span<const SizeType> indices_ffa,
                   std::span<const float> phase_shift,
                   std::span<FoldType> folds_out,
                   SizeType n_leaves,
                   SizeType physical_start_idx,
                   SizeType capacity) noexcept;

    SizeType score_and_filter(std::span<const FoldType> folds_tree,
                              std::span<float> scores_tree,
                              std::span<SizeType> indices_tree,
                              float threshold,
                              SizeType n_leaves,
                              float wlse_tau                     = 0.0F,
                              std::span<float> report_scores_out = {});

    /**
     * shift_add followed by score_and_filter, fused over small tiles of
     * leaves that stay in cache. Scores, the passing indices and the folds
     * of passing leaves are identical to the two calls; only passing folds
     * are written, to @p folds_out. @p indices_tree holds the tree origins
     * on entry and the passing local indices on return.
     */
    SizeType shift_add_score(std::span<const FoldType> folds_tree,
                             std::span<SizeType> indices_tree,
                             std::span<const FoldType> folds_ffa,
                             std::span<const SizeType> indices_ffa,
                             std::span<const float> phase_shift,
                             PassingFolds<FoldType> folds_out,
                             std::span<float> scores_out,
                             float threshold,
                             SizeType n_leaves,
                             SizeType physical_start_idx,
                             SizeType capacity,
                             float wlse_tau                     = 0.0F,
                             std::span<float> report_scores_out = {});

    /// S/N threshold of the stage scored next: sets the Kadane scans.
    void set_kadane_threshold(double threshold);

    /// Stage-tempered WLSE score of @p n_leaves folds (for terminal rescued
    /// archive filtering in WLSE mode).
    void score_folds_wlse(std::span<const FoldType> folds,
                          std::span<float> scores,
                          SizeType n_leaves,
                          float wlse_tau);

    void transform(std::span<double> leaves_tree,
                   std::span<SizeType> indices_tree,
                   std::pair<double, double> coord_next,
                   std::pair<double, double> coord_cur,
                   SizeType n_leaves) const;

    /// Circular orbits: counters to which every later transform adds the
    /// leaves it propagates as snap- and as crackle-resolved orbits; nullptr
    /// stops counting. The polynomial bases ignore it.
    void set_basis_counts(std::array<SizeType, 2>* counts) noexcept {
        m_basis_counts = counts;
    }

    void ascend(std::span<const FoldType> folds_ffa,
                std::span<const double> leaves_tree,
                std::span<FoldType> folds_tree,
                std::span<float> scores_tree,
                std::span<float> scores_ep_tree,
                std::span<const uint32_t> idx_segments,
                std::span<const std::pair<double, double>> coord_segments,
                std::pair<double, double> coord_cur,
                std::span<SizeType> scratch_param_indices,
                std::span<float> scratch_phase_shift,
                SizeType n_leaves);

    void report(std::span<double> leaves_tree,
                std::pair<double, double> coord_report,
                SizeType n_leaves) const;

    /// Winning boxcar width of each final fold; first configured width wins
    /// ties.
    void final_widths(std::span<const FoldType> folds,
                      std::span<std::uint32_t> widths);

private:
    BranchingBasis m_basis;
    std::vector<SizeType> m_param_grid_count_init;
    std::vector<double> m_dparams_init;
    search::PulsarSearchConfig m_cfg;
    SizeType m_branch_max;
    SizeType m_n_coords_init{1};
    std::array<SizeType, 2>* m_basis_counts{nullptr};
    // Exact SIMD boxcar scorer (and the lane FFT for Fourier folds), with
    // the scratch of one scoring tile.
    std::unique_ptr<detail::EPScorer<FoldType>> m_scorer;

    /** Boxcar max S/N of @p n_leaves folds [n][2][nbins or nbins_f]. */
    void score_folds(std::span<const FoldType> folds,
                     std::span<float> scores,
                     SizeType n_leaves);
};

} // namespace loki::core
