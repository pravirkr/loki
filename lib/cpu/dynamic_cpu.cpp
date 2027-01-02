#include "lib/core/dynamic.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "loki/common/types.hpp"
#include "loki/detection/score.hpp"
#include "loki/search/configs.hpp"

#include "lib/core/chebyshev.hpp"
#include "lib/core/circular.hpp"
#include "lib/core/kernels.hpp"
#include "lib/core/taylor.hpp"
#include "lib/cpu/boxcar_kernels.hpp"
#include "lib/cpu/kadane_kernels.hpp"
#include "lib/cpu/lane_fft.hpp"
#include "lib/cpu/lane_scorer.hpp"
#include "lib/detail/error_check.hpp"
#include "lib/detail/utils.hpp"
#include "lib/search/ep_support.hpp"
#include "lib/utils/workspace_impl.hpp"

namespace loki::core {

namespace detail {

/// Leaves per fused scoring tile: one scorer group, one lane FFT call.
constexpr SizeType kEPScoreTile = lane_fft::kLanes;
static_assert(kEPScoreTile == detection::detail::BoxcarScorer3D::kLaneStride);

/**
 * Scoring state of one prune functor: the exact SIMD boxcar scorer, the
 * Kadane scorer, the lane FFT for Fourier folds, and one tile of scratch.
 * Every profile is scored on its own (one SIMD lane, one transform lane), so
 * a score does not depend on how the leaves are cut into tiles.
 */
template <SupportedFoldType FoldType> class EPScorer {
public:
    static constexpr bool kComplex = std::is_same_v<FoldType, ComplexType>;

    explicit EPScorer(const search::PulsarSearchConfig& cfg)
        : m_nbins(cfg.get_nbins()),
          m_stride(2 * (kComplex ? cfg.get_nbins_f() : cfg.get_nbins())),
          m_widths(cfg.get_scoring_widths()),
          m_score_mode(cfg.get_score_mode()),
          m_boxcar(m_nbins,
                   m_widths.data(),
                   m_widths.size(),
                   m_score_mode,
                   /*multi_stage=*/true,
                   detection::detail::kGlrtDefaultEtaFloor,
                   cfg.get_wlse_priors()),
          m_lane_scorer(m_nbins, m_widths),
          m_use_kadane(cfg.get_use_boxcar_kadane()),
          m_kadane(m_nbins, std::ranges::max(m_widths), cfg.get_target_snr()),
          m_tile(kEPScoreTile * m_stride) {
        if constexpr (!kComplex) {
            m_e.resize(m_nbins * kEPScoreTile);
            m_v.resize(m_nbins * kEPScoreTile);
        }
        if constexpr (kComplex) {
            m_transform.emplace(m_nbins);
        }
    }

    /// Takes the Kadane scans for the threshold of a stage.
    void set_kadane_threshold(double threshold) {
        m_kadane.set_threshold(threshold);
    }

    [[nodiscard]] FoldType* tile() noexcept { return m_tile.data(); }
    [[nodiscard]] SizeType stride() const noexcept { return m_stride; }

    /// Boxcar max S/N of m <= kEPScoreTile folds [m][stride].
    void boxcar(const FoldType* folds, SizeType m, float* scores) {
        if (m_score_mode == detection::ScoreMode::kBoxcarGlrt) {
            const auto [e, v] = lanes(folds, m);
            m_lane_scorer.maxima(e, v, m, m_boxcar, scores);
            return;
        }
        if constexpr (kComplex) {
            m_transform->inverse(folds, m);
            m_boxcar.score_lanes_max(m_transform->e_lanes(),
                                     m_transform->v_lanes(), m, scores);
        } else {
            m_boxcar.score_max(folds, m, scores);
        }
    }

    /// Winning boxcar width of m <= kEPScoreTile folds; the first configured
    /// width wins an exact tie. In double_boxcar_glrt mode, reports w1 + w2
    /// when the double-peak branch wins.
    void widths(const FoldType* folds, SizeType m, std::uint32_t* out) {
        if (m_score_mode == detection::ScoreMode::kDoubleBoxcarGlrt) {
            std::array<float, kEPScoreTile> scores{};
            if constexpr (kComplex) {
                m_transform->inverse(folds, m);
                m_boxcar.score_lanes_max_with_widths(m_transform->e_lanes(),
                                                     m_transform->v_lanes(), m,
                                                     scores.data(), out);
            } else {
                m_boxcar.score_max_with_widths(folds, m, scores.data(), out);
            }
            return;
        }
        std::array<float, kEPScoreTile> best;
        best.fill(std::numeric_limits<float>::lowest());
        std::fill_n(out, m, static_cast<std::uint32_t>(m_widths.front()));
        const auto emit = [&](SizeType p, SizeType iw, float snr) {
            if (snr > best[p]) {
                best[p] = snr;
                out[p]  = static_cast<std::uint32_t>(m_widths[iw]);
            }
        };
        if constexpr (kComplex) {
            m_transform->inverse(folds, m);
            m_boxcar.score_lanes(m_transform->e_lanes(), m_transform->v_lanes(),
                                 m, emit);
        } else {
            m_boxcar.score(folds, m, emit);
        }
    }

    /// Stage-tempered WLSE score (and optional raw M_max report score) of
    /// m <= kEPScoreTile folds [m][stride].
    void score_wlse(const FoldType* folds,
                    SizeType m,
                    float wlse_tau,
                    float* prune_scores,
                    float* report_scores = nullptr) {
        if constexpr (kComplex) {
            m_transform->inverse(folds, m);
            m_boxcar.score_lanes_wlse(m_transform->e_lanes(),
                                      m_transform->v_lanes(), m, wlse_tau,
                                      prune_scores, report_scores);
        } else {
            m_boxcar.score_wlse(folds, m, wlse_tau, prune_scores,
                                report_scores);
        }
    }

    /// The configured score (boxcar or Kadane) of m <= kEPScoreTile folds.
    void score(const FoldType* folds,
               SizeType m,
               float* scores,
               float wlse_tau       = 0.0F,
               float* report_scores = nullptr) {
        if (!m_use_kadane || !m_kadane.active()) {
            if (detection::is_wlse_score_mode(m_score_mode) &&
                wlse_tau > 0.0F) {
                score_wlse(folds, m, wlse_tau, scores, report_scores);
                return;
            }
            boxcar(folds, m, scores);
            if (report_scores != nullptr) {
                std::copy_n(scores, m, report_scores);
            }
            return;
        }
        alignas(64) std::array<float, kEPScoreTile> snr;
        alignas(64) std::array<float, kEPScoreTile> width;
        const auto [e, v] = lanes(folds, m);
        m_kadane.score(e, v, snr, width);
        std::copy_n(snr.begin(), m, scores);
        if (report_scores != nullptr) {
            std::copy_n(scores, m, report_scores);
        }
    }

private:
    /// The (e, v) profiles of m <= kEPScoreTile folds in lane layout.
    std::pair<const float*, const float*> lanes(const FoldType* folds,
                                                SizeType m) {
        if constexpr (kComplex) {
            m_transform->inverse(folds, m);
            return {m_transform->e_lanes(), m_transform->v_lanes()};
        } else {
            detection::detail::rows_to_lanes(folds, m_nbins, m, m_e.data(),
                                             m_v.data());
            return {m_e.data(), m_v.data()};
        }
    }

    SizeType m_nbins;
    SizeType m_stride;
    std::vector<SizeType> m_widths;
    detection::ScoreMode m_score_mode;
    detection::detail::BoxcarScorer3D m_boxcar;
    detection::detail::LaneScorer m_lane_scorer; ///< kBoxcarGlrt only
    // Lane layout of time-domain folds.
    utils::UninitVector<float> m_e;
    utils::UninitVector<float> m_v;
    bool m_use_kadane;
    detection::detail::KadaneScorer m_kadane;
    std::optional<lane_fft::EVTransform> m_transform;
    utils::UninitVector<FoldType> m_tile;
};

} // namespace detail

template <SupportedFoldType FoldType>
PruneDPFuncts<FoldType>::PruneDPFuncts(
    std::string_view poly_basis,
    std::span<const SizeType> param_grid_count_init,
    std::span<const double> dparams_init,
    search::PulsarSearchConfig cfg,
    SizeType branch_max)
    : m_param_grid_count_init(param_grid_count_init.begin(),
                              param_grid_count_init.end()),
      m_dparams_init(dparams_init.begin(), dparams_init.end()),
      m_cfg(std::move(cfg)),
      m_branch_max(branch_max),
      m_scorer(std::make_unique<detail::EPScorer<FoldType>>(m_cfg)) {
    const auto n_params = m_cfg.get_nparams();
    if (poly_basis == "taylor" && n_params <= 5) {
        m_basis = n_params == 5 ? BranchingBasis::kCircTaylor
                                : BranchingBasis::kPolyTaylor;
    } else if (poly_basis == "chebyshev" && n_params <= 4) {
        m_basis = BranchingBasis::kPolyChebyshev;
    } else {
        throw std::runtime_error(fmt::format(
            "Unknown poly_basis: '{}'. Valid options: 'taylor', 'chebyshev'",
            poly_basis));
    }
    search::detail::check_ep_seed_grid(m_param_grid_count_init, "EP pruning");
    for (const auto count : m_param_grid_count_init) {
        m_n_coords_init *= count;
    }
}

template <SupportedFoldType FoldType>
PruneDPFuncts<FoldType>::~PruneDPFuncts() = default;

template <SupportedFoldType FoldType>
void PruneDPFuncts<FoldType>::final_widths(std::span<const FoldType> folds,
                                           std::span<std::uint32_t> widths) {
    const auto stride = m_scorer->stride();
    error_check::check_equal(folds.size(), widths.size() * stride,
                             "final_widths: folds size mismatch");
    for (SizeType p = 0; p < widths.size(); p += detail::kEPScoreTile) {
        const auto count = std::min(detail::kEPScoreTile, widths.size() - p);
        m_scorer->widths(folds.data() + p * stride, count, widths.data() + p);
    }
}

template <SupportedFoldType FoldType>
void PruneDPFuncts<FoldType>::set_kadane_threshold(double threshold) {
    m_scorer->set_kadane_threshold(threshold);
}

template <SupportedFoldType FoldType>
void PruneDPFuncts<FoldType>::score_folds(std::span<const FoldType> folds,
                                          std::span<float> scores,
                                          SizeType n_leaves) {
    const auto stride = m_scorer->stride();
    error_check::check_greater_equal(folds.size(), n_leaves * stride,
                                     "score_folds: folds size mismatch");
    error_check::check_greater_equal(scores.size(), n_leaves,
                                     "score_folds: scores size mismatch");
    for (SizeType p0 = 0; p0 < n_leaves; p0 += detail::kEPScoreTile) {
        const SizeType m = std::min(detail::kEPScoreTile, n_leaves - p0);
        m_scorer->boxcar(folds.data() + (p0 * stride), m, scores.data() + p0);
    }
}

template <SupportedFoldType FoldType>
std::span<const FoldType>
PruneDPFuncts<FoldType>::load_segment(std::span<const FoldType> ffa_fold,
                                      SizeType seg_idx) const {
    const auto nbins   = m_cfg.get_nbins();
    const auto nbins_f = m_cfg.get_nbins_f();
    if constexpr (std::is_same_v<FoldType, ComplexType>) {
        return ffa_fold.subspan(seg_idx * m_n_coords_init * 2 * nbins_f,
                                m_n_coords_init * 2 * nbins_f);
    } else {
        return ffa_fold.subspan(seg_idx * m_n_coords_init * 2 * nbins,
                                m_n_coords_init * 2 * nbins);
    }
}

template <SupportedFoldType FoldType>
void PruneDPFuncts<FoldType>::shift_add(std::span<const FoldType> folds_tree,
                                        std::span<const SizeType> indices_tree,
                                        std::span<const FoldType> folds_ffa,
                                        std::span<const SizeType> indices_ffa,
                                        std::span<const float> phase_shift,
                                        std::span<FoldType> folds_out,
                                        SizeType n_leaves,
                                        SizeType physical_start_idx,
                                        SizeType capacity) noexcept {
    if constexpr (std::is_same_v<FoldType, float>) {
        core::shift_add_linear_batch(
            folds_tree.data(), indices_tree.data(), folds_ffa.data(),
            indices_ffa.data(), phase_shift.data(), folds_out.data(),
            m_cfg.get_nbins(), n_leaves, physical_start_idx, capacity);
    } else {
        core::shift_add_linear_complex_batch(
            folds_tree.data(), indices_tree.data(), folds_ffa.data(),
            indices_ffa.data(), phase_shift.data(), folds_out.data(),
            m_cfg.get_nbins_f(), m_cfg.get_nbins(), n_leaves,
            physical_start_idx, capacity);
    }
}

template <SupportedFoldType FoldType>
void PruneDPFuncts<FoldType>::score_folds_wlse(std::span<const FoldType> folds,
                                               std::span<float> scores,
                                               SizeType n_leaves,
                                               float wlse_tau) {
    const auto stride = m_scorer->stride();
    error_check::check_greater_equal(folds.size(), n_leaves * stride,
                                     "score_folds_wlse: folds size mismatch");
    error_check::check_greater_equal(scores.size(), n_leaves,
                                     "score_folds_wlse: scores size mismatch");
    for (SizeType p0 = 0; p0 < n_leaves; p0 += detail::kEPScoreTile) {
        const SizeType m = std::min(detail::kEPScoreTile, n_leaves - p0);
        m_scorer->score_wlse(folds.data() + (p0 * stride), m, wlse_tau,
                             scores.data() + p0);
    }
}

template <SupportedFoldType FoldType>
SizeType
PruneDPFuncts<FoldType>::score_and_filter(std::span<const FoldType> folds_tree,
                                          std::span<float> scores_tree,
                                          std::span<SizeType> indices_tree,
                                          float threshold,
                                          SizeType n_leaves,
                                          float wlse_tau,
                                          std::span<float> report_scores_out) {
    const auto stride  = m_scorer->stride();
    SizeType n_passing = 0;
    float* report_ptr =
        report_scores_out.empty() ? nullptr : report_scores_out.data();
    for (SizeType p0 = 0; p0 < n_leaves; p0 += detail::kEPScoreTile) {
        const SizeType m = std::min(detail::kEPScoreTile, n_leaves - p0);
        m_scorer->score(folds_tree.data() + (p0 * stride), m,
                        scores_tree.data() + p0, wlse_tau,
                        report_ptr != nullptr ? (report_ptr + p0) : nullptr);
        for (SizeType i = p0; i < p0 + m; ++i) {
            if (scores_tree[i] >= threshold) {
                indices_tree[n_passing++] = i;
            }
        }
    }
    return n_passing;
}

template <SupportedFoldType FoldType>
SizeType
PruneDPFuncts<FoldType>::shift_add_score(std::span<const FoldType> folds_tree,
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
                                         float wlse_tau,
                                         std::span<float> report_scores_out) {
    const auto stride  = m_scorer->stride();
    FoldType* tile     = m_scorer->tile();
    SizeType n_passing = 0;
    float* report_ptr =
        report_scores_out.empty() ? nullptr : report_scores_out.data();
    for (SizeType p0 = 0; p0 < n_leaves; p0 += detail::kEPScoreTile) {
        const SizeType m = std::min(detail::kEPScoreTile, n_leaves - p0);
        // Reads the origins of leaves [p0, p0 + m) before any passing index
        // (always < p0 + m) is written over them.
        shift_add(folds_tree, indices_tree.subspan(p0, m), folds_ffa,
                  indices_ffa.subspan(p0, m), phase_shift.subspan(p0, m),
                  std::span(tile, m * stride), m, physical_start_idx, capacity);
        m_scorer->score(tile, m, scores_out.data() + p0, wlse_tau,
                        report_ptr != nullptr ? (report_ptr + p0) : nullptr);
        for (SizeType i = 0; i < m; ++i) {
            if (scores_out[p0 + i] >= threshold) {
                SizeType slot = p0 + i;
                if (folds_out.ring_capacity != 0) {
                    slot = folds_out.ring_start + n_passing;
                    if (slot >= folds_out.ring_capacity) {
                        slot -= folds_out.ring_capacity;
                    }
                }
                std::copy_n(tile + (i * stride), stride,
                            folds_out.data + (slot * stride));
                indices_tree[n_passing++] = p0 + i;
            }
        }
    }
    return n_passing;
}

template <SupportedFoldType FoldType>
void PruneDPFuncts<FoldType>::seed(std::span<const FoldType> fold_segment,
                                   std::span<double> seed_leaves,
                                   std::span<float> seed_scores,
                                   std::pair<double, double> coord_init) {
    const auto n_params = m_cfg.get_nparams();
    const auto n_leaves = poly_taylor_seed(
        m_param_grid_count_init, m_dparams_init, m_cfg.get_param_limits(),
        seed_leaves, coord_init, n_params);
    if (m_basis == BranchingBasis::kPolyChebyshev) {
        poly_taylor_to_cheby_batch(seed_leaves, coord_init, n_leaves, n_params);
    }
    error_check::check_greater_equal(seed_scores.size(), n_leaves,
                                     "seed_scores size mismatch");
    error_check::check_equal(fold_segment.size(), n_leaves * m_scorer->stride(),
                             "fold_segment size mismatch");
    score_folds(fold_segment, seed_scores, n_leaves);
}

template <SupportedFoldType FoldType>
SizeType
PruneDPFuncts<FoldType>::branch(std::span<double> leaves_tree,
                                std::span<double> leaves_branch,
                                std::span<SizeType> leaves_origins,
                                std::pair<double, double> coord_cur,
                                std::pair<double, double> coord_prev,
                                SizeType n_leaves,
                                memory::BranchingWorkspace& branch_ws) const {
    const auto nbins = m_cfg.get_nbins();
    const auto eta   = m_cfg.get_eta();
    switch (m_basis) {
    case BranchingBasis::kPolyChebyshev:
        return poly_chebyshev_branch_batch(
            leaves_tree, leaves_branch, leaves_origins, coord_cur, coord_prev,
            nbins, eta, m_branch_max, n_leaves, m_cfg.get_nparams(), branch_ws);
    case BranchingBasis::kCircTaylor:
        return circ_taylor_branch_batch(
            leaves_tree, leaves_branch, leaves_origins, coord_cur, nbins, eta,
            m_branch_max, n_leaves, m_cfg.get_propagator_significance(),
            branch_ws);
    case BranchingBasis::kPolyTaylor:
        break;
    }
    return poly_taylor_branch_batch(leaves_tree, leaves_branch, leaves_origins,
                                    coord_cur, nbins, eta, m_branch_max,
                                    n_leaves, m_cfg.get_nparams(), branch_ws);
}

template <SupportedFoldType FoldType>
SizeType
PruneDPFuncts<FoldType>::validate(std::span<double> leaves_branch,
                                  std::span<SizeType> leaves_origins,
                                  std::pair<double, double> /*coord_cur*/,
                                  SizeType n_leaves) const {
    if (m_basis != BranchingBasis::kCircTaylor) {
        return n_leaves;
    }
    return circ_taylor_validate_batch(
        leaves_branch, leaves_origins, n_leaves, m_cfg.get_p_orb_min(),
        circ_omega_min_sq(m_cfg.get_p_orb_max()), m_cfg.get_x_mass_const(),
        m_cfg.get_validation_significance(),
        m_cfg.get_propagator_significance());
}

template <SupportedFoldType FoldType>
void PruneDPFuncts<FoldType>::resolve(std::span<const double> leaves_branch,
                                      std::span<SizeType> param_indices,
                                      std::span<float> phase_shift,
                                      std::pair<double, double> coord_add,
                                      std::pair<double, double> coord_cur,
                                      std::pair<double, double> coord_init,
                                      SizeType n_leaves) const {
    const auto n_params     = m_cfg.get_nparams();
    const auto n_accel_init = m_param_grid_count_init[n_params - 2];
    const auto n_freq_init  = m_param_grid_count_init[n_params - 1];
    switch (m_basis) {
    case BranchingBasis::kPolyTaylor:
        poly_taylor_resolve_batch(
            leaves_branch, param_indices, phase_shift, m_cfg.get_param_limits(),
            coord_add, coord_cur, coord_init, n_accel_init, n_freq_init,
            m_cfg.get_nbins(), n_leaves, n_params);
        break;
    case BranchingBasis::kPolyChebyshev:
        poly_chebyshev_resolve_batch(
            leaves_branch, param_indices, phase_shift, m_cfg.get_param_limits(),
            coord_add, coord_cur, coord_init, n_accel_init, n_freq_init,
            m_cfg.get_nbins(), n_leaves, n_params);
        break;
    case BranchingBasis::kCircTaylor:
        circ_taylor_resolve_batch(
            leaves_branch, param_indices, phase_shift, m_cfg.get_param_limits(),
            coord_add, coord_cur, coord_init, n_accel_init, n_freq_init,
            m_cfg.get_nbins(), n_leaves, m_cfg.get_propagator_significance());
        break;
    }
}

template <SupportedFoldType FoldType>
void PruneDPFuncts<FoldType>::transform(std::span<double> leaves_tree,
                                        std::span<SizeType> indices_tree,
                                        std::pair<double, double> coord_next,
                                        std::pair<double, double> coord_cur,
                                        SizeType n_leaves) const {
    const bool conservative = m_cfg.get_use_conservative_tile();
    switch (m_basis) {
    case BranchingBasis::kPolyTaylor:
        poly_taylor_transform_batch(leaves_tree, indices_tree, coord_next,
                                    coord_cur, n_leaves, m_cfg.get_nparams(),
                                    conservative);
        break;
    case BranchingBasis::kPolyChebyshev:
        if (conservative) {
            throw std::logic_error(
                "Conservative tile not implemented for Chebyshev basis");
        }
        poly_chebyshev_transform_batch(leaves_tree, indices_tree, coord_next,
                                       coord_cur, n_leaves,
                                       m_cfg.get_nparams());
        break;
    case BranchingBasis::kCircTaylor:
        circ_taylor_transform_batch(
            leaves_tree, indices_tree, coord_next, coord_cur, n_leaves,
            conservative, m_cfg.get_propagator_significance(), m_basis_counts);
        break;
    }
}

template <SupportedFoldType FoldType>
void PruneDPFuncts<FoldType>::ascend(
    std::span<const FoldType> folds_ffa,
    std::span<const double> leaves_tree,
    std::span<FoldType> folds_tree,
    std::span<float> scores_tree,
    std::span<float> scores_ep_tree,
    std::span<const uint32_t> idx_segments,
    std::span<const std::pair<double, double>> coord_segments,
    std::pair<double, double> coord_cur,
    std::span<SizeType> scratch_param_indices,
    std::span<float> scratch_phase_shift,
    SizeType n_leaves) {
    const auto n_params     = m_cfg.get_nparams();
    const auto n_accel_init = m_param_grid_count_init[n_params - 2];
    const auto n_freq_init  = m_param_grid_count_init[n_params - 1];
    const auto nbins        = m_cfg.get_nbins();
    const auto n_segments   = idx_segments.size();
    switch (m_basis) {
    case BranchingBasis::kPolyTaylor:
        poly_taylor_ascend_resolve_batch(
            leaves_tree, scratch_param_indices, scratch_phase_shift,
            m_cfg.get_param_limits(), coord_segments, coord_cur, n_accel_init,
            n_freq_init, nbins, n_leaves, n_params, n_segments);
        break;
    case BranchingBasis::kPolyChebyshev:
        poly_chebyshev_ascend_resolve_batch(
            leaves_tree, scratch_param_indices, scratch_phase_shift,
            m_cfg.get_param_limits(), coord_segments, coord_cur, n_accel_init,
            n_freq_init, nbins, n_leaves, n_params, n_segments);
        break;
    case BranchingBasis::kCircTaylor:
        circ_taylor_ascend_resolve_batch(
            leaves_tree, scratch_param_indices, scratch_phase_shift,
            m_cfg.get_param_limits(), coord_segments, coord_cur, n_accel_init,
            n_freq_init, nbins, n_leaves, n_segments,
            m_cfg.get_propagator_significance());
        break;
    }

    // Keep the pruning scores; scores_tree gets those of the refolded leaves.
    std::copy_n(scores_tree.begin(), n_leaves, scores_ep_tree.begin());

    error_check::check_equal(folds_tree.size(), n_leaves * m_scorer->stride(),
                             "fold_segment size mismatch");
    if constexpr (std::is_same_v<FoldType, ComplexType>) {
        shift_add_ascend_linear_complex_batch(
            folds_ffa.data(), idx_segments.data(), scratch_param_indices.data(),
            scratch_phase_shift.data(), folds_tree.data(), m_cfg.get_nbins_f(),
            nbins, m_n_coords_init, n_leaves, n_segments);
    } else {
        shift_add_ascend_linear_batch(
            folds_ffa.data(), idx_segments.data(), scratch_param_indices.data(),
            scratch_phase_shift.data(), folds_tree.data(), nbins,
            m_n_coords_init, n_leaves, n_segments);
    }
    score_folds(folds_tree, scores_tree, n_leaves);
}

template <SupportedFoldType FoldType>
void PruneDPFuncts<FoldType>::report(std::span<double> leaves_tree,
                                     std::pair<double, double> coord_report,
                                     SizeType n_leaves) const {
    if (m_basis == BranchingBasis::kPolyChebyshev) {
        poly_cheby_to_taylor_batch(leaves_tree, coord_report, n_leaves,
                                   m_cfg.get_nparams());
    }
    poly_taylor_report_batch(leaves_tree, coord_report, n_leaves,
                             m_cfg.get_nparams());
}

template class PruneDPFuncts<float>;
template class PruneDPFuncts<ComplexType>;

} // namespace loki::core
