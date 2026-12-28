#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <future>
#include <ios>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <BS_thread_pool.hpp>
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <spdlog/spdlog.h>

#include "loki/algorithms/injection_truth.hpp"
#include "loki/algorithms/prune_rfi.hpp"
#include "loki/common/interrupt.hpp"
#include "loki/common/types.hpp"
#include "loki/search/configs.hpp"

#include "lib/algorithms/ffa_engine.hpp"
#include "lib/algorithms/prune_engine.hpp"
#include "lib/core/dynamic.hpp"
#include "lib/detail/error_check.hpp"
#include "lib/detail/progress.hpp"
#include "lib/detail/psr_utils.hpp"
#include "lib/detail/timing.hpp"
#include "lib/detail/utils.hpp"
#include "lib/detection/canonical_widths.hpp"
#include "lib/search/cands.hpp"
#include "lib/search/ep_support.hpp"
#include "lib/search/late_archive.hpp"
#include "lib/search/prune_mask.hpp"
#include "lib/search/slice_scratch.hpp"
#include "lib/utils/workspace_impl.hpp"
#include "lib/utils/world_tree.hpp"

namespace loki::algorithms {

namespace {

// Number of individual harvests echoed to the log at info level per run;
// beyond this only per-level summaries are emitted.
constexpr SizeType kMaxHarvestLogLines = 16;

// Parameters of a circular-orbit search (crackle, snap, jerk, accel, freq).
constexpr SizeType kCircularParams = 5;

template <SupportedFoldType FoldType> class PruneImpl {
public:
    // External workspace constructor only
    PruneImpl(memory::EPWorkspaceCPU<FoldType>& workspace,
              search::PulsarSearchConfig cfg,
              std::span<const float> threshold_scheme,
              SizeType max_sugg,
              SizeType batch_size,
              SizeType branch_max,
              std::string_view poly_basis,
              const PruneRFIConfig& rfi_config,
              const search::GridMask& mask_base)
        : m_workspace_ptr(&workspace),
          m_cfg(cfg.has_explicit_nsegments() ? std::move(cfg)
                                             : cfg.with_ep_default_nsegments()),
          m_ffa_plan(m_cfg),
          m_threshold_scheme(threshold_scheme.begin(), threshold_scheme.end()),
          m_max_sugg(max_sugg),
          m_batch_size(batch_size),
          m_branch_max(branch_max),
          m_poly_basis(poly_basis),
          m_total_levels(m_threshold_scheme.size()),
          m_rfi(&rfi_config),
          m_mask_base(&mask_base) {
        error_check::check_less_equal(m_cfg.get_nparams(), 5,
                                      "Pruning not supported for nparams > 5.");
        m_prune_funcs = core::create_prune_dp_functs<FoldType>(
            m_poly_basis, m_ffa_plan.get_param_counts().back(),
            m_ffa_plan.get_dparams_actual().back(),
            m_ffa_plan.get_nsegments_active(),
            m_ffa_plan.get_tsegments().back(), m_cfg, m_batch_size,
            m_branch_max);
        const auto n_params = m_cfg.get_nparams();
        error_check::check_equal(
            m_mask_base->get_n_accel(),
            m_ffa_plan.get_param_counts().back()[n_params - 2],
            "PruneImpl: mask acceleration grid does not match the FFA plan");
        error_check::check_equal(
            m_mask_base->get_n_freq(),
            m_ffa_plan.get_param_counts().back()[n_params - 1],
            "PruneImpl: mask frequency grid does not match the FFA plan");
        m_leaf_scratch.resize(m_workspace_ptr->world_tree.get_leaves_stride());
    }

    ~PruneImpl()                           = default;
    PruneImpl(const PruneImpl&)            = delete;
    PruneImpl& operator=(const PruneImpl&) = delete;
    PruneImpl(PruneImpl&&)                 = delete;
    PruneImpl& operator=(PruneImpl&&)      = delete;

    [[nodiscard]] float get_memory_usage_gib() const noexcept {
        return get_workspace().get_memory_usage_gib();
    }

    /// Reduce each run's final leaves before writing them; null keeps all.
    void set_leaf_reduction(
        const search::detail::LeafReductionSpec* reduction) noexcept {
        m_reduction = reduction;
    }

    /// Prune each run's seeds in the frequency slices between @p f_edges
    /// (checked by the engine); empty prunes them all at once.
    void set_seed_slices(std::span<const SizeType> f_edges) {
        m_seed_edges.assign(f_edges.begin(), f_edges.end());
    }

    /// Rows of final leaves a run of seed slices holds in memory before it
    /// spills to its scratch: this worker's share of slice_spill_rows().
    void set_spill_rows(SizeType rows) {
        m_spill_rows = std::max<SizeType>(rows, 1);
    }

    /// Optional truth ephemeris for per-level injection tracking (null
    /// disables).
    void set_injection_truth(const InjectionTruth* truth) noexcept {
        m_truth = truth;
    }

    void execute(std::span<const FoldType> ffa_fold,
                 SizeType ref_seg,
                 std::span<const SizeType> ascend_levels,
                 const std::filesystem::path& outdir,
                 const std::optional<std::filesystem::path>& log_file,
                 const std::optional<std::filesystem::path>& result_file,
                 progress::MultiprocessProgressTracker* tracker,
                 int task_id,
                 bool show_progress) {
        const std::string run_name =
            fmt::format("{:03d}_{:02d}", ref_seg, task_id);

        const auto& ws                 = get_workspace();
        const auto memory_tree_gb      = ws.world_tree.get_memory_usage_gib();
        const auto memory_workspace_gb = ws.prune.get_memory_usage_gib();
        const auto memory_total_gb     = get_memory_usage_gib();
        spdlog::debug("Pruning run {:03d}: Memory Usage: {:.2f} GB total "
                      "({:.2f} GB tree + {:.2f} GB workspace)",
                      ref_seg, memory_total_gb, memory_tree_gb,
                      memory_workspace_gb);

        // Setup log and result files
        std::filesystem::path const actual_log_file =
            log_file.value_or(outdir / fmt::format("tmp_{}_log.txt", run_name));
        std::filesystem::path const actual_result_file = result_file.value_or(
            outdir / fmt::format("tmp_{}_results.h5", run_name));
        // A run's own files start empty: an earlier search that died may have
        // left some of the same name.
        if (!result_file) {
            std::filesystem::remove(actual_result_file);
        }
        std::ofstream log(actual_log_file,
                          log_file ? std::ios::app : std::ios::trunc);
        log << fmt::format("Pruning log for ref segment: {}\n", ref_seg);
        log.close();

        const auto nsegments = m_ffa_plan.get_nsegments_active();
        const auto n_slices  = get_n_seed_slices();
        // A task of the shared display, or a bar of its own.
        std::unique_ptr<progress::ProgressTracker> bar;
        if (tracker != nullptr) {
            bar = std::make_unique<progress::ProgressTracker>(tracker, task_id);
        } else if (show_progress) {
            bar = std::make_unique<progress::ProgressTracker>(
                fmt::format("Pruning segment {:03d}", ref_seg),
                (nsegments - 1) * n_slices,
                /*show=*/true, progress::ProgressBar::Kind::kPruning);
        }

        initialize_run(ffa_fold, ref_seg);
        const SizeType archive_top_k = m_cfg.get_late_archive_top_k();
        if (n_slices == 1) {
            initialize(ffa_fold, ref_seg, actual_log_file, std::nullopt);
            prune_seeds(ffa_fold, ascend_levels, actual_log_file, bar.get(),
                        /*progress_offset=*/0);
            if (archive_top_k > 0 && !m_late_archive.empty()) {
                apply_late_archive_single(ffa_fold, m_late_archive);
            }
            // Write results (after transforming to middle of the data)
            report_survivors(actual_result_file, run_name);
        } else {
            // Prune the seeds slice by slice over the same FFA output and
            // write one merged result for the run. The finished slices'
            // final leaves stay in memory up to this worker's share of
            // slice_spill_rows() rows, then go to a scratch beside the
            // result file.
            SliceResults merged;
            merged.scratch_stem = search::detail::slice_scratch_stem(
                actual_result_file, run_name);
            search::detail::LateArchive<FoldType> run_archive;
            for (SizeType s = 0; s < n_slices; ++s) {
                std::ofstream slice_log(actual_log_file, std::ios::app);
                slice_log << fmt::format("Seed slice {} of {}\n", s + 1,
                                         n_slices);
                slice_log.close();
                initialize(ffa_fold, ref_seg, actual_log_file,
                           search::SeedSlice{.f_begin = m_seed_edges[s],
                                             .f_end   = m_seed_edges[s + 1]});
                prune_seeds(ffa_fold, ascend_levels, actual_log_file, bar.get(),
                            s * (nsegments - 1));
                if (archive_top_k > 0 && !m_late_archive.empty()) {
                    run_archive.merge_slice(m_late_archive, archive_top_k);
                    m_late_archive.clear();
                }
                collect_slice(merged);
            }
            if (archive_top_k > 0 && !run_archive.empty()) {
                apply_late_archive_merged(ffa_fold, run_archive, merged);
            }
            report_merged(actual_result_file, run_name, merged);
        }

        // Final log entries
        std::ofstream final_log(actual_log_file, std::ios::app);
        final_log << fmt::format("Pruning run complete for ref segment {}\n",
                                 ref_seg);
        final_log << fmt::format("Time: {}\n\n", m_pstats.get_timer_summary());
        final_log.close();
        spdlog::debug("Pruning run {:03d}: complete", ref_seg);
        spdlog::debug("Pruning run {:03d}: stats: {}", ref_seg,
                      m_pstats.get_stats_summary());
        spdlog::debug("Pruning run {:03d}: timer: {}", ref_seg,
                      m_pstats.get_concise_timer_summary());
    }

private:
    // The observer pointer that always points to the active workspace.
    memory::EPWorkspaceCPU<FoldType>* m_workspace_ptr{nullptr};

    search::PulsarSearchConfig m_cfg;
    plans::FFAPlan<FoldType> m_ffa_plan;
    const search::detail::LeafReductionSpec* m_reduction{nullptr};
    std::vector<float> m_threshold_scheme;
    SizeType m_max_sugg;
    SizeType m_batch_size;
    SizeType m_branch_max;
    std::string m_poly_basis;
    SizeType m_total_levels;
    /// Frequency-cell edges of the seed slices; empty: one slice.
    std::vector<SizeType> m_seed_edges;
    SizeType m_spill_rows{search::detail::slice_spill_rows()};

    bool m_prune_complete{false};
    SizeType m_prune_level{};
    psr_utils::MiddleOutScheme m_snail_scheme;
    search::PruneStatsCollection m_pstats;
    std::unique_ptr<core::PruneDPFuncts<FoldType>> m_prune_funcs;

    // RFI control (see PruneRFIConfig). The base mask is shared (read-only)
    // across runs; m_mask is the per-run overlay that also accumulates the
    // windows of harvested candidates.
    const PruneRFIConfig* m_rfi;
    const search::GridMask* m_mask_base;
    const InjectionTruth* m_truth{nullptr};
    search::GridMask m_mask;
    search::HarvestBuffer<FoldType> m_harvest;
    SizeType m_n_harvested_total{}; ///< Includes harvests beyond the cap
    std::vector<double> m_leaf_scratch;
    std::vector<float> m_branched_report_scores;
    search::detail::LateArchive<FoldType> m_late_archive;

    [[nodiscard]] memory::EPWorkspaceCPU<FoldType>& get_workspace() noexcept {
        return *m_workspace_ptr;
    }
    [[nodiscard]] const memory::EPWorkspaceCPU<FoldType>&
    get_workspace() const noexcept {
        return *m_workspace_ptr;
    }

    /// Duration of the data covered by the middle-out scheme (seconds).
    [[nodiscard]] double get_tobs_scheme() const noexcept {
        return static_cast<double>(m_ffa_plan.get_nsegments_active()) *
               m_ffa_plan.get_tsegments().back();
    }

    [[nodiscard]] bool veto_enabled_at_level(SizeType level) const noexcept {
        return m_rfi->impulsive_veto && level >= m_rfi->impulsive_min_level;
    }

    [[nodiscard]] float get_harvest_threshold(SizeType level) const noexcept {
        if (m_rfi->harvest_scheme.empty() ||
            level > m_rfi->harvest_scheme.size()) {
            return kHarvestDisabled;
        }
        return m_rfi->harvest_scheme[level - 1];
    }

    [[nodiscard]] SizeType get_n_accel() const {
        const auto& counts = m_ffa_plan.get_param_counts().back();
        return counts[m_cfg.get_nparams() - 2];
    }
    [[nodiscard]] SizeType get_n_freq() const {
        return m_ffa_plan.get_param_counts().back().back();
    }
    [[nodiscard]] SizeType get_n_seed_slices() const noexcept {
        return m_seed_edges.empty() ? 1 : m_seed_edges.size() - 1;
    }

    void
    record_injection_trace(SizeType level, SizeType seg_idx, float threshold) {
        if (m_truth == nullptr) {
            return;
        }
        constexpr float kNoLeafDist = 1e30F;
        const auto coord            = m_snail_scheme.get_coord(level);
        const SizeType n_params     = m_cfg.get_nparams();
        std::array<double, 5> truth_p{};
        m_truth->eval_at(coord.first, n_params, truth_p.data());

        const auto& world_tree = get_workspace().world_tree;
        const auto leaves_cv   = world_tree.get_leaves_circular_view();
        const auto scores_cv   = world_tree.get_scores_circular_view();
        const SizeType stride  = world_tree.get_leaves_stride();
        const double cell_tol  = m_truth->cell_tol;

        float best_dist        = kNoLeafDist;
        float best_near_score  = 0.0F;
        float best_inbox_score = std::numeric_limits<float>::lowest();
        SizeType n_in_box      = 0;

        const auto scan = [&](std::span<const double> leaves,
                              std::span<const float> scores) {
            const SizeType n = scores.size();
            for (SizeType i = 0; i < n; ++i) {
                const SizeType lo   = i * stride;
                const double f0     = leaves[lo + ((n_params + 1) * 2) + 0];
                const double v      = leaves[lo + ((n_params - 1) * 2) + 0];
                const double dv     = leaves[lo + ((n_params - 1) * 2) + 1];
                const double s      = 1.0 - (v * utils::kInvCval);
                const double f_leaf = f0 * s;
                const double df     = std::abs(f0 * dv * utils::kInvCval);
                const double df_err = std::abs(f_leaf - truth_p[n_params - 1]);
                double d_max =
                    df > 0.0 ? (df_err / df) : (df_err <= 1e-12 ? 0.0 : 1e30);
                for (SizeType j = 0; j + 1 < n_params; ++j) {
                    const double val = leaves[lo + (j * 2) + 0];
                    const double err = leaves[lo + (j * 2) + 1];
                    const double p   = val / s;
                    const double dp  = std::hypot(
                        err / s, (val * utils::kInvCval / (s * s)) * dv);
                    const double diff = std::abs(p - truth_p[j]);
                    const double dj =
                        dp > 0.0 ? (diff / dp) : (diff <= 1e-12 ? 0.0 : 1e30);
                    d_max = std::max(d_max, dj);
                }
                const auto d_f = static_cast<float>(d_max);
                const float sc = scores[i];
                if (d_f < best_dist ||
                    (d_f == best_dist && sc > best_near_score)) {
                    best_dist       = d_f;
                    best_near_score = sc;
                }
                if (d_max <= cell_tol) {
                    ++n_in_box;
                    best_inbox_score = std::max(best_inbox_score, sc);
                }
            }
        };
        scan(leaves_cv.first, scores_cv.first);
        scan(leaves_cv.second, scores_cv.second);

        m_pstats.update_injection_trace(InjectionLevelTrace{
            .level         = level,
            .seg_idx       = seg_idx,
            .n_in_box      = n_in_box,
            .t_mid         = coord.first,
            .threshold     = threshold,
            .dist_min      = best_dist,
            .nearest_score = best_near_score,
            .in_box_score  = n_in_box > 0 ? best_inbox_score : 0.0F,
        });
    }

    /// Per-run state, shared by the run's seed slices: the snail scheme, the
    /// seeds of every coordinate (each slice adds its own to the tree) and
    /// the RFI state (the mask grows with harvests across slices).
    void initialize_run(std::span<const FoldType> ffa_fold, SizeType ref_seg) {
        auto& ws               = get_workspace();
        const auto& world_tree = ws.world_tree;
        const auto nsegments   = m_ffa_plan.get_nsegments_active();
        const auto tseg        = m_ffa_plan.get_tsegments().back();
        m_snail_scheme = psr_utils::MiddleOutScheme(nsegments, ref_seg, tseg);
        m_prune_funcs->seed(
            m_prune_funcs->load_segment(ffa_fold, m_snail_scheme.get_ref_idx()),
            ws.seed_leaves, ws.seed_scores, m_snail_scheme.get_coord(0));

        // Per-run RFI state: start from the shared static mask
        m_mask.assign(*m_mask_base);
        m_harvest = search::HarvestBuffer<FoldType>(
            world_tree.get_leaves_stride(), world_tree.get_folds_stride(),
            m_rfi->harvest_store_folds);
        m_n_harvested_total = 0;
        spdlog::debug("Pruning run {:03d}: initialized", ref_seg);
    }

    /// Seeds the world tree with every seed (@p slice empty) or with one
    /// seed slice, and starts the level stats.
    void initialize(std::span<const FoldType> ffa_fold,
                    SizeType ref_seg,
                    const std::filesystem::path& log_file,
                    std::optional<search::SeedSlice> slice) {
        auto& ws         = get_workspace();
        auto& world_tree = ws.world_tree;
        world_tree.reset();

        m_prune_level    = 0;
        m_prune_complete = false;
        if (m_cfg.get_late_archive_top_k() > 0) {
            m_late_archive.reset(m_ffa_plan.get_nsegments_active(),
                                 world_tree.get_leaves_stride(),
                                 world_tree.get_folds_stride());
        } else {
            m_late_archive.clear();
        }

        // Initialize the world tree with the first segment (seeded once per
        // run by initialize_run)
        const auto fold_segment =
            m_prune_funcs->load_segment(ffa_fold, m_snail_scheme.get_ref_idx());
        auto n_leaves           = m_ffa_plan.get_ncoords().back();
        SizeType n_seeds_masked = 0;
        if (slice) {
            // The slice's seeds, less the masked ones (the mask may have
            // grown by harvests in earlier slices of this run).
            const auto n_accel = get_n_accel();
            const auto n_freq  = get_n_freq();
            error_check::check_equal(
                n_accel * n_freq, n_leaves,
                "PruneImpl: seed slices need one seed per grid cell");
            n_leaves          = n_accel * (slice->f_end - slice->f_begin);
            const auto n_keep = search::select_slice_seeds(
                ws.seed_keep_indices, n_accel, n_freq, *slice, m_mask);
            n_seeds_masked = n_leaves - n_keep;
            world_tree.add_initial_scattered(ws.seed_leaves, fold_segment,
                                             ws.seed_scores,
                                             ws.seed_keep_indices, n_keep);
            spdlog::debug("Pruning run {:03d}: seed slice f cells [{}, {}): "
                          "{} of {} seeds ({} masked)",
                          ref_seg, slice->f_begin, slice->f_end, n_keep,
                          n_leaves, n_seeds_masked);
        } else if (m_mask.empty()) {
            world_tree.add_initial(ws.seed_leaves, fold_segment, ws.seed_scores,
                                   n_leaves);
        } else {
            // Seed leaf i sits on base-grid cell i: drop the masked ones.
            const auto n_keep =
                m_mask.select_seeds(ws.seed_keep_indices, n_leaves);
            n_seeds_masked = n_leaves - n_keep;
            world_tree.add_initial_scattered(ws.seed_leaves, fold_segment,
                                             ws.seed_scores,
                                             ws.seed_keep_indices, n_keep);
            spdlog::debug("Pruning run {:03d}: pulsar mask removed {} of {} "
                          "seeds ({} grid cells masked)",
                          ref_seg, n_seeds_masked, n_leaves, m_mask.count());
        }

        // Initialize the prune stats
        m_pstats = search::PruneStatsCollection();
        const search::PruneStats pstats_cur{
            .level           = m_prune_level,
            .seg_idx         = m_snail_scheme.get_segment_idx(m_prune_level),
            .threshold       = 0,
            .score_min       = world_tree.get_score_min(),
            .score_max       = world_tree.get_score_max(),
            .n_branches      = n_leaves,
            .n_leaves        = n_leaves,
            .n_leaves_phy    = world_tree.get_size(),
            .n_leaves_surv   = world_tree.get_size(),
            .n_leaves_masked = n_seeds_masked,
        };
        m_pstats.update_stats(pstats_cur);
        record_injection_trace(m_prune_level, pstats_cur.seg_idx, 0.0F);

        // Write the initial prune stats to the log file
        std::ofstream log(log_file, std::ios::app);
        log << pstats_cur.get_summary();
        log.close();
        if (world_tree.get_size() == 0) {
            m_prune_complete = true;
        }
    }

    /// Prunes the seeded tree through every level, then the final ascend.
    void prune_seeds(std::span<const FoldType> ffa_fold,
                     std::span<const SizeType> ascend_levels,
                     const std::filesystem::path& log_file,
                     progress::ProgressTracker* bar,
                     SizeType progress_offset) {
        auto& world_tree     = get_workspace().world_tree;
        const auto nsegments = m_ffa_plan.get_nsegments_active();
        for (SizeType iter = 0; iter < nsegments - 1; ++iter) {
            loki::check_interrupt();
            execute_iteration(ffa_fold, log_file);
            // Check for early termination (no survivors)
            if (m_prune_complete) {
                spdlog::debug(
                    "Pruning terminated early at iteration {} - no survivors",
                    iter + 1);
                break;
            }
            // Should we reintegrate survivors at this level?
            if (!ascend_levels.empty() &&
                std::ranges::find(ascend_levels, m_prune_level) !=
                    ascend_levels.end()) {
                ascend_survivors_batched(ffa_fold);
                // ascend() backs up pre-ascend scores (S_wlse in WLSE mode)
                // into scores_ep and writes fresh raw M_max into scores.
                // After a mid-run ascend, copy raw M_max into scores_ep so the
                // next level's impulsive veto compares child M_max against
                // ascended parent M_max rather than S_wlse. Leave the final
                // ascend alone so scores_ep keeps the pre-ascend backup.
                if (iter + 1 < nsegments - 1 &&
                    detection::is_wlse_score_mode(m_cfg.get_score_mode())) {
                    const auto scores_cv =
                        world_tree.get_scores_circular_view();
                    const auto scores_ep_cv =
                        world_tree.get_scores_ep_circular_view();
                    std::ranges::copy(scores_cv.first,
                                      scores_ep_cv.first.begin());
                    std::ranges::copy(scores_cv.second,
                                      scores_ep_cv.second.begin());
                }
            }
            if (bar != nullptr) {
                bar->set_score(world_tree.get_score_max());
                bar->set_leaves(world_tree.get_size_lb());
                bar->set_progress(progress_offset + iter + 1);
            }
        }

        // Final ascend if needed
        if (ascend_levels.empty() ||
            std::ranges::find(ascend_levels, m_prune_level) ==
                ascend_levels.end()) {
            ascend_survivors_batched(ffa_fold);
        }
    }

    /// The final leaves of a run pruned in seed slices (on disk), and its
    /// stats.
    /// Final leaves of the run's slices: in memory up to m_spill_rows rows
    /// (the worker's share of search::detail::slice_spill_rows()), then all
    /// on disk.
    struct SliceResults {
        std::vector<double> leaves;
        std::vector<float> scores;
        std::vector<float> scores_ep;
        std::vector<std::uint32_t> widths;
        /// Set once the rows outgrow the memory cap.
        std::unique_ptr<search::detail::SliceScratch> scratch;
        std::filesystem::path scratch_stem;
        search::PruneStatsCollection stats;
        /// Deepest level any slice reached.
        SizeType prune_level{0};
    };

    /// Final widths of the tree's leaves (Taylor basis, else empty), then
    /// the leaves transformed to the middle of the data, in place.
    std::vector<std::uint32_t> finalize_survivors() {
        auto& world_tree    = get_workspace().world_tree;
        const auto n_leaves = world_tree.get_size();
        std::vector<std::uint32_t> widths;
        if (m_poly_basis == "taylor") {
            widths.resize(n_leaves);
            const auto folds = world_tree.get_folds_circular_view();
            const auto nfirst =
                folds.first.size() / world_tree.get_folds_stride();
            m_prune_funcs->final_widths(folds.first,
                                        std::span(widths).first(nfirst));
            m_prune_funcs->final_widths(folds.second,
                                        std::span(widths).subspan(nfirst));
        }
        if (n_leaves > 0) {
            const auto leaves_view = world_tree.get_leaves_circular_view();
            const auto coord_mid   = m_snail_scheme.get_coord(m_prune_level);
            search::detail::check_report_epoch(m_cfg, coord_mid.first,
                                               "EPMultiPass::report");
            const auto leaves_stride = world_tree.get_leaves_stride();
            const auto n1            = leaves_view.first.size() / leaves_stride;
            const auto n2 = leaves_view.second.size() / leaves_stride;
            m_prune_funcs->report(leaves_view.first, coord_mid, n1);
            if (n2 > 0) {
                m_prune_funcs->report(leaves_view.second, coord_mid, n2);
            }
        }
        return widths;
    }

    /// Appends this slice's final leaves and stats to @p merged.
    void collect_slice(SliceResults& merged) {
        const auto widths      = finalize_survivors();
        const auto& world_tree = get_workspace().world_tree;
        const auto leaves      = world_tree.get_leaves_circular_view();
        const auto scores      = world_tree.get_scores_circular_view();
        const auto scores_ep   = world_tree.get_scores_ep_circular_view();
        if (!merged.scratch &&
            merged.scores.size() + world_tree.get_size() <= m_spill_rows) {
            const auto append = [](auto& dst, const auto& view) {
                dst.insert(dst.end(), view.first.begin(), view.first.end());
                dst.insert(dst.end(), view.second.begin(), view.second.end());
            };
            append(merged.leaves, leaves);
            append(merged.scores, scores);
            append(merged.scores_ep, scores_ep);
            merged.widths.insert(merged.widths.end(), widths.begin(),
                                 widths.end());
        } else {
            if (!merged.scratch) {
                // Over the cap: the rows held so far go first, in order.
                merged.scratch = std::make_unique<search::detail::SliceScratch>(
                    merged.scratch_stem, world_tree.get_leaves_stride());
                merged.scratch->append_leaves(merged.leaves);
                merged.scratch->append_scores(merged.scores);
                merged.scratch->append_scores_ep(merged.scores_ep);
                merged.scratch->append_widths(merged.widths);
                std::vector<double>().swap(merged.leaves);
                std::vector<float>().swap(merged.scores);
                std::vector<float>().swap(merged.scores_ep);
                std::vector<std::uint32_t>().swap(merged.widths);
            }
            auto& scratch = *merged.scratch;
            scratch.append_leaves(leaves.first);
            scratch.append_leaves(leaves.second);
            scratch.append_scores(scores.first);
            scratch.append_scores(scores.second);
            scratch.append_scores_ep(scores_ep.first);
            scratch.append_scores_ep(scores_ep.second);
            scratch.append_widths(widths);
        }
        merged.stats.merge_slice(m_pstats);
        merged.prune_level = std::max(merged.prune_level, m_prune_level);
    }

    /// Writes the merged result of a run pruned in seed slices.
    void report_merged(const std::filesystem::path& actual_result_file,
                       std::string_view run_name,
                       SliceResults& merged) {
        // The run's stats and depth, as one prune of all seeds has them.
        m_pstats                        = std::move(merged.stats);
        m_prune_level                   = merged.prune_level;
        const auto total_pruning_gflops = compute_total_prune_gflops();
        auto result_writer              = search::PruneResultWriter(
            actual_result_file, search::PruneResultWriter::Mode::kAppend);
        if (merged.scratch) {
            search::detail::log_scratch_volume(*merged.scratch, run_name);
            result_writer.write_run_results(
                run_name, m_snail_scheme.get_data(), *merged.scratch,
                total_pruning_gflops, m_cfg.get_nparams(), m_pstats,
                m_reduction);
        } else {
            result_writer.write_run_results(
                run_name, m_snail_scheme.get_data(),
                {std::span<double>(merged.leaves), {}},
                {std::span<float>(merged.scores), {}},
                {std::span<float>(merged.scores_ep), {}}, total_pruning_gflops,
                merged.scores.size(), m_cfg.get_nparams(), m_pstats,
                merged.widths, m_reduction);
        }
        if (m_rfi->has_harvest()) {
            result_writer.write_run_harvest(
                run_name, m_harvest, m_cfg.get_nparams(), m_n_harvested_total);
        }
    }

    void ascend_survivors_batched(std::span<const FoldType> ffa_fold) {
        if (m_prune_complete) {
            return;
        }
        auto& ws               = get_workspace();
        auto& world_tree       = ws.world_tree;
        const auto n_survivors = world_tree.get_size();
        if (n_survivors == 0) {
            return;
        }
        spdlog::debug("Ascending survivors at level {}", m_prune_level);
        auto& prune_ws       = ws.prune;
        const auto coord_mid = m_snail_scheme.get_coord(m_prune_level);
        const auto segment_coords_so_far =
            m_snail_scheme.get_segment_coords_so_far(m_prune_level);
        const auto& idx_segments   = segment_coords_so_far.first;
        const auto& coord_segments = segment_coords_so_far.second;
        const auto batch_cap =
            std::max(SizeType{1}, std::min(m_batch_size, n_survivors));

        memory::CircularView<double> const leaves_cv =
            world_tree.get_leaves_circular_view();
        memory::CircularView<FoldType> const folds_cv =
            world_tree.get_folds_circular_view();
        memory::CircularView<float> const scores_cv =
            world_tree.get_scores_circular_view();
        memory::CircularView<float> const scores_ep_cv =
            world_tree.get_scores_ep_circular_view();

        const auto leaves_stride = world_tree.get_leaves_stride();
        const auto folds_stride  = world_tree.get_folds_stride();

        auto const process_region = [&](std::span<const double> leaves_region,
                                        std::span<FoldType> folds_region,
                                        std::span<float> scores_region,
                                        std::span<float> scores_ep_region) {
            if (leaves_region.empty()) {
                return;
            }
            error_check::check_equal(
                leaves_region.size() % leaves_stride, SizeType{0},
                "ascend_survivors_batched: leaves segment not stride-aligned");
            const auto n_leaves_region = leaves_region.size() / leaves_stride;
            error_check::check_equal(
                folds_region.size(), n_leaves_region * folds_stride,
                "ascend_survivors_batched: folds/leaves leaf count mismatch");
            error_check::check_equal(
                scores_region.size(), n_leaves_region,
                "ascend_survivors_batched: scores/leaves leaf count mismatch");
            error_check::check_equal(
                scores_ep_region.size(), n_leaves_region,
                "ascend_survivors_batched: scores_ep/leaves leaf count "
                "mismatch");

            for (SizeType off = 0; off < n_leaves_region; off += batch_cap) {
                const auto chunk = std::min(batch_cap, n_leaves_region - off);
                m_prune_funcs->ascend(
                    ffa_fold,
                    leaves_region.subspan(off * leaves_stride,
                                          chunk * leaves_stride),
                    folds_region.subspan(off * folds_stride,
                                         chunk * folds_stride),
                    scores_region.subspan(off, chunk),
                    scores_ep_region.subspan(off, chunk), idx_segments,
                    coord_segments, coord_mid, prune_ws.branched_param_idx,
                    prune_ws.branched_phase_shift, chunk);
            }
        };

        process_region(leaves_cv.first, folds_cv.first, scores_cv.first,
                       scores_ep_cv.first);
        process_region(leaves_cv.second, folds_cv.second, scores_cv.second,
                       scores_ep_cv.second);
    }

    void report_survivors(const std::filesystem::path& actual_result_file,
                          std::string_view run_name) {
        auto& world_tree    = get_workspace().world_tree;
        const auto n_leaves = world_tree.get_size();
        // Widths, then the transform to the middle of the data
        const auto widths = finalize_survivors();

        memory::CircularView<double> const leaves_view =
            world_tree.get_leaves_circular_view();
        memory::CircularView<float> const scores_view =
            world_tree.get_scores_circular_view();
        memory::CircularView<float> const scores_ep_view =
            world_tree.get_scores_ep_circular_view();

        const auto total_pruning_gflops = compute_total_prune_gflops();
        // Write results
        auto result_writer = search::PruneResultWriter(
            actual_result_file, search::PruneResultWriter::Mode::kAppend);
        result_writer.write_run_results(
            run_name, m_snail_scheme.get_data(), leaves_view, scores_view,
            scores_ep_view, total_pruning_gflops, n_leaves, m_cfg.get_nparams(),
            m_pstats, widths, m_reduction);
        if (m_rfi->has_harvest()) {
            result_writer.write_run_harvest(
                run_name, m_harvest, m_cfg.get_nparams(), m_n_harvested_total);
        }
    }

    [[nodiscard]] double compute_total_prune_gflops() const {
        const auto packed_stats = m_pstats.get_packed_data();
        const auto& level_stats = packed_stats.first;
        if (level_stats.empty()) {
            return 0.0;
        }

        const auto n_params = static_cast<double>(m_cfg.get_nparams());
        const auto nbins    = static_cast<double>(m_cfg.get_nbins());
        const auto nbins_f  = static_cast<double>(m_cfg.get_nbins_f());
        const auto n_widths = static_cast<double>(m_cfg.get_n_scoring_widths());
        const auto n_biases =
            static_cast<double>(m_cfg.get_n_boxcar_kadane_biases());
        const auto conservative_tile =
            static_cast<double>(m_cfg.get_use_conservative_tile());

        auto const score_flops = [&](double n_leaves) {
            return n_leaves *
                   ((3.0 * nbins) +
                    (n_widths * ((2.0 * nbins) + (nbins / 4) + 11.0)));
        };
        auto const score_flops_kadane = [&](double n_leaves) {
            return n_leaves * (((3.0 * nbins) + 1.0) +
                               (n_biases * ((4.0 * nbins) + 11.0)));
        };
        auto const irfft_flops = [&](double n_leaves) {
            if constexpr (std::is_same_v<FoldType, ComplexType>) {
                return (2.0 * n_leaves) * nbins * std::log2(nbins);
            } else {
                return 0.0;
            }
        };
        auto const shift_add_flops = [&](double n_leaves) {
            if constexpr (std::is_same_v<FoldType, ComplexType>) {
                return n_leaves * 2.0 * nbins_f * 8.0;
            } else {
                return n_leaves * 2.0 * nbins;
            }
        };

        auto const branch_flops = [&](double n_branches, double n_leaves) {
            // Dominant Taylor branch arithmetic: per-parameter step/shift work
            // over input branches plus child-center generation over outputs.
            return (n_branches * n_params * 10.0) + (n_leaves * n_params * 2.0);
        };
        auto const resolve_flops = [&](double n_leaves) {
            // Polynomial propagation to acceleration/frequency plus phase and
            // nearest-grid arithmetic. The order-dependent part scales with
            // the number of Taylor parameters.
            return n_leaves * ((6.0 * n_params) + 16.0);
        };
        auto const transform_flops = [&](double n_leaves) {
            // Value propagation is triangular in the Taylor order; conservative
            // tiles also propagate uncertainty with squared terms and sqrt.
            const auto value_flops = n_params * (n_params + 1.0);
            const auto error_flops =
                conservative_tile * n_params * ((2.0 * n_params) + 1.0);
            return n_leaves * (value_flops + error_flops);
        };
        auto const report_flops = [&](double n_leaves) {
            // Gauge transform and error propagation for all non-frequency
            // parameters, plus final frequency/error conversion.
            return n_leaves * (((n_params - 1.0) * 12.0) + 4.0);
        };

        double total_flops = 0.0;
        for (const auto& stats : level_stats) {
            const auto n_branches    = static_cast<double>(stats.n_branches);
            const auto n_leaves      = static_cast<double>(stats.n_leaves);
            const auto n_leaves_phy  = static_cast<double>(stats.n_leaves_phy);
            const auto n_leaves_surv = static_cast<double>(stats.n_leaves_surv);

            if (stats.level == 0) {
                total_flops += irfft_flops(n_leaves_surv);
                total_flops += score_flops(n_leaves_surv);
                continue;
            }

            // n_leaves_phy is the post-mask count: masked leaves are resolved
            // but never shift-added or scored.
            total_flops += branch_flops(n_branches, n_leaves);
            total_flops +=
                resolve_flops(static_cast<double>(stats.n_leaves_resolved));
            total_flops += shift_add_flops(n_leaves_phy);
            total_flops += irfft_flops(n_leaves_phy);
            if (m_cfg.get_use_boxcar_kadane()) {
                total_flops += score_flops_kadane(n_leaves_phy);
            } else {
                total_flops += score_flops(n_leaves_phy);
            }
            total_flops += transform_flops(n_leaves_surv);
        }

        const auto& final_stats = level_stats.back();
        const auto n_final_survivors =
            static_cast<double>(final_stats.n_leaves_surv);
        const auto segment_coords =
            m_snail_scheme.get_segment_coords_so_far(m_prune_level);
        const auto n_segments =
            static_cast<double>(segment_coords.first.size());

        total_flops += n_segments * resolve_flops(n_final_survivors);
        total_flops += n_segments * shift_add_flops(n_final_survivors);
        total_flops += irfft_flops(n_final_survivors);
        total_flops += score_flops(n_final_survivors);
        total_flops += report_flops(n_final_survivors);

        return total_flops * 1.0e-9;
    }

    void execute_iteration(std::span<const FoldType> ffa_fold,
                           const std::filesystem::path& log_file) {
        if (m_prune_complete) {
            return;
        }
        ++m_prune_level;
        error_check::check_less_equal(
            m_prune_level, m_threshold_scheme.size(),
            "Pruning complete - exceeded threshold scheme length");

        auto& ws         = get_workspace();
        auto& world_tree = ws.world_tree;
        // Prepare for in-place update: mark start of write region, reset size
        // for new suggestions.
        world_tree.prepare_in_place_update();

        search::PruneIterationStats stats;
        const auto seg_idx_cur = m_snail_scheme.get_segment_idx(m_prune_level);
        const auto threshold   = m_threshold_scheme[m_prune_level - 1];
        // Capture the number of branches *before* finalizing the update
        const auto n_branches  = world_tree.get_size_old();
        const auto n_overloads = world_tree.get_n_overloads();

        // A circular stage's transforms count its leaves by basis.
        std::array<SizeType, 2> basis_counts{};
        const bool circular = m_cfg.get_nparams() == kCircularParams;
        if (circular) {
            m_prune_funcs->set_basis_counts(&basis_counts);
        }
        execute_iteration_batched(ffa_fold, seg_idx_cur, threshold, stats);
        m_prune_funcs->set_basis_counts(nullptr);
        if (world_tree.get_n_overloads() > n_overloads) {
            spdlog::debug(
                "Pruning level {:3d}: the world tree overflowed in {} "
                "batch(es); survivors were trimmed and the output "
                "depends on the batch size",
                m_prune_level, world_tree.get_n_overloads() - n_overloads);
        }

        // Finalize: make new region active, defragment for contiguous access.
        world_tree.finalize_in_place_update();

        // Update statistics
        stats.norm_scores(world_tree.get_size());
        const search::PruneStats pstats_cur{
            .level             = m_prune_level,
            .seg_idx           = seg_idx_cur,
            .threshold         = threshold,
            .score_min         = stats.score_min,
            .score_max         = stats.score_max,
            .n_branches        = n_branches,
            .n_leaves          = stats.n_leaves,
            .n_leaves_resolved = stats.n_leaves_resolved,
            .n_leaves_phy      = stats.n_leaves_phy,
            .n_leaves_surv     = world_tree.get_size(),
            .n_leaves_masked   = stats.n_leaves_masked,
            .n_leaves_vetoed   = stats.n_leaves_vetoed,
            .n_harvested       = stats.n_harvested,
            .n_overloads       = world_tree.get_n_overloads() - n_overloads,
        };
        // Write stats to log
        std::ofstream log(log_file, std::ios::app);
        log << pstats_cur.get_summary();
        log.close();
        m_pstats.update_stats(pstats_cur, stats.batch_timers);
        record_injection_trace(m_prune_level, seg_idx_cur, threshold);
        if (m_cfg.get_late_archive_top_k() > 0) {
            record_late_archive(m_prune_level);
        }
        if (circular) {
            m_pstats.update_circular(search::CircularStageCounts{
                .level            = m_prune_level,
                .n_leaves_snap    = basis_counts[0],
                .n_leaves_crackle = basis_counts[1]});
        }
        if (stats.n_harvested > 0) {
            spdlog::debug("Pruning level {:3d}: harvested {} candidate(s) "
                          "(run total {}, recorded {}, mask cells {})",
                          m_prune_level, stats.n_harvested, m_n_harvested_total,
                          m_harvest.size(), m_mask.count());
        }

        // Check if no survivors
        if (world_tree.get_size() == 0) {
            m_prune_complete = true;
            spdlog::debug("Pruning run complete at level {} - no survivors",
                          m_prune_level);
            return;
        }
    }

    // Iteration flow: Branch -> Validate -> Resolve -> Load/Shift/Add -> Score
    // -> Filter -> Transform -> Add to buffer.
    // Buffer manages space via trimming; advances consumption post-batch.
    void execute_iteration_batched(std::span<const FoldType> ffa_fold,
                                   SizeType seg_idx_cur,
                                   float threshold,
                                   search::PruneIterationStats& stats) {
        auto& ws         = get_workspace();
        auto& world_tree = ws.world_tree;
        auto& prune_ws   = ws.prune;
        auto& branch_ws  = ws.branch;

        // Get coordinates
        const auto coord_init = m_snail_scheme.get_coord(0);
        const auto coord_prev = m_snail_scheme.get_coord(m_prune_level - 1);
        const auto coord_next = m_snail_scheme.get_coord(m_prune_level);
        const auto coord_cur  = m_snail_scheme.get_current_coord(m_prune_level);
        const auto coord_add  = m_snail_scheme.get_segment_coord(m_prune_level);

        // Load fold segment for current level
        const auto ffa_fold_segment =
            m_prune_funcs->load_segment(ffa_fold, seg_idx_cur);

        auto current_threshold = threshold;

        const auto n_branches = world_tree.get_size_old();
        const auto batch_size =
            std::max<SizeType>(1, std::min(m_batch_size, n_branches));

        // RFI-control state for this level
        const auto leaves_stride     = world_tree.get_leaves_stride();
        const bool veto_active       = veto_enabled_at_level(m_prune_level);
        const auto harvest_threshold = get_harvest_threshold(m_prune_level);
        const bool harvest_active    = is_harvest_enabled(harvest_threshold);
        // The post-score pass is only needed when it can remove leaves; the
        // mask itself is applied before shift-add (and only grows here through
        // harvesting).
        const bool post_score_active = veto_active || harvest_active;

        const bool is_wlse =
            detection::is_wlse_score_mode(m_cfg.get_score_mode());
        const float wlse_tau =
            is_wlse ? detection::detail::wlse_stage_tau(
                          m_cfg.get_target_snr(), m_prune_level - 1,
                          m_threshold_scheme.size(), m_cfg.get_wlse_tau_scale())
                    : 0.0F;
        // Carry raw M_max alongside S_wlse whenever harvest or impulsive veto
        // can inspect scores (impulsive veto needs parent M_max at all levels).
        const bool veto_configured = m_rfi != nullptr && m_rfi->impulsive_veto;
        const bool track_report_scores =
            is_wlse && (post_score_active || veto_configured);
        if (track_report_scores &&
            m_branched_report_scores.size() < prune_ws.max_branched_leaves) {
            m_branched_report_scores.resize(prune_ws.max_branched_leaves);
        }

        timing::SimpleTimer timer;

        // Process branches in batches
        // Process branches in potentially split batches to handle wraps
        SizeType total_processed = 0;
        while (total_processed < n_branches) {
            const SizeType remaining       = n_branches - total_processed;
            const SizeType this_batch_size = std::min(batch_size, remaining);
            // Get contiguous span; it may be smaller if wrap occurs
            // Read from the beginning of unconsumed data
            auto [leaves_tree_span, current_batch_size] =
                world_tree.get_leaves_span(this_batch_size);
            if (current_batch_size == 0) {
                throw std::runtime_error(
                    fmt::format("Loaded batch size is 0: total_processed={}, "
                                "this_batch_size={}, remaining={}",
                                total_processed, this_batch_size, remaining));
            }
            total_processed += current_batch_size;

            // Branch
            timer.start();
            const auto n_leaves_batch = m_prune_funcs->branch(
                leaves_tree_span, prune_ws.branched_leaves,
                prune_ws.branched_indices, coord_cur, coord_prev,
                current_batch_size, branch_ws);
            stats.batch_timers["branch"] += timer.stop();
            stats.n_leaves += n_leaves_batch;
            if (n_leaves_batch == 0) {
                world_tree.consume_read(current_batch_size);
                continue;
            }
            error_check::check_less_equal(
                n_leaves_batch, prune_ws.max_branched_leaves,
                "Branch factor exceeded workspace size:n_leaves_batch <= "
                "max_branched_leaves");

            // Validation
            timer.start();
            const auto n_leaves_after_validation = m_prune_funcs->validate(
                prune_ws.branched_leaves, prune_ws.branched_indices, coord_cur,
                n_leaves_batch);
            stats.batch_timers["validate"] += timer.stop();
            if (n_leaves_after_validation == 0) {
                world_tree.consume_read(current_batch_size);
                continue;
            }

            // Resolve
            timer.start();
            m_prune_funcs->resolve(
                prune_ws.branched_leaves, prune_ws.branched_param_idx,
                prune_ws.branched_phase_shift, coord_add, coord_cur, coord_init,
                n_leaves_after_validation);
            stats.batch_timers["resolve"] += timer.stop();
            stats.n_leaves_resolved += n_leaves_after_validation;

            // Pulsar mask: drop leaves resolving to a masked base-grid cell
            // before the expensive shift-add and scoring stages.
            auto n_leaves_active = n_leaves_after_validation;
            if (!m_mask.empty()) {
                timer.start();
                n_leaves_active = m_mask.filter_resolved(
                    prune_ws.branched_leaves, prune_ws.branched_indices,
                    prune_ws.branched_param_idx, prune_ws.branched_phase_shift,
                    leaves_stride, n_leaves_after_validation);
                stats.n_leaves_masked +=
                    n_leaves_after_validation - n_leaves_active;
                stats.batch_timers["rfi"] += timer.stop();
            }
            stats.n_leaves_phy += n_leaves_active;
            if (n_leaves_active == 0) {
                world_tree.consume_read(current_batch_size);
                continue;
            }

            // Stage-consistency veto needs the parent score of each leaf;
            // gather it now while branched_indices still holds tree origins
            // (score_and_filter overwrites them with passing local ids).
            const auto physical_start_idx = world_tree.get_physical_start_idx();
            const auto capacity           = world_tree.get_capacity();
            if (veto_active) {
                timer.start();
                gather_parent_scores(
                    is_wlse ? world_tree.get_scores_ep()
                            : world_tree.get_scores(),
                    prune_ws.branched_indices, prune_ws.branched_parent_scores,
                    n_leaves_active, physical_start_idx, capacity);
                stats.batch_timers["rfi"] += timer.stop();
            }

            // Load, shift, add (tree origins to physical indices), score and
            // filter, tile by tile; only passing folds are stored. When every
            // leaf of the batch would fit in the tree and no post-score pass
            // can drop a passing leaf, the passing folds go straight into the
            // free tree slots in append order (what add_batch_scattered's
            // fast path would store), and only leaves and scores are copied
            // afterwards.
            const bool direct_folds =
                !post_score_active &&
                world_tree.get_space_left() >= n_leaves_active;
            const core::PassingFolds<FoldType> passing_folds =
                direct_folds
                    ? core::PassingFolds<
                          FoldType>{.data =
                                        world_tree.get_folds_writable().data(),
                                    .ring_start = world_tree.get_write_head(),
                                    .ring_capacity = capacity}
                    : core::PassingFolds<FoldType>{
                          .data = prune_ws.branched_folds.data()};
            timer.start();
            const std::span<float> report_span =
                track_report_scores ? std::span<float>(m_branched_report_scores)
                                          .first(n_leaves_active)
                                    : std::span<float>{};
            SizeType n_leaves_passing = m_prune_funcs->shift_add_score(
                world_tree.get_folds(), prune_ws.branched_indices,
                ffa_fold_segment, prune_ws.branched_param_idx,
                prune_ws.branched_phase_shift, passing_folds,
                prune_ws.branched_scores, current_threshold, n_leaves_active,
                physical_start_idx, capacity, wlse_tau, report_span);
            auto const branched_scores_span =
                std::span<const float>(prune_ws.branched_scores)
                    .first(n_leaves_active);
            const auto [min_it, max_it] =
                std::ranges::minmax_element(branched_scores_span);
            stats.score_min = std::min(stats.score_min, *min_it);
            stats.score_max = std::max(stats.score_max, *max_it);
            stats.batch_timers["score"] += timer.stop();

            // Veto and early harvest on the passing list (index-only work)
            if (post_score_active && n_leaves_passing > 0) {
                timer.start();
                n_leaves_passing = apply_rfi_post_score(
                    prune_ws, coord_cur, seg_idx_cur, veto_active,
                    harvest_threshold, n_leaves_passing, stats);
                stats.batch_timers["rfi"] += timer.stop();
            }

            if (n_leaves_passing == 0) {
                world_tree.consume_read(current_batch_size);
                continue;
            }
            error_check::check_less_equal(
                n_leaves_passing, prune_ws.max_branched_leaves,
                "n_leaves_passing <= max_branched_leaves");

            // Transform
            timer.start();
            m_prune_funcs->transform(prune_ws.branched_leaves,
                                     prune_ws.branched_indices, coord_next,
                                     coord_cur, n_leaves_passing);
            stats.batch_timers["transform"] += timer.stop();

            // Add batch to output suggestions
            timer.start();
            const std::span<const float> tree_report_span =
                (is_wlse && veto_configured)
                    ? std::span<const float>(m_branched_report_scores)
                          .first(n_leaves_active)
                    : std::span<const float>{};
            if (direct_folds) {
                world_tree.add_batch_scattered_prefolded(
                    prune_ws.branched_leaves, prune_ws.branched_scores,
                    prune_ws.branched_indices, n_leaves_passing,
                    tree_report_span);
            } else {
                current_threshold = world_tree.add_batch_scattered(
                    prune_ws.branched_leaves, prune_ws.branched_folds,
                    prune_ws.branched_scores, prune_ws.branched_indices,
                    current_threshold, n_leaves_passing,
                    m_cfg.get_overflow_keep_fraction(), tree_report_span);
            }
            stats.batch_timers["batch_add"] += timer.stop();
            // Notify the buffer that a batch of the old suggestions has been
            // consumed
            world_tree.consume_read(current_batch_size);
        }
    }

    // Gather the tree score of the parent of each branched leaf. Uses the same
    // logical -> physical circular index mapping as shift_add.
    static void gather_parent_scores(std::span<const float> tree_scores,
                                     std::span<const SizeType> origins,
                                     std::span<float> parent_scores,
                                     SizeType n_leaves,
                                     SizeType physical_start_idx,
                                     SizeType capacity) noexcept {
        for (SizeType i = 0; i < n_leaves; ++i) {
            const auto logical = origins[i] + physical_start_idx;
            const auto physical =
                logical < capacity ? logical : logical - capacity;
            parent_scores[i] = tree_scores[physical];
        }
    }

    /**
     * @brief Veto and early-harvest over passing leaves.
     *
     * @details Operates on `branched_indices[0..n_passing)`, which after
     * score_and_filter() holds the local ids of the leaves above threshold.
     * Leaves are sorted by score descending so the brightest member of a
     * cluster is harvested. Then: (1) drop if the cell is already masked,
     * (2) drop if the stage-consistency veto fires, (3) harvest leaves at or
     * above the harvest threshold. The index list is compacted in place so that
     * transform()/add_batch_scattered() only see survivors.
     *
     * @return Number of surviving leaves.
     */
    SizeType apply_rfi_post_score(memory::PruneWorkspace<FoldType>& prune_ws,
                                  std::pair<double, double> coord_cur,
                                  SizeType seg_idx_cur,
                                  bool veto_active,
                                  float harvest_threshold,
                                  SizeType n_passing,
                                  search::PruneIterationStats& stats) {
        auto& indices = prune_ws.branched_indices;
        const auto& scores =
            detection::is_wlse_score_mode(m_cfg.get_score_mode())
                ? m_branched_report_scores
                : prune_ws.branched_scores;
        const auto& parents   = prune_ws.branched_parent_scores;
        const auto& param_idx = prune_ws.branched_param_idx;
        const auto n_seg      = m_prune_level; // segments in the parent
        const bool harvest_on = is_harvest_enabled(harvest_threshold);
        const auto n_cells    = m_mask.get_n_cells();

        auto const first = indices.begin();
        auto const last  = first + static_cast<std::ptrdiff_t>(n_passing);
        std::stable_sort(first, last, [&](SizeType lhs, SizeType rhs) {
            return scores[lhs] > scores[rhs];
        });

        auto const cell_masked = [&](SizeType local_idx) {
            if (!harvest_on) {
                return false;
            }
            const auto cell = param_idx[local_idx];
            return cell < n_cells && m_mask.is_masked(cell);
        };

        // (1) already-masked cells, (2) impulsive veto
        SizeType write = 0;
        for (SizeType k = 0; k < n_passing; ++k) {
            const auto idx = indices[k];
            if (cell_masked(idx)) {
                continue;
            }
            if (veto_active &&
                is_impulsive_segment(scores[idx], parents[idx], n_seg,
                                     m_rfi->impulsive_kappa,
                                     m_rfi->impulsive_min_snr)) {
                ++stats.n_leaves_vetoed;
                continue;
            }
            indices[write++] = idx;
        }
        n_passing = write;

        // (3) early harvest (mask is live, so same-batch neighbours of a
        // just-harvested source are dropped without a second recording)
        write = 0;
        for (SizeType k = 0; k < n_passing; ++k) {
            const auto idx   = indices[k];
            const auto score = scores[idx];
            if (cell_masked(idx)) {
                continue;
            }
            if (harvest_on && score >= harvest_threshold) {
                harvest_leaf(prune_ws, idx, score, coord_cur, seg_idx_cur);
                ++stats.n_harvested;
                continue;
            }
            indices[write++] = idx;
        }
        return write;
    }

    /// Record a harvested leaf from the branch workspace and extend the mask.
    void harvest_leaf(const memory::PruneWorkspace<FoldType>& prune_ws,
                      SizeType idx,
                      float score,
                      std::pair<double, double> coord_cur,
                      SizeType seg_idx_cur) {
        const auto leaves_stride = prune_ws.leaves_stride;
        const auto folds_stride  = prune_ws.folds_stride;
        const auto leaf_src = std::span<const double>(prune_ws.branched_leaves)
                                  .subspan(idx * leaves_stride, leaves_stride);
        const auto fold_src = std::span<const FoldType>(prune_ws.branched_folds)
                                  .subspan(idx * folds_stride, folds_stride);
        harvest_candidate(leaf_src, fold_src, score, coord_cur, seg_idx_cur);
    }

    /// Convert a leaf to physical parameters, record it, and widen the mask.
    void harvest_candidate(std::span<const double> leaf,
                           std::span<const FoldType> fold,
                           float score,
                           std::pair<double, double> coord_cur,
                           SizeType seg_idx_cur) {
        constexpr SizeType kParamStride = 2U;
        const auto n_params             = m_cfg.get_nparams();

        std::ranges::copy(leaf, m_leaf_scratch.begin());
        m_prune_funcs->report(m_leaf_scratch, coord_cur, 1);
        const auto a = m_leaf_scratch[(n_params - 2) * kParamStride];
        const auto da =
            std::abs(m_leaf_scratch[((n_params - 2) * kParamStride) + 1]);
        const auto f = m_leaf_scratch[(n_params - 1) * kParamStride];
        const auto df =
            std::abs(m_leaf_scratch[((n_params - 1) * kParamStride) + 1]);
        const auto t_ref = coord_cur.first;

        const auto a_lim = m_cfg.get_param_limits()[n_params - 2];
        const auto a_max = std::max(std::abs(a_lim.min), std::abs(a_lim.max));
        const auto window =
            make_harvest_window(f, a, df, da, t_ref, get_tobs_scheme(),
                                m_rfi->harvest_mask_ntiles, a_max);
        m_mask.add_window(window, m_rfi->n_harmonics,
                          m_rfi->fractional_harmonics);
        ++m_n_harvested_total;

        if (m_harvest.size() < m_rfi->max_harvests) {
            if (m_harvest.empty()) {
                // One allocation of the cap: bounded, and what the EP
                // planner budgets per worker (ep_harvest_bytes).
                m_harvest.reserve(m_rfi->max_harvests);
            }
            m_harvest.push(m_leaf_scratch, fold, score, m_prune_level,
                           seg_idx_cur, t_ref);
            if (m_harvest.size() <= kMaxHarvestLogLines) {
                spdlog::info("Pruning level {:3d}: harvested candidate "
                             "score {:.2f}, f = {:.9f} Hz, a = {:.4e} m/s^2 "
                             "(t_ref = {:.1f} s)",
                             m_prune_level, score, f, a, t_ref);
            }
        }
    }

    void record_late_archive(SizeType level) {
        const SizeType top_k = m_cfg.get_late_archive_top_k();
        const SizeType nsegs = m_ffa_plan.get_nsegments_active();
        if (top_k == 0 || level < m_late_archive.start_level ||
            level + 1 >= nsegs) {
            return;
        }
        const auto& world_tree = get_workspace().world_tree;
        if (world_tree.get_size() == 0) {
            return;
        }
        const auto scores_cv    = world_tree.get_scores_circular_view();
        const auto leaves_cv    = world_tree.get_leaves_circular_view();
        const auto folds_cv     = world_tree.get_folds_circular_view();
        const SizeType l_stride = world_tree.get_leaves_stride();
        const SizeType f_stride = world_tree.get_folds_stride();
        const auto top_idx      = search::detail::select_top_k_indices(
            scores_cv.first, scores_cv.second, top_k, leaves_cv.first,
            leaves_cv.second, l_stride);
        if (top_idx.empty()) {
            return;
        }
        const SizeType n1 = scores_cv.first.size();
        auto& bucket      = m_late_archive.buckets[level];
        bucket.count      = top_idx.size();
        bucket.leaves.resize(bucket.count * l_stride);
        bucket.folds.resize(bucket.count * f_stride);
        bucket.scores.resize(bucket.count);
        for (SizeType i = 0; i < bucket.count; ++i) {
            const SizeType idx = top_idx[i];
            if (idx < n1) {
                std::copy_n(leaves_cv.first.data() + (idx * l_stride), l_stride,
                            bucket.leaves.data() + (i * l_stride));
                std::copy_n(folds_cv.first.data() + (idx * f_stride), f_stride,
                            bucket.folds.data() + (i * f_stride));
                bucket.scores[i] = scores_cv.first[idx];
            } else {
                const SizeType j = idx - n1;
                std::copy_n(leaves_cv.second.data() + (j * l_stride), l_stride,
                            bucket.leaves.data() + (i * l_stride));
                std::copy_n(folds_cv.second.data() + (j * f_stride), f_stride,
                            bucket.folds.data() + (i * f_stride));
                bucket.scores[i] = scores_cv.second[j];
            }
        }
    }

    struct RescuedLeaves {
        std::vector<double> leaves;
        std::vector<FoldType> folds;
        std::vector<float> scores;
        std::vector<float> scores_ep;
        SizeType count{0};
    };

    RescuedLeaves
    extend_late_archive(std::span<const FoldType> ffa_fold,
                        search::detail::LateArchive<FoldType>& archive) {
        RescuedLeaves out;
        const SizeType nsegments = m_ffa_plan.get_nsegments_active();
        if (nsegments < 2 || archive.empty()) {
            return out;
        }
        auto& ws                = get_workspace();
        auto& world_tree        = ws.world_tree;
        auto& prune_ws          = ws.prune;
        auto& branch_ws         = ws.branch;
        const SizeType l_stride = world_tree.get_leaves_stride();
        const SizeType f_stride = world_tree.get_folds_stride();
        const auto coord_init   = m_snail_scheme.get_coord(0);

        std::vector<double> front_leaves;
        std::vector<FoldType> front_folds;
        std::vector<float> front_ep_scores;
        SizeType front_count = 0;
        std::vector<double> next_leaves;
        std::vector<FoldType> next_folds;
        std::vector<float> next_ep_scores;
        std::vector<SizeType> pass_idx;

        for (SizeType lvl = archive.start_level + 1; lvl < nsegments; ++lvl) {
            loki::check_interrupt();
            auto& bucket = archive.buckets[lvl - 1];
            if (bucket.count > 0) {
                front_leaves.insert(front_leaves.end(), bucket.leaves.begin(),
                                    bucket.leaves.end());
                front_folds.insert(front_folds.end(), bucket.folds.begin(),
                                   bucket.folds.end());
                front_ep_scores.insert(front_ep_scores.end(), bucket.count,
                                       0.0F);
                front_count += bucket.count;
                std::vector<double>().swap(bucket.leaves);
                std::vector<FoldType>().swap(bucket.folds);
                std::vector<float>().swap(bucket.scores);
                bucket.count = 0;
            }
            if (front_count == 0) {
                continue;
            }
            const auto coord_prev = m_snail_scheme.get_coord(lvl - 1);
            const auto coord_cur  = m_snail_scheme.get_current_coord(lvl);
            const auto coord_next = m_snail_scheme.get_coord(lvl);
            const auto coord_add  = m_snail_scheme.get_segment_coord(lvl);
            const auto seg_idx    = m_snail_scheme.get_segment_idx(lvl);
            const auto ffa_seg = m_prune_funcs->load_segment(ffa_fold, seg_idx);

            next_leaves.clear();
            next_folds.clear();
            next_ep_scores.clear();
            SizeType next_count = 0;
            const SizeType batch_cap =
                std::max<SizeType>(1, std::min(m_batch_size, front_count));
            for (SizeType off = 0; off < front_count; off += batch_cap) {
                const SizeType n_in = std::min(batch_cap, front_count - off);
                auto batch_leaves =
                    std::span<double>(front_leaves)
                        .subspan(off * l_stride, n_in * l_stride);
                auto batch_folds =
                    std::span<const FoldType>(front_folds)
                        .subspan(off * f_stride, n_in * f_stride);

                const SizeType n_branch = m_prune_funcs->branch(
                    batch_leaves, prune_ws.branched_leaves,
                    prune_ws.branched_indices, coord_cur, coord_prev, n_in,
                    branch_ws);
                if (n_branch == 0) {
                    continue;
                }
                const SizeType n_val = m_prune_funcs->validate(
                    prune_ws.branched_leaves, prune_ws.branched_indices,
                    coord_cur, n_branch);
                if (n_val == 0) {
                    continue;
                }
                m_prune_funcs->resolve(prune_ws.branched_leaves,
                                       prune_ws.branched_param_idx,
                                       prune_ws.branched_phase_shift, coord_add,
                                       coord_cur, coord_init, n_val);
                SizeType n_act = n_val;
                if (!m_mask.empty()) {
                    n_act = m_mask.filter_resolved(
                        prune_ws.branched_leaves, prune_ws.branched_indices,
                        prune_ws.branched_param_idx,
                        prune_ws.branched_phase_shift, l_stride, n_val);
                    if (n_act == 0) {
                        continue;
                    }
                }
                m_prune_funcs->shift_add(
                    batch_folds, prune_ws.branched_indices, ffa_seg,
                    prune_ws.branched_param_idx, prune_ws.branched_phase_shift,
                    prune_ws.branched_folds, n_act, 0, n_in);
                pass_idx.resize(n_act);
                const bool is_wlse =
                    detection::is_wlse_score_mode(m_cfg.get_score_mode());
                const float lvl_wlse_tau =
                    (is_wlse && !m_threshold_scheme.empty())
                        ? detection::detail::wlse_stage_tau(
                              m_cfg.get_target_snr(), lvl - 1,
                              m_threshold_scheme.size(),
                              m_cfg.get_wlse_tau_scale())
                        : 0.0F;
                (void)m_prune_funcs->score_and_filter(
                    prune_ws.branched_folds, prune_ws.branched_scores, pass_idx,
                    -1e30F, n_act, lvl_wlse_tau);

                auto winners = search::detail::select_greedy_winners(
                    std::span<const SizeType>(prune_ws.branched_indices)
                        .first(n_act),
                    std::span<const float>(prune_ws.branched_scores)
                        .first(n_act),
                    {}, n_in, n_act);
                if (winners.empty()) {
                    continue;
                }
                m_prune_funcs->transform(prune_ws.branched_leaves, winners,
                                         coord_next, coord_cur, winners.size());
                const SizeType old_l = next_leaves.size();
                const SizeType old_f = next_folds.size();
                next_leaves.resize(old_l + (winners.size() * l_stride));
                next_folds.resize(old_f + (winners.size() * f_stride));
                for (SizeType i = 0; i < winners.size(); ++i) {
                    const SizeType c = winners[i];
                    std::copy_n(
                        prune_ws.branched_leaves.data() + (c * l_stride),
                        l_stride, next_leaves.data() + old_l + (i * l_stride));
                    std::copy_n(prune_ws.branched_folds.data() + (c * f_stride),
                                f_stride,
                                next_folds.data() + old_f + (i * f_stride));
                    next_ep_scores.push_back(prune_ws.branched_scores[c]);
                }
                next_count += winners.size();
            }
            front_leaves.swap(next_leaves);
            front_folds.swap(next_folds);
            front_ep_scores.swap(next_ep_scores);
            front_count = next_count;
        }
        archive.clear();
        if (front_count == 0) {
            return out;
        }

        // Deduplicate converged trajectories before final ascend.
        const auto uniq = search::detail::deduplicate_leaves(
            front_leaves, front_count, l_stride);
        if (uniq.size() < front_count) {
            std::vector<double> dedup_l(uniq.size() * l_stride);
            std::vector<FoldType> dedup_f(uniq.size() * f_stride);
            std::vector<float> dedup_s(uniq.size());
            for (SizeType i = 0; i < uniq.size(); ++i) {
                std::copy_n(front_leaves.data() + (uniq[i] * l_stride),
                            l_stride, dedup_l.data() + (i * l_stride));
                std::copy_n(front_folds.data() + (uniq[i] * f_stride), f_stride,
                            dedup_f.data() + (i * f_stride));
                dedup_s[i] = front_ep_scores[uniq[i]];
            }
            front_leaves.swap(dedup_l);
            front_folds.swap(dedup_f);
            front_ep_scores.swap(dedup_s);
            front_count = uniq.size();
        }

        const SizeType final_lvl = nsegments - 1;
        const auto coord_mid     = m_snail_scheme.get_coord(final_lvl);
        const auto seg_coords =
            m_snail_scheme.get_segment_coords_so_far(final_lvl);
        std::vector<float> front_scores = std::move(front_ep_scores);
        std::vector<float> front_scores_ep(front_count, 0.0F);
        const SizeType ascend_cap =
            std::max<SizeType>(1, std::min(m_batch_size, front_count));
        for (SizeType off = 0; off < front_count; off += ascend_cap) {
            const SizeType chunk = std::min(ascend_cap, front_count - off);
            m_prune_funcs->ascend(
                ffa_fold,
                std::span<const double>(front_leaves)
                    .subspan(off * l_stride, chunk * l_stride),
                std::span<FoldType>(front_folds)
                    .subspan(off * f_stride, chunk * f_stride),
                std::span<float>(front_scores).subspan(off, chunk),
                std::span<float>(front_scores_ep).subspan(off, chunk),
                seg_coords.first, seg_coords.second, coord_mid,
                prune_ws.branched_param_idx, prune_ws.branched_phase_shift,
                chunk);
        }

        const float final_thresh = m_threshold_scheme.empty()
                                       ? static_cast<float>(m_cfg.get_snr_min())
                                       : m_threshold_scheme.back();
        const bool is_wlse_final =
            detection::is_wlse_score_mode(m_cfg.get_score_mode()) &&
            !m_threshold_scheme.empty();
        std::vector<float> front_wlse;
        if (is_wlse_final) {
            front_wlse.resize(front_count, 0.0F);
            const float final_tau = detection::detail::wlse_stage_tau(
                m_cfg.get_target_snr(), m_threshold_scheme.size() - 1,
                m_threshold_scheme.size(), m_cfg.get_wlse_tau_scale());
            m_prune_funcs->score_folds_wlse(front_folds, front_wlse,
                                            front_count, final_tau);
        }
        std::vector<SizeType> kept;
        kept.reserve(front_count);
        for (SizeType i = 0; i < front_count; ++i) {
            const float gate_score =
                is_wlse_final ? front_wlse[i] : front_scores[i];
            if (gate_score >= final_thresh) {
                kept.push_back(i);
            }
        }
        if (kept.empty()) {
            return out;
        }
        std::sort(kept.begin(), kept.end(), [&](SizeType a, SizeType b) {
            if (front_scores[a] != front_scores[b]) {
                return front_scores[a] > front_scores[b];
            }
            return search::detail::leaf_bytes_less(
                front_leaves.data() + (a * l_stride),
                front_leaves.data() + (b * l_stride), l_stride);
        });

        out.count = kept.size();
        out.leaves.resize(out.count * l_stride);
        out.folds.resize(out.count * f_stride);
        out.scores.resize(out.count);
        out.scores_ep.resize(out.count);
        for (SizeType i = 0; i < out.count; ++i) {
            const SizeType k = kept[i];
            std::copy_n(front_leaves.data() + (k * l_stride), l_stride,
                        out.leaves.data() + (i * l_stride));
            std::copy_n(front_folds.data() + (k * f_stride), f_stride,
                        out.folds.data() + (i * f_stride));
            out.scores[i]    = front_scores[k];
            out.scores_ep[i] = front_scores_ep[k];
        }
        return out;
    }

    void
    apply_late_archive_single(std::span<const FoldType> ffa_fold,
                              search::detail::LateArchive<FoldType>& archive) {
        auto rescued = extend_late_archive(ffa_fold, archive);
        if (rescued.count == 0) {
            return;
        }
        auto& world_tree         = get_workspace().world_tree;
        const SizeType l_stride  = world_tree.get_leaves_stride();
        const SizeType f_stride  = world_tree.get_folds_stride();
        const SizeType final_lvl = m_ffa_plan.get_nsegments_active() - 1;
        const float final_thresh = m_threshold_scheme.empty()
                                       ? static_cast<float>(m_cfg.get_snr_min())
                                       : m_threshold_scheme.back();

        if (!m_prune_complete && world_tree.get_size() > 0) {
            const auto existing = world_tree.get_leaves_circular_view();
            const auto novel    = search::detail::filter_out_existing_leaves(
                rescued.leaves, rescued.count, existing.first, existing.second,
                l_stride);
            if (novel.empty()) {
                return;
            }
            if (novel.size() < rescued.count) {
                RescuedLeaves filtered;
                filtered.count = novel.size();
                filtered.leaves.resize(filtered.count * l_stride);
                filtered.folds.resize(filtered.count * f_stride);
                filtered.scores.resize(filtered.count);
                filtered.scores_ep.resize(filtered.count);
                for (SizeType i = 0; i < filtered.count; ++i) {
                    const SizeType k = novel[i];
                    std::copy_n(rescued.leaves.data() + (k * l_stride),
                                l_stride,
                                filtered.leaves.data() + (i * l_stride));
                    std::copy_n(rescued.folds.data() + (k * f_stride), f_stride,
                                filtered.folds.data() + (i * f_stride));
                    filtered.scores[i]    = rescued.scores[k];
                    filtered.scores_ep[i] = rescued.scores_ep[k];
                }
                rescued = std::move(filtered);
            }
        } else {
            world_tree.reset();
            m_prune_level    = final_lvl;
            m_prune_complete = false;
        }
        const SizeType added = world_tree.append_ascended(
            rescued.leaves, rescued.folds, rescued.scores, rescued.scores_ep,
            rescued.count);
        if (added > 0) {
            spdlog::debug(
                "Late archive: rescued {} leaf/leaves above threshold {:.2f} "
                "(max S/N {:.2f})",
                added, final_thresh, rescued.scores[0]);
            if (m_truth != nullptr) {
                search::PruneStatsCollection rescued_stats;
                rescued_stats.update_injection_trace(
                    search::detail::trace_rescued_leaves(
                        *m_truth, rescued.leaves, rescued.scores_ep, added,
                        m_cfg.get_nparams(), l_stride, final_lvl,
                        m_snail_scheme.get_segment_idx(final_lvl),
                        m_snail_scheme.get_coord(final_lvl).first,
                        final_thresh));
                m_pstats.merge_slice(rescued_stats, /*sum_resolved=*/false);
            }
        }
    }

    void
    apply_late_archive_merged(std::span<const FoldType> ffa_fold,
                              search::detail::LateArchive<FoldType>& archive,
                              SliceResults& merged) {
        auto rescued = extend_late_archive(ffa_fold, archive);
        if (rescued.count == 0) {
            return;
        }
        auto& world_tree         = get_workspace().world_tree;
        const SizeType l_stride  = world_tree.get_leaves_stride();
        const SizeType final_lvl = m_ffa_plan.get_nsegments_active() - 1;
        const float final_thresh = m_threshold_scheme.empty()
                                       ? static_cast<float>(m_cfg.get_snr_min())
                                       : m_threshold_scheme.back();

        // Compute final widths and transform rescued leaves to the midpoint,
        // matching finalize_survivors() on the main tree.
        std::vector<std::uint32_t> widths;
        if (m_poly_basis == "taylor") {
            widths.resize(rescued.count);
            m_prune_funcs->final_widths(rescued.folds, widths);
        }
        // The injection trace is taken before the leaves move to the
        // reporting epoch, as on the unsliced path and on CUDA.
        std::vector<double> pre_report;
        if (m_truth != nullptr) {
            pre_report = rescued.leaves;
        }
        const auto coord_mid = m_snail_scheme.get_coord(final_lvl);
        search::detail::check_report_epoch(m_cfg, coord_mid.first,
                                           "EPMultiPass::report");
        m_prune_funcs->report(rescued.leaves, coord_mid, rescued.count);

        const auto novel =
            merged.scratch ? merged.scratch->filter_new_leaves(rescued.leaves,
                                                               rescued.count)
                           : search::detail::filter_out_existing_leaves(
                                 rescued.leaves, rescued.count, merged.leaves,
                                 {}, l_stride);
        if (novel.empty()) {
            return;
        }
        std::vector<double> new_leaves(novel.size() * l_stride);
        std::vector<float> new_scores(novel.size());
        std::vector<float> new_scores_ep(novel.size());
        std::vector<std::uint32_t> new_widths;
        if (!widths.empty()) {
            new_widths.resize(novel.size());
        }
        for (SizeType i = 0; i < novel.size(); ++i) {
            const SizeType k = novel[i];
            std::copy_n(rescued.leaves.data() + (k * l_stride), l_stride,
                        new_leaves.data() + (i * l_stride));
            new_scores[i]    = rescued.scores[k];
            new_scores_ep[i] = rescued.scores_ep[k];
            if (!widths.empty()) {
                new_widths[i] = widths[k];
            }
        }

        if (!merged.scratch &&
            merged.scores.size() + novel.size() <= m_spill_rows) {
            merged.leaves.insert(merged.leaves.end(), new_leaves.begin(),
                                 new_leaves.end());
            merged.scores.insert(merged.scores.end(), new_scores.begin(),
                                 new_scores.end());
            merged.scores_ep.insert(merged.scores_ep.end(),
                                    new_scores_ep.begin(), new_scores_ep.end());
            merged.widths.insert(merged.widths.end(), new_widths.begin(),
                                 new_widths.end());
        } else {
            if (!merged.scratch) {
                merged.scratch = std::make_unique<search::detail::SliceScratch>(
                    merged.scratch_stem, l_stride);
                merged.scratch->append_leaves(merged.leaves);
                merged.scratch->append_scores(merged.scores);
                merged.scratch->append_scores_ep(merged.scores_ep);
                merged.scratch->append_widths(merged.widths);
                std::vector<double>().swap(merged.leaves);
                std::vector<float>().swap(merged.scores);
                std::vector<float>().swap(merged.scores_ep);
                std::vector<std::uint32_t>().swap(merged.widths);
            }
            merged.scratch->append_leaves(new_leaves);
            merged.scratch->append_scores(new_scores);
            merged.scratch->append_scores_ep(new_scores_ep);
            merged.scratch->append_widths(new_widths);
        }
        merged.prune_level = std::max(merged.prune_level, final_lvl);
        spdlog::debug(
            "Late archive: rescued {} leaf/leaves across slices above "
            "threshold {:.2f} (max S/N {:.2f})",
            novel.size(), final_thresh, new_scores[0]);
        if (m_truth != nullptr) {
            std::vector<double> novel_pre_report(novel.size() * l_stride);
            for (SizeType i = 0; i < novel.size(); ++i) {
                std::copy_n(pre_report.data() + (novel[i] * l_stride), l_stride,
                            novel_pre_report.data() + (i * l_stride));
            }
            // The slices' statistics become the run's in report_merged().
            search::PruneStatsCollection rescued_stats;
            rescued_stats.update_injection_trace(
                search::detail::trace_rescued_leaves(
                    *m_truth, novel_pre_report, new_scores_ep, novel.size(),
                    m_cfg.get_nparams(), l_stride, final_lvl,
                    m_snail_scheme.get_segment_idx(final_lvl),
                    m_snail_scheme.get_coord(final_lvl).first, final_thresh));
            merged.stats.merge_slice(rescued_stats, /*sum_resolved=*/false);
        }
    }
}; // End Prune::Impl definition

// EPMultiPassCpuEngine implementation
template <SupportedFoldType FoldType>
class EPMultiPassCpuEngine : public detail::EPMultiPassEngine<FoldType> {
public:
    // Self-owned workspace constructor
    EPMultiPassCpuEngine(search::PulsarSearchConfig cfg,
                         std::span<const float> threshold_scheme,
                         std::optional<SizeType> n_runs,
                         std::optional<std::vector<SizeType>> ref_segs,
                         std::span<const SizeType> ascend_levels,
                         SizeType max_sugg,
                         SizeType batch_size,
                         std::string_view poly_basis,
                         bool show_progress,
                         PruneRFIConfig rfi_config)
        : m_cfg(cfg.has_explicit_nsegments() ? std::move(cfg)
                                             : cfg.with_ep_default_nsegments()),
          m_threshold_scheme(threshold_scheme.begin(), threshold_scheme.end()),
          m_n_runs(n_runs),
          m_ref_segs(std::move(ref_segs)),
          m_ascend_levels(ascend_levels.begin(), ascend_levels.end()),
          m_max_sugg(max_sugg),
          m_batch_size(batch_size),
          m_poly_basis(poly_basis),
          m_show_progress(show_progress),
          m_rfi_config(std::move(rfi_config)),
          m_ffa_plan(m_cfg),
          m_nthreads(m_cfg.get_nthreads()),
          m_n_workers(
              detail::compute_ep_n_workers(m_nthreads, m_n_runs, m_ref_segs)) {
        // Create branching pattern and branch max
        const auto forecast = m_ffa_plan.forecast_branching(m_poly_basis);
        m_branching_pattern = forecast.mean;
        m_branch_max        = detail::compute_branch_max(forecast.max_children);

        // Allocate workspaces
        const auto nsegments = m_ffa_plan.get_nsegments_active();
        setup_rfi_control(nsegments);
        m_workspace_storage.reserve(m_n_workers);
        const auto ncoords_ffa = m_ffa_plan.get_ncoords().back();
        if constexpr (std::is_same_v<FoldType, ComplexType>) {
            for (SizeType i = 0; i < m_n_workers; ++i) {
                m_workspace_storage.emplace_back(
                    m_batch_size, m_branch_max, m_max_sugg, ncoords_ffa,
                    m_cfg.get_nparams(), m_cfg.get_nbins_f(), nsegments);
            }
        } else {
            for (SizeType i = 0; i < m_n_workers; ++i) {
                m_workspace_storage.emplace_back(
                    m_batch_size, m_branch_max, m_max_sugg, ncoords_ffa,
                    m_cfg.get_nparams(), m_cfg.get_nbins(), nsegments);
            }
        }
        // Validate storage
        error_check::check_greater_equal(
            m_workspace_storage.size(), m_n_workers,
            "EPMultiPass: Allocated workspaces size is less than the number "
            "of workers.");
        // Point at our internal storage
        // INVARIANT: m_workspace_storage must not be modified after
        // m_workspaces is set. Both move and copy of Impl are deleted to
        // enforce this.
        m_workspaces.reserve(m_workspace_storage.size());
        for (auto& ws : m_workspace_storage) {
            m_workspaces.push_back(&ws);
        }

        // Allocate internal FFA resources
        m_ffa_workspace_storage = memory::FFAWorkspaceCPU<FoldType>(m_ffa_plan);
        m_ffa_workspace_ptr     = &m_ffa_workspace_storage;
        m_ffa_fold_storage.resize(m_ffa_plan.get_buffer_size(), FoldType{});
        m_ffa_fold_span = std::span(m_ffa_fold_storage);
    }

    // External workspace constructor
    EPMultiPassCpuEngine(
        std::span<memory::EPWorkspaceCPU<FoldType>* const> external_workspaces,
        search::PulsarSearchConfig cfg,
        std::span<const float> threshold_scheme,
        std::optional<SizeType> n_runs,
        std::optional<std::vector<SizeType>> ref_segs,
        std::span<const SizeType> ascend_levels,
        SizeType max_sugg,
        SizeType batch_size,
        std::string_view poly_basis,
        bool show_progress,
        PruneRFIConfig rfi_config)
        : m_workspaces(external_workspaces.begin(), external_workspaces.end()),
          m_cfg(cfg.has_explicit_nsegments() ? std::move(cfg)
                                             : cfg.with_ep_default_nsegments()),
          m_threshold_scheme(threshold_scheme.begin(), threshold_scheme.end()),
          m_n_runs(n_runs),
          m_ref_segs(std::move(ref_segs)),
          m_ascend_levels(ascend_levels.begin(), ascend_levels.end()),
          m_max_sugg(max_sugg),
          m_batch_size(batch_size),
          m_poly_basis(poly_basis),
          m_show_progress(show_progress),
          m_rfi_config(std::move(rfi_config)),
          m_ffa_plan(m_cfg),
          m_nthreads(m_cfg.get_nthreads()),
          m_n_workers(
              detail::compute_ep_n_workers(m_nthreads, m_n_runs, m_ref_segs)) {
        // Create branching pattern and branch max
        const auto forecast = m_ffa_plan.forecast_branching(m_poly_basis);
        m_branching_pattern = forecast.mean;
        m_branch_max        = detail::compute_branch_max(forecast.max_children);
        // Validate workspaces
        const auto ncoords_ffa = m_ffa_plan.get_ncoords().back();
        const auto nsegments   = m_ffa_plan.get_nsegments_active();
        setup_rfi_control(nsegments);
        error_check::check_greater_equal(
            m_workspaces.size(), m_n_workers,
            "EPMultiPass: Provided external workspaces is less than the "
            "number of workers (min(nthreads, runs)).");
        const SizeType nbins = std::is_same_v<FoldType, ComplexType>
                                   ? m_cfg.get_nbins_f()
                                   : m_cfg.get_nbins();
        for (const auto* ws : m_workspaces) {
            ws->validate(m_batch_size, m_branch_max, m_max_sugg, ncoords_ffa,
                         m_cfg.get_nparams(), nbins, nsegments);
        }

        // Allocate internal FFA resources
        m_ffa_workspace_storage = memory::FFAWorkspaceCPU<FoldType>(m_ffa_plan);
        m_ffa_workspace_ptr     = &m_ffa_workspace_storage;
        m_ffa_fold_storage.resize(m_ffa_plan.get_buffer_size(), FoldType{});
        m_ffa_fold_span = std::span(m_ffa_fold_storage);
    }

    // Fully external pipeline constructor: external EP workspaces, external
    // FFA workspace & fold buffer
    EPMultiPassCpuEngine(
        std::span<memory::EPWorkspaceCPU<FoldType>* const> external_workspaces,
        memory::FFAWorkspaceCPU<FoldType>& external_ffa_workspace,
        std::span<FoldType> external_ffa_fold,
        search::PulsarSearchConfig cfg,
        std::span<const float> threshold_scheme,
        std::optional<SizeType> n_runs,
        std::optional<std::vector<SizeType>> ref_segs,
        std::span<const SizeType> ascend_levels,
        SizeType max_sugg,
        SizeType batch_size,
        std::string_view poly_basis,
        bool show_progress,
        PruneRFIConfig rfi_config)
        : m_workspaces(external_workspaces.begin(), external_workspaces.end()),
          m_ffa_workspace_ptr(&external_ffa_workspace),
          m_ffa_fold_span(external_ffa_fold),
          m_cfg(cfg.has_explicit_nsegments() ? std::move(cfg)
                                             : cfg.with_ep_default_nsegments()),
          m_threshold_scheme(threshold_scheme.begin(), threshold_scheme.end()),
          m_n_runs(n_runs),
          m_ref_segs(std::move(ref_segs)),
          m_ascend_levels(ascend_levels.begin(), ascend_levels.end()),
          m_max_sugg(max_sugg),
          m_batch_size(batch_size),
          m_poly_basis(poly_basis),
          m_show_progress(show_progress),
          m_rfi_config(std::move(rfi_config)),
          m_ffa_plan(m_cfg),
          m_nthreads(m_cfg.get_nthreads()),
          m_n_workers(
              detail::compute_ep_n_workers(m_nthreads, m_n_runs, m_ref_segs)) {
        // Create branching pattern and branch max
        const auto forecast = m_ffa_plan.forecast_branching(m_poly_basis);
        m_branching_pattern = forecast.mean;
        m_branch_max        = detail::compute_branch_max(forecast.max_children);
        // Validate workspaces
        const auto ncoords_ffa = m_ffa_plan.get_ncoords().back();
        const auto nsegments   = m_ffa_plan.get_nsegments_active();
        setup_rfi_control(nsegments);
        error_check::check_greater_equal(
            m_workspaces.size(), m_n_workers,
            "EPMultiPass: Provided external workspaces is less than the "
            "number of workers (min(nthreads, runs)).");
        const SizeType nbins = std::is_same_v<FoldType, ComplexType>
                                   ? m_cfg.get_nbins_f()
                                   : m_cfg.get_nbins();
        for (const auto* ws : m_workspaces) {
            ws->validate(m_batch_size, m_branch_max, m_max_sugg, ncoords_ffa,
                         m_cfg.get_nparams(), nbins, nsegments);
        }

        // Validate external FFA resources
        m_ffa_workspace_ptr->validate(m_ffa_plan);
        error_check::check_greater_equal(
            m_ffa_fold_span.size(), m_ffa_plan.get_buffer_size(),
            "EPMultiPass: Provided external ffa_fold buffer is too small");
    }

    ~EPMultiPassCpuEngine() override                             = default;
    EPMultiPassCpuEngine(const EPMultiPassCpuEngine&)            = delete;
    EPMultiPassCpuEngine& operator=(const EPMultiPassCpuEngine&) = delete;
    EPMultiPassCpuEngine(EPMultiPassCpuEngine&&)                 = delete;
    EPMultiPassCpuEngine& operator=(EPMultiPassCpuEngine&&)      = delete;

    void set_leaf_reduction(
        std::optional<search::detail::LeafReductionSpec> spec) override {
        m_reduction = std::move(spec);
    }

    void set_seed_slices(std::vector<SizeType> f_edges) override {
        search::check_seed_slice_edges(
            f_edges, m_ffa_plan.get_param_counts().back().back());
        m_seed_edges = std::move(f_edges);
    }

    void set_injection_truth(std::optional<InjectionTruth> truth) override {
        if (truth && m_poly_basis != "taylor") {
            throw std::invalid_argument(
                "EPMultiPass: injection tracking requires poly_basis == "
                "'taylor'");
        }
        m_truth = std::move(truth);
    }

    void execute(std::span<const float> ts_e,
                 std::span<const float> ts_v,
                 const std::filesystem::path& outdir,
                 std::string_view file_prefix) override {
        timing::SimpleTimer timer;
        timer.start();
        std::tie(ts_e, ts_v) = search::detail::ep_input_series(
            m_cfg, ts_e, ts_v, "EPMultiPass::execute");
        // Before the FFA, which can take long.
        std::error_code ec;
        std::filesystem::create_directories(outdir, ec);
        if (!std::filesystem::exists(outdir)) {
            throw std::runtime_error(
                fmt::format("EPMultiPass::execute: Failed to create output "
                            "directory '{}': {}",
                            outdir.string(), ec.message()));
        }
        spdlog::debug("EPMultiPass: Initializing with FFA");

        const auto buffer_size = m_ffa_plan.get_buffer_size();
        const auto fold_size   = m_ffa_plan.get_fold_size();
        auto const fold_span   = m_ffa_fold_span.first(buffer_size);
        {
            // The FFA engine is not needed once the fold is computed: free
            // it before pruning, which holds the peak memory.
            const auto ffa = detail::make_ffa_cpu<FoldType>(
                *m_ffa_workspace_ptr, m_cfg, m_show_progress);
            ffa->execute(ts_e, ts_v, fold_span);
        }
        const auto ffa_fold =
            std::span<const FoldType>(fold_span).first(fold_size);

        // Setup output files and directory
        const auto nsegments = m_ffa_plan.get_nsegments_active();
        const std::string filebase =
            fmt::format("{}_pruning_nstages_{}", file_prefix, nsegments);
        const auto log_file =
            (outdir / fmt::format("{}_log.txt", filebase)).lexically_normal();
        const auto result_file =
            (outdir / fmt::format("{}_results.h5", filebase))
                .lexically_normal();

        // Determine ref_segs to process
        auto ref_segs_to_process = utils::determine_ref_segs(
            m_ffa_plan.get_nsegments_ref_pool(m_n_runs, m_ref_segs.has_value()),
            m_n_runs, m_ref_segs);
        spdlog::debug("Starting Pruning for {} runs, with {} threads ({} "
                      "workers)",
                      ref_segs_to_process.size(), m_nthreads, m_n_workers);

        // Initialize log file
        std::ofstream log(log_file);
        log << "Pruning log\n";
        log.close();

        // Write metadata to result file
        auto writer = search::PruneResultWriter(
            result_file, search::PruneResultWriter::Mode::kWrite);
        writer.write_metadata(m_cfg.get_param_names(), nsegments, m_max_sugg,
                              m_threshold_scheme, m_rfi_config);
        // Execute based on thread count
        if (m_nthreads == 1) {
            execute_single_threaded(ffa_fold, ref_segs_to_process, outdir,
                                    log_file, result_file);
        } else {
            execute_multi_threaded(ffa_fold, ref_segs_to_process, outdir,
                                   log_file, result_file);
        }
        const auto ep_time = timer.stop();
        // Write final runtime to result file
        auto writer_final = search::PruneResultWriter(
            result_file, search::PruneResultWriter::Mode::kAppend);
        writer_final.write_runtime(ep_time);
        spdlog::info("Pruning complete in {:.2f} s. Results saved to {}",
                     ep_time, result_file.string());
    }

private:
    // Pool of owned workspaces
    std::vector<memory::EPWorkspaceCPU<FoldType>> m_workspace_storage;
    // One workspace per worker thread: owned (above) or caller-provided.
    std::vector<memory::EPWorkspaceCPU<FoldType>*> m_workspaces;

    // FFA resources (either owned or non-owning external references)
    memory::FFAWorkspaceCPU<FoldType> m_ffa_workspace_storage;
    memory::FFAWorkspaceCPU<FoldType>* m_ffa_workspace_ptr{nullptr};
    std::vector<FoldType> m_ffa_fold_storage;
    std::span<FoldType> m_ffa_fold_span;

    search::PulsarSearchConfig m_cfg;
    std::vector<float> m_threshold_scheme;
    std::optional<SizeType> m_n_runs;
    std::optional<std::vector<SizeType>> m_ref_segs;
    std::vector<SizeType> m_ascend_levels;
    SizeType m_max_sugg;
    SizeType m_batch_size;
    std::string m_poly_basis;
    bool m_show_progress;
    std::optional<search::detail::LeafReductionSpec> m_reduction;
    std::optional<InjectionTruth> m_truth;
    std::vector<SizeType> m_seed_edges;
    PruneRFIConfig m_rfi_config;

    plans::FFAPlan<FoldType> m_ffa_plan;
    int m_nthreads;
    // Workers pruning at the same time: min(nthreads, runs).
    SizeType m_n_workers;
    std::vector<double> m_branching_pattern;
    SizeType m_branch_max{0};
    // Static pulsar mask on the FFA base grid, shared read-only by all runs
    search::GridMask m_mask_base;

    // Safely get the workspace for a specific thread index
    [[nodiscard]] memory::EPWorkspaceCPU<FoldType>&
    get_thread_workspace(SizeType thread_idx = 0) noexcept {
        return *m_workspaces[thread_idx];
    }

    // Validate the RFI configuration and rasterise the static pulsar mask
    // onto the (accel, freq) grid that resolve() snaps to.
    void setup_rfi_control(SizeType nsegments) {
        m_rfi_config.validate(nsegments);
        // Harvest thresholds follow this search's own threshold scheme.
        m_rfi_config = m_rfi_config.expand_harvest(m_threshold_scheme);
        m_rfi_config.validate(nsegments);
        const auto n_params = m_cfg.get_nparams();
        error_check::check_greater_equal(
            n_params, SizeType{2},
            "EPMultiPass: pruning requires at least 2 parameters");
        const auto& counts = m_ffa_plan.get_param_counts().back();
        const auto limits  = m_cfg.get_param_limits();
        m_mask_base =
            search::GridMask(limits[n_params - 2], counts[n_params - 2],
                             limits[n_params - 1], counts[n_params - 1]);
        m_mask_base.add_windows(m_rfi_config.pulsar_mask,
                                m_rfi_config.n_harmonics,
                                m_rfi_config.fractional_harmonics);
        if (m_rfi_config.is_active()) {
            spdlog::info(
                "EPMultiPass: RFI control: {} mask window(s) ({} harmonics{}) "
                "-> {} of {} grid cells masked; harvesting {}; impulsive "
                "veto {}",
                m_rfi_config.pulsar_mask.size(), m_rfi_config.n_harmonics,
                m_rfi_config.fractional_harmonics ? ", fractional" : "",
                m_mask_base.count(), m_mask_base.get_n_cells(),
                m_rfi_config.has_harvest() ? "on" : "off",
                m_rfi_config.impulsive_veto ? "on" : "off");
        }
    }

    void execute_single_threaded(std::span<const FoldType> ffa_fold,
                                 std::span<const SizeType> ref_segs,
                                 const std::filesystem::path& outdir,
                                 const std::filesystem::path& log_file,
                                 const std::filesystem::path& result_file) {
        auto& ws   = get_thread_workspace(0);
        auto prune = PruneImpl<FoldType>(
            ws, m_cfg, m_threshold_scheme, m_max_sugg, m_batch_size,
            m_branch_max, m_poly_basis, m_rfi_config, m_mask_base);
        prune.set_leaf_reduction(m_reduction ? &*m_reduction : nullptr);
        prune.set_seed_slices(m_seed_edges);
        prune.set_injection_truth(m_truth ? &*m_truth : nullptr);
        for (const auto ref_seg : ref_segs) {
            prune.execute(ffa_fold, ref_seg, m_ascend_levels, outdir, log_file,
                          result_file,
                          /*tracker=*/nullptr, /*task_id=*/0, m_show_progress);
        }
    }

    void execute_multi_threaded(std::span<const FoldType> ffa_fold,
                                const std::vector<SizeType>& ref_segs,
                                const std::filesystem::path& outdir,
                                const std::filesystem::path& log_file,
                                const std::filesystem::path& result_file) {
        // Only create progress tracker if show_progress is true
        std::unique_ptr<progress::MultiprocessProgressTracker> tracker;
        if (m_show_progress) {
            tracker = std::make_unique<progress::MultiprocessProgressTracker>(
                "Pruning tree");
            tracker->start();
        }
        // Create thread pool
        BS::thread_pool pool(m_n_workers);

        // Submit tasks for each ref_seg
        std::vector<std::future<void>> futures;
        futures.reserve(ref_segs.size());
        std::vector<int> task_ids;
        task_ids.reserve(ref_segs.size());

        const auto nsegments = m_ffa_plan.get_nsegments_active();
        const auto n_slices =
            m_seed_edges.empty() ? SizeType{1} : m_seed_edges.size() - 1;
        int id = 0;
        for (const auto ref_seg : ref_segs) {
            if (tracker) {
                id = tracker->add_task(
                    fmt::format("Pruning segment {:03d}", ref_seg),
                    (nsegments - 1) * n_slices,
                    /*transient=*/true);
            } else {
                id++;
            }
            task_ids.push_back(id);

            // NOLINTNEXTLINE(bugprone-exception-escape): BS::thread_pool stores it in the future
            auto future = pool.submit_task([this, ref_seg, outdir,
                                            tracker_ptr = tracker.get(), id,
                                            &ffa_fold]() mutable {
                // Runs still queued at an interrupt stop before starting.
                loki::check_interrupt();
                const auto thread_idx = BS::this_thread::get_index().value();
                auto& ws              = get_thread_workspace(thread_idx);
                auto prune            = PruneImpl<FoldType>(
                    ws, m_cfg, m_threshold_scheme, m_max_sugg, m_batch_size,
                    m_branch_max, m_poly_basis, m_rfi_config, m_mask_base);
                prune.set_leaf_reduction(m_reduction ? &*m_reduction : nullptr);
                prune.set_seed_slices(m_seed_edges);
                prune.set_injection_truth(m_truth ? &*m_truth : nullptr);
                // The workers' runs share the in-memory cap: a bright line
                // fills all of them at once.
                prune.set_spill_rows(search::detail::slice_spill_rows() /
                                     m_n_workers);

                prune.execute(
                    ffa_fold, ref_seg, m_ascend_levels, outdir,
                    /*log_file=*/std::nullopt,
                    /*result_file=*/std::nullopt, /*tracker=*/tracker_ptr,
                    /*task_id=*/id, /*show_progress=*/m_show_progress);
            });
            futures.push_back(std::move(future));
        }
        // Wait for all tasks to complete and handle exceptions
        std::vector<std::pair<SizeType, std::string>> errors;
        bool interrupted = false;
        for (size_t i = 0; i < futures.size(); ++i) {
            // Set to false once the run is known to be complete.
            bool failed = true;
            try {
                futures[i].get();
                failed = false;
            } catch (const loki::Interrupted&) {
                interrupted = true;
            } catch (const std::exception& e) {
                const std::string error_msg = fmt::format(
                    "Error in ref_seg {}: {}", ref_segs[i], e.what());
                errors.emplace_back(ref_segs[i], error_msg);
            } catch (...) {
                // Keep draining: every future must be collected.
                errors.emplace_back(ref_segs[i],
                                    fmt::format("Error in ref_seg {}: unknown "
                                                "exception",
                                                ref_segs[i]));
            }
            if (failed) {
                // Not merged: a run may stop halfway through its results.
                std::error_code ec;
                std::filesystem::remove(
                    outdir / fmt::format("tmp_{:03d}_{:02d}_results.h5",
                                         ref_segs[i], task_ids[i]),
                    ec);
            }
        }
        if (tracker) {
            tracker->stop();
        }
        if (!interrupted && errors.empty()) {
            spdlog::debug("All tasks completed successfully.");
            search::merge_prune_result_files(outdir, log_file, result_file);
            return;
        }
        // Keep the completed runs, as the single-threaded path does.
        try {
            search::merge_prune_result_files(outdir, log_file, result_file);
        } catch (const std::exception& e) {
            spdlog::error("Merging the completed runs failed: {}", e.what());
        }
        if (interrupted) {
            throw loki::Interrupted();
        }
        spdlog::warn("Completed with {} errors out of {} tasks.", errors.size(),
                     ref_segs.size());

        // Log errors to file
        std::ofstream log(log_file, std::ios::app);
        for (const auto& [ref_seg, error_msg] : errors) {
            log << fmt::format("Error processing ref_seg {}: {}\n", ref_seg,
                               error_msg);
        }
        log.close();
        spdlog::error("Errors occurred during processing. Last error: {}",
                      errors.back().second);
        throw std::runtime_error(
            fmt::format("Multi-threaded execution failed: {} out of {} tasks "
                        "failed",
                        errors.size(), ref_segs.size()));
    }
}; // End EPMultiPassCpuEngine definition

} // namespace

namespace detail {

template <SupportedFoldType FoldType>
std::unique_ptr<EPMultiPassEngine<FoldType>>
make_ep_cpu(search::PulsarSearchConfig cfg,
            std::span<const float> threshold_scheme,
            std::optional<SizeType> n_runs,
            std::optional<std::vector<SizeType>> ref_segs,
            std::span<const SizeType> ascend_levels,
            SizeType max_sugg,
            SizeType batch_size,
            std::string_view poly_basis,
            bool show_progress,
            PruneRFIConfig rfi_config) {
    return std::make_unique<EPMultiPassCpuEngine<FoldType>>(
        std::move(cfg), threshold_scheme, n_runs, std::move(ref_segs),
        ascend_levels, max_sugg, batch_size, poly_basis, show_progress,
        std::move(rfi_config));
}

template <SupportedFoldType FoldType>
std::unique_ptr<EPMultiPassEngine<FoldType>>
make_ep_cpu(std::span<memory::EPWorkspaceCPU<FoldType>* const> workspaces,
            search::PulsarSearchConfig cfg,
            std::span<const float> threshold_scheme,
            std::optional<SizeType> n_runs,
            std::optional<std::vector<SizeType>> ref_segs,
            std::span<const SizeType> ascend_levels,
            SizeType max_sugg,
            SizeType batch_size,
            std::string_view poly_basis,
            bool show_progress,
            PruneRFIConfig rfi_config) {
    return std::make_unique<EPMultiPassCpuEngine<FoldType>>(
        workspaces, std::move(cfg), threshold_scheme, n_runs,
        std::move(ref_segs), ascend_levels, max_sugg, batch_size, poly_basis,
        show_progress, std::move(rfi_config));
}

template <SupportedFoldType FoldType>
std::unique_ptr<EPMultiPassEngine<FoldType>>
make_ep_cpu(std::span<memory::EPWorkspaceCPU<FoldType>* const> workspaces,
            memory::FFAWorkspaceCPU<FoldType>& ffa_workspace,
            std::span<FoldType> ffa_fold,
            search::PulsarSearchConfig cfg,
            std::span<const float> threshold_scheme,
            std::optional<SizeType> n_runs,
            std::optional<std::vector<SizeType>> ref_segs,
            std::span<const SizeType> ascend_levels,
            SizeType max_sugg,
            SizeType batch_size,
            std::string_view poly_basis,
            bool show_progress,
            PruneRFIConfig rfi_config) {
    return std::make_unique<EPMultiPassCpuEngine<FoldType>>(
        workspaces, ffa_workspace, ffa_fold, std::move(cfg), threshold_scheme,
        n_runs, std::move(ref_segs), ascend_levels, max_sugg, batch_size,
        poly_basis, show_progress, std::move(rfi_config));
}

template std::unique_ptr<EPMultiPassEngine<float>>
make_ep_cpu<float>(search::PulsarSearchConfig,
                   std::span<const float>,
                   std::optional<SizeType>,
                   std::optional<std::vector<SizeType>>,
                   std::span<const SizeType>,
                   SizeType,
                   SizeType,
                   std::string_view,
                   bool,
                   PruneRFIConfig);

template std::unique_ptr<EPMultiPassEngine<ComplexType>>
make_ep_cpu<ComplexType>(search::PulsarSearchConfig,
                         std::span<const float>,
                         std::optional<SizeType>,
                         std::optional<std::vector<SizeType>>,
                         std::span<const SizeType>,
                         SizeType,
                         SizeType,
                         std::string_view,
                         bool,
                         PruneRFIConfig);

template std::unique_ptr<EPMultiPassEngine<float>>
make_ep_cpu<float>(std::span<memory::EPWorkspaceCPU<float>* const>,
                   search::PulsarSearchConfig,
                   std::span<const float>,
                   std::optional<SizeType>,
                   std::optional<std::vector<SizeType>>,
                   std::span<const SizeType>,
                   SizeType,
                   SizeType,
                   std::string_view,
                   bool,
                   PruneRFIConfig);

template std::unique_ptr<EPMultiPassEngine<float>>
make_ep_cpu<float>(std::span<memory::EPWorkspaceCPU<float>* const>,
                   memory::FFAWorkspaceCPU<float>&,
                   std::span<float>,
                   search::PulsarSearchConfig,
                   std::span<const float>,
                   std::optional<SizeType>,
                   std::optional<std::vector<SizeType>>,
                   std::span<const SizeType>,
                   SizeType,
                   SizeType,
                   std::string_view,
                   bool,
                   PruneRFIConfig);

template std::unique_ptr<EPMultiPassEngine<ComplexType>>
make_ep_cpu<ComplexType>(std::span<memory::EPWorkspaceCPU<ComplexType>* const>,
                         search::PulsarSearchConfig,
                         std::span<const float>,
                         std::optional<SizeType>,
                         std::optional<std::vector<SizeType>>,
                         std::span<const SizeType>,
                         SizeType,
                         SizeType,
                         std::string_view,
                         bool,
                         PruneRFIConfig);

template std::unique_ptr<EPMultiPassEngine<ComplexType>>
make_ep_cpu<ComplexType>(std::span<memory::EPWorkspaceCPU<ComplexType>* const>,
                         memory::FFAWorkspaceCPU<ComplexType>&,
                         std::span<ComplexType>,
                         search::PulsarSearchConfig,
                         std::span<const float>,
                         std::optional<SizeType>,
                         std::optional<std::vector<SizeType>>,
                         std::span<const SizeType>,
                         SizeType,
                         SizeType,
                         std::string_view,
                         bool,
                         PruneRFIConfig);

} // namespace detail

} // namespace loki::algorithms
