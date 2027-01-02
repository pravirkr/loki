#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <spdlog/spdlog.h>

#include "loki/algorithms/ep_regions.hpp"
#include "loki/algorithms/prune_rfi.hpp"
#include "loki/common/coord.hpp"
#include "loki/common/interrupt.hpp"
#include "loki/common/plans.hpp"
#include "loki/common/types.hpp"
#include "loki/search/configs.hpp"

#include "lib/algorithms/ep_memory.hpp"
#include "lib/algorithms/planner_memory.hpp"
#include "lib/algorithms/prune_engine.hpp"
#include "lib/detail/progress.hpp"
#include "lib/detail/timing.hpp"
#include "lib/detail/utils.hpp"
#include "lib/pipelines/ep_freq_sweep_engine.hpp"
#include "lib/pipelines/ep_sweep_common.hpp"
#include "lib/search/ep_support.hpp"
#include "lib/utils/workspace_impl.hpp"

namespace loki::pipelines {

namespace {

template <SupportedFoldType FoldType>
class EPFreqSweepCpuEngine final : public detail::EPFreqSweepEngine {
public:
    EPFreqSweepCpuEngine(
        search::PulsarSearchConfig cfg,
        bool show_progress,
        float min_pd,
        std::string_view poly_basis,
        float ref_ducy,
        algorithms::PruneRFIConfig rfi_config,
        const std::optional<std::filesystem::path>& plan_cache_file,
        std::optional<SizeType> n_runs,
        const std::optional<std::vector<SizeType>>& ref_segs)
        : m_base_cfg(cfg.has_explicit_nsegments()
                         ? std::move(cfg)
                         : cfg.with_ep_default_nsegments()),
          m_show_progress(show_progress),
          m_min_pd(min_pd),
          m_poly_basis(poly_basis),
          m_ref_ducy(ref_ducy),
          m_rfi_config(std::move(rfi_config)),
          m_n_runs(n_runs),
          m_ref_segs(ref_segs),
          m_n_workers(algorithms::detail::compute_ep_n_workers(
              m_base_cfg.get_nthreads(), m_n_runs, m_ref_segs)),
          m_memory{
              .nparams   = m_base_cfg.get_nparams(),
              .nsamps    = m_base_cfg.get_nsamps(),
              .n_workers = static_cast<int>(m_n_workers),
              .harvest = algorithms::detail::EPHarvestBound::from(m_rfi_config),
              .rfi_active = m_rfi_config.is_active(),
              .wlse_active =
                  detection::is_wlse_score_mode(m_base_cfg.get_score_mode()),
              .late_archive_top_k = m_base_cfg.get_late_archive_top_k(),
              .share_ffa_fold     = true,
          },
          m_region_planner(m_base_cfg,
                           min_pd,
                           poly_basis,
                           ref_ducy,
                           plan_cache_file,
                           m_rfi_config,
                           m_n_workers,
                           m_n_runs,
                           m_ref_segs) {
        const auto& stats = m_region_planner.get_stats();
        spdlog::info(
            "EPFreqSweep initialized: {} chunks planned, max memory: {:.2f} GB "
            "(process limit: {:.2f} GB), max_sugg: {}",
            m_region_planner.get_nchunks(), stats.get_max_memory_gb(),
            m_base_cfg.get_max_process_memory_gb(),
            utils::format_pow2(stats.get_max_sugg()));

        // Allocate shared FFA workspace and fold buffer once for the entire
        // sweep
        m_ffa_workspace = memory::FFAWorkspaceCPU<FoldType>(
            stats.get_max_buffer_size(), stats.get_max_coord_size(),
            m_base_cfg.get_nparams());
        m_ffa_fold.resize(stats.get_max_buffer_size(), FoldType{});
        check_shared_allocation(stats.get_max_buffer_size(),
                                stats.get_max_coord_size());

        spdlog::debug(
            "EPFreqSweep allocated shared FFA workspace: buffer_size={}, "
            "coord_size={}",
            stats.get_max_buffer_size(), stats.get_max_coord_size());
    }

    ~EPFreqSweepCpuEngine() final                                = default;
    EPFreqSweepCpuEngine(const EPFreqSweepCpuEngine&)            = delete;
    EPFreqSweepCpuEngine& operator=(const EPFreqSweepCpuEngine&) = delete;
    EPFreqSweepCpuEngine(EPFreqSweepCpuEngine&&)                 = delete;
    EPFreqSweepCpuEngine& operator=(EPFreqSweepCpuEngine&&)      = delete;

    void set_leaf_reduction(
        std::optional<search::detail::LeafReductionSpec> spec) override {
        m_reduction = std::move(spec);
    }

    void set_injection_truth(
        std::optional<algorithms::InjectionTruth> truth) override {
        if (truth && m_poly_basis != "taylor") {
            throw std::invalid_argument(
                "EPFreqSweep: injection tracking requires poly_basis == "
                "'taylor'");
        }
        m_truth = std::move(truth);
    }

    void execute(const detail::SweepInput& input,
                 const std::filesystem::path& outdir,
                 std::string_view file_prefix) override {
        timing::SimpleTimer sweep_timer;
        sweep_timer.start();
        std::span<const float> ts_e;
        std::span<const float> ts_v;
        std::tie(ts_e, ts_v) = input.host_spans("EPFreqSweep::execute");
        std::tie(ts_e, ts_v) = search::detail::ep_input_series(
            m_base_cfg, ts_e, ts_v, "EPFreqSweep::execute");

        std::error_code ec;
        std::filesystem::create_directories(outdir, ec);
        if (!std::filesystem::exists(outdir)) {
            throw std::runtime_error(fmt::format(
                "EPFreqSweep::execute: Failed to create output directory '{}': "
                "{}",
                outdir.string(), ec.message()));
        }

        const auto result_file =
            (outdir / fmt::format("{}_ep_results.h5", file_prefix))
                .lexically_normal();
        const auto tmp_dir =
            (outdir / fmt::format(".tmp_{}_ep_chunks", file_prefix))
                .lexically_normal();
        std::filesystem::create_directories(tmp_dir, ec);
        // Removed on every exit, including an interrupt or a failed chunk.
        const detail::RemoveOnExit remove_tmp_dir(tmp_dir);

        const auto& chunk_cfgs = m_region_planner.get_chunk_cfgs();
        const SizeType nchunks = chunk_cfgs.size();
        // Harvest thresholds follow each chunk's own threshold scheme.
        std::vector<algorithms::PruneRFIConfig> chunk_rfi;
        if (m_rfi_config.is_active()) {
            for (const auto& chunk : chunk_cfgs) {
                chunk_rfi.push_back(
                    m_rfi_config.expand_harvest(chunk.threshold_scheme));
            }
        }
        detail::EPSweepFile results(result_file, chunk_cfgs, m_base_cfg,
                                    m_min_pd, m_poly_basis, m_ref_ducy, "cpu",
                                    chunk_rfi);
        spdlog::debug("EPFreqSweep: starting sweep over {} chunks", nchunks);

        const auto& stats = m_region_planner.get_stats();

        // One bar over the chunks; a single chunk shows its own bars instead.
        progress::ProgressTracker bar("Pruning chunks", nchunks,
                                      m_show_progress && nchunks > 1);
        for (const auto& group : algorithms::detail::ep_chunk_groups(
                 std::span<const algorithms::EPChunkConfig>(chunk_cfgs))) {
            const SizeType chunk_idx  = group.begin;
            const SizeType range_end  = group.end;
            const SizeType batch_size = group.batch_size;
            auto memory               = m_memory;
            memory.batch_size         = batch_size;
            memory.shared_fold_bytes =
                stats.get_max_buffer_size() * sizeof(FoldType);

            // Guard against plans (e.g. stale caches) whose branch_max is
            // smaller than what the chunk's own plan needs.
            for (SizeType i = chunk_idx; i < range_end; ++i) {
                const plans::FFAPlan<FoldType> plan(chunk_cfgs[i].cfg);
                const auto needed = algorithms::detail::compute_branch_max(
                    plan.forecast_branching(m_poly_basis).max_children);
                if (needed > group.branch_max) {
                    throw std::runtime_error(fmt::format(
                        "EPFreqSweep: chunk {} needs branch_max={} but the "
                        "plan provides {}. Re-plan (stale plan cache?).",
                        i, needed, group.branch_max));
                }
            }

            SizeType group_transient = 0;
            for (SizeType i = chunk_idx; i < range_end; ++i) {
                group_transient = std::max(group_transient,
                                           chunk_cfgs[i].ffa_transient_bytes);
            }
            check_group_budget(
                group,
                algorithms::detail::ep_workers_bytes<FoldType>(
                    memory, group.nbins, group.max_sugg,
                    algorithms::detail::ep_group_thread_bytes<FoldType>(memory,
                                                                        group)),
                stats.get_max_buffer_size(), stats.get_max_coord_size(),
                group_transient);

            const SizeType effective_nbins =
                std::is_same_v<FoldType, ComplexType>
                    ? chunk_cfgs[chunk_idx].cfg.get_nbins_f()
                    : group.nbins;

            // Allocate workspaces once for this band (one per worker). The
            // internal FFA buffer is idle while a chunk is pruned: it holds
            // the folds of the first trees.
            const SizeType tree_folds = group.max_sugg * 2 * effective_nbins;
            const SizeType n_shared =
                algorithms::detail::ep_n_shared_trees<FoldType>(
                    memory, group.nbins, group.max_sugg);
            std::vector<memory::EPWorkspaceCPU<FoldType>> workspaces;
            workspaces.reserve(m_n_workers);
            for (SizeType t = 0; t < m_n_workers; ++t) {
                workspaces.emplace_back(
                    batch_size, group.branch_max, group.max_sugg, group.ncoords,
                    m_base_cfg.get_nparams(), effective_nbins, group.nsegments,
                    t < n_shared ? std::span(m_ffa_workspace.fold_internal)
                                       .subspan(t * tree_folds, tree_folds)
                                 : std::span<FoldType>{});
            }
            std::vector<memory::EPWorkspaceCPU<FoldType>*> workspace_ptrs;
            workspace_ptrs.reserve(workspaces.size());
            for (auto& ws : workspaces) {
                workspace_ptrs.push_back(&ws);
            }
            check_workspace_allocation(group, workspaces.front());

            spdlog::debug(
                "EPFreqSweep: allocated {} workspaces for chunks {}..{} "
                "(nbins={}, max_sugg={}, {:.2f} GB per workspace)",
                m_n_workers, chunk_idx, range_end - 1, effective_nbins,
                utils::format_pow2(group.max_sugg),
                workspaces.front().get_memory_usage_gib());

            // Process all chunks in this nbins band reusing workspaces
            for (SizeType i = chunk_idx; i < range_end; ++i) {
                loki::check_interrupt();
                const auto& chunk = chunk_cfgs[i];
                spdlog::debug(
                    "EPFreqSweep: processing chunk {}/{} - nominal "
                    "f=[{:08.3f}, "
                    "{:08.3f}] Hz, actual f=[{:08.3f}, {:08.3f}] Hz (nbins={}, "
                    "max_sugg={})",
                    i + 1, nchunks, chunk.nominal_f_start, chunk.nominal_f_end,
                    chunk.actual_f_start, chunk.actual_f_end,
                    chunk.cfg.get_nbins(), utils::format_pow2(chunk.max_sugg));

                const std::string chunk_prefix = fmt::format("chunk_{:04d}", i);
                // Internal pipeline: build the CPU engine directly on the
                // shared workspaces, FFA buffers and plan cache.
                const auto chunk_ep = algorithms::detail::make_ep_cpu<FoldType>(
                    std::span(workspace_ptrs), m_ffa_workspace,
                    std::span(m_ffa_fold), chunk.cfg, chunk.threshold_scheme,
                    m_n_runs, m_ref_segs,
                    /*ascend_levels=*/{}, chunk.max_sugg, batch_size,
                    m_poly_basis, m_show_progress && (nchunks == 1),
                    m_rfi_config);
                if (m_reduction) {
                    auto spec = *m_reduction;
                    spec.nbins =
                        static_cast<std::uint32_t>(chunk.cfg.get_nbins());
                    chunk_ep->set_leaf_reduction(spec);
                }
                chunk_ep->set_seed_slices(chunk.seed_slice_edges);
                chunk_ep->set_result_target(results.path(),
                                            detail::EPSweepFile::group(i));
                if (m_truth) {
                    chunk_ep->set_injection_truth(m_truth);
                }

                chunk_ep->execute(ts_e, ts_v, tmp_dir, chunk_prefix);
                bar.set_progress(i + 1);
            }
        }
        bar.mark_as_completed();

        const auto total_runtime       = sweep_timer.stop();
        const double accumulated_flops = results.finish(total_runtime);

        spdlog::info(
            "EPFreqSweep complete: {} chunks processed in {:.2f} seconds "
            "({:.2f} GFLOPs). Results saved to '{}'",
            nchunks, total_runtime, accumulated_flops, result_file.string());
    }

private:
    search::PulsarSearchConfig m_base_cfg;
    bool m_show_progress;
    float m_min_pd;
    std::string m_poly_basis;
    float m_ref_ducy;
    algorithms::PruneRFIConfig m_rfi_config;
    std::optional<search::detail::LeafReductionSpec> m_reduction;
    std::optional<algorithms::InjectionTruth> m_truth;
    std::optional<SizeType> m_n_runs;
    std::optional<std::vector<SizeType>> m_ref_segs;
    // Workers pruning at the same time: min(nthreads, runs).
    SizeType m_n_workers;
    algorithms::detail::EPMemoryContext m_memory;
    algorithms::EPRegionPlanner<FoldType> m_region_planner;

    memory::FFAWorkspaceCPU<FoldType> m_ffa_workspace;
    std::vector<FoldType> m_ffa_fold;

    // Runtime checks of the plan against the memory model (docs/memory.md).
    // They only fire on a bug or a model drift: the planner guarantees the
    // budget and the model mirrors the allocations exactly.

    /// Before allocating a group: the model total must fit the budget.
    void check_group_budget(const algorithms::detail::EPChunkGroup& group,
                            SizeType workers_bytes,
                            SizeType buffer_size,
                            SizeType coord_size,
                            SizeType ffa_transient_bytes) const {
        const double total_gb = algorithms::detail::ep_total_gb(
            workers_bytes,
            algorithms::detail::ep_fixed_bytes<FoldType>(
                m_memory, buffer_size, coord_size, ffa_transient_bytes));
        detail::check_ep_group_budget(
            group, total_gb,
            algorithms::detail::effective_memory_limit_gb(
                m_base_cfg.get_max_process_memory_gb()),
            m_memory.n_workers);
    }

    /// After allocating a group: a workspace must not exceed the model.
    void check_workspace_allocation(
        const algorithms::detail::EPChunkGroup& group,
        const memory::EPWorkspaceCPU<FoldType>& ws) const {
        const auto model = static_cast<double>(
            algorithms::detail::ep_workspace_bytes<FoldType>(
                m_memory.nparams, group.nbins, group.nsegments, group.ncoords,
                group.max_sugg, group.branch_max, group.batch_size));
        const double actual =
            static_cast<double>(ws.get_memory_usage_gib()) * utils::kBytesPerGB;
        detail::check_ep_workspace_vs_model(group, actual, model);
    }

    /// After allocating the shared FFA buffers: they must match the model.
    void check_shared_allocation(SizeType buffer_size,
                                 SizeType coord_size) const {
        const SizeType actual =
            (m_ffa_workspace.fold_internal.size() * sizeof(FoldType)) +
            (m_ffa_workspace.coords.size() * sizeof(coord::FFACoord)) +
            (m_ffa_workspace.coords_freq.size() * sizeof(coord::FFACoordFreq)) +
            (m_ffa_fold.size() * sizeof(FoldType));
        const SizeType model = algorithms::detail::ep_shared_bytes<FoldType>(
            m_memory.nparams, buffer_size, coord_size);
        detail::check_ep_shared_vs_model(actual, model);
    }
};

} // namespace

namespace detail {
std::unique_ptr<EPFreqSweepEngine> make_ep_freq_sweep_cpu(
    const search::PulsarSearchConfig& cfg,
    bool show_progress,
    float min_pd,
    std::string_view poly_basis,
    float ref_ducy,
    const algorithms::PruneRFIConfig& rfi_config,
    const std::optional<std::filesystem::path>& plan_cache_file,
    std::optional<SizeType> n_runs,
    const std::optional<std::vector<SizeType>>& ref_segs) {
    if (cfg.get_use_fourier()) {
        return std::make_unique<EPFreqSweepCpuEngine<ComplexType>>(
            cfg, show_progress, min_pd, poly_basis, ref_ducy, rfi_config,
            plan_cache_file, n_runs, ref_segs);
    }
    return std::make_unique<EPFreqSweepCpuEngine<float>>(
        cfg, show_progress, min_pd, poly_basis, ref_ducy, rfi_config,
        plan_cache_file, n_runs, ref_segs);
}
} // namespace detail

} // namespace loki::pipelines
