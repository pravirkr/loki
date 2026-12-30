#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <cuda/std/span>
#include <cuda_runtime.h>
#include <fmt/format.h>
#include <spdlog/spdlog.h>
#include <thrust/device_vector.h>

#include "loki/algorithms/ep_regions.hpp"
#include "loki/algorithms/prune_rfi.hpp"
#include "loki/common/backend.hpp"
#include "loki/common/plans.hpp"
#include "loki/common/types.hpp"
#include "loki/search/configs.hpp"

#include "lib/algorithms/ep_memory.hpp"
#include "lib/algorithms/ep_memory_cuda.hpp"
#include "lib/algorithms/planner_memory.hpp"
#include "lib/algorithms/prune_engine.hpp"
#include "lib/cuda/cuda_utils.cuh"
#include "lib/cuda/fft_cuda.cuh"
#include "lib/cuda/interrupt_cuda.cuh"
#include "lib/cuda/prune_cuda.cuh"
#include "lib/cuda/types_cuda.cuh"
#include "lib/cuda/workspace_cuda.cuh"
#include "lib/detail/nvtx.hpp"
#include "lib/detail/progress.hpp"
#include "lib/detail/timing.hpp"
#include "lib/detail/utils.hpp"
#include "lib/pipelines/ep_freq_sweep_engine.hpp"
#include "lib/pipelines/ep_sweep_common.hpp"
#include "lib/search/ep_support.hpp"

namespace loki::pipelines {

namespace {

/**
 * @brief EPFreqSweep on one CUDA device.
 *
 * Chunks come from EPRegionPlanner(Exec::cuda), so the plan is fitted to the
 * device memory. The sweep owns every shared buffer: the input series, the
 * FFA workspace and the fold buffer for the whole sweep, and one EP workspace
 * per run of chunks with the same nbins, sized from the run's maxima. The
 * runs (reference segments) of a chunk are pruned serially on one stream, so
 * a single worker's buffers are all there is to budget.
 */
template <SupportedFoldType FoldType>
class EPFreqSweepCudaEngine final : public detail::EPFreqSweepEngine {
    using FoldTypeCUDA = CudaFoldType<FoldType>;
    using DeviceFoldT  = DeviceFoldType<FoldTypeCUDA>;

public:
    EPFreqSweepCudaEngine(
        search::PulsarSearchConfig cfg,
        bool show_progress,
        float min_pd,
        std::string_view poly_basis,
        float ref_ducy,
        const std::optional<std::filesystem::path>& plan_cache_file,
        std::optional<SizeType> n_runs,
        const std::optional<std::vector<SizeType>>& ref_segs,
        int device_id,
        algorithms::PruneRFIConfig rfi_config)
        : m_base_cfg(cfg.has_explicit_nsegments()
                         ? std::move(cfg)
                         : cfg.with_ep_default_nsegments()),
          m_show_progress(show_progress),
          m_min_pd(min_pd),
          m_poly_basis(poly_basis),
          m_ref_ducy(ref_ducy),
          m_n_runs(n_runs),
          m_ref_segs(ref_segs),
          m_device_id(device_id),
          m_memory{
              .nparams    = m_base_cfg.get_nparams(),
              .nsamps     = m_base_cfg.get_nsamps(),
              .n_workers  = 1,
              .batch_size = algorithms::detail::kEPBatchSizeCuda,
              .harvest = algorithms::detail::EPHarvestBound::from(rfi_config),
              .rfi_active = rfi_config.is_active(),
              .wlse_active =
                  detection::is_wlse_score_mode(m_base_cfg.get_score_mode()),
              .kind   = algorithms::detail::EPMemoryKind::kCuda,
              .device = device_id,
              .cub_scratch_bytes =
                  &algorithms::detail::ep_cuda_cub_scratch_bytes,
              .share_ffa_fold = true,
          },
          m_region_planner(m_base_cfg,
                           min_pd,
                           poly_basis,
                           ref_ducy,
                           plan_cache_file,
                           rfi_config,
                           std::nullopt,
                           m_n_runs,
                           m_ref_segs,
                           Exec::cuda(device_id)),
          m_fft_manager(device_id),
          m_stream(cuda_utils::ScopedStream::create(
              device_id,
              cudaStreamDefault,
              "EPFreqSweep: cudaStreamCreate failed")) {
        cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        const auto& stats      = m_region_planner.get_stats();
        const auto& chunk_cfgs = m_region_planner.get_chunk_cfgs();
        // Each chunk's RFI control, with the harvest scheme of its own
        // threshold scheme (written to the results, run by its pruning).
        if (rfi_config.is_active()) {
            for (const auto& chunk : chunk_cfgs) {
                m_chunk_rfi.push_back(
                    rfi_config.expand_harvest(chunk.threshold_scheme));
            }
        }
        spdlog::info(
            "EPFreqSweep (CUDA {}): {} chunks planned, peak {:.2f} GB of "
            "device memory (limit {:.2f} GB), max_sugg: {}",
            m_device_id, m_region_planner.get_nchunks(),
            stats.get_max_memory_gb(), stats.get_memory_limit_gb(),
            utils::format_pow2(stats.get_max_sugg()));

        // The FFA workspace needs the deepest chunk's level count and the
        // largest chunk's brute-fold tables.
        SizeType max_levels = 0;
        algorithms::detail::EPBruteTableSizes max_tables;
        for (const auto& chunk : chunk_cfgs) {
            const plans::FFAPlan<FoldType> plan(chunk.cfg);
            max_levels = std::max(max_levels, plan.get_n_levels());
            const auto tables =
                algorithms::detail::ep_cuda_brute_table_sizes(plan);
            max_tables.nfreqs = std::max(max_tables.nfreqs, tables.nfreqs);
            max_tables.phase_map_entries = std::max(
                max_tables.phase_map_entries, tables.phase_map_entries);
        }

        // Shared buffers, held for the whole sweep.
        m_ffa_workspace = memory::FFAWorkspaceCUDA<FoldTypeCUDA>(
            stats.get_max_buffer_size(), stats.get_max_coord_size(), max_levels,
            m_base_cfg.get_nparams(), false);
        m_ffa_workspace.reserve_brute_tables(max_tables.nfreqs,
                                             max_tables.phase_map_entries);
        m_fold_d.resize(stats.get_max_buffer_size(), DeviceFoldT{});
        check_shared_allocation(stats.get_max_buffer_size(),
                                stats.get_max_coord_size());

        if constexpr (std::is_same_v<FoldTypeCUDA, ComplexTypeCUDA>) {
            std::vector<SizeType> n_reals;
            n_reals.reserve(chunk_cfgs.size());
            for (const auto& chunk : chunk_cfgs) {
                n_reals.push_back(chunk.cfg.get_nbins());
            }
            m_fft_manager.prepare_plans(n_reals);
        }

        // What the sweep still has to allocate on top of the shared buffers.
        auto peak_memory = m_memory;
        peak_memory.shared_fold_bytes =
            stats.get_max_buffer_size() * sizeof(DeviceFoldT);
        SizeType peak_group_bytes = 0;
        for (const auto& group : algorithms::detail::ep_chunk_groups(
                 std::span<const algorithms::EPChunkConfig>(chunk_cfgs))) {
            peak_group_bytes =
                std::max(peak_group_bytes,
                         algorithms::detail::ep_group_thread_bytes<FoldType>(
                             peak_memory, group));
        }
        m_extra_peak_gb =
            static_cast<double>(peak_group_bytes + stats.get_max_buffer_size() *
                                                       sizeof(DeviceFoldT)) /
            utils::kBytesPerGB;

        spdlog::debug("EPFreqSweep (CUDA {}): allocated the shared buffers "
                      "(buffer_size={}, coord_size={}, {} levels)",
                      m_device_id, stats.get_max_buffer_size(),
                      stats.get_max_coord_size(), max_levels);
    }

    ~EPFreqSweepCudaEngine() final {
        // Drains, so nothing uses the buffers any more.
        m_stream.reset();
        cuda_utils::release_on_device(m_device_id, m_fold_d, m_ts_e_d, m_ts_v_d,
                                      m_ffa_workspace);
    }
    EPFreqSweepCudaEngine(const EPFreqSweepCudaEngine&)            = delete;
    EPFreqSweepCudaEngine& operator=(const EPFreqSweepCudaEngine&) = delete;
    EPFreqSweepCudaEngine(EPFreqSweepCudaEngine&&)                 = delete;
    EPFreqSweepCudaEngine& operator=(EPFreqSweepCudaEngine&&)      = delete;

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
        cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);

        const bool resident   = input.resident();
        const SizeType nsamps = search::detail::ep_input_nsamps(
            m_base_cfg, resident ? input.device_e.size() : input.host_e.size(),
            resident ? input.device_v.size() : input.host_v.size(),
            "EPFreqSweep::execute");
        // The plan counts the input (docs/memory.md); a resident series
        // already holds it, host input is copied in below.
        check_device_has_room(
            resident ? 0 : algorithms::detail::ep_input_bytes(nsamps));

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

        // The inputs stay on the device for the whole sweep: a resident
        // series in place, host input copied once.
        const cudaStream_t stream = m_stream.get();
        cuda::std::span<const float> in_e;
        cuda::std::span<const float> in_v;
        if (resident) {
            in_e = {input.device_e.data(), nsamps};
            in_v = {input.device_v.data(), nsamps};
        } else {
            m_ts_e_d.resize(nsamps);
            m_ts_v_d.resize(nsamps);
            cuda_utils::check_cuda_call(
                cudaMemcpyAsync(thrust::raw_pointer_cast(m_ts_e_d.data()),
                                input.host_e.data(), nsamps * sizeof(float),
                                cudaMemcpyHostToDevice, stream),
                "EPFreqSweep: cudaMemcpyAsync ts_e failed");
            cuda_utils::check_cuda_call(
                cudaMemcpyAsync(thrust::raw_pointer_cast(m_ts_v_d.data()),
                                input.host_v.data(), nsamps * sizeof(float),
                                cudaMemcpyHostToDevice, stream),
                "EPFreqSweep: cudaMemcpyAsync ts_v failed");
            cuda_utils::check_cuda_call(
                cudaStreamSynchronize(stream),
                "EPFreqSweep: input copy synchronization failed");
            in_e = {thrust::raw_pointer_cast(m_ts_e_d.data()), nsamps};
            in_v = {thrust::raw_pointer_cast(m_ts_v_d.data()), nsamps};
        }
        // Host input is freed on every exit (the next execute() copies
        // again); a resident series stays with its owner.
        struct ReleaseInput {
            thrust::device_vector<float>& e;
            thrust::device_vector<float>& v;
            ReleaseInput(thrust::device_vector<float>& e_in,
                         thrust::device_vector<float>& v_in)
                : e(e_in),
                  v(v_in) {}
            ReleaseInput(const ReleaseInput&)            = delete;
            ReleaseInput& operator=(const ReleaseInput&) = delete;
            ReleaseInput(ReleaseInput&&)                 = delete;
            ReleaseInput& operator=(ReleaseInput&&)      = delete;
            ~ReleaseInput() {
                e.clear();
                e.shrink_to_fit();
                v.clear();
                v.shrink_to_fit();
            }
        } const release_input(m_ts_e_d, m_ts_v_d);

        const auto& chunk_cfgs = m_region_planner.get_chunk_cfgs();
        const SizeType nchunks = chunk_cfgs.size();
        detail::EPSweepWriter result_writer(
            result_file, chunk_cfgs, m_base_cfg, m_min_pd, m_poly_basis,
            m_ref_ducy, m_reduction,
            std::span<const algorithms::PruneRFIConfig>(m_chunk_rfi));
        spdlog::debug("EPFreqSweep (CUDA {}): starting sweep over {} chunks",
                      m_device_id, nchunks);

        const auto& stats = m_region_planner.get_stats();
        const double limit_gb =
            stats.get_memory_limit_gb() -
            algorithms::detail::ep_memory_reserve_gb(m_base_cfg, m_memory.kind);
        SizeType sweep_transient = 0;
        for (const auto& chunk : chunk_cfgs) {
            sweep_transient =
                std::max(sweep_transient, chunk.ffa_transient_bytes);
        }

        // One bar over the chunks; a single chunk shows its own bars instead.
        progress::ProgressTracker bar("Pruning chunks", nchunks,
                                      m_show_progress && nchunks > 1);
        for (const auto& group : algorithms::detail::ep_chunk_groups(
                 std::span<const algorithms::EPChunkConfig>(chunk_cfgs))) {
            const SizeType kBatchSize = group.batch_size;
            auto group_memory         = m_memory;
            group_memory.batch_size   = kBatchSize;
            group_memory.shared_fold_bytes =
                stats.get_max_buffer_size() * sizeof(DeviceFoldT);
            check_branch_max(chunk_cfgs, group);

            // Guard against plans (e.g. stale caches) that no longer fit.
            const SizeType thread_bytes =
                algorithms::detail::ep_group_thread_bytes<FoldType>(
                    group_memory, group);
            detail::check_ep_group_budget(
                group,
                algorithms::detail::ep_total_gb(
                    m_memory.n_workers, thread_bytes,
                    algorithms::detail::ep_fixed_bytes<FoldType>(
                        m_memory, stats.get_max_buffer_size(),
                        stats.get_max_coord_size(), sweep_transient)),
                limit_gb, m_memory.n_workers);

            const SizeType effective_nbins =
                std::is_same_v<FoldType, ComplexType>
                    ? chunk_cfgs[group.begin].cfg.get_nbins_f()
                    : group.nbins;
            const SizeType capacity =
                algorithms::detail::ep_cuda_effective_max_sugg(
                    kBatchSize, group.branch_max, group.max_sugg);

            // This allocation is used first by FFA, then by pruning. The
            // previous group synchronized before releasing its borrowed views.
            const auto tree_fold_size = capacity * 2 * effective_nbins;
            cuda_utils::DeviceVectorNoInit<DeviceFoldT> shared_folds(
                std::max(stats.get_max_buffer_size(), tree_fold_size));
            m_ffa_workspace.shared_fold_internal =
                cuda_utils::as_span(shared_folds)
                    .first(stats.get_max_buffer_size());
            // Drop the borrowed view with the allocation, also on a throw.
            struct ResetSharedFolds {
                cuda::std::span<DeviceFoldT>& view;
                ~ResetSharedFolds() { view = {}; }
            } const reset_shared_folds{m_ffa_workspace.shared_fold_internal};
            // One workspace for this run of chunks.
            memory::EPWorkspaceCUDA<FoldTypeCUDA> workspace(
                kBatchSize, group.branch_max, capacity, group.ncoords,
                m_base_cfg.get_nparams(), effective_nbins, group.nsegments,
                stream,
                cuda_utils::as_span(shared_folds).first(tree_fold_size));
            const cuda_utils::DrainOnUnwind drain(stream);
            cuda_utils::check_cuda_call(
                cudaStreamSynchronize(stream),
                "EPFreqSweep: workspace allocation failed");
            detail::check_ep_workspace_vs_model(
                group, static_cast<double>(workspace.get_memory_usage_bytes()),
                static_cast<double>(
                    algorithms::detail::ep_cuda_ep_workspace_bytes<FoldType>(
                        group_memory, group.nbins, group.nsegments,
                        group.ncoords, group.max_sugg, group.branch_max)));
            spdlog::debug(
                "EPFreqSweep (CUDA {}): allocated a workspace for chunks "
                "{}..{} (nbins={}, max_sugg={}, {:.2f} GB)",
                m_device_id, group.begin, group.end - 1, effective_nbins,
                utils::format_pow2(capacity), workspace.get_memory_usage_gib());

            algorithms::EPCudaSharedPipeline<FoldTypeCUDA> pipeline{
                .ep_workspace  = &workspace,
                .ffa_workspace = &m_ffa_workspace,
                .fft_manager   = &m_fft_manager,
                .fold_d        = cuda_utils::as_span(m_fold_d),
                .ts_e_d        = in_e,
                .ts_v_d        = in_v,
                .stream        = stream,
                .ws_max_sugg   = capacity,
                .ws_branch_max = group.branch_max,
                .ws_ncoords    = group.ncoords,
                .ws_nsegments  = group.nsegments,
                .result_sink   = {},
            };

            for (SizeType i = group.begin; i < group.end; ++i) {
                loki::interrupt::check(stream);
                const nvtx::Range chunk_range("ep sweep: chunk");
                const auto& chunk = chunk_cfgs[i];
                spdlog::debug("EPFreqSweep: processing chunk {}/{} - nominal "
                              "f=[{:08.3f}, {:08.3f}] Hz, actual f=[{:08.3f}, "
                              "{:08.3f}] Hz (nbins={}, max_sugg={})",
                              i + 1, nchunks, chunk.nominal_f_start,
                              chunk.nominal_f_end, chunk.actual_f_start,
                              chunk.actual_f_end, chunk.cfg.get_nbins(),
                              utils::format_pow2(chunk.max_sugg));

                spdlog::debug("EP chunk {}: predicted peak {}, live ring {}, "
                              "capacity {}, batch {}",
                              i, utils::format_pow2(chunk.predicted_peak),
                              utils::format_pow2(chunk.predicted_live),
                              utils::format_pow2(chunk.max_sugg),
                              chunk.batch_size);
                pipeline.result_sink = [&result_writer,
                                        i](detail::EPResultPayload payload) {
                    payload.chunk_id = i;
                    result_writer.submit(std::move(payload));
                };
                const std::string chunk_prefix = fmt::format("chunk_{:04d}", i);
                algorithms::EPMultiPassCudaCore<FoldTypeCUDA> chunk_ep(
                    pipeline, chunk.cfg, chunk.threshold_scheme, m_n_runs,
                    m_ref_segs, /*ascend_levels=*/{}, chunk.max_sugg,
                    kBatchSize, m_poly_basis, m_device_id,
                    m_chunk_rfi.empty() ? algorithms::PruneRFIConfig{}
                                        : m_chunk_rfi[i],
                    m_show_progress && (nchunks == 1));
                chunk_ep.set_seed_slices(chunk.seed_slice_edges);
                if (m_truth) {
                    chunk_ep.set_injection_truth(&*m_truth);
                }
                chunk_ep.execute_device(tmp_dir, chunk_prefix);
                bar.set_progress(i + 1);
            }
            cuda_utils::check_cuda_call(
                cudaStreamSynchronize(stream),
                "EPFreqSweep: chunk group synchronization failed");
        }
        bar.mark_as_completed();

        const auto total_runtime = sweep_timer.stop();

        // Wait for all snapshots to reach the final HDF5 file.
        const double accumulated_flops = result_writer.finish(total_runtime);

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
    std::optional<search::detail::LeafReductionSpec> m_reduction;
    std::optional<algorithms::InjectionTruth> m_truth;
    std::optional<SizeType> m_n_runs;
    std::optional<std::vector<SizeType>> m_ref_segs;
    int m_device_id;
    algorithms::detail::EPMemoryContext m_memory;
    algorithms::EPRegionPlanner<FoldType> m_region_planner;
    /// Per chunk, when RFI control is active (else empty).
    std::vector<algorithms::PruneRFIConfig> m_chunk_rfi;

    memory::FFAWorkspaceCUDA<FoldTypeCUDA> m_ffa_workspace;
    math::GpuFFTManager m_fft_manager;
    // Declared before the device buffers so that it outlives them.
    cuda_utils::ScopedStream m_stream;
    thrust::device_vector<DeviceFoldT> m_fold_d;
    thrust::device_vector<float> m_ts_e_d;
    thrust::device_vector<float> m_ts_v_d;
    /// Device memory the sweep still takes on top of the shared buffers and
    /// the brute-fold tables: the largest group's workspace (GB).
    double m_extra_peak_gb{0.0};

    // Runtime checks of the plan against the memory model (docs/memory.md).
    // They only fire on a bug, a stale cache or a model drift: the planner
    // guarantees the budget and the model mirrors the allocations exactly.

    /// The device must still have room for what the sweep allocates next:
    /// the group workspaces and @p input_bytes of host input to copy in.
    void check_device_has_room(SizeType input_bytes) const {
        const double free_gb =
            algorithms::detail::ep_cuda_free_memory_gb(m_device_id);
        const double need_gb =
            m_extra_peak_gb +
            (static_cast<double>(input_bytes) / utils::kBytesPerGB);
        if (free_gb < need_gb) {
            throw std::runtime_error(fmt::format(
                "EPFreqSweep: device {} has {:.2f} GB free but the sweep "
                "still needs up to {:.2f} GB (plan peak {:.2f} GB). Free "
                "device memory or re-plan with a smaller "
                "max_process_memory_gb.",
                m_device_id, free_gb, need_gb,
                m_region_planner.get_stats().get_max_memory_gb()));
        }
    }

    /// Guard against plans whose branch_max is smaller than what a chunk's
    /// own plan needs.
    void
    check_branch_max(const std::vector<algorithms::EPChunkConfig>& chunk_cfgs,
                     const algorithms::detail::EPChunkGroup& group) const {
        for (SizeType i = group.begin; i < group.end; ++i) {
            const plans::FFAPlan<FoldType> plan(chunk_cfgs[i].cfg);
            const auto needed = algorithms::detail::compute_branch_max(
                plan.forecast_branching(m_poly_basis).max_children);
            if (needed > group.branch_max) {
                throw std::runtime_error(fmt::format(
                    "EPFreqSweep: chunk {} needs branch_max={} but the plan "
                    "provides {}. Re-plan (stale plan cache?).",
                    i, needed, group.branch_max));
            }
        }
    }

    /// After allocating the shared FFA buffers: they must match the model.
    void check_shared_allocation(SizeType buffer_size,
                                 SizeType coord_size) const {
        const SizeType actual = m_ffa_workspace.get_buffers_bytes() +
                                (m_fold_d.size() * sizeof(DeviceFoldT));
        const SizeType model =
            algorithms::detail::ep_cuda_shared_bytes<FoldType>(
                m_memory.nparams, buffer_size, coord_size);
        detail::check_ep_shared_vs_model(actual, model);
    }
};

} // namespace

namespace detail {
std::unique_ptr<EPFreqSweepEngine> make_ep_freq_sweep_gpu(
    const search::PulsarSearchConfig& cfg,
    bool show_progress,
    float min_pd,
    std::string_view poly_basis,
    float ref_ducy,
    const std::optional<std::filesystem::path>& plan_cache_file,
    std::optional<SizeType> n_runs,
    const std::optional<std::vector<SizeType>>& ref_segs,
    int device_id,
    const algorithms::PruneRFIConfig& rfi_config) {
    if (cfg.get_use_fourier()) {
        return std::make_unique<EPFreqSweepCudaEngine<ComplexType>>(
            cfg, show_progress, min_pd, poly_basis, ref_ducy, plan_cache_file,
            n_runs, ref_segs, device_id, rfi_config);
    }
    return std::make_unique<EPFreqSweepCudaEngine<float>>(
        cfg, show_progress, min_pd, poly_basis, ref_ducy, plan_cache_file,
        n_runs, ref_segs, device_id, rfi_config);
}
} // namespace detail

} // namespace loki::pipelines
