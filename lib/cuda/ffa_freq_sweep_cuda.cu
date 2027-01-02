#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <spdlog/spdlog.h>
#include <thrust/device_vector.h>

#include "loki/algorithms/regions.hpp"
#include "loki/common/backend.hpp"
#include "loki/common/plans.hpp"
#include "loki/common/types.hpp"
#include "loki/search/candidates.hpp"
#include "loki/search/configs.hpp"

#include "lib/algorithms/ep_memory.hpp"
#include "lib/algorithms/ep_memory_cuda.hpp"
#include "lib/algorithms/ffa_windows.hpp"
#include "lib/algorithms/planner_memory.hpp"
#include "lib/cuda/cuda_utils.cuh"
#include "lib/cuda/ffa_cuda.cuh"
#include "lib/cuda/ffa_score_cuda.cuh"
#include "lib/cuda/fft_cuda.cuh"
#include "lib/cuda/interrupt_cuda.cuh"
#include "lib/cuda/score_cuda.cuh"
#include "lib/cuda/workspace_cuda.cuh"
#include "lib/detail/error_check.hpp"
#include "lib/detail/nvtx.hpp"
#include "lib/detail/progress.hpp"
#include "lib/detail/timing.hpp"
#include "lib/detection/double_boxcar.hpp"
#include "lib/pipelines/ffa_freq_sweep_engine.hpp"
#include "lib/search/cands.hpp"
#include "lib/search/ffa_sweep_candidates.hpp"

namespace loki::pipelines {

template <SupportedFoldTypeCUDA FoldTypeCUDA>
class FFAFreqSweepCudaEngine final : public detail::FFAFreqSweepEngine {
public:
    using HostFoldT   = HostFoldType<FoldTypeCUDA>;
    using DeviceFoldT = DeviceFoldType<FoldTypeCUDA>;

    FFAFreqSweepCudaEngine(search::FFASearchConfig cfg,
                           int device_id,
                           bool show_progress)
        : m_base_cfg(std::move(cfg)),
          m_device_id(device_id),
          m_show_progress(show_progress),
          m_region_planner(create_region_planner(m_base_cfg, m_device_id)),
          m_region_decode(build_region_decode_table<HostFoldT>(
              m_region_planner.get_cfgs())),
          m_cands(m_region_planner.get_stats().get_max_candidates()),
          m_fft_manager(device_id) {
        const cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        const auto& planner_stats = m_region_planner.get_stats();
        // Without the input, which may be on the device already.
        algorithms::detail::check_cuda_has_room(
            "FFAFreqSweep", m_device_id,
            planner_stats.get_freq_sweep_memory_usage() -
                planner_stats.get_input_memory_usage());
        // Allocate buffers once, sized for the largest chunk
        m_ffa_workspace = memory::FFAWorkspaceCUDA<FoldTypeCUDA>(
            planner_stats.get_max_buffer_size(),
            planner_stats.get_max_coord_size(),
            planner_stats.get_max_ffa_levels(), m_base_cfg.get_nparams());
        // And the brute-fold tables: grown in the loop, the old and the new
        // one would exist at once, which the plan does not count.
        algorithms::detail::EPBruteTableSizes tables;
        for (const auto& cfg : m_region_planner.get_cfgs()) {
            const auto t = algorithms::detail::ep_cuda_brute_table_sizes(
                plans::FFAPlan<HostFoldT>(cfg));
            tables.nfreqs = std::max(tables.nfreqs, t.nfreqs);
            tables.starts = std::max(tables.starts, t.starts);
        }
        m_ffa_workspace.reserve_brute_tables(tables.nfreqs, tables.starts);
        if constexpr (std::is_same_v<FoldTypeCUDA, ComplexTypeCUDA>) {
            const auto& cfgs = m_region_planner.get_cfgs();
            std::vector<SizeType> n_reals;
            n_reals.reserve(cfgs.size());
            for (const auto& cfg : cfgs) {
                n_reals.push_back(cfg.get_nbins());
            }
            m_fft_manager.prepare_plans(n_reals);
        }
        if constexpr (std::is_same_v<FoldTypeCUDA, ComplexTypeCUDA>) {
            // The FFT tables of the fused Fourier scorer, uploaded before the
            // pipeline.
            for (const auto& cfg : m_region_planner.get_cfgs()) {
                const auto nbins = cfg.get_nbins();
                if (core::ffa_final_score_fourier_supported(nbins)) {
                    (void)m_ffa_workspace.fft_table(nbins);
                }
            }
        }
        // Per-chunk widths as the kernels take them (host source of the
        // async uploads).
        m_widths_u32.reserve(m_region_decode.size());
        for (const auto& dec : m_region_decode) {
            m_widths_u32.emplace_back(dec.widths.begin(), dec.widths.end());
        }
        const auto scratch_size = planner_stats.get_max_scores_scratch_size();
        // The host forecast counts this much (ffa_cuda_host_bytes).
        const auto staging_size =
            std::min(scratch_size, algorithms::detail::kGpuScoreScratchCap);
        m_scores_staging.resize(staging_size);
        m_indices_staging.resize(staging_size);
        m_write_param_sets_batch.resize(
            planner_stats.get_write_param_sets_size());
        m_width_batch.resize(algorithms::kFFAFreqSweepWriteBatchSize);
        m_nbins_batch.resize(algorithms::kFFAFreqSweepWriteBatchSize);
        m_ffa_stats = std::make_unique<search::FFAStatsCollection>();
        m_stream    = cuda_utils::ScopedStream::create(m_device_id);

        m_fold_time_d.resize(planner_stats.get_max_buffer_size_time());
        // Two score-scratch slots: the GPU fills one while the host copies
        // the other out. Fused chunks drop pairs past the capacity (and are
        // rescored); unfused chunks are planned to fit.
        m_copy_stream = cuda_utils::ScopedStream::create(m_device_id,
                                                         cudaStreamNonBlocking);
        SizeType max_widths = 0;
        for (const auto& widths : m_widths_u32) {
            max_widths = std::max(max_widths, widths.size());
        }
        for (auto& slot : m_slots) {
            slot.scores_d.resize(scratch_size);
            slot.indices_d.resize(scratch_size);
            slot.widths_d.resize(max_widths);
            slot.done   = cuda_utils::create_event();
            slot.copied = cuda_utils::create_event();
        }

        // Device memory the planner budgets for the sweep. "Other" is the
        // brute-fold tables.
        const float total_gb = planner_stats.get_freq_sweep_memory_usage();
        const float other_gb = total_gb -
                               planner_stats.get_buffer_memory_usage() -
                               planner_stats.get_coord_memory_usage() -
                               planner_stats.get_device_extra_memory_usage();
        spdlog::info("FfaFreqSweep device memory {:.2f} GB ({:.2f} GB fold "
                     "buffers + {:.2f} GB coords + {:.2f} GB extra + {:.2f} "
                     "GB other)",
                     total_gb, planner_stats.get_buffer_memory_usage(),
                     planner_stats.get_coord_memory_usage(),
                     planner_stats.get_device_extra_memory_usage(), other_gb);
        spdlog::info("FfaFreqSweep will process {} chunks, keeping up to "
                     "{} candidates in RAM before flushing to disk",
                     m_region_planner.get_nregions(), m_cands.get_capacity());
    }

    ~FFAFreqSweepCudaEngine() noexcept final {
        // Both drain, so nothing uses the buffers any more.
        m_copy_stream.reset();
        m_stream.reset();
        for (auto& slot : m_slots) {
            cuda_utils::release_on_device(m_device_id, slot.scores_d,
                                          slot.indices_d, slot.widths_d,
                                          slot.done, slot.copied);
        }
        cuda_utils::release_on_device(m_device_id, m_ts_e_d, m_ts_v_d,
                                      m_fold_time_d, m_widths_d,
                                      m_ffa_workspace);
    }
    FFAFreqSweepCudaEngine(const FFAFreqSweepCudaEngine&)            = delete;
    FFAFreqSweepCudaEngine& operator=(const FFAFreqSweepCudaEngine&) = delete;
    FFAFreqSweepCudaEngine(FFAFreqSweepCudaEngine&&)                 = delete;
    FFAFreqSweepCudaEngine& operator=(FFAFreqSweepCudaEngine&&)      = delete;

    void execute(const detail::SweepInput& input,
                 const std::filesystem::path& outdir,
                 std::string_view file_prefix,
                 std::string_view config_toml,
                 const search::CandidateOptions& candidates) override {
        const nvtx::Range range("ffa sweep (cuda)");
        const cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        timing::SimpleTimer sweep_timer;
        sweep_timer.start();
        timing::SimpleTimer timer;
        // The host's time: "ffa" is what it spends queueing the GPU's work and
        // waiting for it (folds, merges and scores; no stage has a time of its
        // own), "io" the rest.
        search::FFATimerStats timers;
        timer.start();
        // Reset accumulated state so repeated execute() calls are independent
        m_ffa_stats = std::make_unique<search::FFAStatsCollection>();
        m_cands.clear();
        m_total_passing_scores = 0;
        m_cap.reset();
        if (candidates.enabled && candidates.max_per_cell != 0) {
            m_cap.emplace(candidates, m_base_cfg.get_tobs());
        }
        // An earlier call that threw may have left a slot selected.
        m_ffa_workspace.select_staging_slot(-1);

        // The input on the device: a resident series in place, host input
        // copied once.
        cudaStream_t stream = m_stream.get();
        // The copy of an earlier call would count as room taken.
        cuda_utils::release_on_device(m_device_id, m_ts_e_d, m_ts_v_d);
        if (input.resident()) {
            if (input.device_e.size() != input.device_v.size()) {
                throw std::invalid_argument(
                    "FFAFreqSweep::execute: ts_e and ts_v sizes differ");
            }
            m_in_e = {input.device_e.data(), input.device_e.size()};
            m_in_v = {input.device_v.data(), input.device_v.size()};
        } else {
            const auto ts_e = input.host_e;
            const auto ts_v = input.host_v;
            algorithms::detail::check_cuda_has_room(
                "FFAFreqSweep", m_device_id,
                static_cast<double>(ts_e.size_bytes() + ts_v.size_bytes()) /
                    utils::kBytesPerGB);
            m_ts_e_d.resize(ts_e.size());
            m_ts_v_d.resize(ts_v.size());
            cuda_utils::check_cuda_call(
                cudaMemcpyAsync(thrust::raw_pointer_cast(m_ts_e_d.data()),
                                ts_e.data(), ts_e.size() * sizeof(float),
                                cudaMemcpyHostToDevice, stream),
                "cudaMemcpyAsync ts_e failed");
            cuda_utils::check_cuda_call(
                cudaMemcpyAsync(thrust::raw_pointer_cast(m_ts_v_d.data()),
                                ts_v.data(), ts_v.size() * sizeof(float),
                                cudaMemcpyHostToDevice, stream),
                "cudaMemcpyAsync ts_v failed");
            cuda_utils::check_cuda_call(
                cudaStreamSynchronize(stream),
                "Input data copy stream synchronization failed");
            m_in_e = {thrust::raw_pointer_cast(m_ts_e_d.data()),
                      m_ts_e_d.size()};
            m_in_v = {thrust::raw_pointer_cast(m_ts_v_d.data()),
                      m_ts_v_d.size()};
        }

        // Write metadata to result file
        const std::string filebase = fmt::format("{}_ffa", file_prefix);
        const auto result_file =
            outdir / fmt::format("{}_results.h5", filebase);
        auto writer = search::FFAResultWriter(
            result_file, search::FFAResultWriter::Mode::kWrite);
        writer.write_metadata(
            search::FFAResultMetadata(m_base_cfg, config_toml, "cuda"));
        writer.write_regions(m_region_planner.get_cfgs());
        timers["io"] += timer.stop();

        double accumulated_flops     = 0.0;
        const auto& ffa_regions_cfgs = m_region_planner.get_cfgs();
        // Two-slot pipeline: chunk i runs on the GPU while the host
        // collects chunk i - 1's candidates and writes them out.
        std::optional<InFlight> prev;
        // Synchronize both streams before unwinding prev or member staging
        // buffers if an exception or interrupt unwinds execute().
        struct StreamDrainGuard {
            cudaStream_t copy_stream;
            cudaStream_t compute_stream;
            ~StreamDrainGuard() noexcept {
                if (copy_stream != nullptr) {
                    (void)cudaStreamSynchronize(copy_stream);
                }
                if (compute_stream != nullptr) {
                    (void)cudaStreamSynchronize(compute_stream);
                }
            }
        } stream_drain_guard{m_copy_stream.get(), stream};
        std::vector<SizeType> redo;
        // One bar over the chunks: the merge levels of a chunk are only
        // queued, so they have no progress to show.
        progress::ProgressTracker bar("Computing FFA", ffa_regions_cfgs.size(),
                                      m_show_progress);
        const auto finish = [&](InFlight& f) {
            finish_in_flight(f, writer, timers, redo);
            bar.set_progress(f.region + 1 - redo.size());
        };
        for (SizeType i = 0; i < ffa_regions_cfgs.size(); ++i) {
            loki::interrupt::check(stream);
            const search::FFASearchConfig& cfg_cur = ffa_regions_cfgs[i];
            const auto& freq_limits = cfg_cur.get_param_limits().back();
            spdlog::debug("Processing chunk f0 (Hz): [{:08.3f}, {:08.3f}]",
                          freq_limits.min, freq_limits.max);
            accumulated_flops += m_region_decode[i].gflops;
            const nvtx::Range chunk_range("ffa sweep: chunk");
            timer.start();
            auto core = std::make_unique<algorithms::FFACudaCore<FoldTypeCUDA>>(
                m_ffa_workspace, m_fft_manager, cfg_cur, m_device_id,
                nominal_band(i));
            if (!algorithms::detail::gpu_fused_score_applies(
                    core->get_plan())) {
                // Unfused chunk: drain the pipeline and run it in order.
                timers["ffa"] += timer.stop();
                if (prev) {
                    finish(*prev);
                    prev.reset();
                }
                execute_ffa_region(*core, i, writer, timers, stream);
                bar.set_progress(i + 1 - redo.size());
                continue;
            }
            const int slot = prev ? 1 - prev->slot : 0;
            InFlight cur{.region = i, .core = std::move(core), .slot = slot};
            launch_in_flight(cur, stream);
            timers["ffa"] += timer.stop();
            if (prev) {
                finish(*prev);
            }
            prev = std::move(cur);
        }
        if (prev) {
            finish(*prev);
            prev.reset();
        }
        // Chunks whose candidates overflowed the scratch, scored again in
        // profile ranges.
        SizeType n_done = ffa_regions_cfgs.size() - redo.size();
        for (const SizeType i : redo) {
            loki::interrupt::check(stream);
            timer.start();
            algorithms::FFACudaCore<FoldTypeCUDA> core(
                m_ffa_workspace, m_fft_manager, ffa_regions_cfgs[i],
                m_device_id, nominal_band(i));
            timers["ffa"] += timer.stop();
            execute_ffa_region(core, i, writer, timers, stream);
            bar.set_progress(++n_done);
        }

        bar.mark_as_completed();
        // Drain whatever is still in RAM
        timer.start();
        flush(writer, /*last=*/true);
        timers["io"] += timer.stop();
        m_ffa_stats->update_stats(timers,
                                  static_cast<float>(accumulated_flops));
        const float total_runtime = sweep_timer.stop();
        writer.write_ffa_stats(*m_ffa_stats, total_runtime);
        writer.finalize();
        spdlog::info("FFA Freq Sweep complete: {} candidates above S/N {:.2f}",
                     m_total_passing_scores, m_base_cfg.get_snr_min());
        spdlog::info("FFA Freq Sweep: wall {:.1f} s; timer: {}", total_runtime,
                     m_ffa_stats->get_concise_timer_summary());
    }

private:
    search::FFASearchConfig m_base_cfg;
    int m_device_id;
    bool m_show_progress;
    algorithms::FFARegionPlanner<HostFoldT> m_region_planner;
    std::vector<search::RegionDecode> m_region_decode;
    // Fixed-capacity accumulator; drained to disk whenever it fills up.
    search::CandidateBuffer m_cands;
    std::optional<search::SweepCellCap> m_cap;

    memory::FFAWorkspaceCUDA<FoldTypeCUDA> m_ffa_workspace;
    math::GpuFFTManager m_fft_manager;
    SizeType m_total_passing_scores{};
    // Host staging for one chunk's compacted device output.
    std::vector<float> m_scores_staging;
    std::vector<uint32_t> m_indices_staging;
    std::vector<double> m_write_param_sets_batch;
    std::vector<std::uint32_t> m_width_batch;
    std::vector<std::uint32_t> m_nbins_batch;
    cuda_utils::ScopedStream m_stream;

    std::unique_ptr<search::FFAStatsCollection> m_ffa_stats;
    // Persistent input/output buffers
    thrust::device_vector<float> m_ts_e_d;
    thrust::device_vector<float> m_ts_v_d;
    /// The input the current execute() searches (own copy or resident).
    cuda::std::span<const float> m_in_e;
    cuda::std::span<const float> m_in_v;
    thrust::device_vector<float> m_fold_time_d;
    thrust::device_vector<uint32_t> m_widths_d;

    struct ScoreSlot {
        explicit ScoreSlot(int device_id) : counter(device_id) {}
        cuda_utils::DeviceVectorNoInit<float> scores_d;
        cuda_utils::DeviceVectorNoInit<uint32_t> indices_d;
        thrust::device_vector<uint32_t> widths_d;
        memory::DeviceCounter counter;
        core::FFAFinalScoreArgs args;
        cuda_utils::UniqueEvent done;   // chunk scored, count copied
        cuda_utils::UniqueEvent copied; // candidates copied out
    };
    std::array<ScoreSlot, 2> m_slots{ScoreSlot(m_device_id),
                                     ScoreSlot(m_device_id)};
    std::vector<std::vector<uint32_t>> m_widths_u32;
    cuda_utils::ScopedStream m_copy_stream;

    memory::DeviceCounter m_passing_counter{m_device_id};

    // The plan of FFARegionPlanner(Exec::cuda), shared with the dry run.
    static algorithms::FFARegionPlanner<HostFoldT>
    create_region_planner(const search::FFASearchConfig& base_cfg,
                          int device_id) {
        return algorithms::FFARegionPlanner<HostFoldT>(base_cfg,
                                                       Exec::cuda(device_id));
    }

    // A fused chunk whose GPU work is queued: its core, and the scratch slot
    // its candidates and count land in.
    struct InFlight {
        SizeType region{};
        std::unique_ptr<algorithms::FFACudaCore<FoldTypeCUDA>> core;
        int slot{};
    };

    /// The part of a chunk's band that no other chunk covers.
    [[nodiscard]] ParamLimit nominal_band(SizeType region) const {
        const auto& chunk = m_region_planner.get_chunk_stats()[region];
        return {.min = chunk.nominal_f_start, .max = chunk.nominal_f_end};
    }

    /// Queue a fused chunk on `stream`. Some plans wait for the GPU here, after
    /// everything queued before: frequency-only ones read back which merge
    /// levels fuse (check_fuse_levels_freq), large accel and jerk ones a sample
    /// of the parent bound (FFAParentBound).
    void launch_in_flight(InFlight& f, cudaStream_t stream) {
        const auto& dec = m_region_decode[f.region];
        const auto& cfg = m_region_planner.get_cfgs()[f.region];
        auto& slot      = m_slots[static_cast<size_t>(f.slot)];
        error_check::check_equal(f.core->get_plan().get_ncoords().back(),
                                 dec.ncoords,
                                 "FfaFreqSweep: decode table is out of sync "
                                 "with the FFA plan");
        error_check::check_less_equal(dec.widths.size(), slot.widths_d.size(),
                                      "FfaFreqSweep: too many boxcar widths");
        // The slot's scratch is free once the host copied its previous
        // chunk out (a no-op before the slot is first used).
        cuda_utils::check_cuda_call(
            cudaStreamWaitEvent(stream, slot.copied.get(), 0),
            "FfaFreqSweep: cudaStreamWaitEvent failed");
        // Every upload of this chunk goes through the slot's pinned staging
        // (truly asynchronous; the slot's previous chunk has finished).
        m_ffa_workspace.select_staging_slot(f.slot);
        const auto& widths_u32 = m_widths_u32[f.region];
        const void* widths_h   = m_ffa_workspace.stage(
            widths_u32.data(), widths_u32.size() * sizeof(uint32_t));
        cuda_utils::check_cuda_call(
            cudaMemcpyAsync(thrust::raw_pointer_cast(slot.widths_d.data()),
                            widths_h, widths_u32.size() * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, stream),
            "FfaFreqSweep: widths upload failed");
        slot.counter.reset(stream);
        const float fold_scale =
            std::is_same_v<FoldTypeCUDA, ComplexTypeCUDA>
                ? 1.0F / static_cast<float>(cfg.get_nbins())
                : 1.0F;
        const auto score_mode = cfg.get_score_mode();
        const float double_c2 =
            (score_mode == detection::ScoreMode::kDoubleBoxcarGlrt)
                ? detection::detail::lookup_double_c2(
                      cfg.get_nbins(), dec.widths, /*multi_stage=*/false)
                : 0.0F;
        slot.args = core::FFAFinalScoreArgs{
            .widths     = thrust::raw_pointer_cast(slot.widths_d.data()),
            .nwidths    = static_cast<uint32_t>(dec.widths.size()),
            .first_pass = true,
            .wmax       = std::ranges::max(widths_u32),
            .threshold  = static_cast<float>(cfg.get_snr_min()),
            .fold_scale = fold_scale,
            .scores     = thrust::raw_pointer_cast(slot.scores_d.data()),
            .indices    = thrust::raw_pointer_cast(slot.indices_d.data()),
            .counter    = slot.counter.data(),
            .capacity   = static_cast<uint32_t>(m_scores_staging.size()),
            .score_mode = score_mode,
            .double_c2  = double_c2,
        };
        const cuda::std::span<DeviceFoldT> work(
            reinterpret_cast<DeviceFoldT*>(
                thrust::raw_pointer_cast(m_fold_time_d.data())),
            f.core->sweep_buffer_size());
        f.core->execute_score(m_in_e, m_in_v, work, slot.args, stream);
        cuda_utils::check_cuda_call(
            cudaMemcpyAsync(slot.counter.h_ptr, slot.counter.d_ptr,
                            sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
            "FfaFreqSweep: counter copy failed");
        cuda_utils::check_cuda_call(cudaEventRecord(slot.done.get(), stream),
                                    "FfaFreqSweep: cudaEventRecord failed");
        m_ffa_workspace.select_staging_slot(-1);
    }

    /// Wait for a queued chunk and move its candidates to the host buffer,
    /// writing the buffer out once it holds kFlushRows candidates.
    void finish_in_flight(InFlight& f,
                          search::FFAResultWriter& writer,
                          search::FFATimerStats& timers,
                          std::vector<SizeType>& redo) {
        const nvtx::Range range("ffa sweep: collect candidates");
        auto& slot                     = m_slots[static_cast<size_t>(f.slot)];
        const cudaStream_t copy_stream = m_copy_stream.get();
        timing::SimpleTimer timer;
        timer.start();
        cuda_utils::check_cuda_call(
            cudaEventSynchronize(slot.done.get()),
            "FfaFreqSweep: cudaEventSynchronize failed");
        timers["ffa"] += timer.stop();
        timer.start();
        const SizeType n_passing = *slot.counter.h_ptr;
        cuda_utils::check_cuda_call(
            cudaStreamWaitEvent(copy_stream, slot.done.get(), 0),
            "FfaFreqSweep: cudaStreamWaitEvent failed");
        if (n_passing > slot.args.capacity) {
            // Rescored in ranges after the sweep (the parent level is gone).
            redo.push_back(f.region);
        } else if (n_passing > 0) {
            // Pageable destination: the copy has completed on return.
            cuda_utils::check_cuda_call(
                cudaMemcpyAsync(m_scores_staging.data(),
                                thrust::raw_pointer_cast(slot.scores_d.data()),
                                n_passing * sizeof(float),
                                cudaMemcpyDeviceToHost, copy_stream),
                "FfaFreqSweep: scores copy failed");
            cuda_utils::check_cuda_call(
                cudaMemcpyAsync(m_indices_staging.data(),
                                thrust::raw_pointer_cast(slot.indices_d.data()),
                                n_passing * sizeof(uint32_t),
                                cudaMemcpyDeviceToHost, copy_stream),
                "FfaFreqSweep: indices copy failed");
        }
        cuda_utils::check_cuda_call(
            cudaEventRecord(slot.copied.get(), copy_stream),
            "FfaFreqSweep: cudaEventRecord failed");
        if (n_passing > slot.args.capacity) {
            timers["io"] += timer.stop();
            return;
        }
        if (n_passing > 0) {
            // Ensure the asynchronous D2H copy into pageable staging has
            // finished before stage_candidates reads m_scores_staging /
            // m_indices_staging.
            cuda_utils::check_cuda_call(
                cudaStreamSynchronize(copy_stream),
                "FfaFreqSweep: copy stream synchronize failed");
        }
        stage_candidates(n_passing, f.region, writer);
        m_total_passing_scores += n_passing;
        if (m_cands.get_size() >= search::kFlushRows) {
            flush(writer);
        }
        timers["io"] += timer.stop();
    }

    /// Applies the cell cap, if any, and writes the buffered candidates out;
    /// with a cap, only if many remain or @p last.
    void flush(search::FFAResultWriter& writer, bool last = false) {
        search::flush_candidates(m_cands, m_region_decode, writer,
                                 m_write_param_sets_batch, m_width_batch,
                                 m_nbins_batch, m_base_cfg.get_nparams(),
                                 m_cap ? &*m_cap : nullptr, last);
    }

    void execute_ffa_region(algorithms::FFACudaCore<FoldTypeCUDA>& the_ffa,
                            SizeType region_id,
                            search::FFAResultWriter& writer,
                            search::FFATimerStats& timers,
                            cudaStream_t stream) {
        timing::SimpleTimer timer;
        timer.start();
        const auto& cfg = m_region_planner.get_cfgs()[region_id];
        const plans::FFAPlan<HostFoldT>& ffa_plan = the_ffa.get_plan();
        const auto& dec                           = m_region_decode[region_id];
        error_check::check_equal(dec.nsegments, SizeType{1},
                                 "FfaFreqSweep::execute_ffa_region: nsegments "
                                 "must be 1 to call scoring function");
        // The decode strides must describe the fold layout we just produced.
        error_check::check_equal(ffa_plan.get_ncoords().back(), dec.ncoords,
                                 "FfaFreqSweep::execute_ffa_region: decode "
                                 "table is out of sync with the FFA plan");
        // Boxcar widths follow nbins, which differs between regions, so they
        // must be re-uploaded per chunk rather than once at construction.
        m_widths_d = dec.widths;
        // Fourier folds skip the IRFFT 1/nbins pass; the scorer applies it
        // to each value as it loads it (the same multiply, so the same bits).
        const float fold_scale =
            std::is_same_v<FoldTypeCUDA, ComplexTypeCUDA>
                ? 1.0F / static_cast<float>(cfg.get_nbins())
                : 1.0F;
        const auto threshold  = static_cast<float>(cfg.get_snr_min());
        const auto score_mode = cfg.get_score_mode();
        const float double_c2 =
            (score_mode == detection::ScoreMode::kDoubleBoxcarGlrt)
                ? detection::detail::lookup_double_c2(
                      cfg.get_nbins(), dec.widths, /*multi_stage=*/false)
                : 0.0F;

        if (algorithms::detail::gpu_fused_score_applies(ffa_plan)) {
            // The last level is merged and scored on chip; the final fold
            // is never stored. The work buffer is the second ping-pong
            // buffer, in fold units.
            core::FFAFinalScoreArgs args{
                .widths     = thrust::raw_pointer_cast(m_widths_d.data()),
                .nwidths    = static_cast<uint32_t>(m_widths_d.size()),
                .first_pass = true,
                .wmax       = std::ranges::max(m_widths_u32[region_id]),
                .threshold  = threshold,
                .fold_scale = fold_scale,
                .scores = thrust::raw_pointer_cast(m_slots[0].scores_d.data()),
                .indices =
                    thrust::raw_pointer_cast(m_slots[0].indices_d.data()),
                .counter    = m_passing_counter.data(),
                .capacity   = static_cast<uint32_t>(m_slots[0].scores_d.size()),
                .score_mode = score_mode,
                .double_c2  = double_c2,
            };
            const cuda::std::span<DeviceFoldT> work(
                reinterpret_cast<DeviceFoldT*>(
                    thrust::raw_pointer_cast(m_fold_time_d.data())),
                the_ffa.sweep_buffer_size());
            m_passing_counter.reset(stream);
            the_ffa.execute_score(m_in_e, m_in_v, work, args, stream);
            const SizeType n_passing = m_passing_counter.value_sync(stream);
            timers["ffa"] += timer.stop();

            if (n_passing <= args.capacity) {
                timer.start();
                copy_candidates_to_host(n_passing, region_id, writer, stream);
                timers["io"] += timer.stop();
            } else {
                rescore_in_ranges(the_ffa, args, the_ffa.get_n_scored(),
                                  n_passing, region_id, writer, timers, stream);
            }
            m_total_passing_scores += n_passing;
            return;
        }

        // Unfused: store the final fold, then score it.
        const auto n_scores = dec.get_n_scores();
        error_check::check_less_equal(
            n_scores, SizeType{m_slots[0].scores_d.size()},
            "FfaFreqSweep::execute_ffa_region: score scratch too small for "
            "an unfused chunk");
        const auto fold_size_time = ffa_plan.get_fold_size_time();
        if constexpr (std::is_same_v<FoldTypeCUDA, ComplexTypeCUDA>) {
            the_ffa.execute(m_in_e, m_in_v,
                            cuda_utils::as_span(
                                m_fold_time_d, ffa_plan.get_buffer_size_time()),
                            stream, /*normalize=*/false);
        } else {
            the_ffa.execute(
                m_in_e, m_in_v,
                cuda_utils::as_span(m_fold_time_d, ffa_plan.get_buffer_size()),
                stream);
        }
        const SizeType n_passing = detection::score_and_filter_cuda_d(
            cuda_utils::as_span(m_fold_time_d, fold_size_time),
            cuda_utils::as_span(m_widths_d),
            cuda_utils::as_span(m_slots[0].scores_d, n_scores),
            cuda_utils::as_span(m_slots[0].indices_d, n_scores), threshold,
            dec.ncoords, dec.nbins, stream, m_passing_counter, fold_scale,
            score_mode, double_c2);
        timers["ffa"] += timer.stop();

        // Every profile was scored: of an accel chunk keep the columns of its
        // own band, as the fused path and the CPU do.
        std::optional<algorithms::detail::FinalColumns> columns;
        if (ffa_plan.get_n_params() == 2) {
            columns = algorithms::detail::final_columns(
                ffa_plan, nominal_band(region_id));
        }
        timer.start();
        m_total_passing_scores += copy_candidates_to_host(
            n_passing, region_id, writer, stream, columns);
        timers["io"] += timer.stop();
    }

    /**
     * @brief More pairs passed than the score scratch holds: score the final
     * level again in profile ranges, halving a range until it fits. The
     * parent level is still intact, so only the fused final level reruns.
     */
    void rescore_in_ranges(algorithms::FFACudaCore<FoldTypeCUDA>& the_ffa,
                           core::FFAFinalScoreArgs args,
                           SizeType ncoords,
                           SizeType n_passing,
                           SizeType region_id,
                           search::FFAResultWriter& writer,
                           search::FFATimerStats& timers,
                           cudaStream_t stream) {
        timing::SimpleTimer timer;
        const SizeType cap = args.capacity;
        const SizeType pieces =
            std::min<SizeType>(ncoords, ((2 * n_passing) + cap - 1) / cap);
        std::vector<std::pair<SizeType, SizeType>> todo;
        for (SizeType i = pieces; i-- > 0;) {
            todo.emplace_back((ncoords * i) / pieces,
                              (ncoords * (i + 1)) / pieces);
        }
        SizeType total = 0;
        while (!todo.empty()) {
            const auto [begin, end] = todo.back();
            todo.pop_back();
            args.profile_begin = static_cast<uint32_t>(begin);
            args.profile_end   = static_cast<uint32_t>(end);
            timer.start();
            m_passing_counter.reset(stream);
            the_ffa.rescore_final(args, stream);
            const SizeType n = m_passing_counter.value_sync(stream);
            timers["ffa"] += timer.stop();
            if (n > cap) {
                // One profile has at most a pair per width.
                error_check::check_greater(
                    end - begin, SizeType{1},
                    "FfaFreqSweep: score scratch below one profile");
                const SizeType mid = begin + ((end - begin) / 2);
                todo.emplace_back(mid, end);
                todo.emplace_back(begin, mid);
                continue;
            }
            timer.start();
            copy_candidates_to_host(n, region_id, writer, stream);
            timers["io"] += timer.stop();
            total += n;
        }
        error_check::check_equal(total, n_passing,
                                 "FfaFreqSweep: range rescoring lost pairs");
    }

    /**
     * @brief Move this chunk's compacted candidates from device to the host
     * accumulator, draining the accumulator whenever it fills up. Returns how
     * many: only those in @p columns of the final grid, if given.
     *
     * @note The filter kernel claims output slots via atomicAdd, so the order
     * within a chunk (and hence the row order in the result file) is not
     * reproducible run to run.
     */
    SizeType copy_candidates_to_host(
        SizeType n_passing,
        SizeType region_id,
        search::FFAResultWriter& writer,
        cudaStream_t stream,
        std::optional<algorithms::detail::FinalColumns> columns =
            std::nullopt) {
        // In pieces: an unfused chunk can have more than the staging holds.
        SizeType total = 0;
        for (SizeType at = 0; at < n_passing; at += m_scores_staging.size()) {
            SizeType n = std::min(m_scores_staging.size(), n_passing - at);
            cuda_utils::check_cuda_call(
                cudaMemcpyAsync(
                    m_scores_staging.data(),
                    thrust::raw_pointer_cast(m_slots[0].scores_d.data()) + at,
                    n * sizeof(float), cudaMemcpyDeviceToHost, stream),
                "scores copy failed");
            cuda_utils::check_cuda_call(
                cudaMemcpyAsync(
                    m_indices_staging.data(),
                    thrust::raw_pointer_cast(m_slots[0].indices_d.data()) + at,
                    n * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
                "passing indices copy failed");
            cuda_utils::check_cuda_call(cudaStreamSynchronize(stream),
                                        "stream synchronization failed");
            if (columns) {
                n = keep_columns(n, region_id, *columns);
            }
            stage_candidates(n, region_id, writer);
            total += n;
        }
        return total;
    }

    /// Drops the staged candidates outside @p columns; returns how many stay.
    SizeType keep_columns(SizeType n_passing,
                          SizeType region_id,
                          algorithms::detail::FinalColumns columns) {
        const auto& dec        = m_region_decode[region_id];
        const SizeType nwidths = dec.widths.size();
        const SizeType row_len = dec.param_counts.back();
        SizeType kept          = 0;
        for (SizeType i = 0; i < n_passing; ++i) {
            const SizeType col = (m_indices_staging[i] / nwidths) % row_len;
            if (col - columns.first < columns.count) {
                m_indices_staging[kept] = m_indices_staging[i];
                m_scores_staging[kept]  = m_scores_staging[i];
                ++kept;
            }
        }
        return kept;
    }

    /// Append the staged candidates of one chunk to the host accumulator,
    /// draining it to disk whenever it fills up.
    void stage_candidates(SizeType n_passing,
                          SizeType region_id,
                          search::FFAResultWriter& writer) {
        SizeType copied = 0;
        while (copied < n_passing) {
            if (m_cands.is_full()) {
                flush(writer);
            }
            const SizeType chunk =
                std::min(m_cands.get_space(), n_passing - copied);
            std::copy_n(m_scores_staging.begin() +
                            static_cast<IndexType>(copied),
                        chunk, m_cands.get_scores_tail(chunk).begin());
            std::copy_n(m_indices_staging.begin() +
                            static_cast<IndexType>(copied),
                        chunk, m_cands.get_indices_tail(chunk).begin());
            m_cands.commit(chunk, static_cast<uint32_t>(region_id));
            copied += chunk;
        }
    }

}; // End FFAFreqSweepCudaEngine definition

namespace detail {
std::unique_ptr<FFAFreqSweepEngine> make_ffa_freq_sweep_gpu(
    const search::FFASearchConfig& cfg, int device_id, bool show_progress) {
    if (cfg.get_use_fourier()) {
        return std::make_unique<FFAFreqSweepCudaEngine<ComplexTypeCUDA>>(
            cfg, device_id, show_progress);
    }
    return std::make_unique<FFAFreqSweepCudaEngine<float>>(cfg, device_id,
                                                           show_progress);
}
} // namespace detail

} // namespace loki::pipelines
