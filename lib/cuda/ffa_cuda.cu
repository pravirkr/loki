#include "lib/cuda/ffa_cuda.cuh"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <cuda_runtime.h>
#include <fmt/ranges.h>
#include <spdlog/spdlog.h>
#include <thrust/copy.h>
#include <thrust/device_vector.h>

#include "loki/common/backend.hpp"
#include "loki/common/plans.hpp"
#include "loki/common/types.hpp"
#include "loki/search/configs.hpp"
#include "loki/utils/fft.hpp"
#include "loki/utils/workspace.hpp"

#include "lib/algorithms/ffa_engine.hpp"
#include "lib/algorithms/ffa_windows.hpp"
#include "lib/algorithms/planner_memory.hpp"
#include "lib/cuda/cuda_utils.cuh"
#include "lib/cuda/ffa_parent_bound_cuda.cuh"
#include "lib/cuda/fft_cuda.cuh"
#include "lib/cuda/kernels_cuda.cuh"
#include "lib/cuda/score_cuda.cuh"
#include "lib/cuda/taylor_cuda.cuh"
#include "lib/cuda/taylor_ffa_cuda.cuh"
#include "lib/cuda/workspace_cuda.cuh"
#include "lib/detail/error_check.hpp"
#include "lib/detail/nvtx.hpp"
#include "lib/detail/progress.hpp"
#include "lib/detail/timing.hpp"
#include "lib/detail/utils.hpp"
#include "lib/detection/double_boxcar.hpp"

namespace loki::algorithms {

// FFACudaCore::Impl implementation
template <SupportedFoldTypeCUDA FoldTypeCUDA>
class FFACudaCore<FoldTypeCUDA>::Impl {
public:
    using HostFoldT   = HostFoldType<FoldTypeCUDA>;
    using DeviceFoldT = DeviceFoldType<FoldTypeCUDA>;

    explicit Impl(search::FFASearchConfig cfg, int device_id)
        : m_cfg(std::move(cfg)),
          m_ffa_plan(m_cfg),
          m_device_id(device_id),
          m_is_freq_only(m_cfg.get_nparams() == 1),
          m_workspace_ptr(&m_workspace_storage),
          m_fft_storage(std::in_place, device_id),
          m_fft_ptr(&*m_fft_storage) {
        cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        m_workspace_storage =
            memory::FFAWorkspaceCUDA<FoldTypeCUDA>(m_ffa_plan);
        m_buffer_size = m_ffa_plan.get_buffer_size();
        // Validate workspace
        const auto& ws = get_workspace();
        ws.validate(m_ffa_plan);
        m_bf_freqs = m_ffa_plan.compute_param_grid(0).back();
        log_info();
    }

    explicit Impl(memory::FFAWorkspaceCUDA<FoldTypeCUDA>& workspace,
                  math::GpuFFTManager& fft_manager,
                  search::FFASearchConfig cfg,
                  int device_id,
                  std::optional<ParamLimit> band = std::nullopt)
        : m_cfg(std::move(cfg)),
          m_ffa_plan(m_cfg),
          m_device_id(device_id),
          m_is_freq_only(m_cfg.get_nparams() == 1),
          m_workspace_storage(),
          m_workspace_ptr(&workspace),
          m_fft_ptr(&fft_manager),
          m_band(band) {
        cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        m_buffer_size = m_ffa_plan.get_buffer_size();
        if (m_band) {
            m_buffer_size = detail::gpu_sweep_buffer_size(m_ffa_plan);
            if (m_ffa_plan.get_n_params() == 2) {
                m_level_windows =
                    detail::plan_level_windows(m_ffa_plan, *m_band);
            }
            if (detail::sweep_merges_four(m_ffa_plan)) {
                m_buffer_size =
                    detail::sweep_buffer_size(m_ffa_plan, m_level_windows);
            }
        }
        // Validate workspace
        const auto& ws = get_workspace();
        ws.validate(m_ffa_plan, m_buffer_size,
                    m_band ? detail::gpu_sweep_coord_size(m_ffa_plan)
                           : m_ffa_plan.get_coord_size());
        // The brute fold uses workspace tables (no per-call allocation).
        m_bf_freqs = m_ffa_plan.compute_param_grid(0).back();
        log_info();
    }

    ~Impl() {
        cuda_utils::release_on_device(m_device_id, m_ts_e_d, m_ts_v_d, m_fold_d,
                                      m_fold_d_time, m_workspace_storage);
    }
    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;
    Impl(Impl&&)                 = delete;
    Impl& operator=(Impl&&)      = delete;

    const plans::FFAPlan<HostFoldT>& get_plan() const { return m_ffa_plan; }
    [[nodiscard]] plans::FFAPlan<HostFoldT> extract_plan() && noexcept {
        return std::move(m_ffa_plan);
    }

    /// Draws a bar over the merge levels of the executions that follow, which
    /// then wait for the device after every level.
    void set_show_progress(bool show) noexcept { m_show_progress = show; }

    void execute_h(std::span<const float> ts_e,
                   std::span<const float> ts_v,
                   std::span<HostFoldT> fold) {
        execute_to_host(ts_e, ts_v, fold, m_fold_d);
    }

    /// Host series in, device fold (complex, or time-domain floats) out.
    /// Returns when the fold is ready.
    template <typename T>
    void execute_h(std::span<const float> ts_e,
                   std::span<const float> ts_v,
                   cuda::std::span<T> fold_d) {
        cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        error_check::check_equal(
            ts_e.size(), m_cfg.get_nsamps(),
            "FFACudaCore::execute_h: ts_e must have size nsamps");
        error_check::check_equal(
            ts_v.size(), ts_e.size(),
            "FFACudaCore::execute_h: ts_v must have size nsamps");

        // Resize buffers only if needed
        if (m_ts_e_d.size() < ts_e.size()) {
            m_ts_e_d.resize(ts_e.size());
            m_ts_v_d.resize(ts_v.size());
        }
        // Copy input data to device
        // The per-thread default stream: no implicit sync with other streams.
        cudaStream_t stream = cudaStreamPerThread;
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
        execute_d(cuda_utils::as_span(m_ts_e_d), cuda_utils::as_span(m_ts_v_d),
                  fold_d, stream);

        // Synchronize stream before returning to host
        cuda_utils::check_cuda_call(cudaStreamSynchronize(stream),
                                    "cudaStreamSynchronize failed");
    }

    /// Folds on the device and replaces @p hits by the hits in score-index
    /// order. The profiles are scored in batches that fit the score scratch.
    void execute_scored_h(std::span<const float> ts_e,
                          std::span<const float> ts_v,
                          float threshold,
                          std::span<const SizeType> widths,
                          std::vector<detection::SnrHit>& hits) {
        const cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        hits.clear();
        error_check::check(!widths.empty(),
                           "FFA::execute_scored: widths must be non-empty");
        error_check::check_equal(
            m_ffa_plan.get_nsegments().back(), SizeType{1},
            "FFA::execute_scored: the top level must be one segment");
        const SizeType nprofiles = m_ffa_plan.get_ncoords().back();
        error_check::check_less_equal(
            nprofiles * widths.size(), SizeType{UINT32_MAX},
            "FFA::execute_scored: ncoords * nwidths exceeds the 32-bit "
            "score index");
        auto& fold_d = [this]() -> thrust::device_vector<float>& {
            if constexpr (std::is_same_v<FoldTypeCUDA, float>) {
                return m_fold_d;
            } else {
                return m_fold_d_time;
            }
        }();
        const SizeType buffer_size = std::is_same_v<FoldTypeCUDA, float>
                                         ? m_ffa_plan.get_buffer_size()
                                         : m_ffa_plan.get_buffer_size_time();
        if (fold_d.size() < buffer_size) {
            fold_d.resize(buffer_size);
        }
        execute_h(ts_e, ts_v, cuda_utils::as_span(fold_d, buffer_size));

        timing::SimpleTimer timer;
        timer.start();
        cudaStream_t stream    = cudaStreamPerThread;
        const SizeType nbins   = m_cfg.get_nbins();
        const SizeType nwidths = widths.size();
        const SizeType batch   = std::clamp<SizeType>(
            detail::kGpuScoreScratchCap / nwidths, 1, nprofiles);
        const std::vector<uint32_t> widths_h(widths.begin(), widths.end());
        const thrust::device_vector<uint32_t> widths_d(widths_h.begin(),
                                                       widths_h.end());
        cuda_utils::DeviceVectorNoInit<float> scores_d(batch * nwidths);
        cuda_utils::DeviceVectorNoInit<uint32_t> indices_d(batch * nwidths);
        memory::DeviceCounter counter(m_device_id);
        const cuda_utils::DrainOnUnwind drain(stream);
        const auto score_mode = m_cfg.get_score_mode();
        const float double_c2 =
            score_mode == detection::ScoreMode::kDoubleBoxcarGlrt
                ? detection::detail::lookup_double_c2(nbins, widths,
                                                      /*multi_stage=*/false)
                : 0.0F;
        std::vector<float> snr;
        std::vector<uint32_t> index;
        for (SizeType begin = 0; begin < nprofiles; begin += batch) {
            const SizeType count = std::min(batch, nprofiles - begin);
            const SizeType n     = detection::score_and_filter_cuda_d(
                cuda_utils::as_span(fold_d, buffer_size)
                    .subspan(begin * 2 * nbins, count * 2 * nbins),
                cuda_utils::as_span(widths_d),
                cuda_utils::as_span(scores_d, count * nwidths),
                cuda_utils::as_span(indices_d, count * nwidths), threshold,
                count, nbins, stream, counter, 1.0F, score_mode, double_c2);
            snr.resize(n);
            index.resize(n);
            thrust::copy_n(scores_d.begin(), n, snr.begin());
            thrust::copy_n(indices_d.begin(), n, index.begin());
            const SizeType first = hits.size();
            for (SizeType i = 0; i < n; ++i) {
                hits.push_back(
                    {static_cast<uint32_t>(begin * nwidths) + index[i],
                     snr[i]});
            }
            std::ranges::sort(std::span(hits).subspan(first), {},
                              &detection::SnrHit::score_index);
        }
        m_last_score_time = timer.stop();
    }
    [[nodiscard]] float get_last_score_time() const noexcept {
        return m_last_score_time;
    }

    void execute_d(cuda::std::span<const float> ts_e_d,
                   cuda::std::span<const float> ts_v_d,
                   cuda::std::span<DeviceFoldT> fold_d,
                   cudaStream_t stream) {
        cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        error_check::check_equal(
            ts_e_d.size(), m_cfg.get_nsamps(),
            "FFACudaCore::execute_d: ts_e must have size nsamps");
        error_check::check_equal(
            ts_v_d.size(), ts_e_d.size(),
            "FFACudaCore::execute_d: ts_v must have size nsamps");
        error_check::check_equal(
            fold_d.size(), m_ffa_plan.get_buffer_size(),
            "FFACudaCore::execute_d: fold must have size buffer_size");

        auto& ws = get_workspace();
        // Resolve the coordinates into the workspace for the FFA plan
        if (m_is_freq_only) {
            ws.resolve_coordinates_freq(m_ffa_plan, stream);
        } else {
            ws.resolve_coordinates(m_ffa_plan, stream);
        }

        // Execute the FFA plan
        execute_unified_device(ts_e_d, ts_v_d, fold_d, stream);
    }

    void execute_h(std::span<const float> ts_e,
                   std::span<const float> ts_v,
                   std::span<float> fold)
        requires(std::is_same_v<FoldTypeCUDA, ComplexTypeCUDA>)
    {
        execute_to_host(ts_e, ts_v, fold, m_fold_d_time);
    }

    void execute_d(cuda::std::span<const float> ts_e_d,
                   cuda::std::span<const float> ts_v_d,
                   cuda::std::span<float> fold_d,
                   cudaStream_t stream,
                   bool normalize = true)
        requires(std::is_same_v<FoldTypeCUDA, ComplexTypeCUDA>)
    {
        cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        const auto fold_size_time      = m_ffa_plan.get_fold_size_time();
        const auto fold_size_fourier   = m_ffa_plan.get_fold_size();
        const auto buffer_size_fourier = m_ffa_plan.get_buffer_size();

        error_check::check_equal(
            ts_e_d.size(), m_cfg.get_nsamps(),
            "FFACudaCore::execute_d: ts_e must have size nsamps");
        error_check::check_equal(
            ts_v_d.size(), ts_e_d.size(),
            "FFACudaCore::execute_d: ts_v must have size nsamps");
        error_check::check_equal(fold_d.size(), 2 * buffer_size_fourier,
                                 "FFACudaCore::execute_d: fold must have size "
                                 "2*buffer_size_fourier");

        auto& ws = get_workspace();
        // Resolve the coordinates for the FFA plan
        if (m_is_freq_only) {
            ws.resolve_coordinates_freq(m_ffa_plan, stream);
        } else {
            ws.resolve_coordinates(m_ffa_plan, stream);
        }

        auto fold_complex = cuda::std::span<ComplexTypeCUDA>(
            reinterpret_cast<ComplexTypeCUDA*>(fold_d.data()),
            buffer_size_fourier);
        // Execute the FFA plan
        execute_unified_device(ts_e_d, ts_v_d, fold_complex, stream,
                               /*output_in_internal_buffer=*/true);
        // IRFFT
        const auto nfft = fold_size_time / m_cfg.get_nbins();
        get_fft().irfft_batch(ws.internal_folds().first(fold_size_fourier),
                              fold_d.first(fold_size_time), nfft,
                              m_cfg.get_nbins(), stream, normalize);
    }

    void execute_score_d(cuda::std::span<const float> ts_e_d,
                         cuda::std::span<const float> ts_v_d,
                         cuda::std::span<DeviceFoldT> work_d,
                         const core::FFAFinalScoreArgs& args,
                         cudaStream_t stream) {
        cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        error_check::check_equal(
            ts_e_d.size(), m_cfg.get_nsamps(),
            "FFACudaCore::execute_score_d: ts_e must have size nsamps");
        error_check::check_equal(
            ts_v_d.size(), ts_e_d.size(),
            "FFACudaCore::execute_score_d: ts_v must have size nsamps");
        error_check::check(
            algorithms::detail::gpu_fused_score_applies(m_ffa_plan),
            "FFACudaCore::execute_score_d: the fused final-level scorer does "
            "not apply to this plan");
        error_check::check_greater_equal(
            work_d.size(), m_buffer_size,
            "FFACudaCore::execute_score_d: work buffer too small");
        const auto levels = m_ffa_plan.get_n_levels();
        error_check::check_greater_equal(
            levels, SizeType{2},
            "FFACudaCore::execute_score_d: needs at least one merge level");
        error_check::check_equal(
            m_ffa_plan.get_nsegments().back(), SizeType{1},
            "FFACudaCore::execute_score_d: final level must have one segment");

        auto& ws        = get_workspace();
        const int depth = algorithms::detail::gpu_fused_score_depth(m_ffa_plan);
        // Accel: the final level is resolved on the fly by the fused scorer.
        m_final_computed = m_ffa_plan.get_n_params() == 2;
        if (m_is_freq_only) {
            ws.resolve_coordinates_freq(m_ffa_plan, stream);
        } else {
            // Merges of four segments have their own coordinates.
            const bool four = detail::sweep_merges_four(m_ffa_plan);
            ws.resolve_coordinates(
                m_ffa_plan, stream,
                four ? levels : static_cast<SizeType>(m_final_computed));
        }
        set_windows(stream);
        DeviceFoldT* in_ptr  = ws.internal_folds().data();
        DeviceFoldT* out_ptr = work_d.data();
        {
            const nvtx::Range range("ffa: brute fold");
            sweep_brute_fold(ts_e_d, ts_v_d, in_ptr, out_ptr, stream);
        }
        const nvtx::Range merge_range("ffa: merges + final score");

        // The last `depth` levels are merged on chip with the scorer. Run
        // levels 1 .. levels - 1 - depth; afterwards in_ptr holds level
        // levels - 1 - depth (the source of the fused kernel).
        const SizeType last = levels - static_cast<SizeType>(depth);
        if (m_is_freq_only) {
            auto coords_base   = ws.coords_freq_d.get_raw_ptrs();
            const auto& groups = get_fuse_groups_up_to(last, stream);
            if (!groups.empty()) {
                execute_freq_fused(in_ptr, out_ptr, coords_base, groups,
                                   stream);
                // Each group writes the other buffer: an odd count ends in
                // out_ptr, an even count back in in_ptr.
                if (groups.size() % 2 == 1) {
                    std::swap(in_ptr, out_ptr);
                }
            }
        } else if (detail::sweep_merges_four(m_ffa_plan)) {
            execute_merges(in_ptr, out_ptr, stream);
        } else {
            auto coords_base = ws.coords_d.get_raw_ptrs();
            for (SizeType i_level = 1; i_level < last; ++i_level) {
                if constexpr (std::is_same_v<FoldTypeCUDA, float>) {
                    execute_iter(in_ptr, out_ptr, coords_base, i_level, stream);
                } else {
                    execute_iter_sweep(in_ptr, out_ptr, i_level, stream);
                }
                std::swap(in_ptr, out_ptr);
            }
        }

        m_score_parent = in_ptr;
        m_score_free   = out_ptr;
        m_score_depth  = depth;
        score_final(args, stream);
    }

    void score_final(const core::FFAFinalScoreArgs& args_in,
                     cudaStream_t stream) {
        cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        // Accel searches: visit 16 accel rows of the final grid together
        // (two levels up, one source row feeds 16 accel x 4 freq final
        // coordinates), so shared ancestors stay in L2.
        core::FFAFinalScoreArgs args = args_in;
        if (m_ffa_plan.get_n_params() == 2) {
            const auto& counts = m_ffa_plan.get_param_counts().back();
            args.grid_rows     = static_cast<uint32_t>(counts[0]);
            args.grid_cols     = static_cast<uint32_t>(m_final_count);
            args.col_first     = static_cast<uint32_t>(m_final_first);
            args.col_stride    = static_cast<uint32_t>(counts[1]);
            args.tile_rows     = kFinalTileRows;
        }
        error_check::check(m_score_parent != nullptr,
                           "FFACudaCore::score_final: execute_score first");
        auto& ws = get_workspace();
        if constexpr (std::is_same_v<FoldTypeCUDA, ComplexTypeCUDA>) {
            if (core::ffa_final_score_fourier_supported(m_cfg.get_nbins())) {
                args.fft_table = ws.fft_table(m_cfg.get_nbins());
            }
        }
        args.scratch              = m_score_free;
        args.scratch_bytes        = m_buffer_size * sizeof(DeviceFoldT);
        args.fft                  = &get_fft();
        const DeviceFoldT* in_ptr = m_score_parent;
        const SizeType last       = m_ffa_plan.get_n_levels() - 1;
        const auto ncoords        = m_ffa_plan.get_ncoords();
        const auto offsets        = m_ffa_plan.get_ncoords_offsets();
        const auto depth          = static_cast<SizeType>(m_score_depth);
        const auto ncoords_cur    = m_n_scored;
        const auto nbins          = m_cfg.get_nbins();
        args.source               = m_windows.empty() ? core::FFALevelWindow{}
                                                      : m_windows[last - depth];
        // Final profiles that their two parents rule out are never merged. A
        // frequency-only level has as many parents as profiles: no gain.
        if (args.first_pass && !m_is_freq_only && depth == 2 &&
            args.profile_begin == 0 && args.profile_end >= ncoords_cur) {
            const auto base = ws.coords_d.get_raw_ptrs();
            core::FFAAccelResolveLevel final_level{};
            core::FFAAccelResolveLevel prev_level{};
            if (m_final_computed) {
                final_level = ws.accel_resolve_level(m_ffa_plan, last);
                prev_level  = ws.accel_resolve_level(m_ffa_plan, last - 1);
            }
            const core::FFAParentLevels levels{
                .fold_in      = in_ptr,
                .fourier      = std::is_same_v<FoldTypeCUDA, ComplexTypeCUDA>,
                .final_level  = m_final_computed ? &final_level : nullptr,
                .coords_final = base.offset(offsets[last]),
                .prev_level   = m_final_computed ? &prev_level : nullptr,
                .coords_prev  = base.offset(offsets[last - 1]),
                .ncoords_cur  = static_cast<uint32_t>(ncoords_cur),
                .ncoords_prev = m_windows[last - 1].per_segment(),
                .ncoords_src  = m_windows[last - 2].per_segment(),
                .nbins        = static_cast<uint32_t>(nbins),
                .prev         = m_windows[last - 1]};
            const SizeType free_bytes = m_buffer_size * sizeof(DeviceFoldT);
            core::FFAParentBound bound(levels, args, m_score_free, free_bytes,
                                       stream);
            if (bound.active()) {
                for (SizeType i = 0; i < bound.positions();
                     i += bound.piece()) {
                    args.survivors   = bound.list();
                    args.profile_end = bound.select(static_cast<uint32_t>(i));
                    launch_final(args, stream);
                }
                return;
            }
        }
        launch_final(args, stream);
    }

    // Scores the profiles of @p all, up to kGpuFusedMaxWidths widths a launch.
    void launch_final(const core::FFAFinalScoreArgs& all, cudaStream_t stream) {
        constexpr auto kMost =
            static_cast<uint32_t>(algorithms::detail::kGpuFusedMaxWidths);
        core::FFAFinalScoreArgs args = all;
        args.width_stride            = all.nwidths;
        for (uint32_t iw = 0; iw < all.nwidths; iw += kMost) {
            args.widths      = all.widths + iw;
            args.nwidths     = std::min(kMost, all.nwidths - iw);
            args.width_first = iw;
            launch_final_widths(args, stream);
        }
    }

    void launch_final_widths(const core::FFAFinalScoreArgs& args,
                             cudaStream_t stream) {
        if (args.profile_end == 0) {
            return;
        }
        auto& ws                  = get_workspace();
        const DeviceFoldT* in_ptr = m_score_parent;
        const SizeType last       = m_ffa_plan.get_n_levels() - 1;
        const auto ncoords        = m_ffa_plan.get_ncoords();
        const auto offsets        = m_ffa_plan.get_ncoords_offsets();
        const auto ncoords_cur    = m_n_scored;
        const auto ncoords_prev   = ncoords[last - 1];
        const auto ncoords_src =
            ncoords[last - static_cast<SizeType>(m_score_depth)];
        const auto nbins = m_cfg.get_nbins();
        if constexpr (std::is_same_v<FoldTypeCUDA, float>) {
            if (m_is_freq_only) {
                const auto base = ws.coords_freq_d.get_raw_ptrs();
                core::ffa_freq_final_score_cuda(
                    in_ptr, base.offset(offsets[last]),
                    base.offset(offsets[last - 1]), ncoords_cur, ncoords_prev,
                    ncoords_src, m_score_depth, nbins, args, stream);
            } else if (m_final_computed) {
                const auto level = ws.accel_resolve_level(m_ffa_plan, last);
                core::ffa_final_score_cuda(
                    in_ptr, level,
                    m_score_depth == 2
                        ? ws.accel_resolve_level(m_ffa_plan, last - 1)
                        : level,
                    ncoords_cur, ncoords_prev, ncoords_src, m_score_depth,
                    nbins, args, stream);
            } else {
                const auto base = ws.coords_d.get_raw_ptrs();
                core::ffa_final_score_cuda(
                    in_ptr, base.offset(offsets[last]),
                    base.offset(offsets[last - 1]), ncoords_cur, ncoords_prev,
                    ncoords_src, m_score_depth, nbins, args, stream);
            }
        } else {
            if (m_is_freq_only) {
                const auto base = ws.coords_freq_d.get_raw_ptrs();
                core::ffa_freq_final_score_fourier_cuda(
                    in_ptr, base.offset(offsets[last]),
                    base.offset(offsets[last - 1]), ncoords_cur, ncoords_prev,
                    ncoords_src, m_score_depth, nbins, args, stream);
            } else if (m_final_computed) {
                const auto level = ws.accel_resolve_level(m_ffa_plan, last);
                core::ffa_final_score_fourier_cuda(
                    in_ptr, level,
                    m_score_depth == 2
                        ? ws.accel_resolve_level(m_ffa_plan, last - 1)
                        : level,
                    ncoords_cur, ncoords_prev, ncoords_src, m_score_depth,
                    nbins, args, stream);
            } else {
                const auto base = ws.coords_d.get_raw_ptrs();
                core::ffa_final_score_fourier_cuda(
                    in_ptr, base.offset(offsets[last]),
                    base.offset(offsets[last - 1]), ncoords_cur, ncoords_prev,
                    ncoords_src, m_score_depth, nbins, args, stream);
            }
        }
    }

private:
    search::FFASearchConfig m_cfg;
    plans::FFAPlan<HostFoldT> m_ffa_plan;
    int m_device_id;
    bool m_is_freq_only;
    // What execute_score scores; the workspace then holds no more than that.
    std::optional<ParamLimit> m_band;
    SizeType m_buffer_size{0};
    static constexpr uint32_t kFinalTileRows = 16;
    // Source level of the fused final kernel and its depth, left by the
    // last execute_score.
    const DeviceFoldT* m_score_parent{nullptr};
    // The other fold buffer: free while the final level is scored.
    DeviceFoldT* m_score_free{nullptr};
    int m_score_depth{1};
    // Accel: the final level's coordinates were not stored.
    bool m_final_computed{false};

    // Columns stored per level (searches with derivatives), the final columns
    // scored and the number of final profiles they make.
    std::vector<core::FFALevelWindow> m_windows;
    SizeType m_final_first{0};
    SizeType m_final_count{0};
    SizeType m_n_scored{0};

    // Restricts an accel search to what the final profiles in the band need.
    void set_windows(cudaStream_t stream) {
        const auto& counts  = m_ffa_plan.get_param_counts();
        const auto ncoords  = m_ffa_plan.get_ncoords();
        const SizeType last = m_ffa_plan.get_n_levels() - 1;
        m_final_first       = 0;
        m_final_count       = counts[last].back();
        m_n_scored          = ncoords[last];
        m_windows.clear();
        if (m_is_freq_only) {
            return;
        }
        for (SizeType i = 0; i <= last; ++i) {
            const auto cols = static_cast<uint32_t>(counts[i].back());
            m_windows.push_back(
                {.first = nullptr,
                 .rows  = static_cast<uint32_t>(ncoords[i] / cols),
                 .cols  = cols,
                 .width = cols});
        }
        if (!m_band || m_ffa_plan.get_n_params() != 2) {
            return;
        }
        m_final_first = m_level_windows.final.first;
        m_final_count = m_level_windows.final.count;
        m_n_scored    = counts[last][0] * m_final_count;
        if (last < 2) {
            return;
        }
        auto& ws         = get_workspace();
        const auto& from = m_level_windows.first;
        if (from.empty()) {
            return;
        }
        if (ws.windows_d.size() < from.size()) {
            ws.windows_d.resize(from.size());
        }
        uint32_t* first_d  = thrust::raw_pointer_cast(ws.windows_d.data());
        const void* staged = ws.stage(from.data(), from.size() * 4);
        cuda_utils::check_cuda_call(
            cudaMemcpyAsync(first_d, staged != nullptr ? staged : from.data(),
                            from.size() * 4, cudaMemcpyHostToDevice, stream),
            "FFACudaCore: windows upload failed");
        for (SizeType i = 0; i < last; ++i) {
            const auto& w = m_level_windows.levels[i];
            if (w.width > 0) {
                m_windows[i].first = first_d + w.offset;
                m_windows[i].width = static_cast<uint32_t>(w.width);
            }
        }
    }
    detail::LevelWindows m_level_windows; // host source of the upload

    std::vector<core::FFAMergeRow> m_merge_rows; // likewise

    // Merges of 2 or 4 segments up to the level the fused scorer reads. The
    // four arrays of coords_d hold two parents per element.
    void execute_merges(DeviceFoldT*& in_ptr,
                        DeviceFoldT*& out_ptr,
                        cudaStream_t stream) {
        const auto merges = detail::sweep_merges(m_ffa_plan);
        if (merges.empty()) {
            return;
        }
        m_merge_rows.clear();
        for (const auto& m : merges) {
            m_merge_rows.insert(m_merge_rows.end(), m.rows.begin(),
                                m.rows.end());
        }
        auto& ws = get_workspace();
        if (ws.merge_rows_d.size() < m_merge_rows.size()) {
            ws.merge_rows_d.resize(m_merge_rows.size());
        }
        const auto bytes   = m_merge_rows.size() * sizeof(core::FFAMergeRow);
        const void* staged = ws.stage(m_merge_rows.data(), bytes);
        auto* rows         = thrust::raw_pointer_cast(ws.merge_rows_d.data());
        cuda_utils::check_cuda_call(
            cudaMemcpyAsync(rows,
                            staged != nullptr ? staged : m_merge_rows.data(),
                            bytes, cudaMemcpyHostToDevice, stream),
            "FFACudaCore: merge rows upload failed");

        const auto base = ws.coords_d.get_raw_ptrs();
        core::FFAMergeCoords coords{
            .cols  = {reinterpret_cast<uint2*>(base.i_tail),
                      reinterpret_cast<uint2*>(base.i_head)},
            .turns = {reinterpret_cast<uint2*>(base.shift_tail),
                      reinterpret_cast<uint2*>(base.shift_head)}};
        for (const auto& m : merges) {
            auto level        = ws.accel_resolve_level(m_ffa_plan, m.level);
            level.n_freq_prev = static_cast<uint32_t>(
                m_ffa_plan.get_param_counts()[m.below][1]);
            core::ffa_merge_resolve_cuda(rows, level, m.ways, coords, stream);
            const SizeType nsegments = m_ffa_plan.get_nsegments()[m.level];
            if constexpr (std::is_same_v<FoldTypeCUDA, float>) {
                core::ffa_merge_cuda(in_ptr, out_ptr, rows, coords,
                                     m_windows[m.below], m_windows[m.level],
                                     m.ways, nsegments, m_cfg.get_nbins(),
                                     stream);
            } else {
                core::ffa_complex_merge_cuda(
                    in_ptr, out_ptr, rows, coords, m_windows[m.below],
                    m_windows[m.level], m.ways, nsegments, m_cfg.get_nbins_f(),
                    stream);
            }
            std::swap(in_ptr, out_ptr);
            rows += m.rows.size();
        }
    }

public:
    [[nodiscard]] SizeType get_n_scored() const noexcept { return m_n_scored; }
    [[nodiscard]] SizeType get_buffer_size() const noexcept {
        return m_buffer_size;
    }

private:
    // Persistent input/output buffers
    thrust::device_vector<float> m_ts_e_d;
    thrust::device_vector<float> m_ts_v_d;
    thrust::device_vector<DeviceFoldT> m_fold_d;
    thrust::device_vector<float> m_fold_d_time;

    bool m_show_progress{false};
    float m_last_score_time{0.0F};

    // FFA workspace ownership
    memory::FFAWorkspaceCUDA<FoldTypeCUDA> m_workspace_storage;
    // The observer pointer that always points to the active workspace.
    memory::FFAWorkspaceCUDA<FoldTypeCUDA>* m_workspace_ptr{nullptr};

    // Empty when the caller supplies the FFT manager.
    std::optional<math::GpuFFTManager> m_fft_storage;
    math::GpuFFTManager* m_fft_ptr{nullptr};

    [[nodiscard]] memory::FFAWorkspaceCUDA<FoldTypeCUDA>&
    get_workspace() noexcept {
        return *m_workspace_ptr;
    }
    [[nodiscard]] const memory::FFAWorkspaceCUDA<FoldTypeCUDA>&
    get_workspace() const noexcept {
        return *m_workspace_ptr;
    }
    /// execute_h into the persistent buffer @p fold_d, then to the host.
    template <typename HostT, typename DeviceT>
    void execute_to_host(std::span<const float> ts_e,
                         std::span<const float> ts_v,
                         std::span<HostT> fold,
                         thrust::device_vector<DeviceT>& fold_d) {
        const cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        if (fold_d.size() < fold.size()) {
            fold_d.resize(fold.size());
        }
        execute_h(ts_e, ts_v, cuda_utils::as_span(fold_d, fold.size()));
        cudaStream_t stream = cudaStreamPerThread;
        cuda_utils::check_cuda_call(
            cudaMemcpyAsync(
                fold.data(), thrust::raw_pointer_cast(fold_d.data()),
                fold.size() * sizeof(DeviceT), cudaMemcpyDeviceToHost, stream),
            "cudaMemcpyAsync fold failed");
        cuda_utils::check_cuda_call(cudaStreamSynchronize(stream),
                                    "cudaStreamSynchronize failed");
    }

    [[nodiscard]] math::GpuFFTManager& get_fft() noexcept { return *m_fft_ptr; }

    void log_info() {
        if (timing::quiet()) {
            return;
        }
        // Log iniital and final fold shapes
        const auto& fold_shapes = m_ffa_plan.get_fold_shapes();
        spdlog::debug("P-FFA [{}] -> [{}]",
                      fmt::join(fold_shapes.front(), ", "),
                      fmt::join(fold_shapes.back(), ", "));
        // The buffers and coordinates this core validates against (a sweep
        // core does not store the levels merged and scored on chip).
        const SizeType coord_size =
            m_band ? algorithms::detail::gpu_sweep_coord_size(m_ffa_plan)
                   : m_ffa_plan.get_coord_size();
        const auto memory_buffer_gb =
            static_cast<float>(2 * m_buffer_size * sizeof(FoldTypeCUDA)) /
            static_cast<float>(utils::kBytesPerGB);
        const auto memory_coord_gb =
            m_ffa_plan.get_coord_size() == 0
                ? 0.0F
                : m_ffa_plan.get_coord_memory_usage() *
                      static_cast<float>(coord_size) /
                      static_cast<float>(m_ffa_plan.get_coord_size());
        spdlog::debug("FFACudaCore Memory{}: {:.2f} GB + {:.2f} GB (coords)",
                      m_band ? " (sweep)" : "", memory_buffer_gb,
                      memory_coord_gb);
    }

    // Level-0 frequencies of the brute fold (host source of the async
    // upload, so it lives as long as this core).
    std::vector<double> m_bf_freqs;

    // Brute fold: tables in the workspace, everything on `stream`. The
    // time-domain fold is one thread per phase bin; Fourier folds are direct
    // (nbins <= nbins_min_lossy_bf) or the time-domain fold plus an R2C.
    void sweep_brute_fold(cuda::std::span<const float> ts_e_d,
                          cuda::std::span<const float> ts_v_d,
                          DeviceFoldT* init_buffer_d,
                          DeviceFoldT* temp_buffer_d,
                          cudaStream_t stream) {
        auto& ws               = get_workspace();
        const SizeType nfreqs  = m_bf_freqs.size();
        const SizeType seg_len = m_ffa_plan.get_segment_lens()[0];
        const SizeType nsegs   = m_ffa_plan.get_nsegments()[0];
        const SizeType nbins   = m_cfg.get_nbins();
        const SizeType nsamps  = m_cfg.get_nsamps();
        const double t_ref =
            m_is_freq_only ? 0.0 : m_ffa_plan.get_tsegments()[0] / 2.0;
        if (ws.bf_freqs_d.size() < nfreqs) {
            ws.bf_freqs_d.resize(nfreqs);
        }
        const void* staged =
            ws.stage(m_bf_freqs.data(), nfreqs * sizeof(double));
        cuda_utils::check_cuda_call(
            cudaMemcpyAsync(thrust::raw_pointer_cast(ws.bf_freqs_d.data()),
                            staged != nullptr ? staged : m_bf_freqs.data(),
                            nfreqs * sizeof(double), cudaMemcpyHostToDevice,
                            stream),
            "sweep_brute_fold: freqs upload failed");
        const double* freqs_d = thrust::raw_pointer_cast(ws.bf_freqs_d.data());
        bool time_fold        = std::is_same_v<FoldTypeCUDA, float>;
        if constexpr (std::is_same_v<FoldTypeCUDA, ComplexTypeCUDA>) {
            time_fold = nbins > m_cfg.get_nbins_min_lossy_bf();
            if (!time_fold) {
                core::brute_fold_ts_complex_cuda(
                    ts_e_d.data(), ts_v_d.data(), init_buffer_d, freqs_d,
                    nfreqs, nsegs, seg_len, m_cfg.get_nbins_f(),
                    m_cfg.get_tsamp(), t_ref, stream, nsamps);
                return;
            }
        }
        const SizeType row_len = detail::gpu_brute_row_len(
            seg_len, nbins, m_cfg.get_tsamp(), std::ranges::max(m_bf_freqs));
        if (ws.bf_starts_d.size() < nfreqs * row_len) {
            ws.bf_starts_d.resize(nfreqs * row_len);
        }
        uint32_t* starts = thrust::raw_pointer_cast(ws.bf_starts_d.data());
        core::brute_fold_bin_starts_cuda(freqs_d, nfreqs, seg_len, nbins,
                                         row_len, m_cfg.get_tsamp(), t_ref,
                                         starts, stream);
        if constexpr (std::is_same_v<FoldTypeCUDA, float>) {
            core::brute_fold_ts_cuda(ts_e_d.data(), ts_v_d.data(),
                                     init_buffer_d, starts, nsegs, nfreqs,
                                     seg_len, nbins, row_len, stream, nsamps);
        } else {
            // Lossy: time-domain fold into the other buffer, then R2C.
            auto* real_temp = reinterpret_cast<float*>(temp_buffer_d);
            const SizeType fold_size_time = nsegs * nfreqs * 2 * nbins;
            core::brute_fold_ts_cuda(ts_e_d.data(), ts_v_d.data(), real_temp,
                                     starts, nsegs, nfreqs, seg_len, nbins,
                                     row_len, stream, nsamps);
            const auto nfft = fold_size_time / nbins;
            get_fft().rfft_batch(
                cuda::std::span<float>(real_temp, fold_size_time),
                cuda::std::span<ComplexTypeCUDA>(init_buffer_d,
                                                 nfft * ((nbins / 2) + 1)),
                nfft, nbins, stream);
        }
    }

    // Fused-merge groups (frequency-only folds) for levels 1 .. n_keep - 1:
    // the sweep merges the levels above on chip with the scorer, execute
    // merges them all (n_keep = levels).
    std::vector<int> m_fuse_groups_up_to;
    SizeType m_fuse_groups_up_to_n{0};

    const std::vector<int>& get_fuse_groups_up_to(SizeType n_keep,
                                                  cudaStream_t stream) {
        if (m_fuse_groups_up_to_n == n_keep) {
            return m_fuse_groups_up_to;
        }
        // Valid for n_keep only once the planning below has succeeded.
        m_fuse_groups_up_to_n = 0;
        m_fuse_groups_up_to.clear();
        if (n_keep < 2) {
            return m_fuse_groups_up_to;
        }
        const auto level_bad =
            get_workspace().check_fuse_levels_freq(m_ffa_plan, stream);
        const auto nbins = m_cfg.get_nbins();
        std::array<bool, 6> k_fits_smem{};
        for (int k = 2; k <= 5; ++k) {
            if constexpr (std::is_same_v<FoldTypeCUDA, float>) {
                k_fits_smem[static_cast<size_t>(k)] =
                    core::ffa_freq_fuse_fits_smem(k, nbins);
            } else {
                k_fits_smem[static_cast<size_t>(k)] =
                    core::ffa_complex_freq_fuse_fits_smem(k,
                                                          m_cfg.get_nbins_f());
            }
        }
        const std::span<const SizeType> ncoords(m_ffa_plan.get_ncoords());
        const std::span<const SizeType> nsegments(m_ffa_plan.get_nsegments());
        const std::span<const uint32_t> bad(level_bad);
        m_fuse_groups_up_to = core::plan_ffa_freq_fuse_groups(
            ncoords.first(n_keep), nsegments.first(n_keep), bad.first(n_keep),
            k_fits_smem);
        m_fuse_groups_up_to_n = n_keep;
        return m_fuse_groups_up_to;
    }

    void execute_freq_fused(DeviceFoldT* current_in_ptr,
                            DeviceFoldT* current_out_ptr,
                            coord::FFACoordFreqDPtrs coords_base,
                            std::span<const int> groups,
                            cudaStream_t stream,
                            progress::ProgressTracker* bar = nullptr) {
        const auto ncoords   = m_ffa_plan.get_ncoords();
        const auto nsegments = m_ffa_plan.get_nsegments();
        const auto offsets   = m_ffa_plan.get_ncoords_offsets();
        const auto nbins     = static_cast<uint32_t>(m_cfg.get_nbins());

        SizeType next_level = 1;
        for (SizeType i_group = 0; i_group < groups.size(); ++i_group) {
            const int k = groups[i_group];
            if (k == 1) {
                if constexpr (std::is_same_v<FoldTypeCUDA, float>) {
                    execute_iter_freq(current_in_ptr, current_out_ptr,
                                      coords_base, next_level, stream);
                } else {
                    execute_iter_sweep(current_in_ptr, current_out_ptr,
                                       next_level, stream);
                }
            } else {
                std::array<const uint32_t*, 5> idxs{};
                std::array<const float*, 5> shifts{};
                std::array<uint32_t, 5> counts{};
                for (int step = 0; step < k; ++step) {
                    const SizeType lvl =
                        next_level + static_cast<SizeType>(step);
                    const auto coords = coords_base.offset(offsets[lvl]);
                    idxs[static_cast<size_t>(step)]   = coords.idx;
                    shifts[static_cast<size_t>(step)] = coords.shift;
                    counts[static_cast<size_t>(step)] =
                        static_cast<uint32_t>(ncoords[lvl]);
                }
                const SizeType out_level =
                    next_level + static_cast<SizeType>(k) - 1;
                if constexpr (std::is_same_v<FoldTypeCUDA, float>) {
                    core::ffa_iter_freq_fused_cuda(
                        current_in_ptr, current_out_ptr, idxs.data(),
                        shifts.data(), counts.data(),
                        static_cast<uint32_t>(ncoords[next_level - 1]),
                        static_cast<uint32_t>(ncoords[out_level]),
                        static_cast<uint32_t>(nsegments[next_level - 1]), nbins,
                        k, stream);
                } else {
                    core::ffa_complex_freq_fused_sweep_cuda(
                        current_in_ptr, current_out_ptr, idxs.data(),
                        shifts.data(), counts.data(),
                        static_cast<uint32_t>(ncoords[next_level - 1]),
                        static_cast<uint32_t>(ncoords[out_level]),
                        static_cast<uint32_t>(nsegments[next_level - 1]),
                        static_cast<uint32_t>(m_cfg.get_nbins_f()), nbins, k,
                        stream);
                }
            }
            if (i_group + 1 < groups.size()) {
                std::swap(current_in_ptr, current_out_ptr);
            }
            next_level += static_cast<SizeType>(k);
            if (bar != nullptr) {
                show_level(*bar, next_level - 1, stream);
            }
        }
    }

    /// Moves the bar to @p level once the device has reached it.
    void show_level(progress::ProgressTracker& bar,
                    SizeType level,
                    cudaStream_t stream) const {
        if (m_show_progress) {
            cuda_utils::check_cuda_call(cudaStreamSynchronize(stream),
                                        "FFACudaCore: merge level failed");
            bar.set_leaves(m_ffa_plan.get_ncoords_lb()[level]);
            bar.set_progress(level);
        }
    }

    void execute_unified_device(cuda::std::span<const float> ts_e_d,
                                cuda::std::span<const float> ts_v_d,
                                cuda::std::span<DeviceFoldT> fold_d,
                                cudaStream_t stream,
                                bool output_in_internal_buffer = false) {
        const auto levels = m_cfg.get_niters_ffa() + 1;
        error_check::check_greater_equal(
            levels, 2,
            "FFACudaCore::execute_unified_device: levels must be greater "
            "than or equal to 2");
        error_check::check(
            m_buffer_size >= m_ffa_plan.get_buffer_size(),
            "FFACudaCore::execute: the workspace only holds the levels "
            "execute_score stores");

        const nvtx::Range range("ffa: execute");
        auto& ws = get_workspace();
        // Use fold_internal from workspace and output fold for ping-pong
        DeviceFoldT* fold_internal_ptr = ws.internal_folds().data();
        DeviceFoldT* fold_result_ptr = thrust::raw_pointer_cast(fold_d.data());

        DeviceFoldT* current_in_ptr  = nullptr;
        DeviceFoldT* current_out_ptr = nullptr;

        // One write per launch: fused groups count once.
        const std::vector<int> unfused(levels - 1, 1);
        const auto& groups =
            m_is_freq_only ? get_fuse_groups_up_to(levels, stream) : unfused;
        error_check::check(!groups.empty(),
                           "FFACudaCore::execute_unified_device: no merge "
                           "level to run");
        // Number of internal ping-pong iterations (excluding the final write)
        const SizeType internal_iters = groups.size() - 1;
        // Determine starting configuration to ensure final result lands in the
        // correct side of the ping-pong table
        const bool odd_swaps        = (internal_iters % 2) == 1;
        const bool init_in_internal = (odd_swaps == output_in_internal_buffer);
        if (init_in_internal) {
            // init -> internal,
            // odd swaps -> ends in result, even swaps -> ends in internal
            current_in_ptr  = fold_internal_ptr;
            current_out_ptr = fold_result_ptr;
        } else {
            // init -> result,
            // even swaps -> ends in result, odd swaps -> ends in internal
            current_in_ptr  = fold_result_ptr;
            current_out_ptr = fold_internal_ptr;
        }

        // Initialize in the current buffer
        sweep_brute_fold(ts_e_d, ts_v_d, current_in_ptr, current_out_ptr,
                         stream);

        progress::ProgressTracker bar("Computing FFA", levels - 1,
                                      m_show_progress,
                                      progress::ProgressBar::Kind::kFFA);
        // FFA iterations: the sweep's merge kernels (fused frequency-only
        // groups; FP32 phasors for complex folds).
        if (m_is_freq_only) {
            execute_freq_fused(current_in_ptr, current_out_ptr,
                               ws.coords_freq_d.get_raw_ptrs(), groups, stream,
                               &bar);
        } else {
            auto coords_base = ws.coords_d.get_raw_ptrs();
            for (SizeType i_level = 1; i_level < levels; ++i_level) {
                if constexpr (std::is_same_v<FoldTypeCUDA, float>) {
                    execute_iter(current_in_ptr, current_out_ptr, coords_base,
                                 i_level, stream);
                } else {
                    execute_iter_sweep(current_in_ptr, current_out_ptr, i_level,
                                       stream);
                }
                if (i_level < levels - 1) {
                    std::swap(current_in_ptr, current_out_ptr);
                }
                show_level(bar, i_level, stream);
            }
        }
        bar.mark_as_completed();
    }

    // Complex merge level of the sweep path (FP32 phasors, reused across
    // segments).
    void execute_iter_sweep(const DeviceFoldT* __restrict__ fold_in,
                            DeviceFoldT* __restrict__ fold_out,
                            SizeType i_level,
                            cudaStream_t stream)
        requires(std::is_same_v<FoldTypeCUDA, ComplexTypeCUDA>)
    {
        auto& ws                = get_workspace();
        const auto nbins        = m_cfg.get_nbins();
        const auto nbins_f      = m_cfg.get_nbins_f();
        const auto nsegments    = m_ffa_plan.get_fold_shapes_time()[i_level][0];
        const auto ncoords_cur  = m_ffa_plan.get_ncoords()[i_level];
        const auto ncoords_prev = m_ffa_plan.get_ncoords()[i_level - 1];
        const auto offset       = m_ffa_plan.get_ncoords_offsets()[i_level];
        if (m_is_freq_only) {
            core::ffa_complex_iter_freq_sweep_cuda(
                fold_in, fold_out,
                ws.coords_freq_d.get_raw_ptrs().offset(offset), ncoords_cur,
                ncoords_prev, nsegments, nbins_f, nbins, stream);
        } else {
            core::ffa_complex_iter_sweep_cuda(
                fold_in, fold_out, ws.coords_d.get_raw_ptrs().offset(offset),
                ncoords_cur, ncoords_prev, nsegments, nbins_f, nbins, stream);
        }
    }

    // Single frequency-only float level (the k = 1 groups).
    void execute_iter_freq(const DeviceFoldT* __restrict__ fold_in,
                           DeviceFoldT* __restrict__ fold_out,
                           coord::FFACoordFreqDPtrs coords_base,
                           SizeType i_level,
                           cudaStream_t stream)
        requires(std::is_same_v<FoldTypeCUDA, float>)
    {
        const auto nbins        = m_cfg.get_nbins();
        const auto nsegments    = m_ffa_plan.get_fold_shapes_time()[i_level][0];
        const auto ncoords_cur  = m_ffa_plan.get_ncoords()[i_level];
        const auto ncoords_prev = m_ffa_plan.get_ncoords()[i_level - 1];
        const auto ncoords_offset = m_ffa_plan.get_ncoords_offsets()[i_level];
        const coord::FFACoordFreqDPtrs coords =
            coords_base.offset(ncoords_offset);
        core::ffa_iter_freq_cuda(fold_in, fold_out, coords, ncoords_cur,
                                 ncoords_prev, nsegments, nbins, stream);
    }

    // Time-domain merge level (complex folds use execute_iter_sweep).
    void execute_iter(const DeviceFoldT* __restrict__ fold_in,
                      DeviceFoldT* __restrict__ fold_out,
                      coord::FFACoordDPtrs coords_base,
                      SizeType i_level,
                      cudaStream_t stream)
        requires(std::is_same_v<FoldTypeCUDA, float>)
    {
        const auto nbins        = m_cfg.get_nbins();
        const auto nsegments    = m_ffa_plan.get_fold_shapes_time()[i_level][0];
        const auto ncoords_cur  = m_ffa_plan.get_ncoords()[i_level];
        const auto ncoords_prev = m_ffa_plan.get_ncoords()[i_level - 1];
        const auto ncoords_offset = m_ffa_plan.get_ncoords_offsets()[i_level];
        const coord::FFACoordDPtrs coords = coords_base.offset(ncoords_offset);
        core::ffa_iter_cuda(fold_in, fold_out, coords, ncoords_cur,
                            ncoords_prev, nsegments, nbins, stream);
    }

}; // End FFACudaCore::Impl definition

// --- Definitions for FFACudaCore ---
template <SupportedFoldTypeCUDA FoldTypeCUDA>
FFACudaCore<FoldTypeCUDA>::FFACudaCore(const search::FFASearchConfig& cfg,
                                       int device_id)
    : m_impl(std::make_unique<Impl>(cfg, device_id)) {}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
FFACudaCore<FoldTypeCUDA>::FFACudaCore(
    memory::FFAWorkspaceCUDA<FoldTypeCUDA>& workspace,
    math::GpuFFTManager& fft_manager,
    const search::FFASearchConfig& cfg,
    int device_id,
    std::optional<ParamLimit> band)
    : m_impl(std::make_unique<Impl>(
          workspace, fft_manager, cfg, device_id, band)) {}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
FFACudaCore<FoldTypeCUDA>::~FFACudaCore() = default;

template <SupportedFoldTypeCUDA FoldTypeCUDA>
FFACudaCore<FoldTypeCUDA>::FFACudaCore(
    FFACudaCore<FoldTypeCUDA>&& other) noexcept = default;

template <SupportedFoldTypeCUDA FoldTypeCUDA>
FFACudaCore<FoldTypeCUDA>& FFACudaCore<FoldTypeCUDA>::operator=(
    FFACudaCore<FoldTypeCUDA>&& other) noexcept = default;

template <SupportedFoldTypeCUDA FoldTypeCUDA>
void FFACudaCore<FoldTypeCUDA>::set_show_progress(bool show) noexcept {
    m_impl->set_show_progress(show);
}
template <SupportedFoldTypeCUDA FoldTypeCUDA>
auto FFACudaCore<FoldTypeCUDA>::get_plan() const noexcept
    -> const plans::FFAPlan<HostFoldT>& {
    return m_impl->get_plan();
}
template <SupportedFoldTypeCUDA FoldTypeCUDA>
auto FFACudaCore<FoldTypeCUDA>::extract_plan() && noexcept
    -> plans::FFAPlan<HostFoldT> {
    return std::move(*m_impl).extract_plan();
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
void FFACudaCore<FoldTypeCUDA>::execute(
    std::span<const float> ts_e,
    std::span<const float> ts_v,
    cuda::std::span<typename FFACudaCore<FoldTypeCUDA>::DeviceFoldT> fold_d) {
    m_impl->execute_h(ts_e, ts_v, fold_d);
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
void FFACudaCore<FoldTypeCUDA>::execute(
    cuda::std::span<const float> ts_e,
    cuda::std::span<const float> ts_v,
    cuda::std::span<typename FFACudaCore<FoldTypeCUDA>::DeviceFoldT> fold,
    cudaStream_t stream) {
    m_impl->execute_d(ts_e, ts_v, fold, stream);
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
void FFACudaCore<FoldTypeCUDA>::execute_score(
    cuda::std::span<const float> ts_e,
    cuda::std::span<const float> ts_v,
    cuda::std::span<typename FFACudaCore<FoldTypeCUDA>::DeviceFoldT> work,
    const core::FFAFinalScoreArgs& args,
    cudaStream_t stream) {
    m_impl->execute_score_d(ts_e, ts_v, work, args, stream);
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
SizeType FFACudaCore<FoldTypeCUDA>::sweep_buffer_size() const noexcept {
    return m_impl->get_buffer_size();
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
SizeType FFACudaCore<FoldTypeCUDA>::get_n_scored() const noexcept {
    return m_impl->get_n_scored();
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
void FFACudaCore<FoldTypeCUDA>::rescore_final(
    const core::FFAFinalScoreArgs& args, cudaStream_t stream) {
    m_impl->score_final(args, stream);
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
void FFACudaCore<FoldTypeCUDA>::execute(cuda::std::span<const float> ts_e,
                                        cuda::std::span<const float> ts_v,
                                        cuda::std::span<float> fold,
                                        cudaStream_t stream,
                                        bool normalize)
    requires(std::is_same_v<FoldTypeCUDA, ComplexTypeCUDA>)
{
    m_impl->execute_d(ts_e, ts_v, fold, stream, normalize);
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
std::tuple<thrust::device_vector<FoldTypeCUDA>,
           plans::FFAPlan<HostFoldType<FoldTypeCUDA>>>
compute_ffa_cuda_device(std::span<const float> ts_e,
                        std::span<const float> ts_v,
                        const search::FFASearchConfig& cfg,
                        int device_id) {
    using HostFoldT   = HostFoldType<FoldTypeCUDA>;
    using DeviceFoldT = DeviceFoldType<FoldTypeCUDA>;
    const cuda_utils::CudaSetDeviceGuard device_guard(device_id);
    FFACudaCore<FoldTypeCUDA> ffa(cfg, device_id);
    const plans::FFAPlan<HostFoldT>& ffa_plan = ffa.get_plan();
    const auto buffer_size                    = ffa_plan.get_buffer_size();
    thrust::device_vector<DeviceFoldT> fold(buffer_size, DeviceFoldT{});
    ffa.execute(ts_e, ts_v, cuda_utils::as_span(fold));
    // RESIZE to actual result size
    const auto fold_size = ffa_plan.get_fold_size();
    fold.resize(fold_size);
    return {std::move(fold), std::move(ffa).extract_plan()};
}

// Explicit instantiation
template class FFACudaCore<float>;
template class FFACudaCore<ComplexTypeCUDA>;

template std::tuple<thrust::device_vector<float>, plans::FFAPlan<float>>
compute_ffa_cuda_device<float>(std::span<const float>,
                               std::span<const float>,
                               const search::FFASearchConfig&,
                               int);

template std::tuple<thrust::device_vector<ComplexTypeCUDA>,
                    plans::FFAPlan<ComplexType>>
compute_ffa_cuda_device<ComplexTypeCUDA>(std::span<const float>,
                                         std::span<const float>,
                                         const search::FFASearchConfig&,
                                         int);

template <SupportedFoldType FoldType>
class FFACudaEngine : public detail::FFAEngine<FoldType> {
    using FoldTypeCUDA = CudaFoldType<FoldType>;
    using DeviceFoldT  = DeviceFoldType<FoldTypeCUDA>;

public:
    FFACudaEngine(const search::FFASearchConfig& cfg,
                  int device_id,
                  bool show_progress)
        : detail::FFAEngine<FoldType>(loki::detail::kGPUBackend),
          m_impl(cfg, device_id),
          m_show_progress(show_progress) {}

    /// Runs on the caller's device workspace and GPU FFT manager.
    FFACudaEngine(memory::FFAWorkspaceCUDA<FoldTypeCUDA>& workspace,
                  math::GpuFFTManager& fft_manager,
                  const search::FFASearchConfig& cfg,
                  int device_id,
                  bool show_progress)
        : detail::FFAEngine<FoldType>(loki::detail::kGPUBackend),
          m_impl(workspace, fft_manager, cfg, device_id),
          m_show_progress(show_progress) {}

    const plans::FFAPlan<FoldType>& get_plan() const noexcept override {
        return m_impl.get_plan();
    }
    plans::FFAPlan<FoldType> extract_plan() && noexcept override {
        return std::move(m_impl).extract_plan();
    }
    float get_last_score_timing() const noexcept override {
        return m_impl.get_last_score_time();
    }
    void execute_scored(std::span<const float> ts_e,
                        std::span<const float> ts_v,
                        float threshold,
                        std::span<const SizeType> widths,
                        std::vector<detection::SnrHit>& hits) override {
        m_impl.set_show_progress(m_show_progress);
        m_impl.execute_scored_h(ts_e, ts_v, threshold, widths, hits);
    }
    void execute(std::span<const float> ts_e,
                 std::span<const float> ts_v,
                 std::span<FoldType> fold) override {
        m_impl.set_show_progress(m_show_progress);
        m_impl.execute_h(ts_e, ts_v, fold);
    }
    void execute(DeviceSpan<const float> ts_e,
                 DeviceSpan<const float> ts_v,
                 DeviceSpan<FoldType> fold,
                 Stream stream) override {
        cudaStream_t custream = static_cast<cudaStream_t>(stream.native);
        cuda::std::span<const float> ts_e_span(ts_e.data(), ts_e.size());
        cuda::std::span<const float> ts_v_span(ts_v.data(), ts_v.size());
        cuda::std::span<DeviceFoldT> fold_span(
            reinterpret_cast<DeviceFoldT*>(fold.data()), fold.size());
        // Only queued: no progress to show.
        m_impl.set_show_progress(false);
        m_impl.execute_d(ts_e_span, ts_v_span, fold_span, custream);
    }
    void execute_return_to_time(std::span<const float> ts_e,
                                std::span<const float> ts_v,
                                std::span<float> fold) override {
        if constexpr (std::is_same_v<FoldType, ComplexType>) {
            m_impl.set_show_progress(m_show_progress);
            m_impl.execute_h(ts_e, ts_v, fold);
        } else {
            throw std::logic_error(
                "execute_return_to_time only valid for Fourier domain");
        }
    }
    void execute_return_to_time(DeviceSpan<const float> ts_e,
                                DeviceSpan<const float> ts_v,
                                DeviceSpan<float> fold,
                                Stream stream) override {
        if constexpr (std::is_same_v<FoldType, ComplexType>) {
            cudaStream_t custream = static_cast<cudaStream_t>(stream.native);
            cuda::std::span<const float> ts_e_span(ts_e.data(), ts_e.size());
            cuda::std::span<const float> ts_v_span(ts_v.data(), ts_v.size());
            cuda::std::span<float> fold_span(fold.data(), fold.size());
            m_impl.set_show_progress(false);
            m_impl.execute_d(ts_e_span, ts_v_span, fold_span, custream);
        } else {
            throw std::logic_error(
                "execute_return_to_time only valid for Fourier domain");
        }
    }

private:
    typename FFACudaCore<FoldTypeCUDA>::Impl m_impl;
    bool m_show_progress;
};

namespace detail {

template <SupportedFoldType FoldType>
std::unique_ptr<FFAEngine<FoldType>> make_ffa_gpu(
    const search::FFASearchConfig& cfg, int device_id, bool show_progress) {
    return std::make_unique<FFACudaEngine<FoldType>>(cfg, device_id,
                                                     show_progress);
}

template <SupportedFoldType FoldType>
std::unique_ptr<FFAEngine<FoldType>>
make_ffa_gpu(memory::FFAWorkspace<FoldType>& workspace,
             math::FFTManager& fft_manager,
             const search::FFASearchConfig& cfg,
             int device_id,
             bool show_progress) {
    return std::make_unique<FFACudaEngine<FoldType>>(
        memory::detail::cuda_workspace(workspace, "FFA"),
        math::detail::cuda_fft(fft_manager, "FFA"), cfg, device_id,
        show_progress);
}

std::tuple<std::vector<float>, plans::FFAPlan<float>>
compute_ffa_scores_gpu(std::span<const float> ts_e,
                       std::span<const float> ts_v,
                       const search::FFASearchConfig& cfg,
                       int device_id,
                       bool show_progress) {
    cuda_utils::CudaSetDeviceGuard device_guard(device_id);
    error_check::check_equal(ts_e.size(), cfg.get_nsamps(),
                             "compute_ffa_scores: ts_e must have size nsamps");
    error_check::check_equal(ts_v.size(), ts_e.size(),
                             "compute_ffa_scores: ts_v must have size nsamps");
    // Scores use the time-domain plan in both modes.
    plans::FFAPlan<float> ffa_plan(cfg);
    const auto nsegments = ffa_plan.get_nsegments().back();
    const auto ncoords   = ffa_plan.get_ncoords().back();
    error_check::check_equal(
        nsegments, 1U, "compute_ffa_scores: nsegments must be 1 for scores");

    // The per-thread default stream: no implicit sync with other streams.
    cudaStream_t stream = cudaStreamPerThread;
    // The only host -> device copies: the time series and the widths.
    const thrust::device_vector<float> ts_e_d(ts_e.begin(), ts_e.end());
    const thrust::device_vector<float> ts_v_d(ts_v.begin(), ts_v.end());
    const auto score_widths = cfg.get_scoring_widths();
    const std::vector<uint32_t> widths_u32(score_widths.begin(),
                                           score_widths.end());
    const thrust::device_vector<uint32_t> widths_d(widths_u32.begin(),
                                                   widths_u32.end());

    // The FFA writes the first fold_size elements, the only ones scored.
    cuda_utils::DeviceVectorNoInit<float> fold_d;
    SizeType fold_size = 0;
    const cuda_utils::DrainOnUnwind drain(stream);
    // The core's workspace must outlive its queued work.
    const auto wait_for_ffa = [stream] {
        cuda_utils::check_cuda_call(cudaStreamSynchronize(stream),
                                    "compute_ffa_scores: FFA failed");
    };
    if (cfg.get_use_fourier()) {
        FFACudaCore<ComplexTypeCUDA> ffa(cfg, device_id);
        ffa.set_show_progress(show_progress);
        const cuda_utils::DrainOnUnwind drain_ffa(stream);
        const auto& plan = ffa.get_plan();
        fold_d.resize(2 * plan.get_buffer_size());
        fold_size = plan.get_fold_size_time();
        ffa.execute(cuda_utils::as_span(ts_e_d), cuda_utils::as_span(ts_v_d),
                    cuda_utils::as_span(fold_d), stream);
        wait_for_ffa();
    } else {
        FFACudaCore<float> ffa(cfg, device_id);
        ffa.set_show_progress(show_progress);
        const cuda_utils::DrainOnUnwind drain_ffa(stream);
        const auto& plan = ffa.get_plan();
        fold_d.resize(plan.get_buffer_size());
        fold_size = plan.get_fold_size();
        ffa.execute(cuda_utils::as_span(ts_e_d), cuda_utils::as_span(ts_v_d),
                    cuda_utils::as_span(fold_d), stream);
        wait_for_ffa();
    }

    thrust::device_vector<float> scores_d(ncoords * widths_u32.size());
    const auto score_mode = cfg.get_score_mode();
    const float double_c2 =
        (score_mode == detection::ScoreMode::kDoubleBoxcarGlrt)
            ? detection::detail::lookup_double_c2(cfg.get_nbins(), score_widths,
                                                  /*multi_stage=*/false)
            : 0.0F;
    detection::snr_boxcar_3d_cuda_d(
        cuda_utils::as_span(fold_d, fold_size), cuda_utils::as_span(widths_d),
        cuda_utils::as_span(scores_d), ncoords, cfg.get_nbins(), stream,
        score_mode, double_c2);
    const cuda_utils::DrainOnUnwind drain_scores(stream);
    // The only device -> host copy: the scores.
    std::vector<float> scores(scores_d.size());
    thrust::copy(scores_d.begin(), scores_d.end(), scores.begin());
    return {std::move(scores), std::move(ffa_plan)};
}

template std::unique_ptr<FFAEngine<float>>
make_ffa_gpu<float>(const search::FFASearchConfig&, int, bool);
template std::unique_ptr<FFAEngine<ComplexType>>
make_ffa_gpu<ComplexType>(const search::FFASearchConfig&, int, bool);
template std::unique_ptr<FFAEngine<float>>
make_ffa_gpu<float>(memory::FFAWorkspace<float>&,
                    math::FFTManager&,
                    const search::FFASearchConfig&,
                    int,
                    bool);
template std::unique_ptr<FFAEngine<ComplexType>>
make_ffa_gpu<ComplexType>(memory::FFAWorkspace<ComplexType>&,
                          math::FFTManager&,
                          const search::FFASearchConfig&,
                          int,
                          bool);

} // namespace detail

} // namespace loki::algorithms
