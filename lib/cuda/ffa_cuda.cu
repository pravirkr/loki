#include "lib/cuda/ffa_cuda.cuh"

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
        if constexpr (std::is_same_v<FoldTypeCUDA, ComplexTypeCUDA>) {
            math::check_gpu_fourier_nbins(m_cfg.get_nbins(), "FFA (CUDA)");
        }
        cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        m_workspace_storage =
            memory::FFAWorkspaceCUDA<FoldTypeCUDA>(m_ffa_plan);
        // Validate workspace
        const auto& ws = get_workspace();
        ws.validate(m_ffa_plan);
        m_bf_freqs = m_ffa_plan.compute_param_grid(0).back();
        log_info();
    }

    explicit Impl(memory::FFAWorkspaceCUDA<FoldTypeCUDA>& workspace,
                  search::FFASearchConfig cfg,
                  int device_id)
        : m_cfg(std::move(cfg)),
          m_ffa_plan(m_cfg),
          m_device_id(device_id),
          m_is_freq_only(m_cfg.get_nparams() == 1),
          m_workspace_storage(),
          m_workspace_ptr(&workspace),
          m_fft_storage(std::in_place, device_id),
          m_fft_ptr(&*m_fft_storage) {
        if constexpr (std::is_same_v<FoldTypeCUDA, ComplexTypeCUDA>) {
            math::check_gpu_fourier_nbins(m_cfg.get_nbins(), "FFA (CUDA)");
        }
        cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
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
                  bool sweep_buffers = false)
        : m_cfg(std::move(cfg)),
          m_ffa_plan(m_cfg),
          m_device_id(device_id),
          m_is_freq_only(m_cfg.get_nparams() == 1),
          m_workspace_storage(),
          m_workspace_ptr(&workspace),
          m_fft_ptr(&fft_manager),
          m_sweep_buffers(sweep_buffers) {
        if constexpr (std::is_same_v<FoldTypeCUDA, ComplexTypeCUDA>) {
            math::check_gpu_fourier_nbins(m_cfg.get_nbins(), "FFA (CUDA)");
        }
        cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        // Validate workspace
        const auto& ws = get_workspace();
        ws.validate(m_ffa_plan, required_buffer_size(),
                    m_sweep_buffers
                        ? algorithms::detail::gpu_sweep_coord_size(m_ffa_plan)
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

    float get_brute_fold_timing() const noexcept { return m_brutefold_time; }

    void execute_h(std::span<const float> ts_e,
                   std::span<const float> ts_v,
                   std::span<HostFoldT> fold) {
        // timing::ScopeTimer timer("FFACudaCore::execute_h");
        cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        error_check::check_equal(
            ts_e.size(), m_cfg.get_nsamps(),
            "FFACudaCore::execute_h: ts_e must have size nsamps");
        error_check::check_equal(
            ts_v.size(), ts_e.size(),
            "FFACudaCore::execute_h: ts_v must have size nsamps");
        error_check::check_equal(
            fold.size(), m_ffa_plan.get_buffer_size(),
            "FFACudaCore::execute_h: fold must have size buffer_size");

        // Resize buffers only if needed
        if (m_ts_e_d.size() < ts_e.size()) {
            m_ts_e_d.resize(ts_e.size());
            m_ts_v_d.resize(ts_v.size());
        }
        if (m_fold_d.size() < fold.size()) {
            m_fold_d.resize(fold.size());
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
        // Execute FFA on device using persistent buffers
        execute_d(cuda_utils::as_span(m_ts_e_d), cuda_utils::as_span(m_ts_v_d),
                  cuda_utils::as_span(m_fold_d), stream);

        // Copy result back to host
        cuda_utils::check_cuda_call(
            cudaMemcpyAsync(fold.data(),
                            thrust::raw_pointer_cast(m_fold_d.data()),
                            fold.size() * sizeof(DeviceFoldT),
                            cudaMemcpyDeviceToHost, stream),
            "cudaMemcpyAsync fold failed");
        // Synchronize stream before returning to host
        cuda_utils::check_cuda_call(cudaStreamSynchronize(stream),
                                    "cudaStreamSynchronize failed");
    }

    void execute_h(std::span<const float> ts_e,
                   std::span<const float> ts_v,
                   cuda::std::span<DeviceFoldT> fold_d) {
        // timing::ScopeTimer timer("FFACudaCore::execute_h");
        cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        error_check::check_equal(
            ts_e.size(), m_cfg.get_nsamps(),
            "FFACudaCore::execute_h: ts_e must have size nsamps");
        error_check::check_equal(
            ts_v.size(), ts_e.size(),
            "FFACudaCore::execute_h: ts_v must have size nsamps");
        error_check::check_equal(
            fold_d.size(), m_ffa_plan.get_buffer_size(),
            "FFACudaCore::execute_d: fold must have size buffer_size");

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
        // Execute FFA on device using persistent buffers
        execute_d(cuda_utils::as_span(m_ts_e_d), cuda_utils::as_span(m_ts_v_d),
                  fold_d, stream);

        // Synchronize stream before returning to host
        cuda_utils::check_cuda_call(cudaStreamSynchronize(stream),
                                    "cudaStreamSynchronize failed");
    }

    void execute_d(cuda::std::span<const float> ts_e_d,
                   cuda::std::span<const float> ts_v_d,
                   cuda::std::span<DeviceFoldT> fold_d,
                   cudaStream_t stream) {
        // timing::ScopeTimer timer("FFACudaCore::execute_d");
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
        // timing::ScopeTimer timer("FFACudaCore::execute_h");
        cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        error_check::check_equal(
            ts_e.size(), m_cfg.get_nsamps(),
            "FFACudaCore::execute_h: ts_e must have size nsamps");
        error_check::check_equal(
            ts_v.size(), ts_e.size(),
            "FFACudaCore::execute_h: ts_v must have size nsamps");
        error_check::check_equal(
            fold.size(), 2 * m_ffa_plan.get_buffer_size(),
            "FFACudaCore::execute_h: fold must have size 2*buffer_size");

        // Resize buffers only if needed
        if (m_ts_e_d.size() < ts_e.size()) {
            m_ts_e_d.resize(ts_e.size());
            m_ts_v_d.resize(ts_v.size());
        }
        if (m_fold_d_time.size() < fold.size()) {
            m_fold_d_time.resize(fold.size());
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
        // Execute FFA on device using persistent buffers
        execute_d(cuda_utils::as_span(m_ts_e_d), cuda_utils::as_span(m_ts_v_d),
                  cuda_utils::as_span(m_fold_d_time), stream);

        // Copy result back to host
        cuda_utils::check_cuda_call(
            cudaMemcpyAsync(
                fold.data(), thrust::raw_pointer_cast(m_fold_d_time.data()),
                fold.size() * sizeof(float), cudaMemcpyDeviceToHost, stream),
            "cudaMemcpyAsync fold failed");
        // Synchronize stream before returning to host
        cuda_utils::check_cuda_call(cudaStreamSynchronize(stream),
                                    "cudaStreamSynchronize failed");
    }

    void execute_d(cuda::std::span<const float> ts_e_d,
                   cuda::std::span<const float> ts_v_d,
                   cuda::std::span<float> fold_d,
                   cudaStream_t stream,
                   bool normalize = true)
        requires(std::is_same_v<FoldTypeCUDA, ComplexTypeCUDA>)
    {
        // timing::ScopeTimer timer("FFACudaCore::execute_d");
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
            work_d.size(), required_buffer_size(),
            "FFACudaCore::execute_score_d: work buffer too small");
        const auto levels = m_ffa_plan.get_n_levels();
        error_check::check_greater_equal(
            levels, SizeType{2},
            "FFACudaCore::execute_score_d: needs at least one merge level");
        error_check::check_equal(
            m_ffa_plan.get_nsegments().back(), SizeType{1},
            "FFACudaCore::execute_score_d: final level must have one segment");

        auto& ws = get_workspace();
        // Accel: the final level is resolved on the fly by the fused scorer.
        m_final_computed = m_ffa_plan.get_n_params() == 2;
        if (m_is_freq_only) {
            ws.resolve_coordinates_freq(m_ffa_plan, stream);
        } else {
            ws.resolve_coordinates(m_ffa_plan, stream,
                                   /*skip_final_accel=*/m_final_computed);
        }
        DeviceFoldT* in_ptr  = ws.internal_folds().data();
        DeviceFoldT* out_ptr = work_d.data();
        {
            const nvtx::Range range("ffa: brute fold");
            initialize_device(ts_e_d, ts_v_d, in_ptr, out_ptr, stream);
        }
        const nvtx::Range merge_range("ffa: merges + final score");

        // The last `depth` levels are merged on chip with the scorer. Run
        // levels 1 .. levels - 1 - depth; afterwards in_ptr holds level
        // levels - 1 - depth (the source of the fused kernel).
        const int depth = algorithms::detail::gpu_fused_score_depth(m_ffa_plan);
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
            args.grid_cols     = static_cast<uint32_t>(counts[1]);
            args.tile_rows     = kFinalTileRows;
        }
        error_check::check(m_score_parent != nullptr,
                           "FFACudaCore::score_final: execute_score first");
        auto& ws = get_workspace();
        if constexpr (std::is_same_v<FoldTypeCUDA, ComplexTypeCUDA>) {
            if (core::ffa_fourier_needs_bluestein(m_cfg.get_nbins())) {
                args.bluestein = ws.bluestein_table(m_cfg.get_nbins());
            }
        }
        const DeviceFoldT* in_ptr = m_score_parent;
        const SizeType last       = m_ffa_plan.get_n_levels() - 1;
        const auto ncoords        = m_ffa_plan.get_ncoords();
        const auto offsets        = m_ffa_plan.get_ncoords_offsets();
        const auto depth          = static_cast<SizeType>(m_score_depth);
        const auto ncoords_cur    = ncoords[last];
        const auto ncoords_prev   = ncoords[last - 1];
        const auto ncoords_src    = ncoords[last - depth];
        const auto nbins          = m_cfg.get_nbins();
        // Final profiles that their two parents rule out are never merged. A
        // frequency-only level has as many parents as profiles: no gain.
        if (args.first_pass && !m_is_freq_only && depth == 2 &&
            args.profile_begin == 0 && args.profile_end >= ncoords_cur) {
            const auto base = ws.coords_d.get_raw_ptrs();
            core::FFAAccelResolveLevel final_level{};
            if (m_final_computed) {
                final_level = ws.accel_resolve_level(m_ffa_plan, last);
            }
            const core::FFAParentLevels levels{
                .fold_in      = in_ptr,
                .fourier      = std::is_same_v<FoldTypeCUDA, ComplexTypeCUDA>,
                .final_level  = m_final_computed ? &final_level : nullptr,
                .coords_final = base.offset(offsets[last]),
                .coords_prev  = base.offset(offsets[last - 1]),
                .ncoords_cur  = static_cast<uint32_t>(ncoords_cur),
                .ncoords_prev = static_cast<uint32_t>(ncoords_prev),
                .ncoords_src  = static_cast<uint32_t>(ncoords_src),
                .nbins        = static_cast<uint32_t>(nbins),
                .prev_cols    = static_cast<uint32_t>(
                    m_ffa_plan.get_param_counts()[last - 1].back())};
            const SizeType free_bytes =
                required_buffer_size() * sizeof(DeviceFoldT);
            core::FFAParentBound bound(levels, args, m_score_free, free_bytes,
                                       stream);
            if (bound.active()) {
                for (SizeType i = 0; i < ncoords_cur; i += bound.piece()) {
                    args.survivors   = bound.list();
                    args.profile_end = bound.select(static_cast<uint32_t>(i));
                    launch_final(args, stream);
                }
                return;
            }
        }
        launch_final(args, stream);
    }

    void launch_final(const core::FFAFinalScoreArgs& args,
                      cudaStream_t stream) {
        if (args.profile_end == 0) {
            return;
        }
        auto& ws                  = get_workspace();
        const DeviceFoldT* in_ptr = m_score_parent;
        const SizeType last       = m_ffa_plan.get_n_levels() - 1;
        const auto ncoords        = m_ffa_plan.get_ncoords();
        const auto offsets        = m_ffa_plan.get_ncoords_offsets();
        const auto ncoords_cur    = ncoords[last];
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
                const auto base = ws.coords_d.get_raw_ptrs();
                core::ffa_final_score_cuda(
                    in_ptr, ws.accel_resolve_level(m_ffa_plan, last),
                    base.offset(offsets[last - 1]), ncoords_cur, ncoords_prev,
                    ncoords_src, m_score_depth, nbins, args, stream);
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
                const auto base = ws.coords_d.get_raw_ptrs();
                core::ffa_final_score_fourier_cuda(
                    in_ptr, ws.accel_resolve_level(m_ffa_plan, last),
                    base.offset(offsets[last - 1]), ncoords_cur, ncoords_prev,
                    ncoords_src, m_score_depth, nbins, args, stream);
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
    // The workspace holds only the levels execute_score stores.
    bool m_sweep_buffers{false};
    static constexpr uint32_t kFinalTileRows = 16;
    // Source level of the fused final kernel and its depth, left by the
    // last execute_score.
    const DeviceFoldT* m_score_parent{nullptr};
    // The other fold buffer: free while the final level is scored.
    DeviceFoldT* m_score_free{nullptr};
    int m_score_depth{1};
    // Accel: the final level's coordinates were not stored.
    bool m_final_computed{false};

    [[nodiscard]] SizeType required_buffer_size() const {
        return m_sweep_buffers
                   ? algorithms::detail::gpu_sweep_buffer_size(m_ffa_plan)
                   : m_ffa_plan.get_buffer_size();
    }

    float m_brutefold_time{0.0F};

    // Persistent input/output buffers
    thrust::device_vector<float> m_ts_e_d;
    thrust::device_vector<float> m_ts_v_d;
    thrust::device_vector<DeviceFoldT> m_fold_d;
    thrust::device_vector<float> m_fold_d_time;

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
            m_sweep_buffers
                ? algorithms::detail::gpu_sweep_coord_size(m_ffa_plan)
                : m_ffa_plan.get_coord_size();
        const auto memory_buffer_gb =
            static_cast<float>(2 * required_buffer_size() *
                               sizeof(FoldTypeCUDA)) /
            static_cast<float>(utils::kBytesPerGB);
        const auto memory_coord_gb =
            m_ffa_plan.get_coord_size() == 0
                ? 0.0F
                : m_ffa_plan.get_coord_memory_usage() *
                      static_cast<float>(coord_size) /
                      static_cast<float>(m_ffa_plan.get_coord_size());
        spdlog::debug("FFACudaCore Memory{}: {:.2f} GB + {:.2f} GB (coords)",
                      m_sweep_buffers ? " (sweep)" : "", memory_buffer_gb,
                      memory_coord_gb);
    }

    // Level-0 frequencies of the brute fold (host source of the async
    // upload, so it lives as long as this core).
    std::vector<double> m_bf_freqs;

    // Brute fold: tables in the workspace, everything on `stream`. The
    // time-domain fold is one block per segment; Fourier folds are direct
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
        if (ws.bf_phase_map_d.size() < nfreqs * seg_len) {
            ws.bf_phase_map_d.resize(nfreqs * seg_len);
        }
        uint32_t* phase_map =
            thrust::raw_pointer_cast(ws.bf_phase_map_d.data());
        core::brute_fold_phase_map_cuda(freqs_d, nfreqs, seg_len, nbins,
                                        m_cfg.get_tsamp(), t_ref, phase_map,
                                        stream);
        if constexpr (std::is_same_v<FoldTypeCUDA, float>) {
            core::brute_fold_segment_cuda(
                ts_e_d.data(), ts_v_d.data(), phase_map, init_buffer_d, nsegs,
                nfreqs, seg_len, nbins, stream, nsamps);
        } else {
            // Lossy: time-domain fold into the other buffer, then R2C.
            auto* real_temp = reinterpret_cast<float*>(temp_buffer_d);
            const SizeType fold_size_time = nsegs * nfreqs * 2 * nbins;
            core::brute_fold_segment_cuda(ts_e_d.data(), ts_v_d.data(),
                                          phase_map, real_temp, nsegs, nfreqs,
                                          seg_len, nbins, stream, nsamps);
            const auto nfft = fold_size_time / nbins;
            get_fft().rfft_batch(
                cuda::std::span<float>(real_temp, fold_size_time),
                cuda::std::span<ComplexTypeCUDA>(init_buffer_d,
                                                 nfft * ((nbins / 2) + 1)),
                nfft, nbins, stream);
        }
    }

    void initialize_device(cuda::std::span<const float> ts_e_d,
                           cuda::std::span<const float> ts_v_d,
                           DeviceFoldT* init_buffer_d,
                           DeviceFoldT* temp_buffer_d,
                           cudaStream_t stream) {
        timing::SimpleTimer timer;
        timer.start();
        sweep_brute_fold(ts_e_d, ts_v_d, init_buffer_d, temp_buffer_d, stream);
        m_brutefold_time += timer.stop();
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
        return m_fuse_groups_up_to;
    }

    void execute_freq_fused(DeviceFoldT* current_in_ptr,
                            DeviceFoldT* current_out_ptr,
                            coord::FFACoordFreqDPtrs coords_base,
                            std::span<const int> groups,
                            cudaStream_t stream) {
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
            required_buffer_size() >= m_ffa_plan.get_buffer_size(),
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
        initialize_device(ts_e_d, ts_v_d, current_in_ptr, current_out_ptr,
                          stream);

        // FFA iterations: the sweep's merge kernels (fused frequency-only
        // groups; FP32 phasors for complex folds).
        if (m_is_freq_only) {
            execute_freq_fused(current_in_ptr, current_out_ptr,
                               ws.coords_freq_d.get_raw_ptrs(), groups, stream);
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
            }
        }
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
    const search::FFASearchConfig& cfg,
    int device_id)
    : m_impl(std::make_unique<Impl>(workspace, cfg, device_id)) {}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
FFACudaCore<FoldTypeCUDA>::FFACudaCore(
    memory::FFAWorkspaceCUDA<FoldTypeCUDA>& workspace,
    math::GpuFFTManager& fft_manager,
    const search::FFASearchConfig& cfg,
    int device_id,
    bool sweep_buffers)
    : m_impl(std::make_unique<Impl>(
          workspace, fft_manager, cfg, device_id, sweep_buffers)) {}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
FFACudaCore<FoldTypeCUDA>::~FFACudaCore() = default;

template <SupportedFoldTypeCUDA FoldTypeCUDA>
FFACudaCore<FoldTypeCUDA>::FFACudaCore(
    FFACudaCore<FoldTypeCUDA>&& other) noexcept = default;

template <SupportedFoldTypeCUDA FoldTypeCUDA>
FFACudaCore<FoldTypeCUDA>& FFACudaCore<FoldTypeCUDA>::operator=(
    FFACudaCore<FoldTypeCUDA>&& other) noexcept = default;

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
float FFACudaCore<FoldTypeCUDA>::get_brute_fold_timing() const noexcept {
    return m_impl->get_brute_fold_timing();
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
void FFACudaCore<FoldTypeCUDA>::execute(
    std::span<const float> ts_e,
    std::span<const float> ts_v,
    std::span<typename FoldTypeTraits<FoldTypeCUDA>::HostType> fold) {
    m_impl->execute_h(ts_e, ts_v, fold);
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
void FFACudaCore<FoldTypeCUDA>::rescore_final(
    const core::FFAFinalScoreArgs& args, cudaStream_t stream) {
    m_impl->score_final(args, stream);
}

template <SupportedFoldTypeCUDA FoldTypeCUDA>
void FFACudaCore<FoldTypeCUDA>::execute(std::span<const float> ts_e,
                                        std::span<const float> ts_v,
                                        std::span<float> fold)
    requires(std::is_same_v<FoldTypeCUDA, ComplexTypeCUDA>)
{
    m_impl->execute_h(ts_e, ts_v, fold);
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
std::tuple<std::vector<HostFoldType<FoldTypeCUDA>>,
           plans::FFAPlan<HostFoldType<FoldTypeCUDA>>>
compute_ffa_cuda(std::span<const float> ts_e,
                 std::span<const float> ts_v,
                 const search::FFASearchConfig& cfg,
                 int device_id,
                 bool quiet) {
    using HostFoldT = HostFoldType<FoldTypeCUDA>;
    const timing::QuietScope quiet_scope(quiet);
    FFACudaCore<FoldTypeCUDA> ffa(cfg, device_id);
    const plans::FFAPlan<HostFoldT>& ffa_plan = ffa.get_plan();
    const auto buffer_size                    = ffa_plan.get_buffer_size();
    std::vector<HostFoldT> fold(buffer_size, HostFoldT{});
    ffa.execute(ts_e, ts_v, std::span<HostFoldT>(fold));
    // RESIZE to actual result size
    const auto fold_size = ffa_plan.get_fold_size();
    fold.resize(fold_size);
    return {std::move(fold), std::move(ffa).extract_plan()};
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

std::tuple<std::vector<float>, plans::FFAPlan<float>>
compute_ffa_fourier_return_to_time_cuda(std::span<const float> ts_e,
                                        std::span<const float> ts_v,
                                        const search::FFASearchConfig& cfg,
                                        int device_id,
                                        bool quiet) {
    const timing::QuietScope quiet_scope(quiet);
    FFACudaCore<ComplexTypeCUDA> ffa(cfg, device_id);
    const plans::FFAPlan<ComplexType>& ffa_plan = ffa.get_plan();
    const auto buffer_size_time = ffa_plan.get_buffer_size_time();
    std::vector<float> fold(buffer_size_time);
    ffa.execute(ts_e, ts_v, std::span<float>(fold));
    // RESIZE to actual result size
    const auto fold_size_time = ffa_plan.get_fold_size_time();
    fold.resize(fold_size_time);
    // Get the plan for the time domain
    plans::FFAPlan<float> ffa_plan_time(cfg);
    return {std::move(fold), std::move(ffa_plan_time)};
}

// Explicit instantiation
template class FFACudaCore<float>;
template class FFACudaCore<ComplexTypeCUDA>;

template std::tuple<std::vector<float>, plans::FFAPlan<float>>
compute_ffa_cuda<float>(std::span<const float>,
                        std::span<const float>,
                        const search::FFASearchConfig&,
                        int,
                        bool);

template std::tuple<std::vector<ComplexType>, plans::FFAPlan<ComplexType>>
compute_ffa_cuda<ComplexTypeCUDA>(std::span<const float>,
                                  std::span<const float>,
                                  const search::FFASearchConfig&,
                                  int,
                                  bool);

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
    FFACudaEngine(const search::FFASearchConfig& cfg, int device_id)
        : detail::FFAEngine<FoldType>(loki::detail::kGPUBackend),
          m_impl(cfg, device_id) {}

    /// Runs on the caller's device workspace and GPU FFT manager.
    FFACudaEngine(memory::FFAWorkspaceCUDA<FoldTypeCUDA>& workspace,
                  math::GpuFFTManager& fft_manager,
                  const search::FFASearchConfig& cfg,
                  int device_id)
        : detail::FFAEngine<FoldType>(loki::detail::kGPUBackend),
          m_impl(workspace, fft_manager, cfg, device_id) {}

    const plans::FFAPlan<FoldType>& get_plan() const noexcept override {
        return m_impl.get_plan();
    }
    plans::FFAPlan<FoldType> extract_plan() && noexcept override {
        return std::move(m_impl).extract_plan();
    }
    float get_brute_fold_timing() const noexcept override {
        return m_impl.get_brute_fold_timing();
    }
    void execute(std::span<const float> ts_e,
                 std::span<const float> ts_v,
                 std::span<FoldType> fold) override {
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
        m_impl.execute_d(ts_e_span, ts_v_span, fold_span, custream);
    }
    void execute_return_to_time(std::span<const float> ts_e,
                                std::span<const float> ts_v,
                                std::span<float> fold) override {
        if constexpr (std::is_same_v<FoldType, ComplexType>) {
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
            m_impl.execute_d(ts_e_span, ts_v_span, fold_span, custream);
        } else {
            throw std::logic_error(
                "execute_return_to_time only valid for Fourier domain");
        }
    }

private:
    typename FFACudaCore<FoldTypeCUDA>::Impl m_impl;
};

namespace detail {

template <SupportedFoldType FoldType>
std::unique_ptr<FFAEngine<FoldType>>
make_ffa_gpu(const search::FFASearchConfig& cfg, int device_id) {
    return std::make_unique<FFACudaEngine<FoldType>>(cfg, device_id);
}

template <SupportedFoldType FoldType>
std::unique_ptr<FFAEngine<FoldType>>
make_ffa_gpu(memory::FFAWorkspace<FoldType>& workspace,
             math::FFTManager& fft_manager,
             const search::FFASearchConfig& cfg,
             int device_id) {
    return std::make_unique<FFACudaEngine<FoldType>>(
        memory::detail::cuda_workspace(workspace, "FFA"),
        math::detail::cuda_fft(fft_manager, "FFA"), cfg, device_id);
}

std::tuple<std::vector<float>, plans::FFAPlan<float>>
compute_ffa_scores_gpu(std::span<const float> ts_e,
                       std::span<const float> ts_v,
                       const search::FFASearchConfig& cfg,
                       int device_id) {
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
        const cuda_utils::DrainOnUnwind drain_ffa(stream);
        const auto& plan = ffa.get_plan();
        fold_d.resize(2 * plan.get_buffer_size());
        fold_size = plan.get_fold_size_time();
        ffa.execute(cuda_utils::as_span(ts_e_d), cuda_utils::as_span(ts_v_d),
                    cuda_utils::as_span(fold_d), stream);
        wait_for_ffa();
    } else {
        FFACudaCore<float> ffa(cfg, device_id);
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
make_ffa_gpu<float>(const search::FFASearchConfig&, int);
template std::unique_ptr<FFAEngine<ComplexType>>
make_ffa_gpu<ComplexType>(const search::FFASearchConfig&, int);
template std::unique_ptr<FFAEngine<float>>
make_ffa_gpu<float>(memory::FFAWorkspace<float>&,
                    math::FFTManager&,
                    const search::FFASearchConfig&,
                    int);
template std::unique_ptr<FFAEngine<ComplexType>>
make_ffa_gpu<ComplexType>(memory::FFAWorkspace<ComplexType>&,
                          math::FFTManager&,
                          const search::FFASearchConfig&,
                          int);

} // namespace detail

} // namespace loki::algorithms
