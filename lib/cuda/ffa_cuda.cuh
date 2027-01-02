#pragma once

/**
 * @file ffa_cuda.cuh
 * @brief Internal CUDA FFA implementation. Not part of the installed API.
 *
 * Included only from lib/cuda translation units. The public type is
 * loki::algorithms::FFA<FoldType>, which dispatches here through FFAEngine.
 */

#include <memory>
#include <span>
#include <tuple>
#include <vector>

#include <cuda/std/span>
#include <cuda_runtime.h>
#include <thrust/device_vector.h>

#include "loki/common/plans.hpp"
#include "loki/common/types.hpp"
#include "loki/search/configs.hpp"

#include "lib/cuda/ffa_score_cuda.cuh"
#include "lib/cuda/fft_cuda.cuh"
#include "lib/cuda/workspace_cuda.cuh"

namespace loki::algorithms {

template <SupportedFoldTypeCUDA FoldTypeCUDA> class FFACudaCore {
public:
    using HostFoldT   = HostFoldType<FoldTypeCUDA>;
    using DeviceFoldT = DeviceFoldType<FoldTypeCUDA>;

    explicit FFACudaCore(const search::FFASearchConfig& cfg, int device_id = 0);

    /// @p band: the final profiles execute_score scores, by frequency. The
    /// workspace (and the work buffer passed to execute_score) then only hold
    /// what those need, sweep_buffer_size() elements, and execute() is
    /// unavailable.
    explicit FFACudaCore(memory::FFAWorkspaceCUDA<FoldTypeCUDA>& workspace,
                         math::GpuFFTManager& fft_manager,
                         const search::FFASearchConfig& cfg,
                         int device_id                  = 0,
                         std::optional<ParamLimit> band = std::nullopt);

    ~FFACudaCore();
    FFACudaCore(FFACudaCore&&) noexcept;
    FFACudaCore& operator=(FFACudaCore&&) noexcept;
    FFACudaCore(const FFACudaCore&)            = delete;
    FFACudaCore& operator=(const FFACudaCore&) = delete;

    const plans::FFAPlan<HostFoldT>& get_plan() const noexcept;
    [[nodiscard]] plans::FFAPlan<HostFoldT> extract_plan() && noexcept;

    /// Draws a bar over the merge levels of execute(), which then waits for
    /// the device after every level.
    void set_show_progress(bool show) noexcept;

    void execute(std::span<const float> ts_e,
                 std::span<const float> ts_v,
                 cuda::std::span<DeviceFoldT> fold_d);

    void execute(cuda::std::span<const float> ts_e,
                 cuda::std::span<const float> ts_v,
                 cuda::std::span<DeviceFoldT> fold,
                 cudaStream_t stream);

    void execute(cuda::std::span<const float> ts_e,
                 cuda::std::span<const float> ts_v,
                 cuda::std::span<float> fold,
                 cudaStream_t stream = nullptr,
                 bool normalize      = true)
        requires(std::is_same_v<FoldTypeCUDA, ComplexTypeCUDA>);

    /**
     * @brief Run the FFA and score the final level without storing it.
     *
     * Every level but the last ping-pongs between the workspace and
     * @p work (sweep_buffer_size() elements). The last level is merged in
     * shared memory and scored; passing (profile, width) pairs are appended
     * to args.scores / args.indices through args.counter, which the caller
     * resets. Requires a final level with one segment. Accel searches only
     * compute and score what the band of the constructor needs.
     */
    void execute_score(cuda::std::span<const float> ts_e,
                       cuda::std::span<const float> ts_v,
                       cuda::std::span<DeviceFoldT> work,
                       const core::FFAFinalScoreArgs& args,
                       cudaStream_t stream);

    /// Elements of each of the two fold buffers of execute_score.
    [[nodiscard]] SizeType sweep_buffer_size() const noexcept;

    /// Final profiles the last execute_score looked at: the range that
    /// args.profile_begin and args.profile_end count in.
    [[nodiscard]] SizeType get_n_scored() const noexcept;

    /// Score the final level again (e.g. a profile range after a scratch
    /// overflow) from the parent level the last execute_score left behind.
    void rescore_final(const core::FFAFinalScoreArgs& args,
                       cudaStream_t stream);

private:
    // The facade engine embeds Impl directly (no extra indirection).
    template <SupportedFoldType> friend class FFACudaEngine;

    class Impl;
    std::unique_ptr<Impl> m_impl;
};

template <SupportedFoldTypeCUDA FoldTypeCUDA>
std::tuple<thrust::device_vector<FoldTypeCUDA>,
           plans::FFAPlan<HostFoldType<FoldTypeCUDA>>>
compute_ffa_cuda_device(std::span<const float> ts_e,
                        std::span<const float> ts_v,
                        const search::FFASearchConfig& cfg,
                        int device_id);

} // namespace loki::algorithms
