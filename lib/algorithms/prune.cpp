#include "loki/algorithms/prune.hpp"

#include <cmath>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "loki/algorithms/prune_rfi.hpp"
#include "loki/common/backend.hpp"
#include "loki/common/types.hpp"
#include "loki/search/configs.hpp"
#include "loki/utils/workspace.hpp"

#include "lib/algorithms/prune_engine.hpp"
#include "lib/common/dispatch.hpp"
#include "lib/detection/kadane_score.hpp"
#include "lib/search/cands.hpp"
#include "lib/search/ep_support.hpp"
#include "lib/utils/workspace_impl.hpp"

namespace loki::algorithms {

namespace {

/// The GPU engine has no impulsive veto; refuse rather than ignore it.
[[maybe_unused]] void check_gpu_supports(const PruneRFIConfig& rfi_config,
                                         Backend backend) {
    if (rfi_config.impulsive_veto) {
        loki::detail::throw_unimplemented(
            "EPMultiPass (rfi_config.impulsive_veto)", backend);
    }
}

template <SupportedFoldType FoldType>
std::unique_ptr<detail::EPMultiPassEngine<FoldType>>
make_ep_engine(search::PulsarSearchConfig cfg,
               std::span<const float> threshold_scheme,
               std::optional<SizeType> n_runs,
               std::optional<std::vector<SizeType>> ref_segs,
               std::span<const SizeType> ascend_levels,
               SizeType max_sugg,
               SizeType batch_size,
               std::string_view poly_basis,
               bool show_progress,
               PruneRFIConfig rfi_config,
               Exec exec) {
    search::detail::check_ep_supported(cfg, "EPMultiPass");
    loki::detail::warn_ignored_nthreads(exec, "EPMultiPass");
    if (exec.backend == Backend::kCPU) {
        return detail::make_ep_cpu<FoldType>(
            std::move(cfg), threshold_scheme, n_runs, std::move(ref_segs),
            ascend_levels, max_sugg, batch_size, poly_basis, show_progress,
            std::move(rfi_config));
    }
#ifdef LOKI_ENABLE_GPU
    if (exec.backend == loki::detail::kGPUBackend) {
        check_gpu_supports(rfi_config, exec.backend);
        return detail::make_ep_gpu<FoldType>(
            std::move(cfg), threshold_scheme, n_runs, std::move(ref_segs),
            ascend_levels, max_sugg, batch_size, poly_basis, exec.device,
            std::move(rfi_config), show_progress);
    }
#endif
    loki::detail::throw_unavailable("EPMultiPass", exec.backend);
}

template <SupportedFoldType FoldType>
std::unique_ptr<detail::EPMultiPassEngine<FoldType>>
make_ep_engine(std::span<memory::EPWorkspace<FoldType>> workspaces,
               search::PulsarSearchConfig cfg,
               std::span<const float> threshold_scheme,
               std::optional<SizeType> n_runs,
               std::optional<std::vector<SizeType>> ref_segs,
               std::span<const SizeType> ascend_levels,
               SizeType max_sugg,
               SizeType batch_size,
               std::string_view poly_basis,
               bool show_progress,
               PruneRFIConfig rfi_config,
               Exec exec) {
    search::detail::check_ep_supported(cfg, "EPMultiPass");
    loki::detail::warn_ignored_nthreads(exec, "EPMultiPass");
    for (const auto& ws : workspaces) {
        loki::detail::check_same_exec(ws.exec(), exec,
                                      "EPMultiPass (workspaces)");
    }
    if (exec.backend == Backend::kCPU) {
        std::vector<memory::EPWorkspaceCPU<FoldType>*> cpu_workspaces;
        cpu_workspaces.reserve(workspaces.size());
        for (auto& ws : workspaces) {
            cpu_workspaces.push_back(
                &memory::detail::cpu_workspace(ws, "EPMultiPass"));
        }
        return detail::make_ep_cpu<FoldType>(
            std::span(cpu_workspaces), std::move(cfg), threshold_scheme, n_runs,
            std::move(ref_segs), ascend_levels, max_sugg, batch_size,
            poly_basis, show_progress, std::move(rfi_config));
    }
#ifdef LOKI_ENABLE_GPU
    if (exec.backend == loki::detail::kGPUBackend) {
        check_gpu_supports(rfi_config, exec.backend);
        if (workspaces.size() != 1) {
            throw std::invalid_argument(
                "EPMultiPass: the GPU backend runs on a single stream and "
                "takes exactly one workspace");
        }
        return detail::make_ep_gpu<FoldType>(
            workspaces.front(), std::move(cfg), threshold_scheme, n_runs,
            std::move(ref_segs), ascend_levels, max_sugg, batch_size,
            poly_basis, exec.device, std::move(rfi_config), show_progress);
    }
#endif
    loki::detail::throw_unavailable("EPMultiPass", exec.backend);
}

} // namespace

namespace detail {

double compute_total_prune_gflops(const search::PulsarSearchConfig& cfg,
                                  const search::PruneStatsCollection& stats,
                                  SizeType n_segments_final,
                                  bool is_fourier) {
    const auto packed_stats = stats.get_packed_data();
    const auto& level_stats = packed_stats.first;
    if (level_stats.empty()) {
        return 0.0;
    }

    const auto n_params = static_cast<double>(cfg.get_nparams());
    const auto nbins    = static_cast<double>(cfg.get_nbins());
    const auto nbins_f  = static_cast<double>(cfg.get_nbins_f());
    const auto n_widths = static_cast<double>(cfg.get_n_scoring_widths());
    // The number of scans does not depend on the threshold.
    const auto n_scans =
        cfg.get_use_boxcar_kadane()
            ? static_cast<double>(
                  detection::detail::make_kadane_plan(
                      cfg.get_nbins(), cfg.get_scoring_widths().back(), 1.0)
                      .nscans)
            : 0.0;
    const auto conservative_tile =
        static_cast<double>(cfg.get_use_conservative_tile());

    auto const score_flops = [&](double n_leaves) {
        return n_leaves * ((3.0 * nbins) +
                           (n_widths * ((2.0 * nbins) + (nbins / 4) + 11.0)));
    };
    auto const score_flops_kadane = [&](double n_leaves) {
        return n_leaves *
               (((3.0 * nbins) + 1.0) + (n_scans * ((4.0 * nbins) + 11.0)));
    };
    auto const irfft_flops = [&](double n_leaves) {
        return is_fourier ? (2.0 * n_leaves) * nbins * std::log2(nbins) : 0.0;
    };
    auto const shift_add_flops = [&](double n_leaves) {
        return n_leaves * 2.0 * (is_fourier ? nbins_f * 8.0 : nbins);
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
    for (const auto& level : level_stats) {
        const auto n_branches    = static_cast<double>(level.n_branches);
        const auto n_leaves      = static_cast<double>(level.n_leaves);
        const auto n_leaves_phy  = static_cast<double>(level.n_leaves_phy);
        const auto n_leaves_surv = static_cast<double>(level.n_leaves_surv);

        if (level.level == 0) {
            total_flops += irfft_flops(n_leaves_surv);
            total_flops += score_flops(n_leaves_surv);
            continue;
        }

        // n_leaves_phy is the post-mask count: masked leaves are resolved
        // but never shift-added or scored.
        total_flops += branch_flops(n_branches, n_leaves);
        total_flops +=
            resolve_flops(static_cast<double>(level.n_leaves_resolved));
        total_flops += shift_add_flops(n_leaves_phy);
        total_flops += irfft_flops(n_leaves_phy);
        if (cfg.get_use_boxcar_kadane()) {
            total_flops += score_flops_kadane(n_leaves_phy);
        } else {
            total_flops += score_flops(n_leaves_phy);
        }
        total_flops += transform_flops(n_leaves_surv);
    }

    const auto& final_stats = level_stats.back();
    const auto n_final_survivors =
        static_cast<double>(final_stats.n_leaves_surv);
    const auto n_segments = static_cast<double>(n_segments_final);

    total_flops += n_segments * resolve_flops(n_final_survivors);
    total_flops += n_segments * shift_add_flops(n_final_survivors);
    total_flops += irfft_flops(n_final_survivors);
    total_flops += score_flops(n_final_survivors);
    total_flops += report_flops(n_final_survivors);

    return total_flops * 1.0e-9;
}

} // namespace detail

template <SupportedFoldType FoldType> class EPMultiPass<FoldType>::Impl {
public:
    explicit Impl(std::unique_ptr<detail::EPMultiPassEngine<FoldType>> engine)
        : m_engine(std::move(engine)) {}

    void execute(std::span<const float> ts_e,
                 std::span<const float> ts_v,
                 const std::filesystem::path& outdir,
                 std::string_view file_prefix) {
        m_engine->execute(ts_e, ts_v, outdir, file_prefix);
    }

    void set_injection_truth(std::optional<InjectionTruth> truth) {
        m_engine->set_injection_truth(std::move(truth));
    }

private:
    std::unique_ptr<detail::EPMultiPassEngine<FoldType>> m_engine;
};

template <SupportedFoldType FoldType>
EPMultiPass<FoldType>::EPMultiPass(
    search::PulsarSearchConfig cfg,
    std::span<const float> threshold_scheme,
    std::optional<SizeType> n_runs,
    std::optional<std::vector<SizeType>> ref_segs,
    std::span<const SizeType> ascend_levels,
    SizeType max_sugg,
    SizeType batch_size,
    std::string_view poly_basis,
    bool show_progress,
    PruneRFIConfig rfi_config,
    Exec exec)
    : m_impl(
          std::make_unique<Impl>(make_ep_engine<FoldType>(std::move(cfg),
                                                          threshold_scheme,
                                                          n_runs,
                                                          std::move(ref_segs),
                                                          ascend_levels,
                                                          max_sugg,
                                                          batch_size,
                                                          poly_basis,
                                                          show_progress,
                                                          std::move(rfi_config),
                                                          exec))) {}

template <SupportedFoldType FoldType>
EPMultiPass<FoldType>::EPMultiPass(
    std::span<memory::EPWorkspace<FoldType>> workspaces,
    search::PulsarSearchConfig cfg,
    std::span<const float> threshold_scheme,
    std::optional<SizeType> n_runs,
    std::optional<std::vector<SizeType>> ref_segs,
    std::span<const SizeType> ascend_levels,
    SizeType max_sugg,
    SizeType batch_size,
    std::string_view poly_basis,
    bool show_progress,
    PruneRFIConfig rfi_config,
    Exec exec)
    : m_impl(
          std::make_unique<Impl>(make_ep_engine<FoldType>(workspaces,
                                                          std::move(cfg),
                                                          threshold_scheme,
                                                          n_runs,
                                                          std::move(ref_segs),
                                                          ascend_levels,
                                                          max_sugg,
                                                          batch_size,
                                                          poly_basis,
                                                          show_progress,
                                                          std::move(rfi_config),
                                                          exec))) {}

template <SupportedFoldType FoldType>
EPMultiPass<FoldType>::~EPMultiPass() = default;

template <SupportedFoldType FoldType>
EPMultiPass<FoldType>::EPMultiPass(EPMultiPass&& other) noexcept = default;

template <SupportedFoldType FoldType>
EPMultiPass<FoldType>&
EPMultiPass<FoldType>::operator=(EPMultiPass&& other) noexcept = default;

template <SupportedFoldType FoldType>
void EPMultiPass<FoldType>::execute(std::span<const float> ts_e,
                                    std::span<const float> ts_v,
                                    const std::filesystem::path& outdir,
                                    std::string_view file_prefix) {
    m_impl->execute(ts_e, ts_v, outdir, file_prefix);
}

template <SupportedFoldType FoldType>
void EPMultiPass<FoldType>::set_injection_truth(
    std::optional<InjectionTruth> truth) {
    m_impl->set_injection_truth(std::move(truth));
}

// Explicit instantiation
template class EPMultiPass<float>;
template class EPMultiPass<ComplexType>;

} // namespace loki::algorithms
