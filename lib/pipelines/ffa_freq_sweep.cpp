#include "loki/pipelines/ffa_freq_sweep.hpp"

#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include <fmt/format.h>
#include <spdlog/spdlog.h>

#include "loki/common/backend.hpp"
#include "loki/pipelines/result_hooks.hpp"
#include "loki/search/configs.hpp"

#include "lib/common/dispatch.hpp"
#include "lib/io/candidate_results.hpp"
#include "lib/pipelines/ffa_freq_sweep_engine.hpp"
#include "lib/pipelines/staged_search.hpp"
#include "lib/pipelines/sweep_input.hpp"

namespace loki::pipelines {

namespace {

std::unique_ptr<detail::FFAFreqSweepEngine> make_ffa_freq_sweep_engine(
    const search::FFASearchConfig& cfg, bool show_progress, Exec exec) {
    loki::detail::warn_ignored_nthreads(exec, "FFAFreqSweep");
    if (exec.backend == Backend::kCPU) {
        return detail::make_ffa_freq_sweep_cpu(cfg, show_progress);
    }
#ifdef LOKI_ENABLE_GPU
    if (exec.backend == loki::detail::kGPUBackend) {
        return detail::make_ffa_freq_sweep_gpu(cfg, exec.device, show_progress);
    }
#endif
    loki::detail::throw_unavailable("FFAFreqSweep", exec.backend);
}

} // namespace

class FFAFreqSweep::Impl {
public:
    explicit Impl(std::unique_ptr<detail::FFAFreqSweepEngine> engine)
        : m_engine(std::move(engine)) {}
    std::unique_ptr<detail::FFAFreqSweepEngine> m_engine;
    search::CandidateOptions candidates;
    ResultHooks hooks;
    Exec exec;
};

FFAFreqSweep::FFAFreqSweep(const search::FFASearchConfig& cfg,
                           bool show_progress,
                           Exec exec)
    : FFAFreqSweep(cfg, search::CandidateOptions{}, show_progress, exec) {}

FFAFreqSweep::FFAFreqSweep(const search::FFASearchConfig& cfg,
                           const search::CandidateOptions& candidates,
                           bool show_progress,
                           Exec exec) {
    if (detection::is_wlse_score_mode(cfg.get_score_mode())) {
        throw std::invalid_argument(
            "FFAFreqSweep: WLSE score modes are EP-only and not supported for "
            "standalone FFA searches");
    }
    if (cfg.get_use_boxcar_kadane()) {
        spdlog::warn("FFAFreqSweep: use_boxcar_kadane selects the pruning "
                     "score of EP and has no effect on an FFA search");
    }
    candidates.validate();
    // On CPU both the persistent engine workspace and postprocessing are
    // resident. Reserve postprocessing before fitting the search chunks.
    auto search_cfg = cfg;
    if (candidates.enabled && exec.backend == Backend::kCPU) {
        const auto remaining =
            cfg.get_max_process_memory_gb() - candidates.memory_gb;
        if (remaining <= 0) {
            throw std::invalid_argument(
                "candidate host memory budget must be smaller than total CPU "
                "search memory budget");
        }
        search_cfg.set_max_process_memory_gb(remaining);
    }
    m_impl = std::make_unique<Impl>(
        make_ffa_freq_sweep_engine(search_cfg, show_progress, exec));
    m_impl->candidates = candidates;
    m_impl->exec       = exec;
}

FFAFreqSweep::~FFAFreqSweep()                                        = default;
FFAFreqSweep::FFAFreqSweep(FFAFreqSweep&& other) noexcept            = default;
FFAFreqSweep& FFAFreqSweep::operator=(FFAFreqSweep&& other) noexcept = default;

void FFAFreqSweep::set_result_hooks(ResultHooks hooks) {
    m_impl->hooks = std::move(hooks);
}

namespace {

/// Searches @p input; with candidates, through a staging spool that is
/// published, or kept for publish_candidates() when that fails.
void run_ffa(detail::FFAFreqSweepEngine& engine,
             const search::CandidateOptions& candidates,
             const ResultHooks& hooks,
             const detail::SweepInput& input,
             const std::filesystem::path& outdir,
             std::string_view file_prefix,
             std::string_view config_toml,
             const io::ObservationMetadata& observation) {
    observation.validate();
    if (!candidates.enabled) {
        // The flat detection file of earlier versions, written in place.
        engine.execute(input, outdir, file_prefix, config_toml, candidates);
        if (hooks.product) {
            hooks.product(outdir /
                          (std::string(file_prefix) + "_ffa_results.h5"));
        }
        return;
    }
    detail::run_staged_search(
        "ffa", outdir, file_prefix, hooks,
        [&](const std::filesystem::path& staging) {
            engine.execute(input, staging, "spool", config_toml, candidates);
        },
        [&](const std::filesystem::path& spool,
            const std::filesystem::path& output) {
            io::detail::write_candidate_results(spool, output, observation,
                                                candidates, hooks.product);
        });
}

} // namespace

void FFAFreqSweep::execute(std::span<const float> ts_e,
                           std::span<const float> ts_v,
                           const std::filesystem::path& outdir,
                           std::string_view file_prefix,
                           std::string_view config_toml,
                           const io::ObservationMetadata& observation) {
    run_ffa(*m_impl->m_engine, m_impl->candidates, m_impl->hooks,
            detail::SweepInput::host(ts_e, ts_v), outdir, file_prefix,
            config_toml, observation);
}

void FFAFreqSweep::execute(const io::SearchSeries& series,
                           const std::filesystem::path& outdir,
                           std::string_view file_prefix,
                           std::string_view config_toml,
                           const io::ObservationMetadata& observation) {
    run_ffa(*m_impl->m_engine, m_impl->candidates, m_impl->hooks,
            detail::sweep_input(series, m_impl->exec, "FFAFreqSweep::execute"),
            outdir, file_prefix, config_toml, observation);
}

void FFAFreqSweep::publish_candidates(
    const std::filesystem::path& spool,
    const std::filesystem::path& output,
    const search::CandidateOptions& candidates,
    const io::ObservationMetadata& observation) {
    candidates.validate();
    observation.validate();
    if (!candidates.enabled) {
        throw std::invalid_argument(
            "publish_candidates needs candidate processing enabled");
    }
    if (!std::filesystem::exists(spool)) {
        throw std::invalid_argument(
            fmt::format("FFA spool '{}' does not exist", spool.string()));
    }
    io::detail::write_candidate_results(spool, output, observation, candidates);
}
} // namespace loki::pipelines
