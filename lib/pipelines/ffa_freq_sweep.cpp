#include "loki/pipelines/ffa_freq_sweep.hpp"

#include <chrono>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#include <fmt/format.h>
#include <spdlog/spdlog.h>

#include "loki/common/backend.hpp"
#include "loki/common/interrupt.hpp"
#include "loki/search/configs.hpp"

#include "lib/common/dispatch.hpp"
#include "lib/io/candidate_results.hpp"
#include "lib/pipelines/ffa_freq_sweep_engine.hpp"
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

namespace {

/// Searches @p input; with candidates, through a staging spool that is
/// published, or kept for publish_candidates() when that fails.
void run_ffa(detail::FFAFreqSweepEngine& engine,
             const search::CandidateOptions& candidates,
             const detail::SweepInput& input,
             const std::filesystem::path& outdir,
             std::string_view file_prefix,
             std::string_view config_toml,
             const io::ObservationMetadata& observation) {
    observation.validate();
    if (!candidates.enabled) {
        // The flat detection file of earlier versions, written in place.
        engine.execute(input, outdir, file_prefix, config_toml);
        return;
    }
    std::filesystem::create_directories(outdir);
    std::filesystem::path staging;
    for (unsigned int attempt = 0; attempt < 100; ++attempt) {
        staging =
            outdir /
            (".loki-ffa-" +
             std::to_string(
                 std::chrono::steady_clock::now().time_since_epoch().count()) +
             "-" + std::to_string(attempt));
        if (std::filesystem::create_directory(staging)) {
            break;
        }
        staging.clear();
    }
    if (staging.empty()) {
        throw std::runtime_error("cannot create FFA staging directory");
    }
    const auto discard_staging = [&staging] {
        std::error_code error;
        std::filesystem::remove_all(staging, error);
    };
    try {
        engine.execute(input, staging, "spool", config_toml);
    } catch (...) {
        // An incomplete search leaves nothing worth keeping.
        discard_staging();
        throw;
    }
    const auto spool = staging / "spool_ffa_results.h5";
    try {
        io::detail::write_candidate_results(
            spool, outdir / (std::string(file_prefix) + "_ffa_results.h5"),
            observation, candidates);
    } catch (...) {
        // The search finished: keep its detections so post-processing can be
        // retried without searching again.
        const std::string_view reason =
            loki::interrupt_requested() ? "was interrupted" : "failed";
        const auto kept = outdir / (std::string(file_prefix) + "_ffa_spool.h5");
        std::error_code error;
        std::filesystem::rename(spool, kept, error);
        if (error) {
            spdlog::error("FFA post-processing {} and the search spool "
                          "could not be kept ({}); it remains in '{}'",
                          reason, error.message(), staging.string());
        } else {
            discard_staging();
            spdlog::error(
                "FFA post-processing {}; the search's detections are kept "
                "in '{}'. Publish them with `loki publish '{}'` (Python: "
                "libloki.ffa.FFAFreqSweep.publish_candidates).",
                reason, kept.string(), kept.string());
        }
        throw;
    }
    discard_staging();
}

} // namespace

void FFAFreqSweep::execute(std::span<const float> ts_e,
                           std::span<const float> ts_v,
                           const std::filesystem::path& outdir,
                           std::string_view file_prefix,
                           std::string_view config_toml,
                           const io::ObservationMetadata& observation) {
    run_ffa(*m_impl->m_engine, m_impl->candidates,
            detail::SweepInput::host(ts_e, ts_v), outdir, file_prefix,
            config_toml, observation);
}

void FFAFreqSweep::execute(const io::SearchSeries& series,
                           const std::filesystem::path& outdir,
                           std::string_view file_prefix,
                           std::string_view config_toml,
                           const io::ObservationMetadata& observation) {
    run_ffa(*m_impl->m_engine, m_impl->candidates,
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
