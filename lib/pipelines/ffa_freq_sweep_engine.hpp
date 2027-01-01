#pragma once

/**
 * @file ffa_freq_sweep_engine.hpp
 * @brief Backend engine interface for FFAFreqSweep. Internal.
 */

#include <filesystem>
#include <memory>
#include <span>
#include <string_view>

#include "loki/search/candidates.hpp"
#include "loki/search/configs.hpp"

#include "lib/pipelines/sweep_input.hpp"

namespace loki::pipelines::detail {

// make_*_cpu is defined in lib/cpu/, make_*_gpu in lib/cuda/ (GPU builds only).

class FFAFreqSweepEngine {
protected:
    FFAFreqSweepEngine() = default;

public:
    virtual ~FFAFreqSweepEngine() = default;

    /// Searches @p input: host arrays, or (CUDA) a resident series. With
    /// candidates and a cell cap in @p candidates, only the detections the cap
    /// keeps are written.
    virtual void execute(const SweepInput& input,
                         const std::filesystem::path& outdir,
                         std::string_view file_prefix,
                         std::string_view config_toml,
                         const search::CandidateOptions& candidates) = 0;

    FFAFreqSweepEngine(const FFAFreqSweepEngine&)            = delete;
    FFAFreqSweepEngine& operator=(const FFAFreqSweepEngine&) = delete;
    FFAFreqSweepEngine(FFAFreqSweepEngine&&)                 = delete;
    FFAFreqSweepEngine& operator=(FFAFreqSweepEngine&&)      = delete;
};

std::unique_ptr<FFAFreqSweepEngine>
make_ffa_freq_sweep_cpu(const search::FFASearchConfig& cfg, bool show_progress);

std::unique_ptr<FFAFreqSweepEngine> make_ffa_freq_sweep_gpu(
    const search::FFASearchConfig& cfg, int device_id, bool show_progress);

} // namespace loki::pipelines::detail
