#pragma once

/**
 * @file ep_freq_sweep_engine.hpp
 * @brief Backend engine interface for EPFreqSweep. Internal.
 */

#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "loki/algorithms/injection_truth.hpp"
#include "loki/algorithms/prune_rfi.hpp"
#include "loki/common/types.hpp"
#include "loki/search/configs.hpp"

#include "lib/pipelines/sweep_input.hpp"
#include "lib/search/candidate_processing.hpp"

namespace loki::pipelines::detail {

// make_ep_freq_sweep_cpu is defined in lib/cpu/, make_ep_freq_sweep_gpu in
// lib/cuda/ (GPU builds only).

class EPFreqSweepEngine {
protected:
    EPFreqSweepEngine() = default;

public:
    virtual ~EPFreqSweepEngine() = default;

    /// Searches @p input: host arrays, or (CUDA) a resident series.
    virtual void execute(const SweepInput& input,
                         const std::filesystem::path& outdir,
                         std::string_view file_prefix) = 0;

    /// Reduce each run's final leaves before writing them (candidate sweeps
    /// with max_per_cell). The spec's nbins is set per chunk.
    virtual void set_leaf_reduction(
        std::optional<search::detail::LeafReductionSpec> spec) = 0;

    /// Optional truth ephemeris for per-level injection tracking.
    virtual void
    set_injection_truth(std::optional<algorithms::InjectionTruth> truth) = 0;

    EPFreqSweepEngine(const EPFreqSweepEngine&)            = delete;
    EPFreqSweepEngine& operator=(const EPFreqSweepEngine&) = delete;
    EPFreqSweepEngine(EPFreqSweepEngine&&)                 = delete;
    EPFreqSweepEngine& operator=(EPFreqSweepEngine&&)      = delete;
};

std::unique_ptr<EPFreqSweepEngine> make_ep_freq_sweep_cpu(
    const search::PulsarSearchConfig& cfg,
    bool show_progress,
    float min_pd,
    std::string_view poly_basis,
    float ref_ducy,
    const algorithms::PruneRFIConfig& rfi_config,
    const std::optional<std::filesystem::path>& plan_cache_file,
    std::optional<SizeType> n_runs,
    const std::optional<std::vector<SizeType>>& ref_segs);

/// GPU engine. Pulsar masking and harvesting run on the GPU; the impulsive veto
/// is CPU-only and rejected by the facade.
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
    const algorithms::PruneRFIConfig& rfi_config);

} // namespace loki::pipelines::detail
