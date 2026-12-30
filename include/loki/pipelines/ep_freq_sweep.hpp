#pragma once

#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "loki/algorithms/injection_truth.hpp"
#include "loki/algorithms/prune_rfi.hpp"
#include "loki/common/backend.hpp"
#include "loki/common/types.hpp"
#include "loki/io/observation.hpp"
#include "loki/io/search_series.hpp"
#include "loki/pipelines/result_hooks.hpp"
#include "loki/search/candidates.hpp"
#include "loki/search/configs.hpp"

namespace loki::pipelines {

/**
 * @brief Frequency sweep pipeline for Extreme Pruning (EP) search.
 *
 * Divides the requested frequency range into optimal chunks using
 * EPRegionPlanner (which runs DynamicThresholdScheme simulation once per coarse
 * band and bisects chunk widths to obey max_process_memory_gb).
 * Executes EPMultiPass on each chunk and merges all chunk candidates into a
 * single unified HDF5 result file: {file_prefix}_ep_results.h5. The file has
 * the same layout on every backend.
 *
 * Backends. On the CPU, runs are pruned by up to nthreads workers and
 * max_process_memory_gb bounds host memory. On CUDA the runs of a chunk are
 * pruned in turn on one stream, the chunks are planned with the CUDA
 * DynamicThresholdScheme, and max_process_memory_gb means device memory only:
 * the plan is fitted to it whatever the device has free, the sweep throws if
 * the plan does not fit on the device (as for FFAFreqSweep), and host memory is
 * never checked.
 * A plan cache written on either backend is accepted on the other: the peak is
 * rechecked with the current backend, and a plan that does not fit is
 * rejected. On both CPU and CUDA, @p rfi_config pulsar masking and early
 * harvest are supported (harvest defaults from PruneRFIConfig::harvest_defaults
 * are expanded per chunk from its own threshold scheme, and an active config is
 * recorded in `chunks/<chunk>/rfi_config`). `impulsive_veto` is CPU-only and
 * rejected on CUDA with std::invalid_argument.
 */
class EPFreqSweep {
public:
    /// The CPU thread count comes from @p cfg; @p exec selects the backend
    /// and the device.
    /// This overload retains the existing run-oriented diagnostic output.
    explicit EPFreqSweep(
        const search::PulsarSearchConfig& cfg,
        bool show_progress                           = true,
        float min_pd                                 = 0.1F,
        std::string_view poly_basis                  = "taylor",
        float ref_ducy                               = 0.1F,
        const algorithms::PruneRFIConfig& rfi_config = {},
        const std::optional<std::filesystem::path>& plan_cache_file =
            std::nullopt,
        std::optional<SizeType> n_runs                = std::nullopt,
        std::optional<std::vector<SizeType>> ref_segs = std::nullopt,
        Exec exec                                     = {});

    /// Publish common candidates after all independent runs have finished.
    /// Currently supports polynomial Taylor. With an active @p rfi_config,
    /// the final leaves are published as usual and each run's
    /// harvested leaves stay in its `harvest` group (docs/candidates.md).
    explicit EPFreqSweep(
        const search::PulsarSearchConfig& cfg,
        const search::CandidateOptions& candidates,
        bool show_progress                           = true,
        float min_pd                                 = 0.1F,
        std::string_view poly_basis                  = "taylor",
        float ref_ducy                               = 0.1F,
        const algorithms::PruneRFIConfig& rfi_config = {},
        const std::optional<std::filesystem::path>& plan_cache_file =
            std::nullopt,
        std::optional<SizeType> n_runs                = std::nullopt,
        std::optional<std::vector<SizeType>> ref_segs = std::nullopt,
        Exec exec                                     = {});

    ~EPFreqSweep();
    EPFreqSweep(EPFreqSweep&&) noexcept;
    EPFreqSweep& operator=(EPFreqSweep&&) noexcept;
    EPFreqSweep(const EPFreqSweep&)            = delete;
    EPFreqSweep& operator=(const EPFreqSweep&) = delete;

    void execute(std::span<const float> ts_e,
                 std::span<const float> ts_v,
                 const std::filesystem::path& outdir        = "./",
                 std::string_view file_prefix               = "test",
                 const io::ObservationMetadata& observation = {});

    /// Searches @p series, which must be on this sweep's backend and
    /// device. On CUDA a series preprocessed there (io::SearchSeries::
    /// preprocess) is searched in place, with no copy through the host.
    void execute(const io::SearchSeries& series,
                 const std::filesystem::path& outdir        = "./",
                 std::string_view file_prefix               = "test",
                 const io::ObservationMetadata& observation = {});

    /// Optional truth ephemeris for per-level injection tracking (Taylor basis
    /// only). When set, each run records `injection_trace` per level.
    void set_injection_truth(std::optional<algorithms::InjectionTruth> truth);

    /// Callbacks of execute() that add metadata to its files.
    void set_result_hooks(ResultHooks hooks);

    /// Retry postprocessing of a completed EP spool without searching again.
    /// With no override, snr_min is read from the saved search configuration.
    /// Candidates default to the EP defaults (per-run reduction on).
    static void
    publish_candidates(const std::filesystem::path& spool,
                       const std::filesystem::path& output,
                       const search::CandidateOptions& candidates =
                           search::CandidateOptions::ep_defaults(),
                       const io::ObservationMetadata& observation = {},
                       std::optional<double> snr_min = std::nullopt);

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace loki::pipelines
