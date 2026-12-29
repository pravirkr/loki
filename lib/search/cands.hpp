#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <highfive/highfive.hpp>

#include "loki/algorithms/injection_truth.hpp"
#include "loki/algorithms/prune_rfi.hpp"
#include "loki/common/types.hpp"
#include "loki/search/configs.hpp"

#include "lib/search/candidate_processing.hpp"
#include "lib/utils/world_tree.hpp"

namespace loki::search {
namespace detail {
class SliceScratch;
} // namespace detail

struct FFATimerStatsPacked {
    float brutefold{};
    float ffa{};
    float score{};
    float io{};
};

class FFATimerStats {
public:
    FFATimerStats();
    [[nodiscard]] float& operator[](const std::string& key);
    [[nodiscard]] const float& operator[](const std::string& key) const;
    [[nodiscard]] const float& at(const std::string& key) const;
    [[nodiscard]] float& at(const std::string& key);
    [[nodiscard]] bool contains(const std::string& key) const;
    [[nodiscard]] auto begin() const;
    [[nodiscard]] auto end() const;
    [[nodiscard]] auto begin();
    [[nodiscard]] auto end();
    [[nodiscard]] float total() const;
    void reset();
    // Accumulation operator
    FFATimerStats& operator+=(const FFATimerStats& other);
    [[nodiscard]] std::string get_concise_timer_summary() const;

private:
    static constexpr std::array kTimerNames = {
        "brutefold",
        "ffa",
        "score",
        "io",
    };
    std::map<std::string, float> m_timers;
};

class FFAStatsCollection {
public:
    FFAStatsCollection() = default;

    void update_stats(const FFATimerStats& timers, float flops = 0.0F);
    // Direct access to accumulated timers
    [[nodiscard]] const FFATimerStats& get_timers() const {
        return m_accumulated_timers;
    }
    [[nodiscard]] float get_flops() const { return m_accumulated_flops; }
    [[nodiscard]] std::string get_concise_timer_summary() const;
    [[nodiscard]] std::vector<FFATimerStatsPacked> get_packed_data() const;

private:
    FFATimerStats m_accumulated_timers;
    float m_accumulated_flops{0.0F};
};

struct PruneStats {
    SizeType level{};
    SizeType seg_idx{};
    float threshold{};
    float score_min            = 0.0;
    float score_max            = 0.0;
    SizeType n_branches        = 1;
    SizeType n_leaves          = 1;
    SizeType n_leaves_resolved = 1;
    SizeType n_leaves_phy      = 1;
    SizeType n_leaves_surv     = 1;
    // RFI-control diagnostics (all zero when the mechanisms are disabled)
    SizeType n_leaves_masked = 0; ///< Rejected by the pulsar mask
    SizeType n_leaves_vetoed = 0; ///< Rejected by the stage-consistency veto
    SizeType n_harvested     = 0; ///< Removed from the tree by early harvest
    /// Batches that overflowed the world tree; each trimmed the stage
    SizeType n_overloads = 0;

    [[nodiscard]] double lb_leaves() const noexcept;
    [[nodiscard]] double lb_leaves_phys() const noexcept;
    [[nodiscard]] double branch_frac() const noexcept;
    [[nodiscard]] double phys_frac() const noexcept;
    [[nodiscard]] double surv_frac() const noexcept;
    [[nodiscard]] std::string get_summary() const;
};

/// Leaves a circular-orbit pruning stage propagated, by leaf basis (the
/// `level_stats_circular` table): those its transform moved as resolved
/// orbits (search::LeafBasis); the rest went through the Taylor channel.
/// Without an overload trim they are the stage's survivors.
struct CircularStageCounts {
    SizeType level{};
    SizeType n_leaves_snap{};    ///< Resolved by snap and acceleration
    SizeType n_leaves_crackle{}; ///< Resolved by crackle and jerk (the hole)
};

struct PruneTimerStatsPacked {
    float branch{};
    float validate{};
    float resolve{};
    float shift_add{};
    float score{};
    float transform{};
    float batch_add{};
    float rfi{};
};

class PruneTimerStats {
public:
    PruneTimerStats();
    [[nodiscard]] float& operator[](const std::string& key);
    [[nodiscard]] const float& operator[](const std::string& key) const;
    [[nodiscard]] const float& at(const std::string& key) const;
    [[nodiscard]] float& at(const std::string& key);
    [[nodiscard]] bool contains(const std::string& key) const;
    [[nodiscard]] auto begin() const;
    [[nodiscard]] auto end() const;
    [[nodiscard]] auto begin();
    [[nodiscard]] auto end();
    [[nodiscard]] float total() const;
    void reset();
    // Accumulation operator
    PruneTimerStats& operator+=(const PruneTimerStats& other);

private:
    static constexpr std::array kTimerNames = {
        "branch",    "validate",  "resolve",   "shift_add", "score",
        "threshold", "transform", "batch_add", "rfi",
    };

    std::map<std::string, float> m_timers;
};

// Iteration stats for pruning
struct PruneIterationStats {
    SizeType n_leaves          = 0;
    SizeType n_leaves_resolved = 0;
    SizeType n_leaves_phy      = 0;
    SizeType n_leaves_masked   = 0;
    SizeType n_leaves_vetoed   = 0;
    SizeType n_harvested       = 0;
    float score_min            = std::numeric_limits<float>::max();
    float score_max            = std::numeric_limits<float>::lowest();
    PruneTimerStats batch_timers;

    void norm_scores(SizeType n_leaves_surv) {
        if (n_leaves_surv == 0) {
            if (score_min == std::numeric_limits<float>::max()) {
                score_min = 0.0F;
            }
            if (score_max == std::numeric_limits<float>::lowest()) {
                score_max = 0.0F;
            }
        }
    }
};

class PruneStatsCollection {
public:
    PruneStatsCollection() = default;

    void update_stats(const PruneStats& stats, const PruneTimerStats& timers);
    void update_stats(const PruneStats& stats);
    /// Record a circular-orbit stage's survivors by basis.
    void update_circular(const CircularStageCounts& counts);
    [[nodiscard]] const std::vector<CircularStageCounts>&
    get_circular_counts() const noexcept {
        return m_circular_list;
    }
    /// Record per-level truth-leaf tracking for an injected pulse.
    void update_injection_trace(const algorithms::InjectionLevelTrace& trace);
    [[nodiscard]] const std::vector<algorithms::InjectionLevelTrace>&
    get_injection_trace() const noexcept {
        return m_injection_trace;
    }
    /**
     * @brief Add the stats of another seed slice of the same run.
     *
     * @details Rows are matched by level (a slice whose tree emptied early
     * has fewer). Counts and timers add up. The score range is the range of
     * the rows that scored leaves (`n_leaves_phy > 0`), so a slice level
     * that scored nothing does not contribute its zeros. The level-0 row
     * keeps `n_leaves_resolved` (seeding resolves nothing), and so does
     * every row unless @p sum_resolved (the CUDA engine does not count
     * resolved leaves: the field keeps its default). Merging the slices of a
     * run, in any order, gives the stats a single prune of all its seeds
     * would have, as long as the slices are exact (see SeedSlice).
     */
    void merge_slice(const PruneStatsCollection& other,
                     bool sum_resolved = true);
    // Direct access to accumulated timers
    [[nodiscard]] const PruneTimerStats& get_timers() const {
        return m_accumulated_timers;
    }
    [[nodiscard]] SizeType get_nstages() const;
    [[nodiscard]] std::optional<PruneStats> get_stats(SizeType level) const;
    [[nodiscard]] std::string get_all_summaries() const;
    [[nodiscard]] std::string get_stats_summary() const;
    [[nodiscard]] std::string get_stats_summary_cuda(float duration) const;
    [[nodiscard]] std::string get_timer_summary() const;
    [[nodiscard]] std::string get_concise_timer_summary() const;
    [[nodiscard]] std::pair<std::vector<PruneStats>,
                            std::vector<PruneTimerStatsPacked>>
    get_packed_data() const;

private:
    std::vector<PruneStats> m_stats_list;
    std::vector<CircularStageCounts> m_circular_list;
    std::vector<algorithms::InjectionLevelTrace> m_injection_trace;
    PruneTimerStats m_accumulated_timers;
};

/**
 * @brief Growable store of candidates harvested early from the EP tree.
 *
 * @details Each record holds the leaf parameters (already converted to
 * physical units at the leaf's reference time), the score, the pruning level
 * and segment index at which it was harvested, the reference time, and
 * optionally the folded profile. Storage grows with the number of harvests
 * unless reserve() is called: the EP pruning reserves the configured cap on
 * the first harvest of a run, so its footprint is bounded and known to the
 * planner (see ep_harvest_bytes).
 */
template <SupportedFoldType FoldType> class HarvestBuffer {
public:
    HarvestBuffer() = default;
    HarvestBuffer(SizeType leaves_stride,
                  SizeType folds_stride,
                  bool store_folds);

    [[nodiscard]] SizeType size() const noexcept { return m_size; }
    [[nodiscard]] bool empty() const noexcept { return m_size == 0; }
    [[nodiscard]] SizeType get_leaves_stride() const noexcept {
        return m_leaves_stride;
    }
    [[nodiscard]] SizeType get_folds_stride() const noexcept {
        return m_folds_stride;
    }
    [[nodiscard]] bool stores_folds() const noexcept { return m_store_folds; }

    void clear() noexcept;

    /// Reserves storage for @p n records (no reallocation up to @p n).
    void reserve(SizeType n);

    /// Bytes currently allocated by the record storage (capacity-based).
    [[nodiscard]] SizeType get_memory_bytes() const noexcept;

    /**
     * @brief Append one record.
     * @param leaf Leaf parameters (leaves_stride doubles).
     * @param fold Folded profile (folds_stride elements); ignored unless
     * folds are stored.
     */
    void push(std::span<const double> leaf,
              std::span<const FoldType> fold,
              float score,
              SizeType level,
              SizeType seg_idx,
              double t_ref);

    [[nodiscard]] std::span<const double> get_leaves() const noexcept {
        return m_leaves;
    }
    [[nodiscard]] std::span<const FoldType> get_folds() const noexcept {
        return m_folds;
    }
    [[nodiscard]] std::span<const float> get_scores() const noexcept {
        return m_scores;
    }
    [[nodiscard]] std::span<const SizeType> get_levels() const noexcept {
        return m_levels;
    }
    [[nodiscard]] std::span<const SizeType> get_seg_idx() const noexcept {
        return m_seg_idx;
    }
    [[nodiscard]] std::span<const double> get_t_ref() const noexcept {
        return m_t_ref;
    }

private:
    SizeType m_leaves_stride{};
    SizeType m_folds_stride{};
    bool m_store_folds{false};
    SizeType m_size{};
    std::vector<double> m_leaves;
    std::vector<FoldType> m_folds;
    std::vector<float> m_scores;
    std::vector<SizeType> m_levels;
    std::vector<SizeType> m_seg_idx;
    std::vector<double> m_t_ref;
};

using HarvestBufferFloat   = HarvestBuffer<float>;
using HarvestBufferComplex = HarvestBuffer<ComplexType>;

/// Metadata written once at the start of an FFA frequency-sweep result file.
struct FFAResultMetadata {
    FFAResultMetadata() = default;
    explicit FFAResultMetadata(const search::FFASearchConfig& cfg,
                               std::string_view config_toml = {},
                               std::string_view backend     = {});

    std::vector<std::string> param_names;
    std::string config_toml;
    std::string backend; ///< Not written when empty.
    double tsamp{};
    SizeType nsamps{};
    double tobs{};
    double f_min{};
    double f_max{};
    double snr_min{};
    double ducy_max{};
    double wtsp{};
    SizeType nbins_min{};
    SizeType nbins_max{};
    double region_growth_factor{};
    double eta{};
    /// Tolerance ratios below the top FFA level (empty = uniform eta).
    std::vector<double> eta_schedule;
    bool use_fourier{};
    std::optional<SizeType> bseg_brute;
    std::optional<SizeType> bseg_ffa;
};

class FFAResultWriter {
public:
    enum class Mode : std::uint8_t { kWrite, kAppend };
    /**
     * @brief Construct a new FFAResultWriter object.
     *
     * @param filename Path to the HDF5 output file.
     * @param mode     kWrite will truncate the file if it exists.
     * kAppend will open an existing file.
     */
    explicit FFAResultWriter(std::filesystem::path filename,
                             Mode mode = Mode::kWrite);
    ~FFAResultWriter();
    // Disable copy/move constructors and operators
    FFAResultWriter(const FFAResultWriter&)            = delete;
    FFAResultWriter& operator=(const FFAResultWriter&) = delete;
    FFAResultWriter(FFAResultWriter&&)                 = delete;
    FFAResultWriter& operator=(FFAResultWriter&&)      = delete;

    void write_metadata(const FFAResultMetadata& metadata);
    void write_regions(std::span<const FFASearchConfig> configs);

    void write_results(std::span<const double> param_sets,
                       std::span<const float> scores,
                       std::span<const std::uint32_t> widths_bins,
                       std::span<const std::uint32_t> nbins,
                       SizeType n_param_sets,
                       SizeType n_params,
                       std::span<const std::uint64_t> detection_ids = {});
    void write_ffa_stats(const FFAStatsCollection& ffa_stats,
                         float total_runtime);
    /// Commit the temporary file and atomically rename to the final path.
    void finalize();

private:
    std::filesystem::path m_final_path;
    Mode m_mode;
    std::string m_group_path;
    std::filesystem::path m_open_path;
    inline static std::mutex m_hdf5_mutex;
    bool m_datasets_initialized{false};
    bool m_metadata_written{false};
    bool m_finalized{false};
    SizeType m_n_params{0};

    std::optional<HighFive::File> m_file;
    [[nodiscard]] HighFive::File& h5_file();
    [[nodiscard]] const HighFive::File& h5_file() const;
    HighFive::File open_file() const;
    void ensure_datasets(SizeType n_params);
};

/**
 * @brief Writes an RFI-control configuration into @p rfi (an empty
 * `rfi_config` group): pulsar_mask, harvest_scheme and the settings as
 * attributes.
 */
void write_rfi_config(HighFive::Group& rfi,
                      const algorithms::PruneRFIConfig& rfi_config);

class PruneResultWriter {
public:
    enum class Mode : std::uint8_t { kWrite, kAppend };

    explicit PruneResultWriter(std::filesystem::path filename,
                               Mode mode              = Mode::kWrite,
                               std::string group_path = "");
    ~PruneResultWriter()                                   = default;
    PruneResultWriter(const PruneResultWriter&)            = delete;
    PruneResultWriter& operator=(const PruneResultWriter&) = delete;
    PruneResultWriter(PruneResultWriter&&)                 = delete;
    PruneResultWriter& operator=(PruneResultWriter&&)      = delete;

    void write_metadata(const std::vector<std::string>& param_names,
                        SizeType nsegments,
                        SizeType max_sugg,
                        std::span<const float> threshold_scheme,
                        const algorithms::PruneRFIConfig& rfi_config = {});

    void write_runtime(float runtime);

    /**
     * @brief Write the harvested candidates of a run under
     * `runs/<run_name>/harvest`.
     *
     * @details Must be called after write_run_results() for the same run.
     * Datasets: param_sets (n, n_params + 2, 2), scores, levels, seg_idx,
     * t_ref, and folds (n, 2, nbins) when the buffer stores folds. The
     * attribute `n_harvested_total` records all harvests including those
     * beyond the recording cap.
     */
    template <SupportedFoldType FoldType>
    void write_run_harvest(std::string_view run_name,
                           const HarvestBuffer<FoldType>& harvest,
                           SizeType n_params,
                           SizeType n_harvested_total);

    void
    write_run_results(std::string_view run_name,
                      std::span<const SizeType> snail_scheme,
                      memory::CircularView<double> leaves_view,
                      memory::CircularView<float> scores_view,
                      memory::CircularView<float> scores_ep_view,
                      double total_pruning_gflops,
                      SizeType n_leaves,
                      SizeType n_params,
                      const PruneStatsCollection& pstats,
                      std::span<const std::uint32_t> widths      = {},
                      const detail::LeafReductionSpec* reduction = nullptr);

    /// write_run_results() of a run whose final leaves are in @p scratch
    /// (seed slices): the same datasets, read from disk in bounded batches.
    void
    write_run_results(std::string_view run_name,
                      std::span<const SizeType> snail_scheme,
                      detail::SliceScratch& scratch,
                      double total_pruning_gflops,
                      SizeType n_params,
                      const PruneStatsCollection& pstats,
                      const detail::LeafReductionSpec* reduction = nullptr);

private:
    /// The row datasets of a run, created before its rows are written.
    struct RunDatasets {
        HighFive::DataSet param_sets;
        HighFive::DataSet scores;
        HighFive::DataSet scores_ep;
        std::optional<HighFive::DataSet> width;
    };
    /// Creates the run group with its datasets and attributes; @p write_rows
    /// fills the row datasets.
    void
    write_run_group(std::string_view run_name,
                    std::span<const SizeType> snail_scheme,
                    double total_pruning_gflops,
                    SizeType n_leaves,
                    SizeType n_params,
                    const PruneStatsCollection& pstats,
                    bool write_widths,
                    const detail::RunLeafReduction* reduced,
                    const detail::LeafReductionSpec* reduction,
                    const std::function<void(const RunDatasets&)>& write_rows);

    std::filesystem::path m_filepath;
    Mode m_mode;
    std::string m_group_path;
    inline static std::mutex m_hdf5_mutex;
    // One run is reduced at a time: a reduction may use the whole candidate
    // memory_gb, which the CPU search budget sets aside once, not once per
    // worker. Its result depends on that budget (the cell cap halves when
    // over it), so the workers take turns rather than share it.
    inline static std::mutex m_reduce_mutex;

    HighFive::File open_file() const;
    HighFive::Group open_runs_group(HighFive::File& file) const;
};

/**
 * @brief Merges temporary HDF5 and log files into final result files.
 *
 * This function merges temporary HDF5 files created during the multiprocessing
 * of pruning results into a final result file. It also merges log files into a
 * single log file. The temporary files are deleted after merging. Merging order
 * is based on ref_seg.
 */
void merge_prune_result_files(const std::filesystem::path& results_dir,
                              const std::filesystem::path& log_file,
                              const std::filesystem::path& result_file);

/**
 * @brief Thread-safe timing statistics collector for parallel code.
 *
 * Designed for OpenMP parallel regions. Each thread maintains its own
 * timing data, which is then reduced/aggregated after the parallel region.
 *
 */
class TimerStats {
public:
    using TimerMap = std::map<std::string, float>;

    TimerStats() = default;
    explicit TimerStats(SizeType num_threads);
    // Returns thread-local timer map.
    [[nodiscard]] TimerMap& get_thread_local();
    // Aggregates timing data across all threads.
    [[nodiscard]] TimerMap aggregate() const;
    // Resets all timing data.
    void reset();
    // Merges timing data from another TimerStats instance.
    void merge(const TimerStats& other);
    [[nodiscard]] std::string summary(float total_time = 0.0F) const;

private:
    static constexpr std::array kTimerNames = {"random", "add_score"};
    std::vector<TimerMap> m_thread_timers;
};

} // namespace loki::search
