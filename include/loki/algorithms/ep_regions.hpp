#pragma once

#include <filesystem>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

#include "loki/algorithms/prune_rfi.hpp"
#include "loki/common/backend.hpp"
#include "loki/common/types.hpp"
#include "loki/search/configs.hpp"

namespace loki::algorithms {

/**
 * @brief Configuration and threshold scheme for a single EP chunk.
 */
struct EPChunkConfig {
    search::PulsarSearchConfig cfg;
    /// Thresholds of this chunk: its region's design.
    std::vector<float> threshold_scheme;
    std::vector<float> branching_pattern;
    SizeType max_sugg{1U << 18U};
    /// Branching capacity of this chunk's own plan (not the region's).
    SizeType branch_max{32U};
    /// Parent batch planned for this chunk; zero uses the backend default.
    SizeType batch_size{0};
    /// Forecast survivors and simultaneous old/new ring occupancy.
    SizeType predicted_peak{0};
    SizeType predicted_live{0};
    double nominal_f_start{0.0};
    double nominal_f_end{0.0};
    double actual_f_start{0.0};
    double actual_f_end{0.0};
    double peak_complexity{1.0};
    /// Pd of the threshold scheme at the chunk's nbins, measured on a fresh
    /// signal sample, and its binomial standard error.
    double pd{0.0};
    double pd_se{0.0};
    /// Memory of this chunk alone: its own per-worker buffers and FFA
    /// buffers plus the inputs. Not the sweep peak (see EPRegionStats).
    double chunk_memory_gb{0.0};
    SizeType nsegments{0};
    SizeType ncoords{0};
    SizeType buffer_size{0};
    SizeType coord_size{0};
    SizeType fold_size{0};
    /// Transient scratch of this chunk's FFA, live while the EP workspace is
    /// (bytes): the brute-fold tables on CUDA, the Fourier phase-step table
    /// on the CPU. Shared across chunks as the maximum.
    SizeType ffa_transient_bytes{0};
    /// Seed slices: each run prunes its seeds in sequential slices of
    /// frequency cells `[seed_slice_edges[s], seed_slice_edges[s + 1])` (every
    /// acceleration) over the same FFA output, so the tree holds one slice at
    /// a time. Empty: one slice, every seed at once. max_sugg,
    /// predicted_peak and predicted_live are then those of the largest slice.
    std::vector<SizeType> seed_slice_edges{};
    /// Forecast final leaves of a run that a CPU worker holds between its
    /// slices (zero with one slice).
    SizeType held_final_leaves{0};
};

/**
 * @brief Statistics for a single planned EP chunk.
 */
struct EPChunkStats {
    SizeType chunk_id{0};
    double nominal_f_start{0.0};
    double nominal_f_end{0.0};
    double actual_f_start{0.0};
    double actual_f_end{0.0};
    double nominal_width{0.0};
    double actual_width{0.0};
    SizeType nbins{0};
    double eta{0.0};
    SizeType ncoords{0};
    SizeType max_sugg{0};
    SizeType branch_max{0};
    SizeType batch_size{0};
    SizeType predicted_peak{0};
    SizeType predicted_live{0};
    double peak_complexity{0.0};
    double pd{0.0};
    double pd_se{0.0};
    /// Memory of this chunk alone (EPChunkConfig::chunk_memory_gb).
    double memory_gb{0.0};
    double overlap_fraction{0.0};
    /// Seed slices of each run (1: every seed at once).
    SizeType n_seed_slices{1};
    /// Forecast total leaves evaluated across all stages of one run.
    double forecast_leaves{0.0};
    /// Planner's per-run search-time estimate for this chunk (seconds, unscaled
    /// CUDA cost model).
    double estimated_search_s{0.0};
};

/**
 * @brief Aggregate statistics for EP regions planned across a frequency sweep.
 */
class EPRegionStats {
public:
    EPRegionStats() = default;
    EPRegionStats(SizeType max_sugg,
                  SizeType max_ncoords,
                  SizeType max_branch_max,
                  float max_memory_gb,
                  std::vector<EPChunkStats> chunk_stats)
        : m_max_sugg(max_sugg),
          m_max_ncoords(max_ncoords),
          m_max_branch_max(max_branch_max),
          m_max_memory_gb(max_memory_gb),
          m_chunk_stats(std::move(chunk_stats)) {}

    EPRegionStats(SizeType max_sugg,
                  SizeType max_ncoords,
                  SizeType max_branch_max,
                  float max_memory_gb,
                  SizeType max_buffer_size,
                  SizeType max_coord_size,
                  SizeType max_fold_size,
                  std::vector<EPChunkStats> chunk_stats)
        : m_max_sugg(max_sugg),
          m_max_ncoords(max_ncoords),
          m_max_branch_max(max_branch_max),
          m_max_memory_gb(max_memory_gb),
          m_max_buffer_size(max_buffer_size),
          m_max_coord_size(max_coord_size),
          m_max_fold_size(max_fold_size),
          m_chunk_stats(std::move(chunk_stats)) {}

    [[nodiscard]] SizeType get_max_sugg() const noexcept { return m_max_sugg; }
    [[nodiscard]] SizeType get_max_ncoords() const noexcept {
        return m_max_ncoords;
    }
    [[nodiscard]] SizeType get_max_branch_max() const noexcept {
        return m_max_branch_max;
    }
    /// Peak memory of the sweep: the largest per-worker buffer set of any
    /// run of equal-nbins chunks plus the shared FFA buffers and the inputs.
    /// Excludes the unmodelled reserve (see docs/memory.md).
    [[nodiscard]] float get_max_memory_gb() const noexcept {
        return m_max_memory_gb;
    }
    /// Memory the plan was fitted to, before the unmodelled reserve: the
    /// config's max_process_memory_gb on the CPU, and on CUDA the smaller of
    /// that and the free device memory less a fixed device reserve.
    [[nodiscard]] double get_memory_limit_gb() const noexcept {
        return m_memory_limit_gb;
    }
    void set_memory_limit_gb(double limit_gb) noexcept {
        m_memory_limit_gb = limit_gb;
    }
    [[nodiscard]] SizeType get_max_buffer_size() const noexcept {
        return m_max_buffer_size;
    }
    [[nodiscard]] SizeType get_max_coord_size() const noexcept {
        return m_max_coord_size;
    }
    [[nodiscard]] SizeType get_max_fold_size() const noexcept {
        return m_max_fold_size;
    }
    [[nodiscard]] SizeType get_nchunks() const noexcept {
        return m_chunk_stats.size();
    }
    [[nodiscard]] const std::vector<EPChunkStats>&
    get_chunk_stats() const noexcept {
        return m_chunk_stats;
    }
    /// Sum of per-chunk forecast leaves across one run.
    [[nodiscard]] double get_total_forecast_leaves() const noexcept {
        double total = 0.0;
        for (const auto& c : m_chunk_stats) {
            total += c.forecast_leaves;
        }
        return total;
    }
    /// Sum of per-chunk planner search-time estimates for one run (seconds).
    [[nodiscard]] double get_estimated_search_s() const noexcept {
        double total = 0.0;
        for (const auto& c : m_chunk_stats) {
            total += c.estimated_search_s;
        }
        return total;
    }

private:
    SizeType m_max_sugg{0};
    SizeType m_max_ncoords{0};
    SizeType m_max_branch_max{0};
    float m_max_memory_gb{0.0F};
    double m_memory_limit_gb{0.0};
    SizeType m_max_buffer_size{0};
    SizeType m_max_coord_size{0};
    SizeType m_max_fold_size{0};
    std::vector<EPChunkStats> m_chunk_stats;
};

/**
 * @brief Workers an EPFreqSweep prunes with: min(nthreads, runs), where runs
 * is n_runs, the number of ref_segs, or nthreads when neither is given.
 *
 * Pass the same value as the n_workers of EPRegionPlanner when a plan is made
 * outside the sweep (plan-only), so that the plan cache matches the sweep.
 */
[[nodiscard]] SizeType
ep_sweep_n_workers(int nthreads,
                   std::optional<SizeType> n_runs,
                   const std::optional<std::vector<SizeType>>& ref_segs);

/**
 * @brief Host memory the final leaves of a CUDA EP sweep take.
 *
 * The device holds the search; the host holds the final leaves of the runs
 * in flight. This is the host memory beyond the CUDA context and the input
 * series.
 */
struct EPCudaHostMemory {
    /// Host bytes of one final leaf: its parameters, two scores and a width.
    SizeType leaf_bytes{0};
    /// Final leaves a run pruned in seed slices holds on the host; past them
    /// it moves its final leaves to a scratch on disk.
    SizeType spill_leaves{0};
    /// Runs whose final leaves are on the host at once: the one the engine
    /// fills, the one the writer writes and one waiting for it.
    SizeType runs_in_flight{0};

    /// Bytes of the final leaves of the runs in flight, each at most
    /// spill_leaves, doubled for the growth of the vectors that collect
    /// them (as the CPU model counts held leaves). A run of one slice holds
    /// all of its tree's final leaves, up to the chunk's max_sugg, which
    /// this does not bound.
    [[nodiscard]] SizeType sweep_bytes() const noexcept {
        constexpr SizeType kGrowth = 2;
        return kGrowth * runs_in_flight * spill_leaves * leaf_bytes;
    }
};

/// The EPCudaHostMemory of a search with @p nparams parameters.
[[nodiscard]] EPCudaHostMemory ep_cuda_host_memory(SizeType nparams);

/**
 * @brief A planner for EP (Extreme Pruning) regions across a frequency sweep.
 *
 * Subdivides a frequency search range into memory-bounded chunks.
 * generate_ffa_regions() gives the regions (nbins, eta), which are never
 * merged. Each region's thresholds are designed once with
 * DynamicThresholdScheme over its whole band, and every chunk of the region
 * runs them. The region is split from its top frequency down. A candidate
 * chunk's noise population is the design's on the chunk's own branching pattern
 * (exact: a schedule's pass rates do not depend on the branching); the world
 * tree (max_sugg) is sized from it with a margin for its Monte Carlo error, and
 * the chunk is accepted only if the exact memory of the sweep with it fits. The
 * chunk's Pd is the design's.
 *
 * Memory model (mirrors EPFreqSweep, see docs/memory.md): per-worker buffers
 * (EP workspace and, when harvesting is enabled, the harvest store) are sized
 * from the maxima of each contiguous run of chunks with the same nbins, while
 * the FFA workspace, the fold buffer and the input series are held for the
 * whole sweep. The peak must stay within
 * max_process_memory_gb minus a fixed reserve for unmodelled memory. If the
 * shared size grows after an earlier run was planned, the plan is recomputed
 * with the shared size fixed (searching a smaller fixed size if needed), so
 * every run fits next to the final shared buffers.
 *
 * Supports saving and loading planned chunk configurations to/from HDF5 cache
 * files with strict validation of all search parameters.
 *
 * Frequency-only EP is unsupported. EP bin counts cannot exceed 1024.
 * @param min_pd Target detection probability of every region's thresholds, in
 * (0, 1]; 1 cannot be met, so the design then aims just below it and warns. A
 * design whose Pd, counted on fresh samples, is below 0.9 min_pd is kept with
 * a warning. Throws std::runtime_error if a region has no schedule.
 * @param rfi_config RFI configuration of the sweep: when harvesting is
 * enabled, each worker's harvest store is budgeted at max_harvests records.
 * @param n_workers Workers pruning at the same time (EPFreqSweep uses
 * min(nthreads, number of runs)); clamped to [1, nthreads]. Defaults to
 * nthreads. Ignored on CUDA, where one worker prunes the runs in turn.
 * @param exec Backend of the sweep the plan is for. On CUDA the threshold
 * schemes are designed with the CUDA DynamicThresholdScheme and memory means
 * device memory only: max_process_memory_gb is capped by the free device
 * memory less a fixed reserve, and host memory is never checked. On CUDA,
 * @p rfi_config pulsar masking and harvesting are budgeted in device memory,
 * while impulsive_veto is rejected (CPU-only). A plan cache written on
 * one backend is accepted on the other: its threshold scheme is statistically
 * equivalent, and load_cache rechecks its peak with the current backend.
 * @tparam FoldType float for time domain, ComplexType for Fourier domain.
 */
template <SupportedFoldType FoldType> class EPRegionPlanner {
public:
    explicit EPRegionPlanner(const search::PulsarSearchConfig& cfg,
                             float min_pd                = 0.1F,
                             std::string_view poly_basis = "taylor",
                             float ref_ducy              = 0.1F,
                             const std::optional<std::filesystem::path>&
                                 plan_cache_file               = std::nullopt,
                             const PruneRFIConfig& rfi_config  = {},
                             std::optional<SizeType> n_workers = std::nullopt,
                             Exec exec                         = {});

    /// Run-aware planning. Existing calls plan conservatively for every run.
    EPRegionPlanner(const search::PulsarSearchConfig& cfg,
                    float min_pd,
                    std::string_view poly_basis,
                    float ref_ducy,
                    const std::optional<std::filesystem::path>& plan_cache_file,
                    const PruneRFIConfig& rfi_config,
                    std::optional<SizeType> n_workers,
                    std::optional<SizeType> n_runs,
                    const std::optional<std::vector<SizeType>>& ref_segs,
                    Exec exec = {});

    ~EPRegionPlanner();
    EPRegionPlanner(EPRegionPlanner&&) noexcept;
    EPRegionPlanner& operator=(EPRegionPlanner&&) noexcept;
    EPRegionPlanner(const EPRegionPlanner&)            = delete;
    EPRegionPlanner& operator=(const EPRegionPlanner&) = delete;

    [[nodiscard]] const std::vector<EPChunkConfig>&
    get_chunk_cfgs() const noexcept;
    [[nodiscard]] SizeType get_nchunks() const noexcept;
    [[nodiscard]] const EPRegionStats& get_stats() const noexcept;

    /// Writes the plan to @p filepath, atomically. Throws, before writing,
    /// if check_ep_plan_cache_owner() does for the same @p replace.
    void save_cache(const std::filesystem::path& filepath,
                    bool replace = false) const;
    void load_cache(const std::filesystem::path& filepath);

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

/// Throws std::invalid_argument if replacing @p filepath with a plan of
/// @p cfg on @p exec would destroy a plan made for other resources: another
/// backend, another `max_process_memory_gb`, or (on the CPU) another thread
/// count. Also if it is no plan cache: another HDF5 file, or a file that is
/// not HDF5. A missing or empty file, a damaged cache and a cache that does not
/// record its resources (written before it did) may be replaced. With
/// @p replace, for a cache nobody asked to keep, a plan made for other
/// resources and a file that is not HDF5 may be too.
void check_ep_plan_cache_owner(const std::filesystem::path& filepath,
                               const search::PulsarSearchConfig& cfg,
                               Exec exec    = {},
                               bool replace = false);

} // namespace loki::algorithms
