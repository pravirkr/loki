#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

#include "loki/search/candidates.hpp"

namespace loki::search::detail {

[[nodiscard]] bool candidate_brighter(const Candidate& a, const Candidate& b);

/// Keeps the CandidateOptions::max_per_cell brightest trials of each
/// frequency cell of each source region (an EP run or an FFA region), so that
/// a bright source in one run cannot displace its detections in another.
/// Cells are cell_bins Fourier bins or cell_log_width in ln(frequency) wide.
/// Trials arrive in any order; candidate_brighter is a total order, so the
/// kept set does not depend on it. The kept trials are charged against
/// CandidateOptions::memory_gb until take() moves them out: when they would
/// exceed it, every cell's keep is halved (max_per_cell_used()), which keeps
/// the kept set independent of the arrival order.
class CellCap {
public:
    /// A kept trial is held by its cell, whose growth may double it, and once
    /// more by take(); a cell adds its hash node and buckets.
    static constexpr std::size_t kBytesPerTrial = 3 * sizeof(Candidate);
    static constexpr std::size_t kBytesPerCell =
        sizeof(std::vector<Candidate>) + 128;
    CellCap(const CandidateOptions& options,
            double tobs,
            std::size_t reserved_bytes = 0);
    void add(const Candidate& candidate);
    /// add() drops a trial at @p f0 below this S/N: that of the weakest trial
    /// of a full cell, else the lowest float.
    [[nodiscard]] float floor_snr(std::uint32_t region, double f0) const;
    /// Moves the kept trials out, in no particular order.
    [[nodiscard]] std::vector<Candidate> take();
    [[nodiscard]] std::uint64_t dropped() const noexcept { return m_dropped; }
    /// Trials held since the last take().
    [[nodiscard]] std::uint64_t kept() const noexcept { return m_kept; }
    /// Trials each cell keeps since the last take(): max_per_cell, or less
    /// when the memory budget forced it lower.
    [[nodiscard]] std::uint64_t max_per_cell_used() const noexcept {
        return m_cap;
    }
    /// Highest S/N dropped since the last take(); zero when none was.
    [[nodiscard]] float max_dropped_snr() const noexcept {
        return m_max_dropped_snr;
    }

private:
    struct Key {
        std::uint32_t region;
        std::int64_t cell;
        bool operator==(const Key&) const = default;
    };
    struct KeyHash {
        std::size_t operator()(const Key& k) const noexcept {
            return std::hash<std::uint64_t>{}(
                (static_cast<std::uint64_t>(k.cell) * 0x9E3779B97F4A7C15ULL) ^
                k.region);
        }
    };
    [[nodiscard]] Key key_of(std::uint32_t region, double f0) const;
    void add_to_full(std::vector<Candidate>& kept, const Candidate& c);
    std::uint64_t m_max;
    std::uint64_t m_cap; ///< Current per-cell keep, at most m_max.
    bool m_log;
    double m_scale{};
    double m_memory_gb{};
    double m_total_memory_gb{};
    std::size_t m_reserved_bytes{0};
    // Each cell is a heap whose front is its weakest kept trial.
    std::unordered_map<Key, std::vector<Candidate>, KeyHash> m_cells;
    std::uint64_t m_kept{};
    std::uint64_t m_dropped{};
    float m_max_dropped_snr{};
};

/// Second stage of the per-run reduction, after CellCap: within each source
/// region, in decreasing S/N, a trial is absorbed by a stronger kept trial
/// that explains it, and only unexplained trials are kept. A stronger trial
/// explains a weaker one, of S/N at most dominance_kappa times its own, when
/// their phase tracks stay within the suppression radius of each other, or
/// when the weaker S/N is at most dominance_kappa times what the stronger
/// trial's pulse would give along the weaker track (a boxcar model of its
/// phase difference). Only kept trials within two cell widths in frequency
/// are compared.
class DominanceReducer {
public:
    DominanceReducer(double tobs, const CandidateOptions& options);
    /// Keeps the trials that no stronger trial of their region explains, in
    /// region and then detection order; returns how many it absorbed.
    std::uint64_t reduce(std::vector<Candidate>& trials) const;

private:
    double m_tobs;
    CandidateOptions m_options;
    bool m_bins;
    double m_reach{}; ///< Hz with cell_bins, else a fraction of frequency.
};

/// The trial of an FFA detection with native parameters @p params in Loki
/// order [..., accel, freq]. Its identity is (region << 32) | score index.
[[nodiscard]] Candidate ffa_candidate(std::span<const double> params,
                                      std::uint64_t id,
                                      float snr,
                                      std::uint32_t width,
                                      std::uint32_t nbins);

/// The trial of an EP final leaf: @p leaf is its spool row of
/// (nparams + 2) x 2 doubles (value, error), parameters in Loki order
/// [..., accel, freq]. Its identity is (run << 32) | index.
[[nodiscard]] Candidate ep_leaf_candidate(std::span<const double> leaf,
                                          std::size_t nparams,
                                          float score,
                                          std::uint32_t width,
                                          std::uint32_t nbins,
                                          std::uint32_t run,
                                          std::uint32_t index);

/// The per-run reduction an EP search applies before writing a run.
struct LeafReductionSpec {
    CandidateOptions options; ///< max_per_cell must be nonzero.
    double snr_min{};
    double tobs{};
    std::uint32_t nbins{}; ///< Fold bins of the run's chunk.
};

/// What the per-run reduction did to one EP run.
struct RunLeafReduction {
    std::uint64_t final_leaves{};  ///< Leaves of the run.
    std::uint64_t above_snr_min{}; ///< Of those, trials at or above snr_min.
    std::uint64_t cell_dropped{};
    std::uint64_t dominated{};
    float max_cell_dropped_snr{};
    std::uint64_t max_per_cell_used{};   ///< Below max_per_cell: memory bound.
    std::vector<std::uint32_t> retained; ///< Leaf indices kept, ascending.
};

/// The per-run reduction fed one leaf at a time, in any order: add() every
/// final leaf of the run with its index, then finish(). The result does not
/// depend on the order (CellCap keeps the same trials in any arrival order).
class RunLeafReducer {
public:
    RunLeafReducer(const LeafReductionSpec& spec, std::size_t nparams);
    void add(std::size_t index,
             std::span<const double> leaf,
             float score,
             std::uint32_t width);
    /// The reduction of the @p n_leaves leaves added.
    [[nodiscard]] RunLeafReduction finish(std::size_t n_leaves);

private:
    const LeafReductionSpec* m_spec;
    std::size_t m_nparams;
    CellCap m_cap;
    std::uint64_t m_above{};
    std::uint64_t m_added{};
};

/// Applies CellCap and, with dominance_kappa, DominanceReducer to the final
/// leaves of one run, exactly as candidate publication does for one run.
/// @p leaf(i) and @p score(i) give leaf i; @p widths has one per leaf.
[[nodiscard]] RunLeafReduction reduce_run_leaves(
    const LeafReductionSpec& spec,
    std::size_t n_leaves,
    std::size_t nparams,
    const std::function<std::span<const double>(std::size_t)>& leaf,
    const std::function<float(std::size_t)>& score,
    std::span<const std::uint32_t> widths);

/// Receives globally S/N-sorted trials. append() returns a provisional
/// identity; cluster_id() resolves it after finish(), which links the tracks.
/// The host index is charged conservatively against
/// CandidateOptions::memory_gb.
class CandidateClusterer {
public:
    CandidateClusterer(double tobs,
                       const CandidateOptions& options,
                       std::size_t reserved_bytes = 0);
    /// Total detections about to be appended (0 if unknown); used to estimate
    /// the worst-case memory_gb in budget errors.
    void set_expected_detections(std::size_t count) noexcept {
        m_expected_detections = count;
    }
    /// The memory_gb that grouping needs if none of @p detections share a
    /// track or a cluster.
    [[nodiscard]] double
    worst_case_memory_gb(std::size_t detections) const noexcept;
    std::uint64_t append(const Candidate& candidate);
    void finish();
    [[nodiscard]] std::uint64_t cluster_id(std::uint64_t provisional) const;
    std::vector<CandidateCluster> clusters;

private:
    static constexpr auto kNoCluster =
        std::numeric_limits<std::uint64_t>::max();
    struct Node {
        Candidate representative;
        double duty{}; // Widest recorded trial: preserves every possible edge.
        std::uint64_t member_count{1};
        std::uint64_t cluster{kNoCluster};
    };
    // The node and cluster vectors while they grow (old plus doubled new) and
    // the tree nodes of the track, cell and harmonic indexes.
    static constexpr std::size_t kBytesPerNode =
        3 * sizeof(Node) + 3 * sizeof(CandidateCluster) + 384;
    // Includes old + new vector allocations during growth, map nodes, and
    // harmonic/serialization scratch. The remaining half is reserved for I/O.
    static constexpr std::size_t kBytesPerCluster =
        8 * sizeof(CandidateCluster) + 256;
    std::uint64_t append_transitive(const Candidate& candidate);
    /// Links the tracks: the connected components of the graph of all of them.
    void finish_transitive();
    /// Sets each cluster's harmonic parent (CandidateOptions::flag_harmonics).
    void flag_harmonic_families();
    [[nodiscard]] double needed_memory_gb(double required_bytes) const noexcept;
    double m_tobs;
    CandidateOptions m_options;
    double m_memory_gb;
    std::size_t m_reserved_bytes{0};
    std::size_t m_expected_detections{0};
    std::size_t m_appended{0};
    /// Anchored: representatives by the phase their track advances.
    std::multimap<double, std::uint64_t> m_index;
    /// Tracks by derivatives and orbital period, 0 for a polynomial.
    std::map<std::pair<std::array<double, 6>, float>, std::uint64_t> m_tracks;
    std::vector<Node> m_nodes;
};

} // namespace loki::search::detail
