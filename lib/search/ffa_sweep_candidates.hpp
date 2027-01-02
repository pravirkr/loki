#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "loki/common/plans.hpp"
#include "loki/common/types.hpp"
#include "loki/search/candidates.hpp"
#include "loki/search/configs.hpp"

#include "lib/detail/error_check.hpp"
#include "lib/detail/math.hpp"
#include "lib/detail/psr_utils.hpp"
#include "lib/detail/utils.hpp"
#include "lib/search/candidate_processing.hpp"
#include "lib/search/cands.hpp"

namespace loki::search {

/**
 * @brief Everything needed to turn a flat score index back into a parameter
 * set, for one FFA chunk.
 *
 * @details Built once per chunk from its own PulsarSearchConfig. Holding the
 * chunk's own scoring widths is essential: the boxcar width set is derived
 * from nbins, which varies between FFA regions, so decoding with the base
 * configuration's widths silently mislabels every chunk with a larger nbins.
 */
struct RegionDecode {
    std::vector<ParamLimit> param_limits; ///< Drift-expanded chunk limits.
    std::vector<SizeType> param_counts;   ///< Grid counts at the last level.
    std::vector<SizeType> param_strides;  ///< Cartesian strides, last level.
    std::vector<SizeType> widths;         ///< This chunk's scoring widths.
    SizeType n_widths{};
    SizeType ncoords{};
    SizeType nbins{};
    SizeType nsegments{};
    /// dt^k / k! for the shift dt from the tree's midpoint to the
    /// observation's; empty without one.
    std::vector<double> epoch_shift;
    double gflops{}; ///< FFA plus scoring cost for this chunk.

    /// @brief Number of raw scores this chunk produces (ncoords * n_widths).
    [[nodiscard]] SizeType get_n_scores() const noexcept {
        return ncoords * n_widths;
    }
};

/**
 * @brief Build the per-chunk decode tables for a planned frequency sweep.
 *
 * @tparam FoldType float or ComplexType (host fold type).
 * @param cfgs The per-chunk search configurations from FFARegionPlanner.
 * @return One RegionDecode per chunk, in planner order.
 */
template <SupportedFoldType FoldType>
std::vector<RegionDecode>
build_region_decode_table(std::span<const search::FFASearchConfig> cfgs) {
    std::vector<RegionDecode> table;
    table.reserve(cfgs.size());
    for (const auto& cfg : cfgs) {
        const plans::FFAPlan<FoldType> plan(cfg);
        const auto limits = cfg.get_param_limits();

        RegionDecode dec;
        dec.param_limits.assign(limits.begin(), limits.end());
        dec.param_counts  = plan.get_param_counts().back();
        dec.param_strides = plan.get_param_cart_strides().back();
        dec.widths        = cfg.get_scoring_widths();
        dec.n_widths      = dec.widths.size();
        dec.ncoords       = plan.get_ncoords().back();
        dec.nbins         = cfg.get_nbins();
        dec.nsegments     = plan.get_nsegments().back();
        if (dec.nsegments == 1 && cfg.get_nparams() >= 2) {
            const double dt =
                0.5 * (cfg.get_tobs() - plan.get_tsegments().back());
            for (SizeType k = 0; dt != 0.0 && k < cfg.get_nparams(); ++k) {
                dec.epoch_shift.push_back(
                    std::pow(dt, k) / static_cast<double>(math::factorial(k)));
            }
        }

        // Scoring cost (data arithmetic only): per bin, a prefix sum and a
        // normalisation, plus one subtract and one max per width.
        const auto score_flops = static_cast<double>(dec.ncoords) *
                                 static_cast<double>(dec.nbins) *
                                 static_cast<double>((2 * dec.n_widths) + 3);
        dec.gflops             = static_cast<double>(plan.get_gflops(
                                     /*return_in_time=*/true)) +
                                 (score_flops * 1e-9);

        error_check::check_less_equal(
            dec.get_n_scores(),
            static_cast<SizeType>(std::numeric_limits<uint32_t>::max()),
            fmt::format("build_region_decode_table: chunk produces {} scores, "
                        "which exceeds the uint32 index range used by the "
                        "candidate buffer",
                        dec.get_n_scores()));
        table.push_back(std::move(dec));
    }
    return table;
}

/**
 * @brief Fixed-capacity, append-only store of surviving FFA candidates.
 *
 * @details The buffer is sized once and never grows, so a pathological chunk
 * (RFI, red noise) cannot drive the process out of memory. Each candidate
 * carries the id of the chunk it came from, which decouples the buffer layout
 * from the chunk iteration order and lets it be drained at any point rather
 * than only on a chunk boundary.
 */
class CandidateBuffer {
public:
    explicit CandidateBuffer(SizeType capacity) : m_capacity(capacity) {
        error_check::check_greater(capacity, SizeType{0},
                                   "CandidateBuffer: capacity must be > 0");
        m_scores.resize(capacity);
        m_local_idx.resize(capacity);
        m_region_id.resize(capacity);
    }

    [[nodiscard]] SizeType get_capacity() const noexcept { return m_capacity; }
    [[nodiscard]] SizeType get_size() const noexcept { return m_size; }
    [[nodiscard]] SizeType get_space() const noexcept {
        return m_capacity - m_size;
    }
    [[nodiscard]] bool is_full() const noexcept { return m_size == m_capacity; }
    void clear() noexcept { m_size = 0; }

    /**
     * @brief Append a single candidate.
     * @note Precondition: !is_full(). Callers must flush first.
     */
    void push(float score, uint32_t local_idx, uint32_t region_id) noexcept {
        m_scores[m_size]    = score;
        m_local_idx[m_size] = local_idx;
        m_region_id[m_size] = region_id;
        ++m_size;
    }

    /**
     * @brief Writable view of the next `n` score slots, for bulk fills.
     * @note Must be paired with commit(n, region_id). Throws if n > space.
     */
    [[nodiscard]] std::span<float> get_scores_tail(SizeType n) {
        check_space(n);
        return std::span(m_scores).subspan(m_size, n);
    }

    /**
     * @brief Writable view of the next `n` local-index slots, for bulk fills.
     * @note Must be paired with commit(n, region_id). Throws if n > space.
     */
    [[nodiscard]] std::span<uint32_t> get_indices_tail(SizeType n) {
        check_space(n);
        return std::span(m_local_idx).subspan(m_size, n);
    }

    /// @brief Publish `n` bulk-filled slots, all belonging to `region_id`.
    void commit(SizeType n, uint32_t region_id) {
        check_space(n);
        std::fill_n(m_region_id.begin() + static_cast<IndexType>(m_size), n,
                    region_id);
        m_size += n;
    }

    [[nodiscard]] std::span<const float> get_scores() const noexcept {
        return std::span(m_scores).first(m_size);
    }
    [[nodiscard]] std::span<const uint32_t> get_local_indices() const noexcept {
        return std::span(m_local_idx).first(m_size);
    }
    [[nodiscard]] std::span<const uint32_t> get_region_ids() const noexcept {
        return std::span(m_region_id).first(m_size);
    }

private:
    SizeType m_capacity;
    SizeType m_size{};
    std::vector<float> m_scores;
    std::vector<uint32_t> m_local_idx; ///< Score index within its own chunk.
    std::vector<uint32_t> m_region_id;

    void check_space(SizeType n) const {
        error_check::check_less_equal(
            n, get_space(),
            fmt::format("CandidateBuffer: requested {} slots but only {} of {} "
                        "are free",
                        n, get_space(), m_capacity));
    }
};

/// The parameters of grid point @p coord_idx of a chunk, at the midpoint of
/// the observation. Never inlined: the cell cap and the written rows need the
/// same bits, which fast-math does not promise for two inlined copies.
[[gnu::noinline]] inline void decode_params(const RegionDecode& dec,
                                            SizeType coord_idx,
                                            std::span<double> params) {
    for (SizeType j = 0; j < params.size(); ++j) {
        const SizeType param_idx = coord_idx / dec.param_strides[j];
        coord_idx -= param_idx * dec.param_strides[j];
        params[j] = psr_utils::get_param_val_at_idx(
            dec.param_limits[j], dec.param_counts[j], param_idx);
    }
    // core::shift_taylor_params_d_f with its powers tabulated: a bright source
    // brings 10^8 candidates.
    if (!dec.epoch_shift.empty()) {
        const auto shifted = [&](SizeType row) {
            double sum = 0.0;
            for (SizeType j = 0; j <= row && j + 1 < params.size(); ++j) {
                sum += params[j] * dec.epoch_shift[row - j];
            }
            return sum;
        };
        params.back() *= 1.0 - (shifted(params.size() - 1) / utils::kCval);
        for (SizeType row = params.size() - 2; row > 0; --row) {
            params[row] = shifted(row);
        }
    }
}

/**
 * @brief Applies the cell cap of candidate publication (detail::CellCap) to a
 * sweep's candidates before they are written.
 *
 * @details A bright source passes 10^8 candidates, of which publication keeps
 * a few hundred. Whatever part of a sweep it sees, the cap drops a candidate
 * only for max_per_cell brighter ones of its cell, which publication would
 * keep in its place, so the published product does not change.
 */
class SweepCellCap {
public:
    SweepCellCap(CandidateOptions options, double tobs)
        : m_options(std::move(options)),
          m_cap(m_options, tobs),
          // A block fits the half of memory_gb that CellCap uses even if every
          // trial has a cell of its own.
          m_block(std::max(SizeType{1},
                           static_cast<SizeType>(
                               m_options.memory_gb * utils::kBytesPerGB / 2 /
                               (detail::CellCap::kBytesPerTrial +
                                detail::CellCap::kBytesPerCell)))) {}

    /// Drops the candidates of @p buf that the cap does not keep.
    void reduce(CandidateBuffer& buf,
                std::span<const RegionDecode> decode_table) {
        // Kept candidates go back to the front, behind the ones being read.
        const auto scores     = buf.get_scores();
        const auto local_idx  = buf.get_local_indices();
        const auto region_ids = buf.get_region_ids();
        buf.clear();
        std::vector<double> params(decode_table[0].param_counts.size());
        for (SizeType start = 0; start < scores.size(); start += m_block) {
            const auto end = std::min(scores.size(), start + m_block);
            for (SizeType i = start; i < end; ++i) {
                const auto region = region_ids[i];
                const auto& dec   = decode_table[region];
                decode_params(dec, local_idx[i] / dec.n_widths, params);
                if (scores[i] < m_cap.floor_snr(region, params.back())) {
                    ++m_dropped;
                    continue;
                }
                m_cap.add(detail::ffa_candidate(
                    params,
                    (static_cast<std::uint64_t>(region) << 32U) | local_idx[i],
                    scores[i],
                    static_cast<std::uint32_t>(
                        dec.widths[local_idx[i] % dec.n_widths]),
                    static_cast<std::uint32_t>(dec.nbins)));
            }
            for (const auto& c : m_cap.take()) {
                buf.push(c.snr, c.source_index, c.source_region);
            }
        }
    }
    [[nodiscard]] const CandidateOptions& get_options() const noexcept {
        return m_options;
    }
    [[nodiscard]] std::uint64_t get_dropped() const noexcept {
        return m_dropped + m_cap.dropped();
    }

private:
    CandidateOptions m_options;
    detail::CellCap m_cap;
    SizeType m_block;
    std::uint64_t m_dropped{};
};

/// Rows worth a write of their own (a chunk of the result file).
inline constexpr SizeType kFlushRows = SizeType{1} << 16U;

/**
 * @brief Decode every buffered candidate and append it to the result file.
 *
 * @details Each candidate is decoded against its own chunk's width count and
 * grid strides. Writes are batched through `param_sets_scratch`, whose size
 * fixes the batch length. FFAResultWriter::write_results appends, so calling
 * this repeatedly is equivalent to one call with the whole sweep. The buffer
 * is cleared on return.
 *
 * @param buf The candidate buffer to drain.
 * @param decode_table Per-chunk decode tables, indexed by region id.
 * @param writer The destination result file.
 * @param param_sets_scratch Staging buffer of size batch * n_params.
 * @param width_scratch Staging buffer of size batch (width in bins).
 * @param nbins_scratch Staging buffer of size batch (fold bins for chunk).
 * @param n_params Number of search parameters.
 * @param cap Applied to the buffer first, if given; unless @p last, the
 * buffer is then written only when too many candidates remain, else kept.
 * @param last No candidates follow: also record what the cap did.
 */
inline void flush_candidates(CandidateBuffer& buf,
                             std::span<const RegionDecode> decode_table,
                             search::FFAResultWriter& writer,
                             std::span<double> param_sets_scratch,
                             std::span<std::uint32_t> width_scratch,
                             std::span<std::uint32_t> nbins_scratch,
                             SizeType n_params,
                             SweepCellCap* cap = nullptr,
                             bool last         = true) {
    if (cap != nullptr) {
        cap->reduce(buf, decode_table);
        if (last) {
            writer.write_cell_cap(cap->get_options(), cap->get_dropped());
        } else if (buf.get_size() <
                   std::min(kFlushRows, buf.get_capacity() / 2)) {
            return;
        }
    }
    if (buf.get_size() == 0) {
        return;
    }
    const SizeType batch_max = param_sets_scratch.size() / n_params;
    error_check::check_greater(batch_max, SizeType{0},
                               "flush_candidates: param_sets_scratch is too "
                               "small to hold a single candidate");

    const auto scores     = buf.get_scores();
    const auto local_idx  = buf.get_local_indices();
    const auto region_ids = buf.get_region_ids();

    std::vector<std::uint64_t> detection_ids(batch_max);
    SizeType batch_start = 0;
    while (batch_start < buf.get_size()) {
        const SizeType batch_count =
            std::min(batch_max, buf.get_size() - batch_start);

        for (SizeType k = 0; k < batch_count; ++k) {
            const SizeType global_idx = batch_start + k;
            const SizeType region_id  = region_ids[global_idx];
            const auto& dec           = decode_table[region_id];
            const SizeType score_idx  = local_idx[global_idx];
            const SizeType coord_idx  = score_idx / dec.n_widths;
            const SizeType width_idx  = score_idx % dec.n_widths;
            detection_ids[k] = (static_cast<std::uint64_t>(region_id) << 32U) |
                               static_cast<std::uint64_t>(score_idx);

            decode_params(dec, coord_idx,
                          param_sets_scratch.subspan(k * n_params, n_params));
            width_scratch[k] =
                static_cast<std::uint32_t>(dec.widths[width_idx]);
            nbins_scratch[k] = static_cast<std::uint32_t>(dec.nbins);
        }

        writer.write_results(
            param_sets_scratch.first(batch_count * n_params),
            scores.subspan(batch_start, batch_count),
            width_scratch.first(batch_count), nbins_scratch.first(batch_count),
            batch_count, n_params,
            std::span<const std::uint64_t>(detection_ids).first(batch_count));
        batch_start += batch_count;
    }
    buf.clear();
}

} // namespace loki::search
