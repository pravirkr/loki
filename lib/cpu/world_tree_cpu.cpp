#include "lib/utils/world_tree.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <span>
#include <tuple>
#include <unordered_map>
#include <utility>

#include <spdlog/spdlog.h>

#include "loki/common/types.hpp"

#include "lib/detail/error_check.hpp"
#include "lib/detail/utils.hpp"
#include "lib/search/peak_floor.hpp"

namespace loki::memory {

namespace {
struct BestIndices {
    float score;
    SizeType win_idx;
};

} // namespace

/**
Circular buffer layout (all indices modulo m_capacity):

┌────────┬───────────────┬───────────────┐
│ unused │  READ REGION  │  WRITE REGION │
└────────┴───────────────┴───────────────┘
           ^ m_head         ^ m_write_start
           size = m_size_old      size = m_size
During an iteration we:
1. prepare_in_place_update() – freezes READ, opens empty WRITE.
2. Consumers call consume_read() as they read.
3. Producers call add()/add_batch() into WRITE.
4. If WRITE fills, prune_on_overload() may delete from WRITE only.
5. finalize_in_place_update() – promotes WRITE to READ.
6. Buffer is circular and not defragmented. It starts at m_head and wraps
   around to m_write_start.

All operations keep the invariant
   m_size_old - m_read_consumed + m_size ≤ m_capacity
- Read region: Old candidates (m_head to m_head + m_size_old -
m_read_consumed).
- Write region: New candidates (m_write_start to m_write_head).
*/
template <SupportedFoldType FoldType>
WorldTree<FoldType>::WorldTree(SizeType capacity,
                               SizeType nparams,
                               SizeType nbins,
                               SizeType max_batch_size)
    : m_capacity(capacity),
      m_nparams(nparams),
      m_nbins(nbins),
      m_max_batch_size(max_batch_size),
      m_leaves_stride((nparams + 2) * kParamStride),
      m_folds_stride(2 * nbins),
      m_leaves(m_capacity * m_leaves_stride, 0.0),
      m_folds(m_capacity * m_folds_stride, FoldType{}),
      m_scores(m_capacity, 0.0F),
      m_scores_ep(m_capacity, 0.0F),
      m_scratch_scores((m_capacity + max_batch_size), 0.0F),
      m_scratch_pending_indices(max_batch_size, 0),
      m_scratch_mask(m_capacity, 0) {
    // Validate inputs
    error_check::check_greater(m_capacity, 0,
                               "WorldTree: capacity must be greater than 0");
    error_check::check_greater(m_nparams, 0,
                               "WorldTree: nparams must be greater than 0");
    error_check::check_greater(m_nbins, 0,
                               "WorldTree: nbins must be greater than 0");
    error_check::check_greater(
        m_max_batch_size, 0,
        "WorldTree: max_batch_size must be greater than 0");
}

// Size and getters
template <SupportedFoldType FoldType>
float WorldTree<FoldType>::get_size_lb() const noexcept {
    return m_size > 0 ? std::log2(static_cast<float>(m_size)) : 0.0F;
}

template <SupportedFoldType FoldType>
float WorldTree<FoldType>::get_score_max() const noexcept {
    if (m_size == 0) {
        return 0.0F;
    }
    auto const regions = get_active_regions(std::span<const float>(m_scores));
    float max_val      = *std::ranges::max_element(regions.first);
    if (!regions.second.empty()) {
        max_val = std::max(max_val, *std::ranges::max_element(regions.second));
    }
    return max_val;
}

template <SupportedFoldType FoldType>
float WorldTree<FoldType>::get_score_min() const noexcept {
    if (m_size == 0) {
        return 0.0F;
    }
    auto const regions = get_active_regions(std::span<const float>(m_scores));
    float min_val      = *std::ranges::min_element(regions.first);
    if (!regions.second.empty()) {
        min_val = std::min(min_val, *std::ranges::min_element(regions.second));
    }
    return min_val;
}

template <SupportedFoldType FoldType>
float WorldTree<FoldType>::get_memory_usage_gib() const noexcept {
    const auto base_bytes =
        (m_leaves.size() * sizeof(double)) +
        (m_folds.size() * sizeof(FoldType)) +
        (m_scores.size() * sizeof(float)) +
        (m_scores_ep.size() * sizeof(float)) +
        (m_scratch_scores.size() * sizeof(float)) +
        (m_scratch_pending_indices.size() * sizeof(SizeType)) +
        (m_scratch_mask.size() * sizeof(uint8_t));
    // Peak temporary allocations (worst case scenario)
    // best_by_key map in compute_uniqueness_mask_inplace (worst case:
    // all unique)
    // const auto extra_temp_bytes =
    //    (m_capacity * (sizeof(int64_t) + sizeof(BestIndices)));
    return static_cast<float>(base_bytes) /
           static_cast<float>(utils::kBytesPerGB);
}

template <SupportedFoldType FoldType>
std::pair<std::span<const double>, SizeType>
WorldTree<FoldType>::get_leaves_span(SizeType n_leaves) const {
    const SizeType available = m_size_old - m_read_consumed;
    error_check::check_less_equal(
        n_leaves, available,
        "get_leaves_span: requested range exceeds available data");

    // Compute physical start: relative to current head of read region
    const auto physical_start =
        get_circular_index(m_read_consumed, m_head, m_capacity);
    // Compute how many contiguous elements we can take before wrap
    const auto actual_size = std::min(n_leaves, m_capacity - physical_start);
    // Return span with correct byte size (actual_size elements, not bytes)
    return {{m_leaves.data() + (physical_start * m_leaves_stride),
             actual_size * m_leaves_stride},
            actual_size};
}

template <SupportedFoldType FoldType>
std::pair<std::span<double>, SizeType>
WorldTree<FoldType>::get_leaves_span(SizeType n_leaves) {
    const SizeType available = m_size_old - m_read_consumed;
    error_check::check_less_equal(
        n_leaves, available,
        "get_leaves_span: requested range exceeds available data");

    // Compute physical start: relative to current head of read region
    const auto physical_start =
        get_circular_index(m_read_consumed, m_head, m_capacity);
    // Compute how many contiguous elements we can take before wrap
    const auto actual_size = std::min(n_leaves, m_capacity - physical_start);
    // Return span with correct byte size (actual_size elements, not bytes)
    return {{m_leaves.data() + (physical_start * m_leaves_stride),
             actual_size * m_leaves_stride},
            actual_size};
}

template <SupportedFoldType FoldType>
CircularView<double> WorldTree<FoldType>::get_leaves_circular_view() noexcept {
    return get_active_regions(std::span(m_leaves), m_leaves_stride);
}
template <SupportedFoldType FoldType>
CircularView<const double>
WorldTree<FoldType>::get_leaves_circular_view() const noexcept {
    return get_active_regions(std::span(m_leaves), m_leaves_stride);
}
template <SupportedFoldType FoldType>
CircularView<FoldType> WorldTree<FoldType>::get_folds_circular_view() noexcept {
    return get_active_regions(std::span(m_folds), m_folds_stride);
}
template <SupportedFoldType FoldType>
CircularView<const FoldType>
WorldTree<FoldType>::get_folds_circular_view() const noexcept {
    return get_active_regions(std::span(m_folds), m_folds_stride);
}

template <SupportedFoldType FoldType>
CircularView<float> WorldTree<FoldType>::get_scores_circular_view() noexcept {
    return get_active_regions(std::span(m_scores), SizeType{1});
}
template <SupportedFoldType FoldType>
CircularView<const float>
WorldTree<FoldType>::get_scores_circular_view() const noexcept {
    return get_active_regions(std::span(m_scores), SizeType{1});
}

template <SupportedFoldType FoldType>
CircularView<float>
WorldTree<FoldType>::get_scores_ep_circular_view() noexcept {
    return get_active_regions(std::span(m_scores_ep), SizeType{1});
}
template <SupportedFoldType FoldType>
CircularView<const float>
WorldTree<FoldType>::get_scores_ep_circular_view() const noexcept {
    return get_active_regions(std::span(m_scores_ep), SizeType{1});
}

template <SupportedFoldType FoldType>
SizeType WorldTree<FoldType>::get_physical_start_idx() const {
    error_check::check(m_is_updating,
                       "WorldTree: get_physical_start_idx only valid "
                       "during updates");
    // Compute physical start: relative to current head of read region
    return get_circular_index(m_read_consumed, m_head, m_capacity);
}

// Mutation operations

template <SupportedFoldType FoldType>
void WorldTree<FoldType>::set_size(SizeType size) {
    error_check::check_less_equal(size, m_capacity,
                                  "WorldTree: Invalid size in set_size()");
    m_size     = size;
    m_head     = 0;
    m_size_old = 0;
}

template <SupportedFoldType FoldType>
void WorldTree<FoldType>::reset() noexcept {
    m_size          = 0;
    m_head          = 0;
    m_size_old      = 0;
    m_is_updating   = false;
    m_read_consumed = 0;
    m_write_head    = 0;
    m_write_start   = 0;
}

template <SupportedFoldType FoldType>
void WorldTree<FoldType>::prepare_in_place_update() {
    error_check::check(
        !m_is_updating,
        "WorldTree: Cannot prepare for update while already updating");
    m_size_old      = m_size;
    m_write_start   = get_circular_index(m_size, m_head, m_capacity);
    m_write_head    = m_write_start;
    m_size          = 0; // The new size starts at 0
    m_is_updating   = true;
    m_read_consumed = 0;
    validate_circular_buffer_state();
}

template <SupportedFoldType FoldType>
void WorldTree<FoldType>::finalize_in_place_update() {
    error_check::check_equal(
        m_read_consumed, m_size_old,
        "finalize_in_place_update: not all old data consumed");
    m_head          = m_write_start;
    m_size_old      = 0;
    m_is_updating   = false;
    m_read_consumed = 0;
    m_write_head    = 0; // Reset for safety
    m_write_start   = 0;
}

template <SupportedFoldType FoldType>
void WorldTree<FoldType>::consume_read(SizeType n) {
    error_check::check_less_equal(m_read_consumed + n, m_size_old,
                                  "WorldTree: read_consumed overflow");
    m_read_consumed += n;

    // Validate circular buffer invariant
    error_check::check_less_equal(
        m_size_old - m_read_consumed + m_size, m_capacity,
        "WorldTree: circular buffer invariant violated");
}

template <SupportedFoldType FoldType>
void WorldTree<FoldType>::convert_to_physical_indices(
    std::span<SizeType> logical_indices, SizeType n_leaves) const {
    error_check::check(
        m_is_updating,
        "WorldTree: convert_to_physical_indices only valid during updates");
    error_check::check_greater_equal(
        logical_indices.size(), n_leaves,
        "convert_to_physical_indices: n_leaves size insufficient");

    // Compute physical start: relative to current head of read region
    const auto physical_start =
        get_circular_index(m_read_consumed, m_head, m_capacity);
    for (SizeType i = 0; i < n_leaves; ++i) {
        logical_indices[i] =
            get_circular_index(logical_indices[i], physical_start, m_capacity);
    }
}

template <SupportedFoldType FoldType>
std::tuple<std::span<const double>, std::span<const FoldType>, float>
WorldTree<FoldType>::get_best() const {
    if (m_size == 0) {
        return {{}, {}, 0.0F};
    }

    auto const regions = get_active_regions(std::span<const float>(m_scores));
    // Find max iterator in first region
    auto const it1        = std::ranges::max_element(regions.first);
    float max_score       = *it1;
    SizeType best_offset  = std::distance(regions.first.begin(), it1);
    SizeType absolute_idx = get_current_start_idx() + best_offset;

    // Check second region if it exists
    if (!regions.second.empty()) {
        auto const it2 = std::ranges::max_element(regions.second);
        if (*it2 > max_score) {
            max_score    = *it2;
            best_offset  = std::distance(regions.second.begin(), it2);
            absolute_idx = best_offset; // Second region starts at 0
        }
    }
    return {
        std::span{m_leaves.data() + (absolute_idx * m_leaves_stride),
                  m_leaves_stride},
        std::span{
            m_folds.data() + (absolute_idx * m_folds_stride),
            m_folds_stride,
        },
        max_score,
    };
}

template <SupportedFoldType FoldType> bool WorldTree<FoldType>::drop_best() {
    if (m_size == 0) {
        return false;
    }
    auto const regions = get_active_regions(std::span<const float>(m_scores));
    auto const it1     = std::ranges::max_element(regions.first);
    float const max_score = *it1;
    auto best_logical =
        static_cast<SizeType>(std::distance(regions.first.begin(), it1));
    if (!regions.second.empty()) {
        auto const it2 = std::ranges::max_element(regions.second);
        if (*it2 > max_score) {
            best_logical = regions.first.size() +
                           static_cast<SizeType>(
                               std::distance(regions.second.begin(), it2));
        }
    }
    error_check::check_greater_equal(m_scratch_mask.size(), m_size,
                                     "WorldTree: scratch_mask too small for "
                                     "drop_best");
    std::fill_n(m_scratch_mask.begin(), m_size, uint8_t{1});
    m_scratch_mask[best_logical] = 0;
    keep(std::span<const uint8_t>(m_scratch_mask.data(), m_size));
    return true;
}

template <SupportedFoldType FoldType>
void WorldTree<FoldType>::add_initial(std::span<const double> leaves_batch,
                                      std::span<const FoldType> folds_batch,
                                      std::span<const float> scores_batch,
                                      SizeType slots_to_write) {
    error_check::check_less_equal(slots_to_write, m_capacity,
                                  "WorldTree: Suggestions too large to add.");
    error_check::check_greater_equal(
        scores_batch.size(), slots_to_write,
        "add_initial: scores_batch smaller than slots_to_write");

    reset(); // Start fresh
    std::copy_n(leaves_batch.begin(), slots_to_write * m_leaves_stride,
                m_leaves.begin());
    std::copy_n(folds_batch.begin(), slots_to_write * m_folds_stride,
                m_folds.begin());
    std::copy_n(scores_batch.begin(), slots_to_write, m_scores.begin());
    std::copy_n(scores_batch.begin(), slots_to_write, m_scores_ep.begin());
    m_size = slots_to_write;
    error_check::check_less_equal(m_size, m_capacity,
                                  "WorldTree: Invalid size after add_initial.");
}

template <SupportedFoldType FoldType>
void WorldTree<FoldType>::add_initial_scattered(
    std::span<const double> leaves_batch,
    std::span<const FoldType> folds_batch,
    std::span<const float> scores_batch,
    std::span<const SizeType> indices_batch,
    SizeType slots_to_write) {
    error_check::check_less_equal(slots_to_write, m_capacity,
                                  "WorldTree: Suggestions too large to add.");
    error_check::check_greater_equal(
        indices_batch.size(), slots_to_write,
        "add_initial_scattered: indices_batch smaller than slots_to_write");
    if (slots_to_write > 0) {
        const auto max_idx =
            *std::ranges::max_element(indices_batch.first(slots_to_write));
        error_check::check_less(max_idx, scores_batch.size(),
                                "add_initial_scattered: index out of range "
                                "for scores_batch");
        error_check::check_greater_equal(
            leaves_batch.size(), (max_idx + 1) * m_leaves_stride,
            "add_initial_scattered: index out of range for leaves_batch");
        error_check::check_greater_equal(
            folds_batch.size(), (max_idx + 1) * m_folds_stride,
            "add_initial_scattered: index out of range for folds_batch");
    }
    reset(); // Start fresh; write head is at slot 0
    scatter_to_circular_copy(leaves_batch.data(), folds_batch.data(),
                             scores_batch.data(), indices_batch.data(),
                             slots_to_write, scores_batch.data());
    error_check::check_equal(m_size, slots_to_write,
                             "WorldTree: Invalid size after "
                             "add_initial_scattered.");
}

template <SupportedFoldType FoldType>
bool WorldTree<FoldType>::add(std::span<const double> leaf,
                              std::span<const FoldType> fold,
                              float score) {
    if (m_size_old + m_size >= m_capacity) {
        return false;
    }
    const auto write_idx = m_write_head;
    std::ranges::copy(leaf, m_leaves.begin() + (write_idx * m_leaves_stride));
    std::ranges::copy(fold, m_folds.begin() + (write_idx * m_folds_stride));
    m_scores[write_idx]    = score;
    m_scores_ep[write_idx] = score;
    m_write_head           = get_circular_index(1, m_write_head, m_capacity);
    ++m_size;
    return true;
}

template <SupportedFoldType FoldType>
SizeType
WorldTree<FoldType>::append_ascended(std::span<const double> leaves_batch,
                                     std::span<const FoldType> folds_batch,
                                     std::span<const float> scores_batch,
                                     std::span<const float> scores_ep_batch,
                                     SizeType count) {
    error_check::check(!m_is_updating,
                       "WorldTree: append_ascended requires finalized tree");
    const auto avail  = m_capacity > m_size ? m_capacity - m_size : SizeType{0};
    const auto to_add = std::min(count, avail);
    if (to_add == 0) {
        return 0;
    }
    const auto start = get_circular_index(m_size, m_head, m_capacity);
    const auto n1    = std::min(to_add, m_capacity - start);
    const auto n2    = to_add - n1;

    std::copy_n(leaves_batch.data(), n1 * m_leaves_stride,
                m_leaves.data() + (start * m_leaves_stride));
    std::copy_n(folds_batch.data(), n1 * m_folds_stride,
                m_folds.data() + (start * m_folds_stride));
    std::copy_n(scores_batch.data(), n1, m_scores.data() + start);
    std::copy_n(scores_ep_batch.data(), n1, m_scores_ep.data() + start);
    if (n2 > 0) {
        std::copy_n(leaves_batch.data() + (n1 * m_leaves_stride),
                    n2 * m_leaves_stride, m_leaves.data());
        std::copy_n(folds_batch.data() + (n1 * m_folds_stride),
                    n2 * m_folds_stride, m_folds.data());
        std::copy_n(scores_batch.data() + n1, n2, m_scores.data());
        std::copy_n(scores_ep_batch.data() + n1, n2, m_scores_ep.data());
    }
    m_size += to_add;
    return to_add;
}

template <SupportedFoldType FoldType>
float WorldTree<FoldType>::add_batch_scattered(
    std::span<const double> leaves_batch,
    std::span<const FoldType> folds_batch,
    std::span<const float> scores_batch,
    std::span<const SizeType> indices_batch,
    float current_threshold,
    SizeType slots_to_write,
    double keep_fraction,
    std::span<const float> report_scores_batch) {
    error_check::check(m_is_updating,
                       "WorldTree: add_batch only allowed during updates");
    // Always use scores_batch to get the correct batch size
    if (slots_to_write == 0) {
        return current_threshold;
    }
    const float* const report_ptr =
        report_scores_batch.empty() ? nullptr : report_scores_batch.data();
    // Fast path: Check if we have enough space immediately
    SizeType space_left = calculate_space_left();
    error_check::check_greater_equal(
        space_left, 0, "WorldTree: Not enough space to add batch.");
    if (slots_to_write <= space_left) {
        scatter_to_circular_copy(leaves_batch.data(), folds_batch.data(),
                                 scores_batch.data(), indices_batch.data(),
                                 slots_to_write, report_ptr);
        return current_threshold;
    }

    // Slow path: Overflow & Pruning (Severity + Top-K Strategy)
    ++m_n_overloads;
    error_check::check_less_equal(slots_to_write, m_max_batch_size,
                                  "WorldTree: Suggestions too large to add.");
    // Determine the Global Pruning Threshold
    const float effective_threshold =
        get_prune_threshold(scores_batch, indices_batch, slots_to_write,
                            current_threshold, keep_fraction);
    // Remove old items that are strictly worse than the new global pruning
    // threshold.
    prune_on_overload(effective_threshold);

    // Add Qualifying Batch Items
    auto const pending_indices =
        std::span(m_scratch_pending_indices.data(), slots_to_write);
    SizeType pending_count = 0;
    for (SizeType i = 0; i < slots_to_write; ++i) {
        const auto src_idx = indices_batch[i];
        if (scores_batch[src_idx] >= effective_threshold) {
            pending_indices[pending_count++] = src_idx;
        }
    }
    space_left          = calculate_space_left();
    const auto n_to_add = std::min(pending_count, space_left);
    if (n_to_add < pending_count) {
        spdlog::warn(
            "WorldTree: Unexpected pruning deficit - pending_count={}, "
            "space_left={}, m_size={}, slots_to_write={}, threshold={}",
            pending_count, space_left, m_size, slots_to_write,
            effective_threshold);
    }
    if (n_to_add == 0) {
        return effective_threshold;
    }
    scatter_to_circular_copy(leaves_batch.data(), folds_batch.data(),
                             scores_batch.data(), pending_indices.data(),
                             n_to_add, report_ptr);
    return effective_threshold;
}

template <SupportedFoldType FoldType>
void WorldTree<FoldType>::add_batch_scattered_prefolded(
    std::span<const double> leaves_batch,
    std::span<const float> scores_batch,
    std::span<const SizeType> indices_batch,
    SizeType slots_to_write,
    std::span<const float> report_scores_batch) {
    error_check::check(m_is_updating,
                       "WorldTree: add_batch only allowed during updates");
    error_check::check_less_equal(
        slots_to_write, calculate_space_left(),
        "WorldTree: prefolded batch exceeds the free slots");
    const float* const report_ptr =
        report_scores_batch.empty() ? nullptr : report_scores_batch.data();
    for (SizeType i = 0; i < slots_to_write; ++i) {
        const auto src_idx = indices_batch[i];
        const auto dst_idx = m_write_head;
        std::copy_n(leaves_batch.begin() + (src_idx * m_leaves_stride),
                    m_leaves_stride,
                    m_leaves.begin() + (dst_idx * m_leaves_stride));
        m_scores[dst_idx] = scores_batch[src_idx];
        if (report_ptr != nullptr) {
            m_scores_ep[dst_idx] = report_ptr[src_idx];
        }
        m_write_head++;
        if (m_write_head == m_capacity) {
            m_write_head = 0;
        }
    }
    m_size += slots_to_write;
}

template <SupportedFoldType FoldType>
void WorldTree<FoldType>::prune_below_peaks(
    const search::detail::PeakCells& cells) {
    using search::detail::PeakCells;
    const auto start = get_current_start_idx();
    const auto key   = [&](SizeType slot) {
        return cells.key(m_leaves.data() + (slot * m_leaves_stride), m_nparams);
    };
    std::unordered_map<std::uint64_t, float> peaks;
    for (SizeType i = 0; i < m_size; ++i) {
        const auto slot = get_circular_index(i, start, m_capacity);
        if (m_scores[slot] >= cells.min_score) {
            float& peak = peaks[key(slot)];
            peak        = std::max(peak, m_scores[slot]);
        }
    }
    SizeType kept = 0;
    for (SizeType i = 0; i < m_size; ++i) {
        const auto slot = get_circular_index(i, start, m_capacity);
        const auto cell = key(slot);
        float peak      = std::numeric_limits<float>::lowest();
        for (unsigned j = 0; j < 9; ++j) {
            const auto it = peaks.find(PeakCells::neighbour(cell, j));
            if (it != peaks.end()) {
                peak = std::max(peak, it->second);
            }
        }
        m_scratch_mask[i] =
            static_cast<uint8_t>(m_scores[slot] >= PeakCells::kFraction * peak);
        kept += m_scratch_mask[i];
    }
    // Few leaves go: fill their slots from the end (as on CUDA) rather than
    // move the whole region up as keep() does.
    for (SizeType to = 0, from = kept; to < kept; ++to) {
        if (m_scratch_mask[to] == 0U) {
            while (m_scratch_mask[from] == 0U) {
                ++from;
            }
            move_slot(get_circular_index(from++, start, m_capacity),
                      get_circular_index(to, start, m_capacity));
        }
    }
    m_size       = kept;
    m_write_head = get_circular_index(kept, start, m_capacity);
}

template <SupportedFoldType FoldType> void WorldTree<FoldType>::deduplicate() {
    error_check::check(m_is_updating,
                       "WorldTree: deduplicate only allowed during updates");
    if (m_size == 0) {
        return;
    }
    compute_uniqueness_mask_in_scratch();
    const auto keep_mask_span =
        std::span<const uint8_t>(m_scratch_mask.data(), m_size);
    keep(keep_mask_span);
}

template <SupportedFoldType FoldType>
void WorldTree<FoldType>::validate(SizeType capacity,
                                   SizeType nparams,
                                   SizeType nbins,
                                   SizeType max_batch_size) const {
    error_check::check_greater_equal(m_capacity, capacity,
                                     "WorldTree: capacity too small");
    error_check::check_equal(m_nparams, nparams, "WorldTree: nparams mismatch");
    error_check::check_equal(m_nbins, nbins, "WorldTree: nbins mismatch");
    error_check::check_greater_equal(m_max_batch_size, max_batch_size,
                                     "WorldTree: max_batch_size too small");
    error_check::check_greater_equal(m_leaves.size(),
                                     capacity * (nparams + 2) * kParamStride,
                                     "WorldTree: leaves size mismatch");
    error_check::check_greater_equal(m_folds.size(), capacity * 2 * nbins,
                                     "WorldTree: folds size mismatch");
    error_check::check_greater_equal(m_scores.size(), capacity,
                                     "WorldTree: scores size mismatch");
    error_check::check_greater_equal(m_scratch_scores.size(),
                                     capacity + max_batch_size,
                                     "WorldTree: scratch_scores size mismatch");
    error_check::check_greater_equal(
        m_scratch_pending_indices.size(), max_batch_size,
        "WorldTree: scratch_pending_indices size mismatch");
    error_check::check_greater_equal(m_scratch_mask.size(), capacity,
                                     "WorldTree: scratch_mask size mismatch");
}

// Generic helper to get active regions for any vector
template <SupportedFoldType FoldType>
template <typename T>
CircularView<T>
WorldTree<FoldType>::get_active_regions(std::span<T> arr,
                                        SizeType stride) const noexcept {
    if (m_size == 0) {
        return {{}, {}};
    }

    const auto start = get_current_start_idx();
    // Handle stride for leaves/folds
    const auto start_offset = start * stride;
    if (start + m_size <= m_capacity) {
        return {{arr.data() + start_offset, m_size * stride}, {}};
    }
    const auto first_count  = m_capacity - start;
    const auto second_count = m_size - first_count;
    return {
        {arr.data() + start_offset, first_count * stride},
        {arr.data(), second_count * stride},
    };
}

template <SupportedFoldType FoldType>
template <typename T>
void WorldTree<FoldType>::copy_to_circular(const T* __restrict__ src,
                                           T* __restrict__ dst,
                                           SizeType dst_start_slot,
                                           SizeType slots,
                                           SizeType stride) const noexcept {
    const auto first_slots = std::min(slots, m_capacity - dst_start_slot);
    const auto first_elems = first_slots * stride;
    const auto dst_offset  = dst_start_slot * stride;

    std::copy_n(src, first_elems, dst + dst_offset);
    const auto second_slots = slots - first_slots;
    if (second_slots > 0) {
        const auto second_elems = second_slots * stride;
        std::copy_n(src + first_elems, second_elems, dst);
    }
}

template <SupportedFoldType FoldType>
void WorldTree<FoldType>::scatter_to_circular_copy(
    const double* __restrict__ src_leaves,
    const FoldType* __restrict__ src_folds,
    const float* __restrict__ src_scores,
    const SizeType* __restrict__ src_indices,
    SizeType slots_to_write,
    const float* __restrict__ src_report_scores) noexcept {
    for (SizeType i = 0; i < slots_to_write; ++i) {
        const auto src_idx = src_indices[i];
        const auto dst_idx = m_write_head;
        std::copy_n(src_leaves + (src_idx * m_leaves_stride), m_leaves_stride,
                    m_leaves.begin() + (dst_idx * m_leaves_stride));
        std::copy_n(src_folds + (src_idx * m_folds_stride), m_folds_stride,
                    m_folds.begin() + (dst_idx * m_folds_stride));
        m_scores[dst_idx] = src_scores[src_idx];
        if (src_report_scores != nullptr) {
            m_scores_ep[dst_idx] = src_report_scores[src_idx];
        }
        m_write_head++;
        if (m_write_head == m_capacity) {
            m_write_head = 0;
        }
    }
    m_size += slots_to_write;
}

template <SupportedFoldType FoldType>
template <typename T>
void WorldTree<FoldType>::copy_from_circular(
    const T* __restrict__ src,
    SizeType src_start_slot,
    SizeType slots,
    SizeType stride,
    T* __restrict__ dst) const noexcept {
    const auto first_slots = std::min(slots, m_capacity - src_start_slot);
    const auto first_elems = first_slots * stride;
    const auto src_offset  = src_start_slot * stride;

    std::copy_n(src + src_offset, first_elems, dst);
    const auto second_slots = slots - first_slots;
    if (second_slots > 0) {
        const auto second_elems = second_slots * stride;
        std::copy_n(src, second_elems, dst + first_elems);
    }
}

template <SupportedFoldType FoldType>
SizeType WorldTree<FoldType>::get_current_start_idx() const noexcept {
    return m_is_updating ? m_write_start : m_head;
}

template <SupportedFoldType FoldType>
constexpr SizeType WorldTree<FoldType>::get_circular_index(
    SizeType logical_idx, SizeType start, SizeType capacity) noexcept {
    return (start + logical_idx) % capacity;
}

template <SupportedFoldType FoldType>
SizeType WorldTree<FoldType>::calculate_space_left() const {
    const auto remaining_old = static_cast<IndexType>(m_size_old) -
                               static_cast<IndexType>(m_read_consumed);
    error_check::check_greater_equal(
        remaining_old, 0, "calculate_space_left: Invalid buffer state");
    const auto space_left = static_cast<IndexType>(m_capacity) -
                            (remaining_old + static_cast<IndexType>(m_size));
    error_check::check_greater_equal(
        space_left, 0, "calculate_space_left: Invalid buffer state");
    return static_cast<SizeType>(space_left);
}

template <SupportedFoldType FoldType>
float WorldTree<FoldType>::get_prune_threshold(
    std::span<const float> scores_batch,
    std::span<const SizeType> indices_batch,
    SizeType slots_to_write,
    float current_threshold,
    double keep_fraction) {
    if (slots_to_write == 0) {
        return current_threshold;
    }
    const auto space_left       = calculate_space_left();
    const auto total_candidates = m_size + slots_to_write;
    const auto total_capacity   = m_size + space_left;
    if (total_candidates <= total_capacity) {
        return current_threshold;
    }
    if (total_capacity == 0) {
        // The unread parents fill the tree: nothing can be stored, so there
        // is no score to rank against.
        return current_threshold;
    }
    error_check::check_greater_equal(
        m_scratch_scores.size(), total_candidates,
        "get_prune_threshold: Invalid scratch buffer size");
    // Gather all candidates (Buffer + Batch) into scratch
    // Copy active circular buffer scores to scratch [0 ... m_size]
    const auto start_idx = get_current_start_idx();
    copy_from_circular(m_scores.data(), start_idx, m_size, SizeType{1},
                       m_scratch_scores.data());
    // Append batch scores [m_size ... total]
    for (SizeType i = 0; i < slots_to_write; ++i) {
        m_scratch_scores[m_size + i] = scores_batch[indices_batch[i]];
    }

    // The item at 'total_capacity-1' (in descending order) is the
    // smallest score we keep (i.e. the threshold).
    const auto begin = m_scratch_scores.begin();
    const auto end   = begin + total_candidates;
    auto const kth   = begin + total_capacity - 1;
    std::nth_element(begin, kth, end, std::greater<float>());
    // To break ties, we use the next representable value greater than
    // the topk score.
    const float topk_threshold =
        std::nextafter(*kth, std::numeric_limits<float>::max());

    // Severity: keep at most keep_fraction of the pool, so that a trim
    // leaves room for the batches after it (0.5: the median of the pool).
    // [begin, kth) holds the total_capacity - 1 highest scores, so a rank at
    // or past kth leaves the top-k threshold in charge.
    const auto keep_rank =
        std::min(total_candidates - 1,
                 static_cast<SizeType>(keep_fraction *
                                       static_cast<double>(total_candidates)));
    auto const mid = begin + keep_rank;
    if (mid >= kth) {
        return std::max(current_threshold, topk_threshold);
    }
    std::nth_element(begin, mid, kth, std::greater<float>());
    const float severity_threshold =
        std::nextafter(*mid, std::numeric_limits<float>::max());
    return std::max({current_threshold, topk_threshold, severity_threshold});
}

template <SupportedFoldType FoldType>
void WorldTree<FoldType>::prune_on_overload(float threshold) {
    error_check::check(
        m_is_updating,
        "WorldTree: prune_on_overload only allowed during updates");
    const auto start = get_current_start_idx();
    for (SizeType i = 0; i < m_size; ++i) {
        m_scratch_mask[i] = static_cast<uint8_t>(
            m_scores[get_circular_index(i, start, m_capacity)] >= threshold);
    }
    keep(std::span<const uint8_t>(m_scratch_mask.data(), m_size));
}

template <SupportedFoldType FoldType>
void WorldTree<FoldType>::move_slot(SizeType from, SizeType to) {
    std::copy_n(m_leaves.begin() + (from * m_leaves_stride), m_leaves_stride,
                m_leaves.begin() + (to * m_leaves_stride));
    std::copy_n(m_folds.begin() + (from * m_folds_stride), m_folds_stride,
                m_folds.begin() + (to * m_folds_stride));
    m_scores[to]    = m_scores[from];
    m_scores_ep[to] = m_scores_ep[from];
}

template <SupportedFoldType FoldType>
void WorldTree<FoldType>::keep(std::span<const uint8_t> keep_mask) {
    // Count how many elements to keep
    const SizeType count =
        std::accumulate(keep_mask.begin(), keep_mask.end(), SizeType{0});
    if (count == m_size) {
        return;
    }
    if (count == 0) {
        m_size = 0;
        if (m_is_updating) {
            m_write_head = m_write_start;
        }
        return;
    }
    const auto start_idx    = get_current_start_idx();
    const SizeType old_size = m_size;
    // Use logical indices to abstract circular wrapping
    SizeType phys_read  = start_idx;
    SizeType phys_write = start_idx;
    SizeType kept_count = 0;
    // Single-pass: scan and compact in-place
    for (SizeType read_logical = 0; read_logical < old_size; ++read_logical) {
        // Check filter condition
        if (keep_mask[read_logical] != 0U) {
            // Move data only if gaps were created
            if (phys_read != phys_write) {
                move_slot(phys_read, phys_write);
            }
            // Advance write pointer (with wrap)
            kept_count++;
            phys_write++;
            if (phys_write == m_capacity) {
                phys_write = 0;
            }
        }
        // Always advance read pointer (with wrap)
        phys_read++;
        if (phys_read == m_capacity) {
            phys_read = 0;
        }
    }

    // Update valid size
    m_size = kept_count;
    // After trimming, the write head must be updated to the new end
    if (m_is_updating) {
        m_write_head = phys_write;
    }
    error_check::check_less_equal(m_size, m_capacity,
                                  "WorldTree: Invalid size after keep");
}

// Memory-efficient uniqueness detection
// Tie-break: keep first occurrence when scores are equal.
template <SupportedFoldType FoldType>
void WorldTree<FoldType>::compute_uniqueness_mask_in_scratch() {
    if (m_size == 0) {
        return;
    }
    std::fill_n(m_scratch_mask.begin(), m_size, uint8_t{0});
    std::unordered_map<int64_t, BestIndices> best_by_key;
    best_by_key.reserve(m_size);

    const auto start_idx = get_current_start_idx();
    for (SizeType i = 0; i < m_size; ++i) {
        const auto buffer_idx    = get_circular_index(i, start_idx, m_capacity);
        const auto leaves_offset = buffer_idx * m_leaves_stride;
        const auto val1 = m_leaves[leaves_offset + ((m_nparams - 2) * 2)];
        const auto val2 = m_leaves[leaves_offset + ((m_nparams - 1) * 2)];
        const auto key =
            static_cast<int64_t>(std::nearbyint((val1 + val2) * 1e9));
        const auto score = m_scores[buffer_idx];

        auto const it = best_by_key.find(key);
        if (it == best_by_key.end()) {
            best_by_key.emplace(key, BestIndices{score, i});
        } else if (score > it->second.score) {
            it->second.score   = score;
            it->second.win_idx = i;
        }
    }

    // Mark the winners
    for (const auto& kv : best_by_key) {
        m_scratch_mask[kv.second.win_idx] = 1;
    }
}

template <SupportedFoldType FoldType>
void WorldTree<FoldType>::validate_circular_buffer_state() {
    // Core invariant: total used space <= capacity
    const auto total_used = (m_size_old - m_read_consumed) + m_size;
    error_check::check_less_equal(total_used, m_capacity,
                                  "Circular buffer invariant violated: "
                                  "total_used > capacity");

    // State consistency checks
    error_check::check_less_equal(m_read_consumed, m_size_old,
                                  "read_consumed cannot exceed size_old");

    error_check::check_less(m_head, m_capacity, "head must be within capacity");

    if (m_is_updating) {
        error_check::check_less(m_write_start, m_capacity,
                                "write_start must be within capacity");
        error_check::check_less(m_write_head, m_capacity,
                                "write_head must be within capacity");
    }
}

// Explicit instantiation
template class WorldTree<float>;
template class WorldTree<ComplexType>;
template void WorldTree<float>::copy_to_circular<float>(
    const float*, float*, SizeType, SizeType, SizeType) const noexcept;
template void WorldTree<ComplexType>::copy_to_circular<float>(
    const float*, float*, SizeType, SizeType, SizeType) const noexcept;
template void WorldTree<float>::copy_from_circular<float>(
    const float*, SizeType, SizeType, SizeType, float*) const noexcept;
template void WorldTree<ComplexType>::copy_from_circular<float>(
    const float*, SizeType, SizeType, SizeType, float*) const noexcept;
} // namespace loki::memory
