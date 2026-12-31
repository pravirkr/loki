#pragma once

/**
 * @file world_tree.hpp
 * @brief Circular-buffer beam (WorldTree) for EP pruning, host memory.
 * Internal.
 */

#include <cstdint>
#include <span>
#include <tuple>
#include <vector>

#include "loki/common/types.hpp"

namespace loki::search::detail {
struct PeakCells;
} // namespace loki::search::detail

namespace loki::memory {

// Helper structure to represent the two contiguous segments
// of a circular buffer.
template <typename T> struct CircularView {
    std::span<T> first;
    std::span<T> second; // Empty if buffer doesn't wrap
};

/**
 * @brief A memory-efficient circular buffer for managing hierarchical search
 * candidates.
 *
 * This class implements a circular buffer for iterative search algorithms to
 * store, prune, and update "candidates". It minimizes memory allocations by
 * avoiding defragmentation and using in-place updates.
 *
 * **Circular Buffer Design:**
 * - Buffer is never defragmented - data remains in circular layout
 * - New candidates are generated from old ones within the same buffer, split
 *   into a "read region" (current iteration's input) and a "write region"
 *   (next iteration's candidates).
 * - Automatic pruning when buffer fills up
 *
 * **State Transitions:**
 * 1. `prepare_for_in_place_update()` - Split buffer: READ region (old) + WRITE
 * region (new, empty)
 * 2. `get_leaves_span()` + `advance_read_consumed()` - Read old data
 * incrementally
 * 3. `add_batch()` - Write new data, auto-trim if needed
 * 4. `finalize_in_place_update()` - Promote WRITE region to be the new READ
 * region
 *
 * WorldTree contains following arrays:
 * - leaves: Parameter sets, shape (capacity, nparams + 2, 2)
 * - folds: Folded profiles, shape (capacity, 2, nbins)
 * - scores: Scores for each leaf, shape (capacity)
 *
 * @tparam FoldType Element type for folded profiles.
 */
template <SupportedFoldType FoldType = float> class WorldTree {
public:
    WorldTree() = default;

    /**
     * @brief Constructor for the WorldTree class.
     *
     * Initializes the internal arrays with the given maximum number of
     * candidates, number of parameters, and number of bins.
     *
     * @param capacity Maximum number of candidates to hold
     * @param nparams Number of parameters
     * @param nbins Number of bins
     * @param max_batch_size Maximum number of candidates that can be added in a
     * single batch. This is used to allocate the scratch buffer.
     */
    WorldTree(SizeType capacity,
              SizeType nparams,
              SizeType nbins,
              SizeType max_batch_size);

    ~WorldTree()                               = default;
    WorldTree(const WorldTree&)                = delete;
    WorldTree& operator=(const WorldTree&)     = delete;
    WorldTree(WorldTree&&) noexcept            = default;
    WorldTree& operator=(WorldTree&&) noexcept = default;

    // Getters
    [[nodiscard]] const std::vector<double>& get_leaves() const noexcept {
        return m_leaves;
    }
    [[nodiscard]] const std::vector<FoldType>& get_folds() const noexcept {
        return m_folds;
    }
    [[nodiscard]] const std::vector<float>& get_scores() const noexcept {
        return m_scores;
    }
    [[nodiscard]] const std::vector<float>& get_scores_ep() const noexcept {
        return m_scores_ep;
    }
    [[nodiscard]] SizeType get_capacity() const noexcept { return m_capacity; }
    [[nodiscard]] SizeType get_nparams() const noexcept { return m_nparams; }
    [[nodiscard]] SizeType get_nbins() const noexcept { return m_nbins; }
    [[nodiscard]] SizeType get_max_batch_size() const noexcept {
        return m_max_batch_size;
    }
    [[nodiscard]] SizeType get_leaves_stride() const noexcept {
        return m_leaves_stride;
    }
    [[nodiscard]] SizeType get_folds_stride() const noexcept {
        return m_folds_stride;
    }
    [[nodiscard]] SizeType get_size() const noexcept { return m_size; }
    [[nodiscard]] SizeType get_size_old() const noexcept { return m_size_old; }
    /// @brief Number of batches that overflowed the tree (and triggered the
    /// median/top-k trim) since construction. A planned run never overflows;
    /// a non-zero count means the output depends on the batch size.
    [[nodiscard]] SizeType get_n_overloads() const noexcept {
        return m_n_overloads;
    }
    [[nodiscard]] float get_size_lb() const noexcept;
    /// @brief Get maximum score in current region
    [[nodiscard]] float get_score_max() const noexcept;
    /// @brief Get minimum score in current region
    [[nodiscard]] float get_score_min() const noexcept;
    /// @brief Estimate memory usage in GB, includes both base storage and
    // estimated peak temporary allocations (scratch buffer).
    [[nodiscard]] float get_memory_usage_gib() const noexcept;

    /**
     * @brief Get span over leaves for processing
     *
     * During updates, returns span over readable (old) region.
     * The span may be truncated at buffer wrap point.
     *
     * @param n_leaves Number of leaves to access
     * @return Pair of (span, actual_size), where actual_size <= requested
     * n_leaves, limited to contiguous segment before wrap.
     */
    [[nodiscard]] std::pair<std::span<const double>, SizeType>
    get_leaves_span(SizeType n_leaves) const;

    /**
     * @brief Get a mutable span over leaves for processing
     *
     * @param n_leaves Number of leaves to access
     * @return Pair of (span, actual_size), where actual_size <= requested
     * n_leaves, limited to contiguous segment before wrap.
     */
    [[nodiscard]] std::pair<std::span<double>, SizeType>
    get_leaves_span(SizeType n_leaves);
    /// @brief Returns a zero-copy two-part view of the leaves circular buffer
    /// (for in-place reporting). Both spans point directly into m_leaves.
    [[nodiscard]] CircularView<double> get_leaves_circular_view() noexcept;
    [[nodiscard]] CircularView<const double>
    get_leaves_circular_view() const noexcept;

    /// @brief Returns a zero-copy two-part view of the leaves circular buffer
    /// (for in-place reporting). Both spans point directly into m_leaves.
    [[nodiscard]] CircularView<FoldType> get_folds_circular_view() noexcept;
    [[nodiscard]] CircularView<const FoldType>
    get_folds_circular_view() const noexcept;

    /// @brief Returns a zero-copy two-part view of the scores circular buffer
    /// (for saving to file). Both spans point directly into m_scores.
    [[nodiscard]] CircularView<float> get_scores_circular_view() noexcept;
    [[nodiscard]] CircularView<const float>
    get_scores_circular_view() const noexcept;

    /// @brief Returns a zero-copy two-part view of the scores circular buffer
    /// (for saving to file). Both spans point directly into m_scores.
    [[nodiscard]] CircularView<float> get_scores_ep_circular_view() noexcept;
    [[nodiscard]] CircularView<const float>
    get_scores_ep_circular_view() const noexcept;

    /// @brief Get physical start index
    [[nodiscard]] SizeType get_physical_start_idx() const;

    /// @brief Set size externally (for initialization)
    void set_size(SizeType size);
    /// @brief Reset buffer to empty state
    void reset() noexcept;
    /// @brief Prepare for in-place update, freezes current data as read region,
    /// opens write region.
    void prepare_in_place_update();
    /// @brief Finalize in-place update, promotes the write region to be the new
    /// read region. All old data must have been consumed.
    void finalize_in_place_update();
    /// @brief Advance read consumed counter
    void consume_read(SizeType n);

    /// @brief Convert logical indices to physical indices
    /**
     * @brief Convert logical indices to physical indices
     *
     * @param logical_indices Logical indices to convert
     * @param n_leaves Number of leaves to convert
     */
    void convert_to_physical_indices(std::span<SizeType> logical_indices,
                                     SizeType n_leaves) const;

    // Get the best candidate (highest score)
    [[nodiscard]] std::
        tuple<std::span<const double>, std::span<const FoldType>, float>
        get_best() const;

    /**
     * @brief Remove the current highest-score candidate.
     *
     * @details Used by overload-triggered harvesting: the bright leaf is
     * recorded and masked, then dropped so it cannot keep branching. Tie-break
     * keeps the first maximum. No-op on an empty tree.
     *
     * @return True if a candidate was removed.
     */
    bool drop_best();

    /**
     * @brief Add initial batch (resets buffer first)
     */
    void add_initial(std::span<const double> leaves_batch,
                     std::span<const FoldType> folds_batch,
                     std::span<const float> scores_batch,
                     SizeType slots_to_write);
    /**
     * @brief Add a selected subset of an initial batch (resets buffer first).
     *
     * @details Copies the `slots_to_write` candidates whose source indices
     * are listed in `indices_batch` from the (possibly larger) contiguous
     * batch arrays. Used to seed the tree with masked seeds removed without
     * compacting the read-only FFA fold segment.
     */
    void add_initial_scattered(std::span<const double> leaves_batch,
                               std::span<const FoldType> folds_batch,
                               std::span<const float> scores_batch,
                               std::span<const SizeType> indices_batch,
                               SizeType slots_to_write);
    // Add a candidate leaf to the Tree if there is space
    [[nodiscard]] bool add(std::span<const double> leaf,
                           std::span<const FoldType> fold,
                           float score);

    /// Append up to @p count already-ascended leaves into the finalized tree
    /// (outside an in-place update), capping at remaining capacity.
    SizeType append_ascended(std::span<const double> leaves_batch,
                             std::span<const FoldType> folds_batch,
                             std::span<const float> scores_batch,
                             std::span<const float> scores_ep_batch,
                             SizeType count);

    /**
     * @brief Add batch during update with threshold filtering, scattered.
     *
     * @return Updated threshold after any trimming
     * Adds filtered batch to write region. If full, trims write region via
     * the threshold of get_prune_threshold (keep_fraction). Makes sure all
     * candidates fit, reclaiming space from consumed old candidates.
     * leaves_batch, folds_batch and scores_batch are scattered and
     * indices_batch is the physical indices of the leaves.
     */
    [[nodiscard]] float
    add_batch_scattered(std::span<const double> leaves_batch,
                        std::span<const FoldType> folds_batch,
                        std::span<const float> scores_batch,
                        std::span<const SizeType> indices_batch,
                        float current_threshold,
                        SizeType slots_to_write,
                        double keep_fraction,
                        std::span<const float> report_scores_batch = {});

    /// Free slots of the write region during an update: slots
    /// [write_head, write_head + n) mod capacity hold no live leaf.
    [[nodiscard]] SizeType get_space_left() const {
        return calculate_space_left();
    }
    [[nodiscard]] SizeType get_write_head() const noexcept {
        return m_write_head;
    }
    /// Fold storage, for a producer that writes folds into free slots.
    [[nodiscard]] std::span<FoldType> get_folds_writable() noexcept {
        return m_folds;
    }

    /**
     * @brief add_batch_scattered for a batch whose folds are already in the
     * tree: the producer wrote the fold of the k-th entry of indices_batch
     * into slot (write_head + k) mod capacity. Copies the leaves and scores
     * into the same slots. The batch must fit (slots_to_write <=
     * get_space_left()), so the tree is not trimmed, as in the fast path of
     * add_batch_scattered.
     */
    void add_batch_scattered_prefolded(
        std::span<const double> leaves_batch,
        std::span<const float> scores_batch,
        std::span<const SizeType> indices_batch,
        SizeType slots_to_write,
        std::span<const float> report_scores_batch = {});

    /// Drops the leaves of the write region that lie far below a brighter one
    /// in the cells around them.
    void prune_below_peaks(const search::detail::PeakCells& cells);

    // Prune to keep only unique candidates
    void deduplicate();

    void validate(SizeType capacity,
                  SizeType nparams,
                  SizeType nbins,
                  SizeType max_batch_size) const;

private:
    constexpr static SizeType kParamStride = 2;

    // Configuration
    SizeType m_capacity{};
    SizeType m_nparams{};
    SizeType m_nbins{};
    SizeType m_max_batch_size{};
    SizeType m_leaves_stride{};
    SizeType m_folds_stride{};

    // Host-side storage
    std::vector<double> m_leaves;   // Shape: (capacity, nparams + 2, 2)
    std::vector<FoldType> m_folds;  // Shape: (capacity, 2, nbins)
    std::vector<float> m_scores;    // Shape: (capacity)
    std::vector<float> m_scores_ep; // Shape: (capacity)

    // Circular buffer state
    bool m_is_updating{false};
    SizeType m_head{0};     // Index of the first valid element
    SizeType m_size{0};     // Number of valid elements in the buffer
    SizeType m_size_old{0}; // Number of elements from previous iteration

    // In-place update state
    SizeType m_write_head{0}; // Index where next element will be written
    SizeType m_write_start{0};
    SizeType m_read_consumed{0};
    SizeType m_n_overloads{0};

    // Scratch buffer for in-place operations
    std::vector<float> m_scratch_scores;
    std::vector<SizeType> m_scratch_pending_indices;
    std::vector<uint8_t> m_scratch_mask;

    // Generic helper to get active regions for any vector
    template <typename T>
    CircularView<T> get_active_regions(std::span<T> arr,
                                       SizeType stride = 1) const noexcept;

    /**
     * @brief Copy slots from contiguous source to circular buffer
     *
     * @param src Source pointer (contiguous)
     * @param dst Destination pointer (circular buffer)
     * @param dst_start_slot Starting slot in destination (circular buffer)
     * @param slots Number of slots to copy
     * @param stride Stride of the elements
     */
    template <typename T>
    void copy_to_circular(const T* __restrict__ src,
                          T* __restrict__ dst,
                          SizeType dst_start_slot,
                          SizeType slots,
                          SizeType stride) const noexcept;

    void scatter_to_circular_copy(
        const double* __restrict__ src_leaves,
        const FoldType* __restrict__ src_folds,
        const float* __restrict__ src_scores,
        const SizeType* __restrict__ src_indices,
        SizeType slots_to_write,
        const float* __restrict__ src_report_scores = nullptr) noexcept;

    /**
     * @brief Copy slots from circular buffer to contiguous destination
     *
     * @param src Source pointer (circular buffer)
     * @param src_start_slot Starting slot in source (circular buffer)
     * @param slots Number of slots to copy from circular buffer
     * @param stride Stride of the elements
     * @param dst Destination pointer (contiguous)
     */
    template <typename T>
    void copy_from_circular(const T* __restrict__ src,
                            SizeType src_start_slot,
                            SizeType slots,
                            SizeType stride,
                            T* __restrict__ dst) const noexcept;

    /**
     * @brief Get starting index for current region
     */
    SizeType get_current_start_idx() const noexcept;

    /**
     * @brief Compute physical index from logical index in circular buffer
     * @param logical_idx Logical index (0-based from start of valid region)
     * @param start Starting physical index of the region
     * @param capacity Total buffer capacity
     * @return Physical index in the buffer
     */
    static constexpr SizeType get_circular_index(SizeType logical_idx,
                                                 SizeType start,
                                                 SizeType capacity) noexcept;

    /**
     * @brief Calculate available space in buffer
     * @return The number of slots available in the write region
     */
    SizeType calculate_space_left() const;

    /**
     * @brief Get prune threshold in current region
     *
     * find a threshold in (Buffer + Batch) so that keeping only scores
     * strictly above it yields at most total_capacity items, and at most
     * keep_fraction of the pooled items (0.5: the median of the pool).
     */
    float get_prune_threshold(std::span<const float> scores_batch,
                              std::span<const SizeType> indices_batch,
                              SizeType slots_to_write,
                              float current_threshold,
                              double keep_fraction);

    /**
     * @brief Prune write region by threshold with in-place update.
     * @param threshold The threshold to use
     *
     * Single-pass approach: safely compacts in-place because write never
     * overtakes read (write_logical ≤ read_logical always holds).
     */
    void prune_on_overload(float threshold);

    /// Copies a leaf to another physical slot.
    void move_slot(SizeType from, SizeType to);

    /**
     * @brief Compact current region keeping only marked elements
     * using boolean mask. Only affects [start_idx, start_idx + m_size);
     * updates m_size.
     */
    void keep(std::span<const uint8_t> keep_mask);

    // Memory-efficient uniqueness detection
    // Tie-break: keep first occurrence when scores are equal.
    void compute_uniqueness_mask_in_scratch();

    void validate_circular_buffer_state();
}; // End WorldTree definition

using WorldTreeFloat   = WorldTree<float>;
using WorldTreeComplex = WorldTree<ComplexType>;

} // namespace loki::memory
