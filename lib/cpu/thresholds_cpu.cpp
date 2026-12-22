#include "loki/detection/thresholds.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <numbers>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <hdf5.h>
#include <highfive/highfive.hpp>
#include <omp.h>
#include <spdlog/spdlog.h>

#include "loki/common/interrupt.hpp"
#include "loki/common/types.hpp"
#include "loki/detection/score.hpp"

#include "lib/detail/error_check.hpp"
#include "lib/detail/math.hpp"
#include "lib/detail/progress.hpp"
#include "lib/detail/timing.hpp"
#include "lib/detail/utils.hpp"
#include "lib/detection/canonical_widths.hpp"
#include "lib/detection/double_boxcar.hpp"
#include "lib/detection/glrt_ref.hpp"
#include "lib/detection/scheme.hpp"
#include "lib/detection/score_engine.hpp"
#include "lib/detection/thresholds_engine.hpp"
#include "lib/search/cands.hpp"

namespace loki::detection {

namespace {

class DualPoolFoldManager;

/**
 * Handle to a pre-allocated score vector (one float per trial).
 */
class ScoreVectorHandle {
public:
    ScoreVectorHandle(float* data,
                      SizeType actual_count,
                      SizeType capacity,
                      DualPoolFoldManager* manager)
        : m_data(data),
          m_count(actual_count),
          m_capacity(capacity),
          m_manager(manager) {}

    ScoreVectorHandle(const ScoreVectorHandle&)            = delete;
    ScoreVectorHandle& operator=(const ScoreVectorHandle&) = delete;

    ScoreVectorHandle(ScoreVectorHandle&& other) noexcept
        : m_data(other.m_data),
          m_count(other.m_count),
          m_capacity(other.m_capacity),
          m_manager(other.m_manager) {
        other.m_manager = nullptr;
    }

    ScoreVectorHandle& operator=(ScoreVectorHandle&& other) noexcept {
        if (this != &other) {
            release();
            m_data          = other.m_data;
            m_count         = other.m_count;
            m_capacity      = other.m_capacity;
            m_manager       = other.m_manager;
            other.m_manager = nullptr;
        }
        return *this;
    }

    ~ScoreVectorHandle() { release(); }

    [[nodiscard]] std::span<float> data() noexcept { return {m_data, m_count}; }
    [[nodiscard]] std::span<const float> data() const noexcept {
        return {m_data, m_count};
    }
    [[nodiscard]] SizeType count() const noexcept { return m_count; }
    [[nodiscard]] SizeType capacity() const noexcept { return m_capacity; }
    void set_count(SizeType count) noexcept {
        assert(count <= m_capacity);
        m_count = count;
    }

private:
    void release() noexcept;

    float* m_data;
    SizeType m_count;
    SizeType m_capacity;
    DualPoolFoldManager* m_manager;
};

/**
 * Handle to a pre-allocated FoldVector. Its destructor automatically returns
 * the memory to the manager.
 */
class FoldVectorHandle {
public:
    FoldVectorHandle(float* data,
                     SizeType actual_ntrials,
                     SizeType capacity_ntrials,
                     SizeType nbins,
                     float variance,
                     DualPoolFoldManager* manager)
        : m_data(data),
          m_actual_ntrials(actual_ntrials),
          m_capacity_ntrials(capacity_ntrials),
          m_nbins(nbins),
          m_variance(variance),
          m_manager(manager) {}

    // Move-only semantics
    FoldVectorHandle(const FoldVectorHandle&)            = delete;
    FoldVectorHandle& operator=(const FoldVectorHandle&) = delete;

    FoldVectorHandle(FoldVectorHandle&& other) noexcept
        : m_data(other.m_data),
          m_actual_ntrials(other.m_actual_ntrials),
          m_capacity_ntrials(other.m_capacity_ntrials),
          m_nbins(other.m_nbins),
          m_variance(other.m_variance),
          m_manager(other.m_manager) {
        other.m_manager = nullptr; // Prevent double deallocation
    }

    FoldVectorHandle& operator=(FoldVectorHandle&& other) noexcept {
        if (this != &other) {
            release();
            m_data             = other.m_data;
            m_actual_ntrials   = other.m_actual_ntrials;
            m_capacity_ntrials = other.m_capacity_ntrials;
            m_nbins            = other.m_nbins;
            m_variance         = other.m_variance;
            m_manager          = other.m_manager;
            other.m_manager    = nullptr;
        }
        return *this;
    }

    ~FoldVectorHandle() { release(); }

    // Interface
    std::span<float> data() { return {m_data, m_actual_ntrials * m_nbins}; }
    std::span<const float> data() const {
        return {m_data, m_actual_ntrials * m_nbins};
    }
    SizeType ntrials() const { return m_actual_ntrials; }
    SizeType nbins() const { return m_nbins; }
    SizeType capacity_ntrials() const { return m_capacity_ntrials; }
    float variance() const { return m_variance; }
    void set_ntrials(SizeType ntrials) {
        assert(ntrials <= m_capacity_ntrials);
        m_actual_ntrials = ntrials;
    }
    void set_variance(float variance) { m_variance = variance; }

    /**
     * Writable view of the full pool slot (capacity trials), for filling before
     * the logical trial count is known. Prefer data() once ntrials is set.
     */
    std::span<float> slot_data() noexcept {
        return {m_data, m_capacity_ntrials * m_nbins};
    }

private:
    void release() noexcept; // Implemented after DualPoolFoldManager

    float* m_data;
    SizeType m_actual_ntrials;
    SizeType m_capacity_ntrials;
    SizeType m_nbins;
    float m_variance;
    DualPoolFoldManager* m_manager;
};

/**
 * A helper struct to encapsulate all data for a single memory pool.
 */
struct Pool {
    std::vector<float> data;
    // Using 'char' as a boolean flag is safer in concurrent contexts
    std::vector<char> slot_occupied;
    std::vector<SizeType> free_slots;
    SizeType free_count;

    Pool(SizeType slots_per_pool, SizeType slot_size_in_floats)
        : data(slots_per_pool * slot_size_in_floats),
          slot_occupied(slots_per_pool, 0),
          free_slots(slots_per_pool),
          free_count(slots_per_pool) {
        std::iota(free_slots.begin(), free_slots.end(), 0);
    }

    std::span<float> get_slot(SizeType idx, SizeType slot_size) noexcept {
        return {data.data() + (idx * slot_size), slot_size};
    }
};

/**
 * A thread-safe, pre-allocated memory manager using a dual-pool (ping-pong)
 * buffering strategy to improve cache locality.
 *
 * Manages two slot types: fold profiles (ntrials x nbins) and per-trial scores
 * (ntrials). Score pools are optional (score_slots_per_pool == 0 when no
 * search runs).
 */
class DualPoolFoldManager {
public:
    DualPoolFoldManager(SizeType nbins,
                        SizeType max_ntrials_per_slot,
                        SizeType fold_slots_per_pool,
                        SizeType score_slots_per_pool = 0)
        : m_nbins(nbins),
          m_max_ntrials(max_ntrials_per_slot),
          m_fold_slot_size_floats(m_max_ntrials * nbins),
          m_score_slot_size_floats(m_max_ntrials),
          m_fold_slots_per_pool(fold_slots_per_pool),
          m_score_slots_per_pool(score_slots_per_pool),
          m_fold_pool_a(fold_slots_per_pool, m_fold_slot_size_floats),
          m_fold_pool_b(fold_slots_per_pool, m_fold_slot_size_floats),
          m_fold_pool_out(&m_fold_pool_a),
          m_fold_pool_in(&m_fold_pool_b),
          m_score_pool_a(score_slots_per_pool, m_score_slot_size_floats),
          m_score_pool_b(score_slots_per_pool, m_score_slot_size_floats),
          m_score_pool_out(&m_score_pool_a),
          m_score_pool_in(&m_score_pool_b) {}

    DualPoolFoldManager(const DualPoolFoldManager&)            = delete;
    DualPoolFoldManager& operator=(const DualPoolFoldManager&) = delete;
    DualPoolFoldManager(DualPoolFoldManager&&)                 = delete;
    DualPoolFoldManager& operator=(DualPoolFoldManager&&)      = delete;

    ~DualPoolFoldManager() = default;

    /**
     * Allocates a new FoldVector from the current "out" pool.
     */
    [[nodiscard]] std::unique_ptr<FoldVectorHandle>
    allocate(SizeType ntrials = 0, float variance = 0.0F) {
        std::scoped_lock const lock(m_mutex);

        if (m_fold_pool_out->free_count == 0) {
            spdlog::error(
                "Fold pool exhausted! Active slots: {}, Max slots: {}",
                m_fold_slots_per_pool - m_fold_pool_out->free_count,
                m_fold_slots_per_pool);
            throw std::runtime_error(
                "DualPoolFoldManager fold 'out' pool exhausted!");
        }

        const auto slot_idx =
            m_fold_pool_out->free_slots[--m_fold_pool_out->free_count];
        m_fold_pool_out->slot_occupied[slot_idx] = 1;

        auto const slot_span =
            m_fold_pool_out->get_slot(slot_idx, m_fold_slot_size_floats);
        return std::make_unique<FoldVectorHandle>(
            slot_span.data(), ntrials, m_max_ntrials, m_nbins, variance, this);
    }

    /**
     * Allocates a score vector from the current score "out" pool.
     */
    [[nodiscard]] std::unique_ptr<ScoreVectorHandle>
    allocate_scores(SizeType count = 0) {
        std::scoped_lock const lock(m_mutex);

        if (m_score_slots_per_pool == 0) {
            throw std::runtime_error(
                "DualPoolFoldManager score pool is not configured");
        }
        if (m_score_pool_out->free_count == 0) {
            spdlog::error(
                "Score pool exhausted! Active slots: {}, Max slots: {}",
                m_score_slots_per_pool - m_score_pool_out->free_count,
                m_score_slots_per_pool);
            throw std::runtime_error(
                "DualPoolFoldManager score 'out' pool exhausted!");
        }

        const auto slot_idx =
            m_score_pool_out->free_slots[--m_score_pool_out->free_count];
        m_score_pool_out->slot_occupied[slot_idx] = 1;

        auto const slot_span =
            m_score_pool_out->get_slot(slot_idx, m_score_slot_size_floats);
        return std::make_unique<ScoreVectorHandle>(slot_span.data(), count,
                                                   m_max_ntrials, this);
    }

    /**
     * Deallocates a fold handle's memory, returning it to the correct pool.
     */
    void deallocate(const float* data_ptr) noexcept {
        std::scoped_lock const lock(m_mutex);

        Pool* target_pool = nullptr;
        if (data_ptr >= m_fold_pool_a.data.data() &&
            data_ptr < m_fold_pool_a.data.data() + m_fold_pool_a.data.size()) {
            target_pool = &m_fold_pool_a;
        } else if (data_ptr >= m_fold_pool_b.data.data() &&
                   data_ptr <
                       m_fold_pool_b.data.data() + m_fold_pool_b.data.size()) {
            target_pool = &m_fold_pool_b;
        } else {
            assert(false &&
                   "Attempted to deallocate fold memory not owned by manager.");
            std::terminate();
        }
        deallocate_from_pool(data_ptr, *target_pool, m_fold_slot_size_floats,
                             m_fold_slots_per_pool);
    }

    /**
     * Deallocates a score handle's memory, returning it to the correct pool.
     */
    void deallocate_scores(const float* data_ptr) noexcept {
        std::scoped_lock const lock(m_mutex);

        Pool* target_pool = nullptr;
        if (data_ptr >= m_score_pool_a.data.data() &&
            data_ptr <
                m_score_pool_a.data.data() + m_score_pool_a.data.size()) {
            target_pool = &m_score_pool_a;
        } else if (data_ptr >= m_score_pool_b.data.data() &&
                   data_ptr < m_score_pool_b.data.data() +
                                  m_score_pool_b.data.size()) {
            target_pool = &m_score_pool_b;
        } else {
            assert(false && "Attempted to deallocate score memory not owned by "
                            "manager.");
            std::terminate();
        }
        deallocate_from_pool(data_ptr, *target_pool, m_score_slot_size_floats,
                             m_score_slots_per_pool);
    }

    /**
     * Swaps the roles of the "in" and "out" pools (folds and scores).
     */
    void swap_pools() {
        std::scoped_lock const lock(m_mutex);
        std::swap(m_fold_pool_in, m_fold_pool_out);
        std::swap(m_score_pool_in, m_score_pool_out);
    }

    /**
     * Returns the total memory size of the two fold pools and score pools.
     */
    [[nodiscard]] SizeType get_memory_size() const noexcept {
        const auto fold_bytes =
            2 * m_fold_slots_per_pool * m_fold_slot_size_floats * sizeof(float);
        const auto score_bytes = 2 * m_score_slots_per_pool *
                                 m_score_slot_size_floats * sizeof(float);
        return fold_bytes + score_bytes;
    }

private:
    static void
    deallocate_from_pool(const float* data_ptr,
                         Pool& pool,
                         SizeType slot_size_floats,
                         [[maybe_unused]] SizeType slots_per_pool) noexcept {
        const auto float_offset = std::distance(
            static_cast<const float*>(pool.data.data()), data_ptr);
        const auto slot_idx =
            static_cast<SizeType>(float_offset) / slot_size_floats;

        assert(slot_idx < slots_per_pool);
        assert(pool.slot_occupied[slot_idx] &&
               "Attempting to deallocate a free slot");

        pool.slot_occupied[slot_idx]       = 0;
        pool.free_slots[pool.free_count++] = slot_idx;
    }

    SizeType m_nbins;
    SizeType m_max_ntrials;
    SizeType m_fold_slot_size_floats;
    SizeType m_score_slot_size_floats;
    SizeType m_fold_slots_per_pool;
    SizeType m_score_slots_per_pool;
    mutable std::mutex m_mutex;

    Pool m_fold_pool_a;
    Pool m_fold_pool_b;
    Pool* m_fold_pool_out;
    Pool* m_fold_pool_in;

    Pool m_score_pool_a;
    Pool m_score_pool_b;
    Pool* m_score_pool_out;
    Pool* m_score_pool_in;
};

inline void ScoreVectorHandle::release() noexcept {
    if (m_manager != nullptr) {
        try {
            m_manager->deallocate_scores(m_data);
        } catch (...) {
            assert(false && "Exception in ScoreVectorHandle::release");
            std::terminate();
        }
        m_manager = nullptr;
    }
}

inline void FoldVectorHandle::release() noexcept {
    if (m_manager != nullptr) {
        try {
            m_manager->deallocate(m_data);
        } catch (...) {
            assert(false && "Exception in FoldVectorHandle::release");
            std::terminate();
        }
        m_manager = nullptr;
    }
}

struct FoldsType {
    std::unique_ptr<FoldVectorHandle> folds_h0;
    std::unique_ptr<FoldVectorHandle> folds_h1;
    std::unique_ptr<ScoreVectorHandle> scores_h0;
    std::unique_ptr<ScoreVectorHandle> scores_h1;

    FoldsType() = default;
    FoldsType(std::unique_ptr<FoldVectorHandle> h0,
              std::unique_ptr<FoldVectorHandle> h1)
        : folds_h0(std::move(h0)),
          folds_h1(std::move(h1)) {}
    FoldsType(std::unique_ptr<FoldVectorHandle> h0,
              std::unique_ptr<FoldVectorHandle> h1,
              std::unique_ptr<ScoreVectorHandle> scores_h0_in,
              std::unique_ptr<ScoreVectorHandle> scores_h1_in)
        : folds_h0(std::move(h0)),
          folds_h1(std::move(h1)),
          scores_h0(std::move(scores_h0_in)),
          scores_h1(std::move(scores_h1_in)) {}

    bool is_valid() const noexcept { return folds_h0 && folds_h1; }

    bool has_scores() const noexcept { return scores_h0 && scores_h1; }

    bool is_empty() const noexcept {
        return !is_valid() || folds_h0->data().empty() ||
               folds_h1->data().empty();
    }

    void invalidate() noexcept {
        folds_h0.reset();
        folds_h1.reset();
        scores_h0.reset();
        scores_h1.reset();
    }

    FoldsType(const FoldsType&)            = delete;
    FoldsType& operator=(const FoldsType&) = delete;
    FoldsType(FoldsType&&)                 = default;
    FoldsType& operator=(FoldsType&&)      = default;

    ~FoldsType() = default;
};

// Alias for clarity
using FoldGrid = std::vector<FoldsType>;

/**
 * A collection of reusable buffers for a single thread to avoid repeated
 * memory allocations in performance-critical loops.
 */
struct ThreadLocalBuffers {
    std::vector<float> profile_scaled;
    std::vector<float> noise;
    std::vector<float> scores;
    std::vector<float> fold_best;
    FoldsType folds_h0;
    FoldsType folds_h1;

    ThreadLocalBuffers(SizeType nbins, SizeType max_ntrials)
        : profile_scaled(nbins),
          noise(max_ntrials * nbins),
          scores(max_ntrials),
          fold_best(nbins) {}
};

// make_keyed_pcg32 purposes. 0-3 belong to evaluate(); run() uses its own, so a
// shared seed never gives the two correlated draws.
constexpr uint32_t kPurposeRunInit = 4; // initial H0/H1 folds
constexpr uint32_t kPurposeRunStep = 5; // one simulated stage transition
constexpr uint32_t kNoTarget       = 0xFFFFFFFFU;
// Seed salt of the pilot simulation of the "pilot" beam guess.
constexpr uint64_t kPilotSalt = 0x9110CA11ULL;

/**
 * Names one simulation work item of run(): (stage, parent cell, target
 * threshold). Each item draws from its own H0 and H1 streams, so the result
 * depends only on the seed and the item, never on the thread count, the
 * schedule or earlier runs.
 */
struct StreamKey {
    uint64_t seed;
    uint32_t stage;
    uint32_t parent;
    uint32_t target;

    [[nodiscard]] math::PCG32 stream(uint32_t branch) const {
        return math::make_keyed_pcg32(seed, kPurposeRunStep, stage, parent,
                                      branch, target);
    }
};

std::unique_ptr<FoldVectorHandle>
simulate_folds(const FoldVectorHandle& folds_in,
               std::span<const float> profile,
               math::PCG32& rng,
               DualPoolFoldManager& manager,
               ThreadLocalBuffers& buffers,
               float bias_snr                              = 0.0F,
               float var_add                               = 1.0F,
               SizeType ntrials                            = 1024,
               search::TimerStats::TimerMap* thread_timers = nullptr) {
    timing::SimpleTimer timer;
    const auto ntrials_in = folds_in.ntrials();
    const auto nbins      = folds_in.nbins();

    if (ntrials_in == 0) {
        throw std::invalid_argument("No trials in the input folds");
    }
    if (thread_timers != nullptr) {
        timer.start();
    }
    auto folds_out         = manager.allocate(ntrials);
    auto const input_data  = folds_in.data();
    auto const output_data = folds_out->data();

    auto const profile_scaled = std::span(buffers.profile_scaled).first(nbins);
    std::ranges::transform(profile, profile_scaled.begin(),
                           [bias_snr](float x) { return x * bias_snr; });
    if (thread_timers != nullptr) {
        (*thread_timers)["io"] += timer.stop();
        timer.start();
    }
    auto const noise = std::span(buffers.noise).first(ntrials * nbins);
    math::NormalSampler::generate(rng, noise, 0.0F, std::sqrt(var_add));
    if (thread_timers != nullptr) {
        (*thread_timers)["random"] += timer.stop();
        timer.start();
    }
    const float var_new = folds_in.variance() + var_add;

    for (SizeType i = 0; i < ntrials; ++i) {
        const SizeType source_trial_idx =
            (i < ntrials_in)
                ? i
                : math::NormalSampler::uniform_index(rng, ntrials_in - 1);
        const auto in_offset  = source_trial_idx * nbins;
        const auto out_offset = i * nbins;
        for (SizeType j = 0; j < nbins; ++j) {
            output_data[out_offset + j] = input_data[in_offset + j] +
                                          noise[out_offset + j] +
                                          profile_scaled[j];
        }
    }
    if (thread_timers != nullptr) {
        (*thread_timers)["add_score"] += timer.stop();
    }
    folds_out->set_variance(var_new);
    return folds_out;
}

std::pair<std::unique_ptr<FoldVectorHandle>, float>
simulate_score_prune_fused(const FoldVectorHandle& folds_in,
                           std::span<const float> profile,
                           math::PCG32& rng,
                           DualPoolFoldManager& manager,
                           ThreadLocalBuffers& buffers,
                           BoxcarWidthsCache& box_cache,
                           float threshold,
                           search::TimerStats::TimerMap& thread_timers,
                           bool keep_best,
                           float bias_snr   = 0.0F,
                           float var_add    = 1.0F,
                           SizeType ntrials = 1024) {
    timing::SimpleTimer timer;
    const auto ntrials_in = folds_in.ntrials();
    const auto nbins      = folds_in.nbins();

    if (ntrials_in == 0) {
        throw std::invalid_argument("No trials in the input folds");
    }
    // Allocate output
    timer.start();
    auto folds_out         = manager.allocate(ntrials);
    auto const input_data  = folds_in.data();
    auto const output_data = folds_out->data();

    // Scale profile by bias_snr
    auto const profile_scaled = std::span(buffers.profile_scaled).first(nbins);
    for (SizeType j = 0; j < nbins; ++j) {
        profile_scaled[j] = profile[j] * bias_snr;
    }
    thread_timers["io"] += timer.stop();
    // Generate noise
    timer.start();
    auto const noise = std::span(buffers.noise).first(ntrials * nbins);
    math::NormalSampler::generate(rng, noise, 0.0F, std::sqrt(var_add));
    thread_timers["random"] += timer.stop();

    // Fill output data
    timer.start();
    const float var_new      = folds_in.variance() + var_add;
    const float stdnoise     = std::sqrt(var_new);
    SizeType ntrials_success = 0;
    auto fold_best           = std::span(buffers.fold_best).first(nbins);
    float snr_best           = std::numeric_limits<float>::lowest();

    float* __restrict__ out_ptr = output_data.data();
    for (SizeType i = 0; i < ntrials; ++i) {
        const SizeType source_trial_idx =
            (i < ntrials_in)
                ? i
                : math::NormalSampler::uniform_index(rng, ntrials_in - 1);
        const auto in_offset    = source_trial_idx * nbins;
        const auto trial_offset = i * nbins;
        const auto out_offset   = ntrials_success * nbins;

        // Generate fold directly into output slot
        for (SizeType j = 0; j < nbins; ++j) {
            out_ptr[out_offset + j] = input_data[in_offset + j] +
                                      noise[trial_offset + j] +
                                      profile_scaled[j];
        }
        // Compute SNR
        const auto fold = std::span<const float>(out_ptr + out_offset, nbins);
        bool snr_above_threshold = false;
        if (keep_best && ntrials_success == 0) {
            // Until a trial passes, keep a copy of the best that fails
            const float snr = detection::snr_boxcar_max_with_cache(
                fold, nbins, box_cache, stdnoise);
            snr_above_threshold = snr > threshold;
            if (!snr_above_threshold && snr > snr_best) {
                snr_best = snr;
                std::ranges::copy(fold, fold_best.begin());
            }
        } else {
            snr_above_threshold = detection::snr_boxcar_threshold_with_cache(
                fold, nbins, box_cache, threshold, stdnoise);
        }
        // Prune if SNR is below threshold
        if (snr_above_threshold) {
            ++ntrials_success;
        }
    }
    // None passed: the best stands in, at the resolution of one trial
    if (keep_best && ntrials_success == 0) {
        std::ranges::copy(fold_best, out_ptr);
        ntrials_success = 1;
    }
    thread_timers["add_score"] += timer.stop();
    const float success =
        static_cast<float>(ntrials_success) / static_cast<float>(ntrials);
    folds_out->set_ntrials(ntrials_success);
    folds_out->set_variance(var_new);
    return {std::move(folds_out), success};
}

float compute_threshold_survival(std::span<const float> scores,
                                 float survive_prob) {
    if (scores.empty()) {
        throw std::invalid_argument("Scores array is empty");
    }
    auto n_surviving =
        static_cast<SizeType>(survive_prob * static_cast<float>(scores.size()));
    n_surviving = std::max(static_cast<SizeType>(1),
                           std::min(n_surviving, scores.size()));

    std::vector<float> top_scores(n_surviving);
    std::ranges::partial_sort_copy(scores, top_scores, std::greater<>());
    return top_scores.back();
}

void prune_folds(FoldVectorHandle& folds_in,
                 std::span<const float> scores,
                 float threshold) {
    const auto ntrials = folds_in.ntrials();
    const auto nbins   = folds_in.nbins();
    error_check::check_equal(scores.size(), ntrials,
                             "Scores size does not match number of trials");

    std::span<float> const data = folds_in.data();
    SizeType ntrials_success    = 0;
    for (SizeType i = 0; i < ntrials; ++i) {
        if (scores[i] > threshold) {
            if (i != ntrials_success) { // Avoid self-copy
                const auto input_offset  = i * nbins;
                const auto output_offset = ntrials_success * nbins;
                std::copy_n(
                    data.begin() + static_cast<IndexType>(input_offset), nbins,
                    data.begin() + static_cast<IndexType>(output_offset));
            }
            ++ntrials_success;
        }
    }
    // Set correct number of trials in output
    folds_in.set_ntrials(ntrials_success);
}

// Next state from survivor counts. Not inlined, so that every caller gets
// the same arithmetic under -ffast-math (the decide pass of
// run_segment_improved must match the folds it commits bit for bit).
[[gnu::noinline]] State next_state(const State& state_cur,
                                   SizeType n_surv_h0,
                                   SizeType ntrials_h0,
                                   SizeType n_surv_h1,
                                   SizeType ntrials_h1,
                                   float threshold,
                                   float nbranches) {
    const float success_h0 =
        static_cast<float>(n_surv_h0) / static_cast<float>(ntrials_h0);
    const float success_h1 =
        static_cast<float>(n_surv_h1) / static_cast<float>(ntrials_h1);
    return state_cur.gen_next(threshold, success_h0, success_h1, nbranches);
}

// The state transition_state() returns, from survivor counts only: no
// folds are copied.
State transition_state_only(const State& state_cur,
                            const FoldsType& folds_cur,
                            float threshold,
                            float nbranches) {
    const auto ntrials_h0 = folds_cur.folds_h0->ntrials();
    const auto ntrials_h1 = folds_cur.folds_h1->ntrials();
    const auto scores_h0  = folds_cur.scores_h0->data();
    const auto scores_h1  = folds_cur.scores_h1->data();
    SizeType n_surv_h0    = 0;
    for (SizeType i = 0; i < ntrials_h0; ++i) {
        n_surv_h0 += scores_h0[i] > threshold ? 1 : 0;
    }
    // None passed: the best stands in, at the resolution of one trial
    n_surv_h0          = std::max<SizeType>(n_surv_h0, 1);
    SizeType n_surv_h1 = 0;
    for (SizeType i = 0; i < ntrials_h1; ++i) {
        n_surv_h1 += scores_h1[i] > threshold ? 1 : 0;
    }
    return next_state(state_cur, n_surv_h0, ntrials_h0, n_surv_h1, ntrials_h1,
                      threshold, nbranches);
}

std::pair<State, FoldsType>
transition_state(const State& state_cur,
                 const FoldsType& folds_cur,
                 float threshold,
                 float nbranches,
                 DualPoolFoldManager& manager,
                 search::TimerStats::TimerMap* thread_timers = nullptr) {
    error_check::check(folds_cur.has_scores(),
                       "transition_state requires pre-computed scores");

    timing::SimpleTimer timer;
    if (thread_timers != nullptr) {
        timer.start();
    }

    const auto ntrials_h0 = folds_cur.folds_h0->ntrials();
    const auto ntrials_h1 = folds_cur.folds_h1->ntrials();
    const auto nbins      = folds_cur.folds_h0->nbins();
    const float variance  = folds_cur.folds_h0->variance();

    // Grab a full pool slot; logical size is set after compaction below.
    // Cannot prune sim_folds in place: the same parent is shared across many
    // threshold transitions in run_segment_improved.
    auto folds_h0_out = manager.allocate(ntrials_h0, variance);
    auto folds_h1_out = manager.allocate(ntrials_h1, variance);

    const auto h0_in     = folds_cur.folds_h0->data();
    const auto h1_in     = folds_cur.folds_h1->data();
    const auto scores_h0 = folds_cur.scores_h0->data();
    const auto scores_h1 = folds_cur.scores_h1->data();
    auto const h0_out    = folds_h0_out->data();
    auto const h1_out    = folds_h1_out->data();

    SizeType n_surv_h0 = 0;
    for (SizeType i = 0; i < ntrials_h0; ++i) {
        if (scores_h0[i] > threshold) {
            const auto in_offset  = i * nbins;
            const auto out_offset = n_surv_h0 * nbins;
            std::copy_n(h0_in.begin() + static_cast<IndexType>(in_offset),
                        nbins,
                        h0_out.begin() + static_cast<IndexType>(out_offset));
            ++n_surv_h0;
        }
    }
    // None passed: the best stands in, at the resolution of one trial
    if (n_surv_h0 == 0) {
        const auto ibest = static_cast<SizeType>(std::distance(
            scores_h0.begin(), std::ranges::max_element(scores_h0)));
        std::copy_n(h0_in.begin() + static_cast<IndexType>(ibest * nbins),
                    nbins, h0_out.begin());
        n_surv_h0 = 1;
    }

    SizeType n_surv_h1 = 0;
    for (SizeType i = 0; i < ntrials_h1; ++i) {
        if (scores_h1[i] > threshold) {
            const auto in_offset  = i * nbins;
            const auto out_offset = n_surv_h1 * nbins;
            std::copy_n(h1_in.begin() + static_cast<IndexType>(in_offset),
                        nbins,
                        h1_out.begin() + static_cast<IndexType>(out_offset));
            ++n_surv_h1;
        }
    }

    folds_h0_out->set_ntrials(n_surv_h0);
    folds_h1_out->set_ntrials(n_surv_h1);

    if (thread_timers != nullptr) {
        (*thread_timers)["io"] += timer.stop();
    }

    // Persistent storage only needs pruned folds; scores are stage-local.
    return {next_state(state_cur, n_surv_h0, ntrials_h0, n_surv_h1, ntrials_h1,
                       threshold, nbranches),
            FoldsType{std::move(folds_h0_out), std::move(folds_h1_out)}};
}

FoldsType
simulate_and_score(const FoldsType& folds_cur,
                   std::span<const float> profile,
                   const StreamKey& key,
                   DualPoolFoldManager& manager,
                   ThreadLocalBuffers& buffers,
                   std::span<const SizeType> box_score_widths,
                   float bias_snr,
                   float var_add,
                   SizeType ntrials,
                   search::TimerStats::TimerMap* thread_timers  = nullptr,
                   const detail::DtsDoubleScorer* double_scorer = nullptr,
                   const detail::DtsWlseScorer* wlse_scorer     = nullptr,
                   float wlse_tau                               = 0.0F) {
    auto rng_h0 = key.stream(0);
    auto rng_h1 = key.stream(1);
    timing::SimpleTimer timer;

    auto folds_h0 =
        simulate_folds(*folds_cur.folds_h0, profile, rng_h0, manager, buffers,
                       0.0F, var_add, ntrials, thread_timers);
    if (thread_timers != nullptr) {
        timer.start();
    }
    auto scores_h0 = manager.allocate_scores(folds_h0->ntrials());
    if (thread_timers != nullptr) {
        (*thread_timers)["io"] += timer.stop();
        timer.start();
    }
    if (double_scorer != nullptr) {
        double_scorer->score_batch(folds_h0->data(), scores_h0->data(),
                                   folds_h0->ntrials(),
                                   std::sqrt(folds_h0->variance()),
                                   /*nthreads=*/1);
    } else if (wlse_scorer != nullptr) {
        wlse_scorer->score_batch(folds_h0->data(), scores_h0->data(),
                                 folds_h0->ntrials(),
                                 std::sqrt(folds_h0->variance()), wlse_tau,
                                 /*nthreads=*/1);
    } else {
        detection::snr_boxcar_2d_max(folds_h0->data(), box_score_widths,
                                     scores_h0->data(), folds_h0->ntrials(),
                                     folds_h0->nbins(),
                                     std::sqrt(folds_h0->variance()));
    }
    if (thread_timers != nullptr) {
        (*thread_timers)["add_score"] += timer.stop();
    }

    auto folds_h1 =
        simulate_folds(*folds_cur.folds_h1, profile, rng_h1, manager, buffers,
                       bias_snr, var_add, ntrials, thread_timers);
    if (thread_timers != nullptr) {
        timer.start();
    }
    auto scores_h1 = manager.allocate_scores(folds_h1->ntrials());
    if (thread_timers != nullptr) {
        (*thread_timers)["io"] += timer.stop();
        timer.start();
    }
    if (double_scorer != nullptr) {
        double_scorer->score_batch(folds_h1->data(), scores_h1->data(),
                                   folds_h1->ntrials(),
                                   std::sqrt(folds_h1->variance()),
                                   /*nthreads=*/1);
    } else if (wlse_scorer != nullptr) {
        wlse_scorer->score_batch(folds_h1->data(), scores_h1->data(),
                                 folds_h1->ntrials(),
                                 std::sqrt(folds_h1->variance()), wlse_tau,
                                 /*nthreads=*/1);
    } else {
        detection::snr_boxcar_2d_max(folds_h1->data(), box_score_widths,
                                     scores_h1->data(), folds_h1->ntrials(),
                                     folds_h1->nbins(),
                                     std::sqrt(folds_h1->variance()));
    }
    if (thread_timers != nullptr) {
        (*thread_timers)["add_score"] += timer.stop();
    }

    return FoldsType{std::move(folds_h0), std::move(folds_h1),
                     std::move(scores_h0), std::move(scores_h1)};
}

std::pair<State, FoldsType>
gen_next_using_surv_prob(const State& state_cur,
                         const FoldsType& folds_cur,
                         float surv_prob_h0,
                         float nbranches,
                         float bias_snr,
                         std::span<const float> profile,
                         std::span<const SizeType> box_score_widths,
                         const StreamKey& key,
                         DualPoolFoldManager& manager,
                         ThreadLocalBuffers& buffers,
                         BoxcarWidthsCache& box_cache,
                         search::TimerStats::TimerMap& thread_timers,
                         float var_add    = 1.0F,
                         SizeType ntrials = 1024) {
    auto rng_h0 = key.stream(0);
    auto rng_h1 = key.stream(1);
    auto folds_h0_sim =
        simulate_folds(*folds_cur.folds_h0, profile, rng_h0, manager, buffers,
                       0.0F, var_add, ntrials);
    auto const scores_h0 =
        std::span(buffers.scores).first(folds_h0_sim->ntrials());
    detection::snr_boxcar_2d_max(folds_h0_sim->data(), box_score_widths,
                                 scores_h0, folds_h0_sim->ntrials(),
                                 folds_h0_sim->nbins(),
                                 std::sqrt(folds_h0_sim->variance()));
    const auto threshold_h0 =
        compute_threshold_survival(scores_h0, surv_prob_h0);
    const auto folds_h0_sim_ntrials = folds_h0_sim->ntrials();
    prune_folds(*folds_h0_sim, scores_h0, threshold_h0);
    const auto success_h0 = static_cast<float>(folds_h0_sim->ntrials()) /
                            static_cast<float>(folds_h0_sim_ntrials);

    auto [folds_h1_pruned, success_h1] = simulate_score_prune_fused(
        *folds_cur.folds_h1, profile, rng_h1, manager, buffers, box_cache,
        threshold_h0, thread_timers, /*keep_best=*/false, bias_snr, var_add,
        ntrials);

    const auto state_next =
        state_cur.gen_next(threshold_h0, success_h0, success_h1, nbranches);
    return {state_next,
            FoldsType{std::move(folds_h0_sim), std::move(folds_h1_pruned)}};
}

float unit_interval(math::PCG32& rng) noexcept {
    return static_cast<float>(rng() >> 8U) * (1.0F / 16777216.0F);
}

void fill_standard_normals(math::PCG32& rng,
                           float* dst,
                           SizeType n,
                           float stddev) {
    math::NormalSampler::generate(rng, std::span<float>(dst, n), 0.0F, stddev);
}

// Create a compound type for State
HighFive::CompoundType create_compound_state() {
    return {
        {"success_h0", HighFive::create_datatype<float>()},
        {"success_h1", HighFive::create_datatype<float>()},
        {"complexity", HighFive::create_datatype<float>()},
        {"complexity_cumul", HighFive::create_datatype<float>()},
        {"success_h1_cumul", HighFive::create_datatype<float>()},
        {"nbranches", HighFive::create_datatype<float>()},
        {"threshold", HighFive::create_datatype<float>()},
        {"cost", HighFive::create_datatype<float>()},
        {"threshold_prev", HighFive::create_datatype<float>()},
        {"success_h1_cumul_prev", HighFive::create_datatype<float>()},
        {"is_empty", HighFive::create_datatype<bool>()},
    };
}

void warn_threshold_saturation(std::span<const float> path,
                               std::span<const float> thresholds,
                               std::string_view who) {
    if (path.empty() || thresholds.empty()) {
        return;
    }
    const float ceiling = thresholds.back();
    for (SizeType s = 0; s < path.size(); ++s) {
        if (path[s] >= ceiling - 1e-5F) {
            spdlog::warn(
                "{}: selected threshold at stage {} ({:.4f}) saturates the "
                "threshold grid ceiling ({:.4f})",
                who, s, path[s], ceiling);
            return;
        }
    }
}

void warn_under_matched_boxcar(std::span<const SizeType> widths,
                               float ref_ducy,
                               SizeType nbins,
                               float s0) {
    if (widths.empty()) {
        return;
    }
    const double fwhm_bins = static_cast<double>(ref_ducy) *
                             static_cast<double>(nbins) *
                             std::sqrt(std::numbers::ln2 / std::numbers::ln10);
    if (static_cast<double>(widths.back()) < 1.2 * fwhm_bins) {
        spdlog::warn(
            "DynamicThresholdScheme: max boxcar width {} is narrower than "
            "1.2 * FWHM ({:.2f} bins for ref_ducy={:.3g}, nbins={}); "
            "profile boxcar S/N s0={:.4f} may be under-matched "
            "(increase ducy_max)",
            widths.back(), 1.2 * fwhm_bins, ref_ducy, nbins, s0);
    }
}

float compute_bias_snr(float snr_final, float profile_s0, SizeType nstages) {
    const float eff_snr =
        (profile_s0 == 1.0F)
            ? snr_final
            : static_cast<float>(static_cast<double>(snr_final) /
                                 static_cast<double>(profile_s0));
    return eff_snr / static_cast<float>(std::sqrt(nstages + 1));
}

// CPU-specific implementation
class ThresholdsCpuEngine final : public detail::ThresholdsEngine {
public:
    ThresholdsCpuEngine(
        std::span<const float> branching_pattern,
        float ref_ducy,
        SizeType nbins,
        SizeType ntrials,
        SizeType nprobs,
        float prob_min,
        float snr_final,
        SizeType nthresholds,
        float ducy_max,
        float wtsp,
        float beam_width,
        SizeType trials_start,
        std::string_view mode,
        int nthreads,
        std::optional<uint64_t> seed,
        bool simulate,
        std::string_view guess,
        float /*min_pd*/,
        float /*w_terminal*/,
        ScoreMode score_mode = ScoreMode::kBoxcarGlrt,
        std::optional<DoubleProfileSpec> double_profile = std::nullopt,
        float wlse_tau_scale                            = 1.0F,
        std::span<const float> wlse_priors              = {})
        : m_branching_pattern(branching_pattern.begin(),
                              branching_pattern.end()),
          m_ref_ducy(ref_ducy),
          m_snr_final(snr_final),
          m_ntrials(ntrials),
          m_ducy_max(ducy_max),
          m_wtsp(wtsp),
          m_beam_width(beam_width),
          m_trials_start(trials_start),
          m_mode(dynamic_threshold_mode_from_string(mode)),
          m_nthreads(nthreads),
          m_score_mode(score_mode),
          m_wlse_tau_scale(wlse_tau_scale),
          m_simulate(simulate),
          m_guess(guess) {
        detail::validate_wlse_mode_compat(
            m_score_mode, static_cast<double>(wlse_tau_scale), wlse_priors);
        const auto beam_guess = detail::beam_guess_from_string(guess);
        if (m_mode != DynamicThresholdMode::kImproved) {
            // make_thresholds_cpu builds mode 'shared' with its own engine;
            // 'descent' uses an evaluation-only 'improved' engine.
            throw std::logic_error("ThresholdsCpuEngine: mode 'improved' only");
        }
        if (m_branching_pattern.empty()) {
            throw std::invalid_argument("Branching pattern is empty");
        }
        if (m_simulate) {
            // The checks of every backend's search (evaluation-only engines
            // take any grid).
            detail::validate_scheme_inputs(
                {.branching_pattern = m_branching_pattern,
                 .ref_ducy          = ref_ducy,
                 .ducy_max          = ducy_max,
                 .wtsp              = wtsp,
                 .beam_width        = beam_width,
                 .prob_min          = prob_min,
                 .snr_final         = snr_final,
                 .nbins             = nbins,
                 .ntrials           = ntrials,
                 .nprobs            = nprobs,
                 .nthresholds       = nthresholds,
                 .batch_size        = 1},
                "ThresholdsCpu");
        } else {
            // Evaluation only (any grid, one stage allowed): the signal and
            // noise the engine simulates must still be well defined.
            detail::validate_signal_inputs(
                {.branching_pattern = m_branching_pattern,
                 .ref_ducy          = ref_ducy,
                 .ducy_max          = ducy_max,
                 .wtsp              = wtsp,
                 .beam_width        = beam_width,
                 .prob_min          = prob_min,
                 .snr_final         = snr_final,
                 .nbins             = nbins,
                 .ntrials           = ntrials,
                 .nprobs            = nprobs,
                 .nthresholds       = nthresholds,
                 .batch_size        = 1},
                1, "ThresholdsCpu");
        }
        m_profile.assign(nbins, 0.0F);
        if (double_profile.has_value()) {
            detail::generate_double_folded_profile(m_profile, nbins,
                                                   *double_profile);
        } else {
            detail::fill_erf_dts_profile(m_profile, nbins, ref_ducy);
        }
        m_probs   = detail::compute_probs(nprobs, prob_min);
        m_nprobs  = m_probs.size();
        m_nbins   = m_profile.size();
        m_nstages = m_branching_pattern.size();
        m_box_score_widths =
            detection::generate_box_width_trials(m_nbins, m_ducy_max, m_wtsp);
        m_nthreads    = std::max(m_nthreads, 1);
        m_timer_stats = search::TimerStats(m_nthreads);

        m_profile_s0 = detail::compute_dts_profile_s0(
            std::span<const float>(m_profile).first(m_nbins),
            m_box_score_widths);
        if (!double_profile.has_value()) {
            warn_under_matched_boxcar(m_box_score_widths, m_ref_ducy, m_nbins,
                                      m_profile_s0);
        }
        if (m_score_mode == ScoreMode::kDoubleBoxcarGlrt) {
            m_double_c2 = detail::lookup_double_c2(m_nbins, m_box_score_widths,
                                                   /*multi_stage=*/true);
            m_double_scorer = detail::DtsDoubleScorer(
                m_nbins, m_box_score_widths, m_double_c2);
            const float amp = detail::compute_dts_double_amplitude(
                std::span<const float>(m_profile).first(m_nbins),
                m_box_score_widths, snr_final, m_double_c2);
            m_bias_snr = amp / static_cast<float>(std::sqrt(m_nstages + 1));
        } else {
            if (is_wlse_score_mode(m_score_mode)) {
                m_wlse_priors = detail::compute_wlse_priors(
                    m_nbins, m_box_score_widths, m_score_mode, wlse_priors);
                m_wlse_scorer = detail::DtsWlseScorer(
                    m_nbins, m_box_score_widths, m_wlse_priors);
            }
            m_bias_snr = compute_bias_snr(snr_final, m_profile_s0, m_nstages);
        }
        m_seed = seed.value_or(std::random_device{}());
        if (beam_guess == detail::BeamGuess::kWindow) {
            // Data-driven beam: every threshold a feasible path may use, and
            // all transitions between consecutive beams (see run()).
            const auto pilot = simulate_h1_scores(
                detail::kWindowTrials, detail::derive_seed(m_seed, kPilotSalt));
            const auto last_row = std::span(pilot).subspan(
                (m_nstages - 1) * detail::kWindowTrials, detail::kWindowTrials);
            std::vector<float> last_sorted(last_row.begin(), last_row.end());
            const SizeType p99_idx = std::min(
                static_cast<SizeType>(std::floor(
                    0.99 * static_cast<double>(detail::kWindowTrials))),
                detail::kWindowTrials - 1);
            std::ranges::nth_element(last_sorted,
                                     last_sorted.begin() +
                                         static_cast<std::ptrdiff_t>(p99_idx));
            const float pilot_h1_p99 = last_sorted[p99_idx];
            m_thresholds             = detail::compute_thresholds(
                0.1F, std::max(snr_final + 5.0F, pilot_h1_p99), nthresholds);
            m_nthresholds = m_thresholds.size();
            m_beam        = detail::window_scheme(pilot, detail::kWindowTrials,
                                                  m_nstages, m_probs.front());
            m_guess_path.resize(m_nstages);
            std::ranges::transform(
                m_beam.lo, m_beam.hi, m_guess_path.begin(),
                [](float lo, float hi) { return 0.5F * (lo + hi); });
            m_all_transitions = true;
        } else {
            // The pilot's signal scores do not depend on the threshold grid,
            // so they come first and lift its ceiling as in the window beam.
            std::vector<float> pilot;
            float grid_max = snr_final + 5.0F;
            if (beam_guess == detail::BeamGuess::kPilot) {
                pilot =
                    simulate_h1_scores(detail::kPilotGuessTrials,
                                       detail::derive_seed(m_seed, kPilotSalt));
                grid_max = std::max(
                    grid_max, detail::last_stage_h1_p99(
                                  pilot, detail::kPilotGuessTrials, m_nstages));
            }
            m_thresholds =
                detail::compute_thresholds(0.1F, grid_max, nthresholds);
            m_nthresholds = m_thresholds.size();
            if (beam_guess == detail::BeamGuess::kPilot) {
                m_guess_path = detail::pilot_guess_scheme(
                    pilot, detail::kPilotGuessTrials, m_branching_pattern,
                    m_trials_start);
            } else {
                m_guess_path = detail::guess_scheme(
                    m_nstages, snr_final, m_branching_pattern, m_trials_start);
            }
            m_beam = detail::centred_beam(m_guess_path, m_beam_width,
                                          m_thresholds.back());
        }

        m_states.resize(m_nstages * m_nthresholds * m_nprobs, State{});
        // An evaluation-only engine needs neither the pools nor stage 0.
        if (m_simulate) {
            const auto [fold_slots_per_pool, score_slots_per_pool] =
                compute_max_allocations_needed();
            m_manager = std::make_unique<DualPoolFoldManager>(
                m_nbins, m_ntrials, fold_slots_per_pool, score_slots_per_pool);
            const auto pool_memory_size = m_manager->get_memory_size();
            const auto pool_memory_size_gb =
                static_cast<float>(pool_memory_size) / 1024.0F / 1024.0F /
                1024.0F;
            spdlog::debug(
                "Pre-allocated 2 fold pools of {} slots and 2 score pools "
                "of {} slots ({:.2f} GB)",
                fold_slots_per_pool, score_slots_per_pool, pool_memory_size_gb);
            m_folds_current.resize(m_nthresholds * m_nprobs);
            m_folds_next.resize(m_nthresholds * m_nprobs);
            init_states_improved();
        }
    }
    ~ThresholdsCpuEngine() override                                = default;
    ThresholdsCpuEngine(const ThresholdsCpuEngine&)                = delete;
    ThresholdsCpuEngine& operator=(const ThresholdsCpuEngine&)     = delete;
    ThresholdsCpuEngine(ThresholdsCpuEngine&&) noexcept            = delete;
    ThresholdsCpuEngine& operator=(ThresholdsCpuEngine&&) noexcept = delete;

    // Getters
    std::vector<float> get_branching_pattern() const override {
        return m_branching_pattern;
    }
    std::vector<float> get_profile() const override { return m_profile; }
    std::vector<float> get_thresholds() const override { return m_thresholds; }
    std::vector<float> get_probs() const override { return m_probs; }
    SizeType get_nstages() const override { return m_nstages; }
    SizeType get_nthresholds() const override { return m_nthresholds; }
    SizeType get_nprobs() const override { return m_nprobs; }
    std::vector<SizeType> get_box_score_widths() const override {
        return m_box_score_widths;
    }
    std::vector<State> get_states() const override {
        check_simulate("get_states");
        return m_states;
    }

    std::vector<float> get_best_path_thresholds(float min_pd) const override {
        check_simulate("get_best_path_thresholds");
        auto path = detail::get_best_path_thresholds(
            std::span<const State>(m_states.data(), m_states.size()),
            m_thresholds, m_probs, m_nstages, m_nthresholds, m_nprobs, min_pd);
        warn_threshold_saturation(path, m_thresholds, "ThresholdsCpu");
        return path;
    }

    // Methods
    void run(SizeType thres_neigh, bool show_progress) override {
        check_simulate("run");
        const auto mode_label = mode_to_string(m_mode);
        spdlog::debug("Running dynamic threshold scheme ({} mode)", mode_label);

        m_timer_stats.reset();
        timing::SimpleTimer total_timer;
        total_timer.start();

        const SizeType neigh = m_all_transitions ? m_nthresholds : thres_neigh;
        // "window" beam: a first pass ranks cell candidates by cost so far;
        // the second ranks them by cost so far plus the first pass's cost
        // to go of their noise survivors (detail::cost_to_go_scheme).
        m_cost_to_go.clear();
        run_pass(neigh, show_progress);
        if (m_all_transitions) {
            m_cost_to_go =
                detail::cost_to_go_scheme(m_states, m_thresholds, m_probs,
                                          m_nstages, m_nthresholds, m_nprobs);
            if (!m_cost_to_go.empty()) {
                run_pass(neigh, show_progress);
            }
        }

        detail::warn_empty_stages(m_states, m_nstages, m_nthresholds, m_nprobs,
                                  "ThresholdsCpu");
        const float total_time = total_timer.stop();
        spdlog::info("Dynamic threshold scheme complete: {}",
                     m_timer_stats.summary(total_time));
    }

    // One forward pass into m_states. Every pass after the first starts
    // from a fresh grid (stage 0 draws the same streams again).
    void run_pass(SizeType neigh, bool show_progress) {
        if (m_has_run) {
            for (auto& folds : m_folds_current) {
                folds.invalidate();
            }
            for (auto& folds : m_folds_next) {
                folds.invalidate();
            }
            std::ranges::fill(m_states, State{});
            init_states_improved();
        }
        m_has_run = true;
        progress::ProgressTracker bar("Computing scheme", m_nstages - 1,
                                      show_progress);
        for (SizeType istage = 1; istage < m_nstages; ++istage) {
            loki::check_interrupt();
            run_segment_improved(istage, neigh);
            m_manager->swap_pools();
            std::swap(m_folds_current, m_folds_next);
            for (auto& fold_opt : m_folds_next) {
                fold_opt.invalidate();
            }
            bar.set_progress(istage);
        }
        bar.mark_as_completed();
    }

    // Save
    std::string save(const std::string& outdir) const override {
        check_simulate("save");
        const std::filesystem::path filebase = fmt::format(
            "dynscheme_{}_nstages_{:03d}_nthresh_{:03d}_nprobs_{:03d}_"
            "ntrials_{:04d}_snr_{:04.1f}_ducy_{:04.2f}_beam_{:03.1f}.h5",
            mode_to_string(m_mode), m_nstages, m_nthresholds, m_nprobs,
            m_ntrials, m_snr_final, m_ref_ducy, m_beam_width);
        std::filesystem::create_directories(outdir);
        const std::filesystem::path filepath =
            std::filesystem::path(outdir) / filebase;
        HighFive::File file(filepath, HighFive::File::Overwrite);
        // Save simple attributes
        file.createAttribute("ntrials", m_ntrials);
        file.createAttribute("snr_final", m_snr_final);
        file.createAttribute("profile_boxcar_s0", m_profile_s0);
        file.createAttribute("ref_ducy", m_ref_ducy);
        file.createAttribute("ducy_max", m_ducy_max);
        file.createAttribute("wtsp", m_wtsp);
        file.createAttribute("beam_width", m_beam_width);
        file.createAttribute("mode", mode_to_string(m_mode));
        file.createAttribute("score_mode",
                             std::string(detection::to_string(m_score_mode)));
        file.createAttribute("double_c2", m_double_c2);
        if (is_wlse_score_mode(m_score_mode)) {
            file.createAttribute("wlse_tau_scale", m_wlse_tau_scale);
            file.createDataSet("wlse_priors", m_wlse_priors);
        }
        file.createAttribute("guess", m_guess);
        file.createAttribute("seed", m_seed);
        file.createAttribute("nthreads", m_nthreads);

        // Create dataset creation property list and enable compression
        HighFive::DataSetCreateProps props;
        props.add(HighFive::Chunking(std::vector<hsize_t>{1024}));
        props.add(HighFive::Deflate(9));

        // Save arrays
        file.createDataSet("branching_pattern", m_branching_pattern);
        file.createDataSet("profile", m_profile);
        file.createDataSet("thresholds", m_thresholds);
        file.createDataSet("probs", m_probs);
        file.createDataSet("guess_path", m_guess_path);
        file.createDataSet("beam_lo", m_beam.lo);
        file.createDataSet("beam_hi", m_beam.hi);
        // Define the 3D dataspace for states
        std::vector<SizeType> dims = {m_nstages, m_nthresholds, m_nprobs};
        HighFive::DataSetCreateProps props_states;
        std::vector<hsize_t> const chunk_dims(dims.begin(), dims.end());
        props_states.add(HighFive::Chunking(chunk_dims));
        auto dataset =
            file.createDataSet("states", HighFive::DataSpace(dims),
                               create_compound_state(), props_states);
        dataset.write_raw(m_states.data());
        spdlog::info("Saved dynamic threshold scheme to {}", filepath.string());
        return filepath.string();
    }

    std::vector<State> evaluate(std::span<const float> thresholds,
                                SizeType ntrials,
                                std::optional<uint64_t> seed,
                                bool h0_only) const override {
        return evaluate_impl(thresholds, ntrials,
                             seed.value_or(std::random_device{}()), h0_only);
    }

    uint64_t get_seed() const override { return m_seed; }

    std::vector<float> simulate_h1_scores(SizeType ntrials,
                                          uint64_t seed) const override {
        if (ntrials == 0 || ntrials > (SizeType{1} << 20U)) {
            throw std::invalid_argument(
                "DynamicThresholdScheme::simulate_h1_scores: ntrials must be "
                "in [1, 2^20]");
        }
        std::vector<float> h1_scores(m_nstages * ntrials, 0.0F);
        run_h1_trials(ntrials, seed, &h1_scores, {}, 0.0F, nullptr);
        return h1_scores;
    }

    std::vector<float> h1_margins_above(std::span<const float> thresholds,
                                        float min_margin,
                                        SizeType n,
                                        uint64_t seed) const override {
        detail::check_schedule(thresholds, m_nstages, n,
                               "DynamicThresholdScheme::h1_margins_above");
        std::vector<float> margins(n, std::numeric_limits<float>::max());
        run_h1_trials(n, seed, nullptr, thresholds, min_margin, &margins);
        return margins;
    }

    SizeType count_h1_survivors(std::span<const float> thresholds,
                                SizeType n,
                                uint64_t seed) const override {
        detail::check_schedule(thresholds, m_nstages, n,
                               "DynamicThresholdScheme::count_h1_survivors");
        return run_h1_trials(n, seed, nullptr, thresholds, 0.0F, nullptr);
    }

    detail::NoiseGenealogy
    simulate_h0_genealogy(std::span<const float> thresholds,
                          SizeType ntrials,
                          uint64_t seed) const override {
        detail::NoiseGenealogy genealogy;
        genealogy.ntrials = ntrials;
        genealogy.scores.assign(m_nstages * ntrials, 0.0F);
        genealogy.parent.assign(m_nstages * ntrials, 0U);
        genealogy.pass_rate.assign(m_nstages, 0.0);
        evaluate_impl(thresholds, ntrials, seed, true, &genealogy);
        return genealogy;
    }

    detail::PairedAuditResult paired_union_audit(std::span<const float> base,
                                                 std::span<const float> trial,
                                                 double r,
                                                 double w_terminal,
                                                 SizeType ntrials,
                                                 uint64_t seed) const override {
        detail::check_schedule(base, m_nstages, ntrials,
                               "ThresholdsCpu::paired_union_audit");
        detail::check_schedule(trial, m_nstages, ntrials,
                               "ThresholdsCpu::paired_union_audit");
        detail::PairedAuditAccumulator acc(m_branching_pattern, r, w_terminal,
                                           ntrials);
        const auto n_u       = static_cast<uint32_t>(ntrials);
        const SizeType nbins = m_nbins;
        const int nthreads   = m_nthreads;
        std::vector<float> folds(ntrials * nbins, 0.0F);
        std::vector<float> generated(ntrials * nbins, 0.0F);
        std::vector<float> noise(ntrials * nbins, 0.0F);
        std::vector<float> scores(ntrials, 0.0F);

        std::vector<uint8_t> alive(ntrials, 3U);
        std::vector<uint32_t> root(ntrials);
        std::iota(root.begin(), root.end(), 0U);

        std::vector<float> next_folds(ntrials * nbins, 0.0F);
        std::vector<uint8_t> next_alive(ntrials, 0U);
        std::vector<uint32_t> next_root(ntrials, 0U);
        std::vector<uint32_t> surv_idx(ntrials, 0U);

        const auto n_items = static_cast<std::int64_t>(ntrials);
        // NOLINTNEXTLINE(openmp-use-default-none): clauses cannot name members
#pragma omp parallel for num_threads(nthreads)
        for (std::int64_t item = 0; item < n_items; ++item) {
            init_eval_fold(seed, 0U, static_cast<uint32_t>(item),
                           folds.data() +
                               (static_cast<SizeType>(item) * nbins));
        }

        float var_in = 1.0F;
        for (SizeType istage = 0; istage < m_nstages; ++istage) {
            loki::check_interrupt();
            const auto stage = static_cast<uint32_t>(istage);
            // NOLINTNEXTLINE(openmp-use-default-none): clauses cannot name members
#pragma omp parallel for num_threads(nthreads)
            for (std::int64_t item = 0; item < n_items; ++item) {
                const auto trial_u = static_cast<uint32_t>(item);
                advance_eval_fold(
                    seed, stage, 0U, trial_u,
                    folds.data() + (static_cast<SizeType>(item) * nbins),
                    noise.data() + (static_cast<SizeType>(item) * nbins),
                    generated.data() + (static_cast<SizeType>(item) * nbins));
            }
            const float stdnoise = std::sqrt(var_in + 1.0F);
            if (m_score_mode == ScoreMode::kDoubleBoxcarGlrt) {
                m_double_scorer.score_batch(generated, scores, ntrials,
                                            stdnoise, nthreads);
            } else if (is_wlse_score_mode(m_score_mode)) {
                const float tau = detail::wlse_stage_tau(
                    m_snr_final, istage, m_nstages, m_wlse_tau_scale);
                m_wlse_scorer.score_batch(generated, scores, ntrials, stdnoise,
                                          tau, nthreads);
            } else {
                detection::detail::snr_boxcar_2d_max_cpu(
                    generated, m_box_score_widths, scores, ntrials, nbins,
                    stdnoise, nthreads);
            }

            const float th0 = base[istage];
            const float th1 = trial[istage];
            uint32_t k_u    = 0;
            for (SizeType i = 0; i < ntrials; ++i) {
                const float sc     = scores[i];
                const uint8_t pass = static_cast<uint8_t>((sc > th0 ? 1U : 0U) |
                                                          (sc > th1 ? 2U : 0U));
                const uint8_t bits = static_cast<uint8_t>(alive[i] & pass);
                alive[i]           = bits;
                if (bits != 0U) {
                    surv_idx[k_u++] = static_cast<uint32_t>(i);
                }
            }
            const SizeType k = acc.add_stage(istage, alive, root);
            if (k == 0 || istage + 1 == m_nstages) {
                break;
            }

            // Keep one copy of every union survivor in [0, k), refill [k, N)
            // i.i.d. with keyed streams matching evaluate_impl().
            for (uint32_t j = 0; j < k_u; ++j) {
                const uint32_t src = surv_idx[j];
                std::copy_n(
                    generated.data() + (static_cast<SizeType>(src) * nbins),
                    nbins,
                    next_folds.data() + (static_cast<SizeType>(j) * nbins));
                next_alive[j] = alive[src];
                next_root[j]  = root[src];
            }
            for (uint32_t j = k_u; j < n_u; ++j) {
                auto boot =
                    math::make_keyed_pcg32(seed, 3U, stage + 1U, 0U, 0U, j);
                const float draw    = unit_interval(boot);
                const uint32_t slot = std::min(
                    static_cast<uint32_t>(draw * static_cast<float>(k_u)),
                    k_u - 1U);
                const uint32_t src = surv_idx[slot];
                std::copy_n(
                    generated.data() + (static_cast<SizeType>(src) * nbins),
                    nbins,
                    next_folds.data() + (static_cast<SizeType>(j) * nbins));
                next_alive[j] = alive[src];
                next_root[j]  = root[src];
            }
            folds.swap(next_folds);
            alive.swap(next_alive);
            root.swap(next_root);
            var_in += 1.0F;
        }
        return acc.finish();
    }

    std::vector<SizeType>
    get_current_thresholds_idx(SizeType istage) const override {
        return detail::beam_indices(m_thresholds, m_beam.lo[istage],
                                    m_beam.hi[istage]);
    }

private:
    /// Initial fold for one evaluation trial (shared by evaluate_impl and
    /// run_h1_trials so RNG stream keys and signal bias live in one place).
    void init_eval_fold(uint64_t eval_seed,
                        uint32_t branch,
                        uint32_t trial,
                        float* dst) const {
        auto rng = math::make_keyed_pcg32(eval_seed, 0U, 0U, 0U, branch, trial);
        fill_standard_normals(rng, dst, m_nbins, 1.0F);
        if (branch == 1U) {
            for (SizeType j = 0; j < m_nbins; ++j) {
                dst[j] += m_profile[j] * m_bias_snr;
            }
        }
    }

    /// One evaluation stage update for one trial (shared by evaluate_impl and
    /// run_h1_trials).
    void advance_eval_fold(uint64_t eval_seed,
                           uint32_t stage,
                           uint32_t branch,
                           uint32_t trial,
                           const float* in,
                           float* noise_buf,
                           float* out) const {
        auto rng =
            math::make_keyed_pcg32(eval_seed, 2U, stage, 0U, branch, trial);
        fill_standard_normals(rng, noise_buf, m_nbins, 1.0F);
        const float scale = (branch == 1U) ? m_bias_snr : 0.0F;
        for (SizeType j = 0; j < m_nbins; ++j) {
            out[j] = in[j] + noise_buf[j] + (scale * m_profile[j]);
        }
    }

    /// L2-tiled H1 trajectory evaluator: processes small tiles of trials per
    /// OpenMP thread instead of stage-wide ntrials x nbins matrices, sharing
    /// init_eval_fold / advance_eval_fold and snr_boxcar_2d_max_cpu with
    /// evaluate_impl() so every float is bit-identical under -ffast-math.
    /// Compacts dead trials within each tile when @p thresholds is non-empty.
    SizeType run_h1_trials(SizeType ntrials,
                           uint64_t eval_seed,
                           std::vector<float>* h1_scores,
                           std::span<const float> thresholds,
                           float min_margin,
                           std::vector<float>* margins) const {
        loki::check_interrupt();
        constexpr SizeType kTile = 64;
        const SizeType nbins     = m_nbins;
        const SizeType nstages   = m_nstages;
        const bool prune         = !thresholds.empty();
        SizeType survivors       = 0;
        const SizeType ntiles    = (ntrials + kTile - 1) / kTile;
        const auto ntiles_s      = static_cast<std::int64_t>(ntiles);

        // NOLINTNEXTLINE(openmp-use-default-none): spans and members captured
#pragma omp parallel num_threads(m_nthreads) reduction(+ : survivors)
        {
            std::vector<float> folds(kTile * nbins);
            std::vector<float> generated(kTile * nbins);
            std::vector<float> noise(kTile * nbins);
            std::vector<float> scores(kTile);
            const SizeType pc_len =
                m_score_mode == ScoreMode::kDoubleBoxcarGlrt
                    ? (nbins + m_double_scorer.max_k + 1)
                    : (is_wlse_score_mode(m_score_mode)
                           ? (nbins + m_wlse_scorer.max_k + 1)
                           : 0);
            std::vector<float> scratch_pc(pc_len);
            std::array<uint32_t, kTile> active_trial{};
            std::array<float, kTile> run_margin{};

#pragma omp for schedule(dynamic)
            for (std::int64_t tile_idx = 0; tile_idx < ntiles_s; ++tile_idx) {
                if (loki::interrupt_requested()) {
                    continue;
                }
                const SizeType base = static_cast<SizeType>(tile_idx) * kTile;
                SizeType n_act      = std::min(kTile, ntrials - base);
                for (SizeType k = 0; k < n_act; ++k) {
                    const auto trial_u = static_cast<uint32_t>(base + k);
                    active_trial[k]    = trial_u;
                    run_margin[k]      = std::numeric_limits<float>::max();
                    init_eval_fold(eval_seed, 1U, trial_u,
                                   folds.data() + (k * nbins));
                }

                float var_in = 1.0F;
                for (SizeType istage = 0; istage < nstages && n_act > 0;
                     ++istage) {
                    if (loki::interrupt_requested()) {
                        break;
                    }
                    const auto stage = static_cast<uint32_t>(istage);
                    for (SizeType k = 0; k < n_act; ++k) {
                        advance_eval_fold(eval_seed, stage, 1U, active_trial[k],
                                          folds.data() + (k * nbins),
                                          noise.data() + (k * nbins),
                                          generated.data() + (k * nbins));
                    }
                    const float stdnoise = std::sqrt(var_in + 1.0F);
                    if (m_score_mode == ScoreMode::kDoubleBoxcarGlrt) {
                        for (SizeType k = 0; k < n_act; ++k) {
                            scores[k] = m_double_scorer.score_one(
                                std::span<const float>(
                                    generated.data() + (k * nbins), nbins),
                                stdnoise, scratch_pc);
                        }
                    } else if (is_wlse_score_mode(m_score_mode)) {
                        const float tau = detail::wlse_stage_tau(
                            m_snr_final, istage, m_nstages, m_wlse_tau_scale);
                        for (SizeType k = 0; k < n_act; ++k) {
                            scores[k] = m_wlse_scorer.score_one(
                                std::span<const float>(
                                    generated.data() + (k * nbins), nbins),
                                stdnoise, tau, scratch_pc);
                        }
                    } else {
                        detection::detail::snr_boxcar_2d_max_cpu(
                            std::span<const float>(generated.data(),
                                                   n_act * nbins),
                            m_box_score_widths,
                            std::span<float>(scores.data(), n_act), n_act,
                            nbins, stdnoise, /*nthreads=*/1);
                    }

                    if (h1_scores != nullptr) {
                        for (SizeType k = 0; k < n_act; ++k) {
                            (*h1_scores)[(istage * ntrials) + active_trial[k]] =
                                scores[k];
                        }
                    }
                    if (!prune) {
                        folds.swap(generated);
                    } else {
                        const float thr   = thresholds[istage];
                        SizeType next_act = 0;
                        for (SizeType k = 0; k < n_act; ++k) {
                            const float m =
                                std::min(run_margin[k], scores[k] - thr);
                            if (m <= min_margin) {
                                if (margins != nullptr) {
                                    (*margins)[active_trial[k]] = m;
                                }
                            } else {
                                active_trial[next_act] = active_trial[k];
                                run_margin[next_act]   = m;
                                std::copy_n(generated.data() + (k * nbins),
                                            nbins,
                                            folds.data() + (next_act * nbins));
                                ++next_act;
                            }
                        }
                        n_act = next_act;
                    }
                    var_in += 1.0F;
                }
                if (prune) {
                    if (margins != nullptr) {
                        for (SizeType k = 0; k < n_act; ++k) {
                            (*margins)[active_trial[k]] = run_margin[k];
                        }
                    }
                    for (SizeType k = 0; k < n_act; ++k) {
                        if (run_margin[k] > 0.0F) {
                            ++survivors;
                        }
                    }
                }
            }
        }
        loki::check_interrupt();
        return survivors;
    }

    /// evaluate(); @p h0_only skips the H1 branch (success_h1 = 1 in the
    /// states). With @p genealogy (and h0_only), the noise scores of every
    /// stage and the slot each trial continues are stored.
    std::vector<State>
    evaluate_impl(std::span<const float> thresholds,
                  SizeType ntrials,
                  uint64_t eval_seed,
                  bool h0_only,
                  detail::NoiseGenealogy* genealogy = nullptr) const {
        detail::check_schedule(thresholds, m_nstages, ntrials,
                               "DynamicThresholdScheme::evaluate");
        const auto ntrials_u     = static_cast<uint32_t>(ntrials);
        const SizeType nbins     = m_nbins;
        const uint32_t branch_hi = h0_only ? 1U : 2U;
        std::vector<float> folds(branch_hi * ntrials * nbins, 0.0F);
        std::vector<float> generated(branch_hi * ntrials * nbins, 0.0F);
        std::vector<float> noise(branch_hi * ntrials * nbins, 0.0F);
        std::vector<float> scores(branch_hi * ntrials, 0.0F);
        std::array<uint32_t, 2> n_in = {ntrials_u, ntrials_u};
        // Slot (of its stage) of every compacted H0 survivor.
        std::vector<uint32_t> order(genealogy != nullptr ? ntrials : 0);
        // Every draw comes from a stream keyed on (purpose, stage, branch,
        // trial), and the survivor compaction below stays serial, so the
        // states are identical for any thread count.
        const int nthreads = m_nthreads;
        const auto n_items = static_cast<std::int64_t>(branch_hi * ntrials);

        // NOLINTNEXTLINE(openmp-use-default-none): clauses cannot name members
#pragma omp parallel for num_threads(nthreads)
        for (std::int64_t item = 0; item < n_items; ++item) {
            const auto branch = static_cast<uint32_t>(item / ntrials_u);
            const auto trial  = static_cast<uint32_t>(item % ntrials_u);
            init_eval_fold(eval_seed, branch, trial,
                           folds.data() +
                               (static_cast<SizeType>(item) * nbins));
        }

        std::vector<State> states(m_nstages);
        State prev   = State::initial();
        float var_in = 1.0F;
        for (SizeType istage = 0; istage < m_nstages; ++istage) {
            loki::check_interrupt();
            const auto stage = static_cast<uint32_t>(istage);
            // NOLINTNEXTLINE(openmp-use-default-none): clauses cannot name members
#pragma omp parallel for num_threads(nthreads)
            for (std::int64_t item = 0; item < n_items; ++item) {
                const auto branch    = static_cast<uint32_t>(item / ntrials_u);
                const auto trial     = static_cast<uint32_t>(item % ntrials_u);
                const uint32_t nsurv = n_in[branch];
                uint32_t src         = trial;
                if (trial >= nsurv) {
                    auto boot = math::make_keyed_pcg32(eval_seed, 3U, stage, 0U,
                                                       branch, trial);
                    const float draw = unit_interval(boot);
                    src              = std::min(
                        static_cast<uint32_t>(draw * static_cast<float>(nsurv)),
                        nsurv - 1U);
                }
                if (genealogy != nullptr && istage > 0) {
                    genealogy->parent[((istage - 1) * ntrials) + trial] =
                        order[src];
                }
                advance_eval_fold(
                    eval_seed, stage, branch, trial,
                    folds.data() + (((branch * ntrials) + src) * nbins),
                    noise.data() + (static_cast<SizeType>(item) * nbins),
                    generated.data() + (static_cast<SizeType>(item) * nbins));
            }
            const float stdnoise = std::sqrt(var_in + 1.0F);
            for (uint32_t branch = 0; branch < branch_hi; ++branch) {
                const auto branch_folds = std::span<const float>(
                    generated.data() + (branch * ntrials * nbins),
                    ntrials * nbins);
                const auto branch_scores = std::span<float>(
                    scores.data() + (branch * ntrials), ntrials);
                if (m_score_mode == ScoreMode::kDoubleBoxcarGlrt) {
                    m_double_scorer.score_batch(branch_folds, branch_scores,
                                                ntrials, stdnoise, nthreads);
                } else if (is_wlse_score_mode(m_score_mode)) {
                    const float tau = detail::wlse_stage_tau(
                        m_snr_final, istage, m_nstages, m_wlse_tau_scale);
                    m_wlse_scorer.score_batch(branch_folds, branch_scores,
                                              ntrials, stdnoise, tau, nthreads);
                } else {
                    detection::detail::snr_boxcar_2d_max_cpu(
                        branch_folds, m_box_score_widths, branch_scores,
                        ntrials, nbins, stdnoise, nthreads);
                }
            }
            if (genealogy != nullptr) {
                std::copy_n(scores.data(), ntrials,
                            genealogy->scores.data() + (istage * ntrials));
            }
            std::array<uint32_t, 2> counts = {0, h0_only ? ntrials_u : 0U};
            for (uint32_t branch = 0; branch < branch_hi; ++branch) {
                const float* branch_scores = scores.data() + (branch * ntrials);
                uint32_t n                 = 0;
                for (uint32_t trial = 0; trial < ntrials_u; ++trial) {
                    if (branch_scores[trial] > thresholds[istage]) {
                        const float* src =
                            generated.data() +
                            (((branch * ntrials) + trial) * nbins);
                        float* dst =
                            folds.data() + (((branch * ntrials) + n) * nbins);
                        std::copy_n(src, nbins, dst);
                        if (genealogy != nullptr) {
                            order[n] = trial;
                        }
                        ++n;
                    }
                }
                // No H0 survivor: keep the best noise trial, counted as one
                if (branch == 0 && n == 0) {
                    const auto best = static_cast<uint32_t>(
                        std::max_element(branch_scores,
                                         branch_scores + ntrials) -
                        branch_scores);
                    std::copy_n(generated.data() + (best * nbins), nbins,
                                folds.data());
                    if (genealogy != nullptr) {
                        order[0] = best;
                    }
                    n = 1;
                }
                counts[branch] = n;
                n_in[branch]   = n;
            }
            const auto ntrials_f = static_cast<float>(ntrials);
            State const next     = prev.gen_next(
                thresholds[istage], static_cast<float>(counts[0]) / ntrials_f,
                static_cast<float>(counts[1]) / ntrials_f,
                m_branching_pattern[istage]);
            if (genealogy != nullptr) {
                genealogy->pass_rate[istage] = static_cast<double>(counts[0]) /
                                               static_cast<double>(ntrials);
            }
            states[istage] = next;
            prev           = next;
            var_in += 1.0F;
            if (counts[1] == 0) {
                break;
            }
        }
        return states;
    }

    std::vector<float> m_branching_pattern;
    float m_ref_ducy;
    float m_snr_final;
    SizeType m_ntrials;
    float m_ducy_max;
    float m_wtsp;
    float m_beam_width;
    SizeType m_trials_start;
    DynamicThresholdMode m_mode;
    int m_nthreads;
    uint64_t m_seed{0};

    std::vector<float> m_profile;
    std::vector<float> m_thresholds;
    std::vector<float> m_probs;
    SizeType m_nprobs;
    SizeType m_nbins;
    SizeType m_nstages;
    SizeType m_nthresholds;
    std::vector<SizeType> m_box_score_widths;
    ScoreMode m_score_mode{ScoreMode::kBoxcarGlrt};
    float m_double_c2{0.0F};
    detail::DtsDoubleScorer m_double_scorer;
    float m_wlse_tau_scale{1.0F};
    std::vector<float> m_wlse_priors;
    detail::DtsWlseScorer m_wlse_scorer;
    float m_profile_s0{1.0F};
    float m_bias_snr;
    std::vector<float> m_guess_path;
    detail::BeamBounds m_beam;
    // "window" beam: every pair of consecutive beam thresholds is a
    // transition, whatever thres_neigh.
    bool m_all_transitions{false};
    // "window" beam: cost to go per stage of the second pass.
    std::vector<float> m_cost_to_go;
    bool m_has_run{false};
    std::vector<State> m_states;

    search::TimerStats m_timer_stats;
    bool m_simulate;
    std::string m_guess;
    std::unique_ptr<DualPoolFoldManager> m_manager;
    FoldGrid m_folds_current;
    FoldGrid m_folds_next;

    void check_simulate(std::string_view what) const {
        if (!m_simulate) {
            throw std::logic_error(
                fmt::format("DynamicThresholdScheme::{}: engine was built for "
                            "evaluate only",
                            what));
        }
    }

    SizeType max_beam_size() const {
        SizeType max_active_per_stage = 0;
        for (SizeType istage = 0; istage < m_nstages; ++istage) {
            max_active_per_stage =
                std::max(max_active_per_stage,
                         get_current_thresholds_idx(istage).size());
        }
        return max_active_per_stage;
    }

    // (fold slots, score slots) per pool of the DualPoolFoldManager.
    std::pair<SizeType, SizeType> pool_slots() const {
        const auto max_active_per_stage = max_beam_size();
        // h0 + h1 per cell
        const auto max_persistent = max_active_per_stage * m_nprobs * 2;
        const auto max_temporary  = static_cast<SizeType>(m_nthreads) * 2;
        SizeType fold_slots       = max_persistent + max_temporary;
        // Full simulated folds (h0 + h1) per parent state in the beam;
        // scores only live in those stage-local folds
        fold_slots += max_active_per_stage * m_nprobs * 2;
        const SizeType score_slots = max_active_per_stage * m_nprobs * 2;
        return {fold_slots, score_slots};
    }

    /// Host bytes of the simulation pools a simulating engine allocates
    /// (also reported by an evaluation-only engine, which allocates none).
    SizeType run_memory_bytes() const override {
        const auto [fold_slots, score_slots] = pool_slots();
        return 2 *
               ((fold_slots * m_ntrials * m_nbins) +
                (score_slots * m_ntrials)) *
               sizeof(float);
    }

    std::pair<SizeType, SizeType> compute_max_allocations_needed() {
        const auto max_active_per_stage = max_beam_size();
        const auto max_persistent       = max_active_per_stage * m_nprobs * 2;
        const auto max_temporary        = static_cast<SizeType>(m_nthreads) * 2;
        const auto [fold_slots, score_slots] = pool_slots();

        const auto max_sim_folds = max_active_per_stage * m_nprobs * 2;
        spdlog::debug("Allocation analysis (improved): {} active thresholds "
                      "max, {} prob bins, {} threads",
                      max_active_per_stage, m_nprobs, m_nthreads);
        spdlog::debug("Fold pool: {} persistent + {} sim_folds + {} "
                      "temporary = {} slots",
                      max_persistent, max_sim_folds, max_temporary, fold_slots);
        spdlog::debug("Score pool: {} stage-local slots", score_slots);
        return {fold_slots, score_slots};
    }

    FoldsType create_initial_fold_state(ThreadLocalBuffers& buffers) {
        const float var_init = 1.0F;
        auto rng_h0 =
            math::make_keyed_pcg32(m_seed, kPurposeRunInit, 0U, 0U, 0U, 0U);
        auto rng_h1 =
            math::make_keyed_pcg32(m_seed, kPurposeRunInit, 0U, 0U, 1U, 0U);
        auto folds_h0_init = m_manager->allocate(m_ntrials);
        auto folds_h1_init = m_manager->allocate(m_ntrials);
        std::ranges::fill(folds_h0_init->data(), 0.0F);
        std::ranges::fill(folds_h1_init->data(), 0.0F);

        auto folds_h0_sim =
            simulate_folds(*folds_h0_init, m_profile, rng_h0, *m_manager,
                           buffers, 0.0F, var_init, m_ntrials);
        auto folds_h1_sim =
            simulate_folds(*folds_h1_init, m_profile, rng_h1, *m_manager,
                           buffers, m_bias_snr, var_init, m_ntrials);
        return FoldsType{std::move(folds_h0_sim), std::move(folds_h1_sim)};
    }

    /// Stream key of one simulated work item of this run.
    [[nodiscard]] StreamKey
    step_key(SizeType istage, SizeType parent, SizeType target) const {
        return {
            .seed   = m_seed,
            .stage  = static_cast<uint32_t>(istage),
            .parent = static_cast<uint32_t>(parent),
            .target = static_cast<uint32_t>(target),
        };
    }

    void init_states_improved() {
        auto buffers_ptr =
            std::make_unique<ThreadLocalBuffers>(m_nbins, m_ntrials);

        const auto fold_state     = create_initial_fold_state(*buffers_ptr);
        State const initial_state = State::initial();
        const auto* double_scorer = m_score_mode == ScoreMode::kDoubleBoxcarGlrt
                                        ? &m_double_scorer
                                        : nullptr;
        const auto* wlse_scorer =
            is_wlse_score_mode(m_score_mode) ? &m_wlse_scorer : nullptr;
        const float wlse_tau =
            wlse_scorer != nullptr
                ? detail::wlse_stage_tau(m_snr_final, 0, m_nstages,
                                         m_wlse_tau_scale)
                : 0.0F;
        const auto fold_sim_state = simulate_and_score(
            fold_state, m_profile, step_key(0, 0, kNoTarget), *m_manager,
            *buffers_ptr, m_box_score_widths, m_bias_snr, 1.0F, m_ntrials,
            nullptr, double_scorer, wlse_scorer, wlse_tau);

        const auto thresholds_idx = get_current_thresholds_idx(0);
        for (SizeType const ithres : thresholds_idx) {
            auto [cur_state, cur_fold_state] = transition_state(
                initial_state, fold_sim_state, m_thresholds[ithres],
                m_branching_pattern[0], *m_manager);

            const auto iprob = utils::find_lower_bin_index(
                m_probs, cur_state.success_h1_cumul);
            if (iprob < 0 || std::cmp_greater_equal(iprob, m_nprobs)) {
                continue;
            }
            const auto fold_idx       = (ithres * m_nprobs) + iprob;
            m_states[fold_idx]        = cur_state;
            m_folds_current[fold_idx] = std::move(cur_fold_state);
        }
    }

    FoldGrid
    pre_simulate_stage_folds(const std::vector<SizeType>& beam_idx_prev,
                             SizeType istage,
                             search::TimerStats& segment_stats) {
        FoldGrid sim_folds(m_nthresholds * m_nprobs);
        const auto stage_offset_prev = (istage - 1) * m_nthresholds * m_nprobs;
        const auto n_beam            = beam_idx_prev.size();
        const auto n_work            = n_beam * m_nprobs;

        // NOLINTNEXTLINE(openmp-use-default-none): clauses cannot name members
#pragma omp parallel num_threads(m_nthreads)
        {
            // Not thread_local: it would keep an earlier scheme's sizes
            auto buffers_ptr =
                std::make_unique<ThreadLocalBuffers>(m_nbins, m_ntrials);

            auto& thread_timers = segment_stats.get_thread_local();
#pragma omp for schedule(dynamic)
            for (SizeType ii = 0; ii < n_work; ++ii) {
                const auto kprob    = ii % m_nprobs;
                const auto ibeam    = ii / m_nprobs;
                const auto jthresh  = beam_idx_prev[ibeam];
                const auto fold_idx = (jthresh * m_nprobs) + kprob;

                const auto prev_state = m_states[stage_offset_prev + fold_idx];
                if (prev_state.is_empty) {
                    continue;
                }
                const auto& prev_fold_state = m_folds_current[fold_idx];
                if (!prev_fold_state.is_valid() || prev_fold_state.is_empty()) {
                    continue;
                }

                const auto* double_scorer =
                    m_score_mode == ScoreMode::kDoubleBoxcarGlrt
                        ? &m_double_scorer
                        : nullptr;
                const auto* wlse_scorer =
                    is_wlse_score_mode(m_score_mode) ? &m_wlse_scorer : nullptr;
                const float wlse_tau =
                    wlse_scorer != nullptr
                        ? detail::wlse_stage_tau(m_snr_final, istage, m_nstages,
                                                 m_wlse_tau_scale)
                        : 0.0F;
                sim_folds[fold_idx] = simulate_and_score(
                    prev_fold_state, m_profile,
                    step_key(istage, fold_idx, kNoTarget), *m_manager,
                    *buffers_ptr, m_box_score_widths, m_bias_snr, 1.0F,
                    m_ntrials, &thread_timers, double_scorer, wlse_scorer,
                    wlse_tau);
            }
        }
        return sim_folds;
    }

    // Run a segment using pre-simulated folds (improved mode)
    // Ranking of the candidates for one cell: cost so far, plus the cost
    // to go of the noise survivors in the second pass of the "window" beam.
    float rank(const State& state, SizeType istage) const noexcept {
        if (m_cost_to_go.empty() || m_cost_to_go[istage] <= 0.0F) {
            return state.complexity_cumul;
        }
        return state.complexity_cumul +
               (m_cost_to_go[istage] * state.complexity);
    }

    void run_segment_improved(SizeType istage, SizeType thres_neigh = 10) {
        const auto beam_idx_cur      = get_current_thresholds_idx(istage);
        const auto beam_idx_prev     = get_current_thresholds_idx(istage - 1);
        const auto stage_offset_prev = (istage - 1) * m_nthresholds * m_nprobs;
        const auto stage_offset_cur  = istage * m_nthresholds * m_nprobs;
        constexpr SizeType kNoParent = std::numeric_limits<SizeType>::max();

        search::TimerStats segment_stats(m_nthreads);
        const auto sim_folds =
            pre_simulate_stage_folds(beam_idx_prev, istage, segment_stats);

        // NOLINTNEXTLINE(openmp-use-default-none): clauses cannot name members
#pragma omp parallel num_threads(m_nthreads)
        {
            auto& thread_timers = segment_stats.get_thread_local();
            // Winning parent cell of each probability bin of this threshold
            std::vector<SizeType> winner(m_nprobs);
#pragma omp for schedule(dynamic)
            for (SizeType i = 0; i < beam_idx_cur.size(); ++i) {
                const auto ithres = beam_idx_cur[i];
                std::ranges::fill(winner, kNoParent);
                const auto neighbour_beam_indices =
                    utils::find_neighbouring_indices(beam_idx_prev, ithres,
                                                     thres_neigh);
                // Decide: candidate states from survivor counts only
                for (SizeType const jthresh : neighbour_beam_indices) {
                    for (SizeType kprob = 0; kprob < m_nprobs; ++kprob) {
                        const auto prev_fold_idx = (jthresh * m_nprobs) + kprob;
                        const auto prev_state =
                            m_states[stage_offset_prev + prev_fold_idx];

                        if (prev_state.is_empty) {
                            continue;
                        }
                        const auto& prev_sim_fold = sim_folds[prev_fold_idx];
                        if (!prev_sim_fold.is_valid() ||
                            prev_sim_fold.is_empty() ||
                            !prev_sim_fold.has_scores()) {
                            continue;
                        }

                        const auto cur_state = transition_state_only(
                            prev_state, prev_sim_fold, m_thresholds[ithres],
                            m_branching_pattern[istage]);

                        const auto iprob = utils::find_lower_bin_index(
                            m_probs, cur_state.success_h1_cumul);
                        if (iprob < 0 ||
                            std::cmp_greater_equal(iprob, m_nprobs)) {
                            continue;
                        }

                        const auto cur_idx       = (ithres * m_nprobs) + iprob;
                        const auto cur_state_idx = stage_offset_cur + cur_idx;

                        State& existing_state = m_states[cur_state_idx];
                        if (existing_state.is_empty ||
                            rank(cur_state, istage) <
                                rank(existing_state, istage)) {
                            existing_state = cur_state;
                            winner[static_cast<SizeType>(iprob)] =
                                prev_fold_idx;
                        }
                    }
                }
                // Commit: the surviving folds of each winner only
                for (SizeType iprob = 0; iprob < m_nprobs; ++iprob) {
                    if (winner[iprob] == kNoParent) {
                        continue;
                    }
                    const auto prev_fold_idx         = winner[iprob];
                    auto [cur_state, cur_fold_state] = transition_state(
                        m_states[stage_offset_prev + prev_fold_idx],
                        sim_folds[prev_fold_idx], m_thresholds[ithres],
                        m_branching_pattern[istage], *m_manager,
                        &thread_timers);
                    m_folds_next[(ithres * m_nprobs) + iprob] =
                        std::move(cur_fold_state);
                }
            }
        }
        m_timer_stats.merge(segment_stats);
    }
}; // End ThresholdsCpuEngine definition

} // namespace

namespace detail {
std::unique_ptr<ThresholdsEngine>
make_thresholds_cpu(std::span<const float> branching_pattern,
                    float ref_ducy,
                    SizeType nbins,
                    SizeType ntrials,
                    SizeType nprobs,
                    float prob_min,
                    float snr_final,
                    SizeType nthresholds,
                    float ducy_max,
                    float wtsp,
                    float beam_width,
                    SizeType trials_start,
                    std::string_view mode,
                    int nthreads,
                    std::optional<uint64_t> seed,
                    bool simulate,
                    std::string_view guess,
                    float min_pd,
                    float w_terminal,
                    float beam_sigma,
                    float reach_sigma,
                    ScoreMode score_mode,
                    std::optional<DoubleProfileSpec> double_profile,
                    float wlse_tau_scale,
                    std::span<const float> wlse_priors) {
    if (is_shared_family(dynamic_threshold_mode_from_string(mode))) {
        if (simulate) {
            return make_thresholds_shared_cpu(
                branching_pattern, ref_ducy, nbins, ntrials, nprobs, snr_final,
                nthresholds, ducy_max, wtsp, beam_width, trials_start, nthreads,
                seed, guess, mode, min_pd, w_terminal, beam_sigma, reach_sigma,
                score_mode, double_profile, wlse_tau_scale, wlse_priors);
        }
        // Evaluation only: the physics is the same in every mode.
        return std::make_unique<ThresholdsCpuEngine>(
            branching_pattern, ref_ducy, nbins, ntrials, nprobs, prob_min,
            snr_final, nthresholds, ducy_max, wtsp, beam_width, trials_start,
            "improved", nthreads, seed, /*simulate=*/false, guess, min_pd,
            w_terminal, score_mode, double_profile, wlse_tau_scale,
            wlse_priors);
    }
    return std::make_unique<ThresholdsCpuEngine>(
        branching_pattern, ref_ducy, nbins, ntrials, nprobs, prob_min,
        snr_final, nthresholds, ducy_max, wtsp, beam_width, trials_start, mode,
        nthreads, seed, simulate, guess, min_pd, w_terminal, score_mode,
        double_profile, wlse_tau_scale, wlse_priors);
}
} // namespace detail

std::vector<State>
evaluate_scheme(std::span<const float> thresholds,
                std::span<const float> branching_pattern,
                float ref_ducy,
                SizeType nbins,
                SizeType ntrials,
                float snr_final,
                float ducy_max,
                float wtsp,
                std::optional<uint64_t> seed,
                ScoreMode score_mode,
                std::optional<DoubleProfileSpec> double_profile,
                float wlse_tau_scale,
                std::span<const float> wlse_priors) {
    error_check::check(!thresholds.empty(), "thresholds cannot be empty");
    error_check::check(!branching_pattern.empty(),
                       "branching_pattern cannot be empty");
    error_check::check_equal(thresholds.size(), branching_pattern.size(),
                             "Number of thresholds must match the number of "
                             "stages");
    // The evaluation of DynamicThresholdScheme::evaluate() on an
    // evaluation-only engine (its grid is unused).
    const auto engine = detail::make_thresholds_cpu(
        branching_pattern, ref_ducy, nbins, ntrials, /*nprobs=*/2,
        /*prob_min=*/0.5F, snr_final, /*nthresholds=*/100, ducy_max, wtsp,
        /*beam_width=*/0.7F, /*trials_start=*/1, "improved", /*nthreads=*/1,
        std::nullopt, /*simulate=*/false, "analytic", 0.1F, 0.0F, 3.0F, 1.0F,
        score_mode, double_profile, wlse_tau_scale, wlse_priors);
    return engine->evaluate(thresholds, ntrials, seed, /*h0_only=*/false);
}

std::vector<State> determine_scheme(std::span<const float> survive_probs,
                                    std::span<const float> branching_pattern,
                                    float ref_ducy,
                                    SizeType nbins,
                                    SizeType ntrials,
                                    float snr_final,
                                    float ducy_max,
                                    float wtsp,
                                    std::optional<uint64_t> seed) {
    error_check::check(!survive_probs.empty(), "thresholds cannot be empty");
    error_check::check(!branching_pattern.empty(),
                       "branching_pattern cannot be empty");
    error_check::check_equal(survive_probs.size(), branching_pattern.size(),
                             "Number of thresholds must match the number of "
                             "stages");

    const auto nstages = branching_pattern.size();
    std::vector<float> profile(nbins, 0.0F);
    detail::fill_erf_dts_profile(profile, nbins, ref_ducy);
    const auto box_score_widths =
        detection::generate_box_width_trials(nbins, ducy_max, wtsp);
    const float profile_s0 =
        detail::compute_dts_profile_s0(profile, box_score_widths);
    const auto bias_snr      = compute_bias_snr(snr_final, profile_s0, nstages);
    const float var_init     = 1.0F;
    const auto initial_state = State::initial();
    // Stages after the path stops stay empty
    std::vector<State> states(nstages);

    const auto slots_per_pool = 10;
    auto manager =
        std::make_unique<DualPoolFoldManager>(nbins, ntrials, slots_per_pool);
    std::vector<FoldsType> folds_current(1);
    std::vector<FoldsType> folds_next(1);

    // Unset seed: a fresh one per call. Keyed streams per stage.
    const uint64_t run_seed = seed.value_or(std::random_device{}());
    auto rng_h0 =
        math::make_keyed_pcg32(run_seed, kPurposeRunInit, 0U, 0U, 0U, 0U);
    auto rng_h1 =
        math::make_keyed_pcg32(run_seed, kPurposeRunInit, 0U, 0U, 1U, 0U);
    // Create initial fold vectors
    auto folds_h0_init = manager->allocate(ntrials);
    auto folds_h1_init = manager->allocate(ntrials);
    std::ranges::fill(folds_h0_init->data(), 0.0F);
    std::ranges::fill(folds_h1_init->data(), 0.0F);
    auto buffers_ptr = std::make_unique<ThreadLocalBuffers>(nbins, 2 * ntrials);
    auto boxcar_widths_cache_ptr =
        std::make_unique<detection::BoxcarWidthsCache>(box_score_widths, nbins);
    // Simulate the initial folds (pruning level = 0)
    auto folds_h0_sim =
        simulate_folds(*folds_h0_init, profile, rng_h0, *manager, *buffers_ptr,
                       0.0F, var_init, ntrials);
    auto folds_h1_sim =
        simulate_folds(*folds_h1_init, profile, rng_h1, *manager, *buffers_ptr,
                       bias_snr, var_init, ntrials);
    FoldsType const initial_fold_state{std::move(folds_h0_sim),
                                       std::move(folds_h1_sim)};
    // Dummy timer object to avoid compiler warning
    search::TimerStats::TimerMap thread_timers;
    for (SizeType istage = 0; istage < nstages; ++istage) {
        const auto prev_state =
            (istage == 0) ? initial_state : states[istage - 1];
        const auto& prev_fold_state =
            (istage == 0) ? initial_fold_state : folds_current[0];
        if (istage > 0 && prev_fold_state.is_empty()) {
            spdlog::info(
                "Path not viable, No trials survived, stopping at stage {}",
                istage);
            break;
        }
        auto [cur_state, cur_fold_state] = gen_next_using_surv_prob(
            prev_state, prev_fold_state, survive_probs[istage],
            branching_pattern[istage], bias_snr, profile, box_score_widths,
            StreamKey{
                .seed   = run_seed,
                .stage  = static_cast<uint32_t>(istage),
                .parent = 0,
                .target = kNoTarget,
            },
            *manager, *buffers_ptr, *boxcar_widths_cache_ptr, thread_timers,
            1.0F, ntrials);
        states[istage] = cur_state;
        if (istage == 0) {
            folds_current[0] = std::move(cur_fold_state);
        } else {
            folds_next[0] = std::move(cur_fold_state);
        }
        if (istage > 0) {
            // Swap the folds
            manager->swap_pools();
            std::swap(folds_current, folds_next);
            for (auto& fold_opt : folds_next) {
                fold_opt.invalidate();
            }
        }
    }
    return states;
}

} // namespace loki::detection

HIGHFIVE_REGISTER_TYPE(loki::detection::State,
                       loki::detection::create_compound_state)
