#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <span>
#include <unordered_set>
#include <utility>
#include <vector>

#include "loki/algorithms/injection_truth.hpp"
#include "loki/common/types.hpp"

#include "lib/detail/utils.hpp"

namespace loki::search::detail {

/// Bitwise less-than over @p stride doubles (exact, deterministic, total).
[[nodiscard]] inline bool
leaf_bytes_less(const double* a, const double* b, SizeType stride) noexcept {
    for (SizeType j = 0; j < stride; ++j) {
        std::uint64_t ba = 0;
        std::uint64_t bb = 0;
        std::memcpy(&ba, a + j, sizeof(ba));
        std::memcpy(&bb, b + j, sizeof(bb));
        if (ba != bb) {
            return ba < bb;
        }
    }
    return false;
}

[[nodiscard]] inline bool
leaf_bytes_equal(const double* a, const double* b, SizeType stride) noexcept {
    return std::memcmp(a, b, stride * sizeof(double)) == 0;
}

[[nodiscard]] inline std::uint64_t leaf_bytes_hash(const double* p,
                                                   SizeType stride) noexcept {
    // FNV-1a over the raw 64-bit IEEE words.
    std::uint64_t h = 14695981039346656037ULL;
    for (SizeType j = 0; j < stride; ++j) {
        std::uint64_t w = 0;
        std::memcpy(&w, p + j, sizeof(w));
        h ^= w;
        h *= 1099511628211ULL;
    }
    return h;
}

/// Insulated per-level top-K archive for greedy late-stage leaf extension.
/// Unused (zero allocations) when EPSearchConfig::get_late_archive_top_k() ==
/// 0.
template <typename FoldType> struct LateArchive {
    struct LevelBucket {
        std::vector<double> leaves;
        std::vector<FoldType> folds;
        std::vector<float> scores;
        SizeType count{0};
    };

    std::vector<LevelBucket> buckets;
    SizeType leaves_stride{0};
    SizeType folds_stride{0};
    SizeType start_level{0};

    void reset(SizeType nsegments, SizeType l_stride, SizeType f_stride) {
        leaves_stride = l_stride;
        folds_stride  = f_stride;
        start_level   = nsegments / 2;
        buckets.clear();
        buckets.resize(nsegments);
    }

    void clear() noexcept {
        buckets.clear();
        leaves_stride = 0;
        folds_stride  = 0;
        start_level   = 0;
    }

    [[nodiscard]] bool empty() const noexcept {
        for (const auto& b : buckets) {
            if (b.count > 0) {
                return false;
            }
        }
        return true;
    }

    /// Merge another slice's per-level top-K archive into this run-level
    /// archive, retaining the exact global top @p top_k per level with
    /// deterministic (score desc, leaf_bytes asc) ordering.
    void merge_slice(const LateArchive& other, SizeType top_k) {
        if (top_k == 0 || other.buckets.empty()) {
            return;
        }
        if (buckets.empty()) {
            leaves_stride = other.leaves_stride;
            folds_stride  = other.folds_stride;
            start_level   = other.start_level;
            buckets.resize(other.buckets.size());
        }
        const SizeType nlevels = std::min(buckets.size(), other.buckets.size());
        for (SizeType lvl = 0; lvl < nlevels; ++lvl) {
            const auto& src = other.buckets[lvl];
            if (src.count == 0) {
                continue;
            }
            auto& dst = buckets[lvl];
            if (dst.count == 0) {
                dst = src;
                continue;
            }
            const SizeType n_dst = dst.count;
            const SizeType n_src = src.count;
            const SizeType total = n_dst + n_src;
            struct Ref {
                float score;
                bool from_src;
                SizeType idx;
            };
            std::vector<Ref> refs;
            refs.reserve(total);
            for (SizeType i = 0; i < n_dst; ++i) {
                refs.push_back(
                    Ref{.score = dst.scores[i], .from_src = false, .idx = i});
            }
            for (SizeType i = 0; i < n_src; ++i) {
                refs.push_back(
                    Ref{.score = src.scores[i], .from_src = true, .idx = i});
            }
            const auto leaf_ptr = [&](const Ref& r) noexcept {
                return (r.from_src ? src.leaves.data() : dst.leaves.data()) +
                       (r.idx * leaves_stride);
            };
            const auto better = [&](const Ref& a, const Ref& b) noexcept {
                if (a.score != b.score) {
                    return a.score > b.score;
                }
                return leaf_bytes_less(leaf_ptr(a), leaf_ptr(b), leaves_stride);
            };
            std::sort(refs.begin(), refs.end(), better);
            const SizeType keep = std::min(top_k, total);
            LevelBucket merged;
            merged.count = keep;
            merged.leaves.resize(keep * leaves_stride);
            merged.folds.resize(keep * folds_stride);
            merged.scores.resize(keep);
            for (SizeType i = 0; i < keep; ++i) {
                const auto& r      = refs[i];
                const double* lsrc = leaf_ptr(r);
                const FoldType* fsrc =
                    (r.from_src ? src.folds.data() : dst.folds.data()) +
                    (r.idx * folds_stride);
                std::copy_n(lsrc, leaves_stride,
                            merged.leaves.data() + (i * leaves_stride));
                std::copy_n(fsrc, folds_stride,
                            merged.folds.data() + (i * folds_stride));
                merged.scores[i] = r.score;
            }
            dst = std::move(merged);
        }
    }
};

/// Returns up to @p k logical indices of the highest scores across the two
/// contiguous regions of a circular score view, ordered by (score desc,
/// leaf_bytes asc when leaves are supplied, else logical_idx asc).
[[nodiscard]] inline std::vector<SizeType>
select_top_k_indices(std::span<const float> first,
                     std::span<const float> second,
                     SizeType k,
                     std::span<const double> leaves_first  = {},
                     std::span<const double> leaves_second = {},
                     SizeType leaves_stride                = 0) {
    const SizeType n1 = first.size();
    const SizeType n  = n1 + second.size();
    if (k == 0 || n == 0) {
        return {};
    }
    const SizeType keep  = std::min(k, n);
    const bool use_bytes = leaves_stride > 0 && !leaves_first.empty();
    const auto leaf_ptr  = [&](SizeType idx) noexcept -> const double* {
        if (idx < n1) {
            return leaves_first.data() + (idx * leaves_stride);
        }
        return leaves_second.data() + ((idx - n1) * leaves_stride);
    };
    struct Entry {
        float score;
        SizeType idx;
    };
    const auto better = [&](const Entry& a, const Entry& b) noexcept {
        if (a.score != b.score) {
            return a.score > b.score;
        }
        if (use_bytes) {
            const double* pa = leaf_ptr(a.idx);
            const double* pb = leaf_ptr(b.idx);
            if (!leaf_bytes_equal(pa, pb, leaves_stride)) {
                return leaf_bytes_less(pa, pb, leaves_stride);
            }
        }
        return a.idx < b.idx;
    };
    std::vector<Entry> heap;
    heap.reserve(keep);

    const auto consider = [&](float sc, SizeType idx) {
        const Entry e{.score = sc, .idx = idx};
        if (heap.size() < keep) {
            heap.push_back(e);
            if (heap.size() == keep) {
                std::make_heap(heap.begin(), heap.end(), better);
            }
        } else if (better(e, heap.front())) {
            std::pop_heap(heap.begin(), heap.end(), better);
            heap.back() = e;
            std::push_heap(heap.begin(), heap.end(), better);
        }
    };

    for (SizeType i = 0; i < n1; ++i) {
        consider(first[i], i);
    }
    for (SizeType i = 0; i < second.size(); ++i) {
        consider(second[i], n1 + i);
    }
    std::sort(heap.begin(), heap.end(), better);
    std::vector<SizeType> out(heap.size());
    for (SizeType i = 0; i < heap.size(); ++i) {
        out[i] = heap[i].idx;
    }
    return out;
}

/// One step of the search for the highest scores with a 256-bin histogram of
/// [@p lo, @p hi) whose end bins hold the scores beyond it: either the cutoff
/// to collect above, or the narrower range to count next.
struct ScoreCut {
    bool collect{false};
    float cutoff{0.0F};
    float lo{0.0F};
    float hi{0.0F};
};

/// Finds the bin of the @p keep-th highest score. Collects from its lower edge
/// if at most @p cap scores lie there or above, else zooms into that bin, so
/// that one far outlier costs a pass and not the resolution of the rest.
/// Rounding can move a score across an edge: the caller checks the count.
[[nodiscard]] inline ScoreCut
cut_score_histogram(std::span<const std::uint32_t, 256> hist,
                    float lo,
                    float hi,
                    SizeType keep,
                    SizeType cap) noexcept {
    SizeType count = 0;
    SizeType b     = hist.size();
    while (b > 0 && count < keep) {
        count += hist[--b];
    }
    const float span  = hi - lo;
    const float width = span / 256.0F;
    const float edge  = lo + (static_cast<float>(b) * width);
    const float below = edge - (1e-5F * span);
    return ScoreCut{.collect = count <= cap,
                    .cutoff  = below,
                    .lo      = b == 0 ? lo : below,
                    .hi      = edge + width};
}

/// For a greedy extension batch of @p n_parents parents producing @p n_children
/// children (each tagged with parent index @p origins[c] and score @p
/// scores[c], optional validity mask @p valid_mask where 0 skips the child),
/// returns the winning child index per parent that has at least one valid
/// child. Tie-breaking keeps the first child with the maximum score.
template <typename IndexT>
[[nodiscard]] inline std::vector<SizeType>
select_greedy_winners(std::span<const IndexT> origins,
                      std::span<const float> scores,
                      std::span<const std::uint8_t> valid_mask,
                      SizeType n_parents,
                      SizeType n_children) {
    constexpr SizeType kNone = std::numeric_limits<SizeType>::max();
    std::vector<float> best_score(n_parents, -1e30F);
    std::vector<SizeType> best_child(n_parents, kNone);
    const bool use_mask = !valid_mask.empty();
    for (SizeType c = 0; c < n_children; ++c) {
        if (use_mask && valid_mask[c] == 0U) {
            continue;
        }
        const auto p = static_cast<SizeType>(origins[c]);
        if (p >= n_parents) {
            continue;
        }
        const float sc = scores[c];
        if (best_child[p] == kNone || sc > best_score[p]) {
            best_score[p] = sc;
            best_child[p] = c;
        }
    }
    std::vector<SizeType> winners;
    winners.reserve(n_parents);
    for (SizeType p = 0; p < n_parents; ++p) {
        if (best_child[p] != kNone) {
            winners.push_back(best_child[p]);
        }
    }
    return winners;
}

/// Deduplicates @p count leaves (each of width @p leaves_stride doubles) by
/// exact bit-level equality of their (leaves_stride) payload, keeping the
/// first occurrence of each distinct leaf. Returns the indices to keep.
[[nodiscard]] inline std::vector<SizeType> deduplicate_leaves(
    std::span<const double> leaves, SizeType count, SizeType leaves_stride) {
    if (count <= 1) {
        std::vector<SizeType> out(count);
        std::iota(out.begin(), out.end(), SizeType{0});
        return out;
    }
    std::vector<SizeType> order(count);
    std::iota(order.begin(), order.end(), SizeType{0});
    const auto less_leaf = [&](SizeType a, SizeType b) noexcept {
        const double* pa = leaves.data() + (a * leaves_stride);
        const double* pb = leaves.data() + (b * leaves_stride);
        if (!leaf_bytes_equal(pa, pb, leaves_stride)) {
            return leaf_bytes_less(pa, pb, leaves_stride);
        }
        return a < b;
    };
    std::sort(order.begin(), order.end(), less_leaf);
    std::vector<SizeType> keep;
    keep.reserve(count);
    keep.push_back(order[0]);
    for (SizeType i = 1; i < count; ++i) {
        if (!leaf_bytes_equal(leaves.data() + (order[i] * leaves_stride),
                              leaves.data() + (order[i - 1] * leaves_stride),
                              leaves_stride)) {
            keep.push_back(order[i]);
        }
    }
    std::sort(keep.begin(), keep.end());
    return keep;
}

/// Returns the indices of candidate leaves in [0, cand_count) that do NOT
/// already exist (exact bit-level match) in @p existing_first U @p
/// existing_second.
[[nodiscard]] inline std::vector<SizeType>
filter_out_existing_leaves(std::span<const double> cand_leaves,
                           SizeType cand_count,
                           std::span<const double> existing_first,
                           std::span<const double> existing_second,
                           SizeType leaves_stride) {
    if (cand_count == 0) {
        return {};
    }
    const SizeType n_ex1 = existing_first.size() / leaves_stride;
    const SizeType n_ex2 = existing_second.size() / leaves_stride;
    if (n_ex1 + n_ex2 == 0) {
        std::vector<SizeType> all(cand_count);
        std::iota(all.begin(), all.end(), SizeType{0});
        return all;
    }
    // Hash only the tiny candidate set, then scan existing leaves once.
    std::unordered_set<std::uint64_t> cand_hashes;
    cand_hashes.reserve(cand_count * 2);
    std::vector<std::uint64_t> hashes(cand_count);
    for (SizeType c = 0; c < cand_count; ++c) {
        hashes[c] = leaf_bytes_hash(cand_leaves.data() + (c * leaves_stride),
                                    leaves_stride);
        cand_hashes.insert(hashes[c]);
    }
    std::vector<std::uint8_t> seen(cand_count, 0U);
    SizeType remaining = cand_count;

    const auto scan = [&](std::span<const double> ex, SizeType n_ex) {
        for (SizeType i = 0; i < n_ex && remaining > 0; ++i) {
            const double* pe      = ex.data() + (i * leaves_stride);
            const std::uint64_t h = leaf_bytes_hash(pe, leaves_stride);
            if (!cand_hashes.contains(h)) {
                continue;
            }
            for (SizeType c = 0; c < cand_count; ++c) {
                if (seen[c] == 0U && hashes[c] == h &&
                    leaf_bytes_equal(pe,
                                     cand_leaves.data() + (c * leaves_stride),
                                     leaves_stride)) {
                    seen[c] = 1U;
                    --remaining;
                }
            }
        }
    };
    scan(existing_first, n_ex1);
    scan(existing_second, n_ex2);

    std::vector<SizeType> out;
    out.reserve(remaining);
    for (SizeType c = 0; c < cand_count; ++c) {
        if (seen[c] == 0U) {
            out.push_back(c);
        }
    }
    return out;
}

/// Distance of a pre-report leaf to the injected signal: the largest offset of
/// a reported parameter over its cell half-width. @p row holds the leaf's
/// (value, error) pairs, velocity last of the @p n_params and the frequency
/// two pairs after it; @p truth holds the signal's parameters at the leaf's
/// epoch, frequency last. The leaf is first taken to the gauge of the report
/// (the velocity absorbed into the frequency, s = 1 - v / c), with its errors.
[[nodiscard]] inline double pre_report_leaf_distance(
    const double* row, SizeType n_params, std::span<const double> truth) {
    const auto offset = [](double diff, double err) {
        return err > 0.0 ? (diff / err) : (diff <= 1e-12 ? 0.0 : 1e30);
    };
    const double f0 = row[(n_params + 1) * 2];
    const double v  = row[(n_params - 1) * 2];
    const double dv = row[((n_params - 1) * 2) + 1];
    const double s  = 1.0 - (v * utils::kInvCval);
    const double df = std::abs(f0 * dv * utils::kInvCval);
    double d_max    = offset(std::abs((f0 * s) - truth[n_params - 1]), df);
    for (SizeType j = 0; j + 1 < n_params; ++j) {
        const double val = row[j * 2];
        const double err = row[(j * 2) + 1];
        const double dp =
            std::hypot(err / s, (val * utils::kInvCval / (s * s)) * dv);
        d_max = std::max(d_max, offset(std::abs((val / s) - truth[j]), dp));
    }
    return d_max;
}

/// Evaluates an InjectionLevelTrace on a small host batch of pre-report leaves
/// (at epoch @p t_mid), matching PruneImpl::record_injection_trace.
[[nodiscard]] inline algorithms::InjectionLevelTrace
trace_rescued_leaves(const algorithms::InjectionTruth& truth,
                     std::span<const double> leaves,
                     std::span<const float> scores,
                     SizeType count,
                     SizeType n_params,
                     SizeType leaves_stride,
                     SizeType level,
                     SizeType seg_idx,
                     double t_mid,
                     float threshold) {
    constexpr float kNoLeafDist = 1e30F;
    std::array<double, 5> truth_p{};
    truth.eval_at(t_mid, n_params, truth_p.data());
    const double cell_tol = truth.cell_tol;

    float best_dist        = kNoLeafDist;
    float best_near_score  = 0.0F;
    float best_inbox_score = std::numeric_limits<float>::lowest();
    SizeType n_in_box      = 0;

    for (SizeType i = 0; i < count; ++i) {
        const double* row  = leaves.data() + (i * leaves_stride);
        const double d_max = pre_report_leaf_distance(row, n_params, truth_p);
        const auto dist    = static_cast<float>(d_max);
        const float sc     = scores[i];
        if (dist < best_dist || (dist == best_dist && sc > best_near_score)) {
            best_dist       = dist;
            best_near_score = sc;
        }
        if (d_max <= cell_tol) {
            ++n_in_box;
            best_inbox_score = std::max(best_inbox_score, sc);
        }
    }
    return algorithms::InjectionLevelTrace{
        .level         = level,
        .seg_idx       = seg_idx,
        .n_in_box      = n_in_box,
        .t_mid         = t_mid,
        .threshold     = threshold,
        .dist_min      = best_dist,
        .nearest_score = best_near_score,
        .in_box_score  = n_in_box > 0 ? best_inbox_score : 0.0F,
    };
}

} // namespace loki::search::detail
