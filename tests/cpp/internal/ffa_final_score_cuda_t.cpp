#ifdef LOKI_ENABLE_CUDA
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cuda_runtime.h>
#include <thrust/device_vector.h>

#include "loki/common/backend.hpp"
#include "loki/common/types.hpp"
#include "loki/detection/score.hpp"

#include "lib/cuda/coord_cuda.cuh"
#include "lib/cuda/cuda_utils.cuh"
#include "lib/cuda/ffa_parent_bound_cuda.cuh"
#include "lib/cuda/ffa_score_cuda.cuh"
#include "lib/cuda/fft_cuda.cuh"
#include "lib/cuda/kernels_cuda.cuh"
#include "lib/cuda/score_cuda.cuh"
#include "lib/cuda/workspace_cuda.cuh"
#include "lib/detection/double_boxcar.hpp"

using loki::Backend;
using loki::SizeType;

namespace {

struct Hits {
    std::vector<uint32_t> indices;
    std::vector<float> scores;
};

// Device hits sorted by index (the atomic slot order is not reproducible).
Hits collect(const thrust::device_vector<float>& scores_d,
             const thrust::device_vector<uint32_t>& indices_d,
             SizeType n) {
    std::vector<float> scores(n);
    std::vector<uint32_t> indices(n);
    loki::cuda_utils::check_cuda_call(
        cudaMemcpy(scores.data(), thrust::raw_pointer_cast(scores_d.data()),
                   n * sizeof(float), cudaMemcpyDeviceToHost),
        "test D2H failed");
    loki::cuda_utils::check_cuda_call(
        cudaMemcpy(indices.data(), thrust::raw_pointer_cast(indices_d.data()),
                   n * sizeof(uint32_t), cudaMemcpyDeviceToHost),
        "test D2H failed");
    std::vector<SizeType> order(n);
    std::iota(order.begin(), order.end(), SizeType{0});
    std::ranges::sort(order, {}, [&](SizeType i) { return indices[i]; });
    Hits out;
    for (const auto i : order) {
        out.indices.push_back(indices[i]);
        out.scores.push_back(scores[i]);
    }
    return out;
}

// Same hits; scores within a few FP32 ULPs (relative 2e-6, absolute 1e-5).
bool near_equal(const Hits& a, const Hits& b) {
    if (a.indices != b.indices || a.scores.size() != b.scores.size()) {
        return false;
    }
    for (SizeType i = 0; i < a.scores.size(); ++i) {
        const float tol = std::max(1e-5F, 2e-6F * std::abs(a.scores[i]));
        if (std::abs(a.scores[i] - b.scores[i]) > tol) {
            return false;
        }
    }
    return true;
}

bool bit_equal(const Hits& a, const Hits& b) {
    return a.indices == b.indices && a.scores.size() == b.scores.size() &&
           std::memcmp(a.scores.data(), b.scores.data(),
                       a.scores.size() * sizeof(float)) == 0;
}

// The hits at or above a threshold that is itself one of the scores (about
// the 200th largest), and that threshold: the hardest case of the first pass.
std::pair<Hits, float> hits_at_own_threshold(const Hits& all) {
    std::vector<float> sorted = all.scores;
    std::ranges::sort(sorted, std::greater<>{});
    const float threshold =
        std::max(1.0F, sorted[std::min<SizeType>(200, sorted.size() - 1)]);
    Hits out;
    for (SizeType i = 0; i < all.scores.size(); ++i) {
        if (all.scores[i] >= threshold) {
            out.indices.push_back(all.indices[i]);
            out.scores.push_back(all.scores[i]);
        }
    }
    return {out, threshold};
}

// Random coordinates of one merge level into a level of `nsrc` coords.
struct LevelCoords {
    thrust::device_vector<uint32_t> i_tail;
    thrust::device_vector<uint32_t> i_head;
    thrust::device_vector<float> s_tail;
    thrust::device_vector<float> s_head;

    LevelCoords(SizeType n,
                SizeType nsrc,
                SizeType nbins,
                bool freq_only,
                std::mt19937& rng) {
        std::uniform_int_distribution<uint32_t> pick(
            0, static_cast<uint32_t>(nsrc - 1));
        std::uniform_real_distribution<float> unif(0.0F, 1.0F);
        std::vector<uint32_t> it(n);
        std::vector<uint32_t> ih(n);
        std::vector<float> st(n);
        std::vector<float> sh(n);
        for (SizeType c = 0; c < n; ++c) {
            it[c] = pick(rng);
            ih[c] = freq_only ? it[c] : pick(rng);
            st[c] = freq_only ? 0.0F : unif(rng) * static_cast<float>(nbins);
            sh[c] = unif(rng) * static_cast<float>(nbins);
        }
        // Coordinates 0 and 1 descend from sources 0 and 1 only.
        for (uint32_t c = 0; c < 2; ++c) {
            it[c] = ih[c] = c;
        }
        i_tail.assign(it.begin(), it.end());
        i_head.assign(ih.begin(), ih.end());
        s_tail.assign(st.begin(), st.end());
        s_head.assign(sh.begin(), sh.end());
    }
    loki::coord::FFACoordDPtrs accel() {
        return {.i_tail     = thrust::raw_pointer_cast(i_tail.data()),
                .shift_tail = thrust::raw_pointer_cast(s_tail.data()),
                .i_head     = thrust::raw_pointer_cast(i_head.data()),
                .shift_head = thrust::raw_pointer_cast(s_head.data()),
                .size       = i_tail.size()};
    }
    loki::coord::FFACoordFreqDPtrs freq() {
        return {.idx   = thrust::raw_pointer_cast(i_tail.data()),
                .shift = thrust::raw_pointer_cast(s_head.data()),
                .size  = i_tail.size()};
    }
};

// The parents of a final (accel, freq) grid: four rows per parent row, two
// columns per parent column, as in a search.
void set_grid_parents(LevelCoords& fin,
                      SizeType grid_rows,
                      SizeType grid_cols,
                      SizeType mid_cols,
                      SizeType nbins,
                      std::mt19937& rng) {
    const SizeType ncoords_cur = grid_rows * grid_cols;
    std::uniform_real_distribution<float> unif(0.0F, 1.0F);
    std::vector<uint32_t> it(ncoords_cur);
    std::vector<uint32_t> ih(ncoords_cur);
    std::vector<float> st(ncoords_cur);
    std::vector<float> sh(ncoords_cur);
    for (SizeType a = 0; a < grid_rows; ++a) {
        for (SizeType f = 0; f < grid_cols; ++f) {
            const SizeType c  = (a * grid_cols) + f;
            const SizeType ma = a / 4;
            const SizeType mf = (f / 2) + (a % 4);
            it[c]             = static_cast<uint32_t>((ma * mid_cols) + mf);
            ih[c]             = static_cast<uint32_t>((ma * mid_cols) + mf + 1);
            st[c]             = unif(rng) * static_cast<float>(nbins);
            sh[c]             = unif(rng) * static_cast<float>(nbins);
        }
    }
    fin.i_tail.assign(it.begin(), it.end());
    fin.i_head.assign(ih.begin(), ih.end());
    fin.s_tail.assign(st.begin(), st.end());
    fin.s_head.assign(sh.begin(), sh.end());
}

// A random source level (2^depth segments, positive variances with a few
// zeros) and random coordinates for the levels above it. Compares the
// unfused levels plus score_and_filter_cuda_d against the fused kernel.
void check_final_score(SizeType nbins,
                       SizeType ncoords_src,
                       SizeType ncoords_cur,
                       std::vector<uint32_t> widths,
                       float fold_scale,
                       bool freq_only,
                       std::uint32_t seed,
                       int depth                       = 1,
                       loki::detection::ScoreMode mode = {},
                       float double_c2                 = 0.0F) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::uniform_real_distribution<float> unif(0.0F, 1.0F);
    const SizeType stride = 2 * nbins;
    const SizeType nseg   = SizeType{1} << static_cast<unsigned>(depth);
    std::vector<float> source(nseg * ncoords_src * stride);
    for (SizeType p = 0; p < nseg * ncoords_src; ++p) {
        for (SizeType i = 0; i < nbins; ++i) {
            source[(p * stride) + i] = normal(rng) + 0.5F;
            // About 1% of the variances are zero (fold_norm_bin -> 0).
            source[(p * stride) + nbins + i] =
                unif(rng) < 0.01F ? 0.0F : 0.5F + unif(rng);
        }
    }
    // Sources 0 and 1 of every segment: no variance at all, and one NaN.
    for (SizeType s = 0; s < nseg; ++s) {
        const auto row = source.begin() +
                         static_cast<std::ptrdiff_t>(s * ncoords_src * stride);
        std::fill_n(row + static_cast<std::ptrdiff_t>(nbins), nbins, 0.0F);
        row[static_cast<std::ptrdiff_t>(stride)] =
            std::numeric_limits<float>::quiet_NaN();
    }
    // depth 2: an intermediate level of ncoords_mid coordinates.
    const SizeType ncoords_mid =
        depth == 2 ? (ncoords_src + ncoords_cur) / 2 : ncoords_src;
    LevelCoords mid(ncoords_mid, ncoords_src, nbins, freq_only, rng);
    LevelCoords fin(ncoords_cur, ncoords_mid, nbins, freq_only, rng);

    const thrust::device_vector<float> source_d(source.begin(), source.end());
    const thrust::device_vector<uint32_t> widths_d(widths.begin(),
                                                   widths.end());
    const SizeType nscores  = ncoords_cur * widths.size();
    const float threshold   = 0.0F;
    const float* source_ptr = thrust::raw_pointer_cast(source_d.data());
    cudaStream_t stream     = nullptr;
    loki::memory::DeviceCounter counter;

    // Unfused: write the levels, then score the final one.
    const auto merge = [&](const float* in, float* out, LevelCoords& c,
                           SizeType ncur, SizeType nprev, SizeType nsegs) {
        if (freq_only) {
            loki::core::ffa_iter_freq_cuda(in, out, c.freq(), ncur, nprev,
                                           nsegs, nbins, stream);
        } else {
            loki::core::ffa_iter_cuda(in, out, c.accel(), ncur, nprev, nsegs,
                                      nbins, stream);
        }
    };
    thrust::device_vector<float> mid_d(2 * ncoords_mid * stride);
    const float* parent_ptr = source_ptr;
    if (depth == 2) {
        merge(source_ptr, thrust::raw_pointer_cast(mid_d.data()), mid,
              ncoords_mid, ncoords_src, 2);
        parent_ptr = thrust::raw_pointer_cast(mid_d.data());
    }
    thrust::device_vector<float> fold_d(ncoords_cur * stride);
    merge(parent_ptr, thrust::raw_pointer_cast(fold_d.data()), fin, ncoords_cur,
          ncoords_mid, 1);
    thrust::device_vector<float> ref_scores_d(nscores);
    thrust::device_vector<uint32_t> ref_indices_d(nscores);
    const SizeType n_ref = loki::detection::score_and_filter_cuda_d(
        loki::cuda_utils::as_span(fold_d), loki::cuda_utils::as_span(widths_d),
        loki::cuda_utils::as_span(ref_scores_d),
        loki::cuda_utils::as_span(ref_indices_d), threshold, ncoords_cur, nbins,
        stream, counter, fold_scale, mode, double_c2);

    // Fused.
    thrust::device_vector<float> scores_d(nscores);
    thrust::device_vector<uint32_t> indices_d(nscores);
    counter.reset(stream);
    loki::core::FFAFinalScoreArgs args{
        .widths     = thrust::raw_pointer_cast(widths_d.data()),
        .nwidths    = static_cast<uint32_t>(widths.size()),
        .threshold  = threshold,
        .fold_scale = fold_scale,
        .scores     = thrust::raw_pointer_cast(scores_d.data()),
        .indices    = thrust::raw_pointer_cast(indices_d.data()),
        .counter    = counter.data(),
        .score_mode = mode,
        .double_c2  = double_c2};
    // Used where the rows do not fit in shared memory: 3 profiles at a time.
    thrust::device_vector<float> scratch_d(3 * stride);
    args.scratch           = thrust::raw_pointer_cast(scratch_d.data());
    args.scratch_bytes     = scratch_d.size() * sizeof(float);
    const auto score_fused = [&] {
        if (freq_only) {
            loki::core::ffa_freq_final_score_cuda(
                source_ptr, fin.freq(), mid.freq(), ncoords_cur, ncoords_mid,
                ncoords_src, depth, nbins, args, stream);
        } else {
            loki::core::ffa_final_score_cuda(
                source_ptr, fin.accel(), mid.accel(), ncoords_cur, ncoords_mid,
                ncoords_src, depth, nbins, args, stream);
        }
        return counter.value_sync(stream);
    };
    const SizeType n_fused = score_fused();

    REQUIRE(n_ref > 0);
    REQUIRE(n_fused == n_ref);
    const auto ref   = collect(ref_scores_d, ref_indices_d, n_ref);
    const auto fused = collect(scores_d, indices_d, n_fused);
    if (mode == loki::detection::ScoreMode::kBoxcarGlrt) {
        CHECK(bit_equal(ref, fused));
        const auto [strong, t] = hits_at_own_threshold(ref);
        args.threshold         = t;
        args.first_pass        = true;
        args.wmax              = std::ranges::max(widths);
        counter.reset(stream);
        const SizeType n_first = score_fused();
        CHECK(bit_equal(strong, collect(scores_d, indices_d, n_first)));
    } else {
        // The fused and standalone double scorers order the same float
        // operations differently.
        CHECK(near_equal(ref, fused));
    }
}

// Fourier variant: the unfused complex levels (the sweep's merge kernel), a
// cuFFT C2R (normalized) and score_and_filter_cuda_d, against the fused
// kernel (on-chip inverse FFT, direct or Bluestein, the 1/nbins deferred to
// fold_scale; depth 2 merges the level in between on chip too). Every
// (profile, width) passes, so the two score lists align by index; the
// phasors and the transforms differ in rounding, so compare with a
// tolerance.
void check_final_score_fourier(SizeType nbins,
                               SizeType ncoords_src,
                               SizeType ncoords_cur,
                               std::vector<uint32_t> widths,
                               bool freq_only,
                               std::uint32_t seed,
                               int depth                       = 1,
                               loki::detection::ScoreMode mode = {},
                               float double_c2                 = 0.0F) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    const SizeType nbins_f = (nbins / 2) + 1;
    const SizeType stride  = 2 * nbins_f;
    const SizeType nseg    = SizeType{1} << static_cast<unsigned>(depth);
    // Source harmonics: e random; v the spectrum of a positive profile.
    std::vector<loki::ComplexTypeCUDA> source(nseg * ncoords_src * stride);
    for (SizeType p = 0; p < nseg * ncoords_src; ++p) {
        for (SizeType k = 0; k < nbins_f; ++k) {
            const float scale = 1.0F / std::sqrt(static_cast<float>(nbins));
            source[(p * stride) + k] = {normal(rng) * scale * 4.0F,
                                        normal(rng) * scale * 4.0F};
            source[(p * stride) + nbins_f + k] =
                k == 0 ? loki::ComplexTypeCUDA{static_cast<float>(nbins), 0.0F}
                       : loki::ComplexTypeCUDA{0.01F * normal(rng),
                                               0.01F * normal(rng)};
        }
    }
    const SizeType ncoords_mid =
        depth == 2 ? (ncoords_src + ncoords_cur) / 2 : ncoords_src;
    LevelCoords mid(ncoords_mid, ncoords_src, nbins, freq_only, rng);
    LevelCoords fin(ncoords_cur, ncoords_mid, nbins, freq_only, rng);
    const thrust::device_vector<loki::ComplexTypeCUDA> source_d(source.begin(),
                                                                source.end());
    const thrust::device_vector<uint32_t> widths_d(widths.begin(),
                                                   widths.end());
    const SizeType nscores = ncoords_cur * widths.size();
    const float threshold  = -1.0e30F;
    const auto* source_ptr = thrust::raw_pointer_cast(source_d.data());
    cudaStream_t stream    = nullptr;
    loki::memory::DeviceCounter counter;

    const auto merge = [&](const loki::ComplexTypeCUDA* in,
                           loki::ComplexTypeCUDA* out, LevelCoords& c,
                           SizeType ncur, SizeType nprev, SizeType nsegs) {
        if (freq_only) {
            loki::core::ffa_complex_iter_freq_sweep_cuda(
                in, out, c.freq(), ncur, nprev, nsegs, nbins_f, nbins, stream);
        } else {
            loki::core::ffa_complex_iter_sweep_cuda(
                in, out, c.accel(), ncur, nprev, nsegs, nbins_f, nbins, stream);
        }
    };
    thrust::device_vector<loki::ComplexTypeCUDA> mid_d(2 * ncoords_mid *
                                                       stride);
    const loki::ComplexTypeCUDA* parent_ptr = source_ptr;
    if (depth == 2) {
        merge(source_ptr, thrust::raw_pointer_cast(mid_d.data()), mid,
              ncoords_mid, ncoords_src, 2);
        parent_ptr = thrust::raw_pointer_cast(mid_d.data());
    }
    thrust::device_vector<loki::ComplexTypeCUDA> fold_c(ncoords_cur * stride);
    merge(parent_ptr, thrust::raw_pointer_cast(fold_c.data()), fin, ncoords_cur,
          ncoords_mid, 1);
    thrust::device_vector<float> fold_r(ncoords_cur * 2 * nbins);
    loki::math::irfft_batch_cuda(loki::cuda_utils::as_span(fold_c),
                                 loki::cuda_utils::as_span(fold_r),
                                 ncoords_cur * 2, nbins, stream, 0);
    thrust::device_vector<float> ref_scores_d(nscores);
    thrust::device_vector<uint32_t> ref_indices_d(nscores);
    const SizeType n_ref = loki::detection::score_and_filter_cuda_d(
        loki::cuda_utils::as_span(fold_r), loki::cuda_utils::as_span(widths_d),
        loki::cuda_utils::as_span(ref_scores_d),
        loki::cuda_utils::as_span(ref_indices_d), threshold, ncoords_cur, nbins,
        stream, counter, 1.0F, mode, double_c2);

    thrust::device_vector<float> scores_d(nscores);
    thrust::device_vector<uint32_t> indices_d(nscores);
    counter.reset(stream);
    const bool on_chip = loki::core::ffa_final_score_fourier_supported(nbins);
    const auto table   = on_chip ? loki::core::ffa_fourier_fft_table(nbins)
                                 : std::vector<loki::ComplexTypeCUDA>{};
    const thrust::device_vector<loki::ComplexTypeCUDA> table_d(table.begin(),
                                                               table.end());
    // Without a transform on chip: batches of 3 profiles in device memory.
    thrust::device_vector<loki::ComplexTypeCUDA> scratch_d(6 * stride);
    loki::math::GpuFFTManager fft(0);
    loki::core::FFAFinalScoreArgs args{
        .widths     = thrust::raw_pointer_cast(widths_d.data()),
        .nwidths    = static_cast<uint32_t>(widths.size()),
        .threshold  = threshold,
        .fold_scale = 1.0F / static_cast<float>(nbins),
        .scores     = thrust::raw_pointer_cast(scores_d.data()),
        .indices    = thrust::raw_pointer_cast(indices_d.data()),
        .counter    = counter.data(),
        .score_mode = mode,
        .double_c2  = double_c2};
    args.fft_table         = thrust::raw_pointer_cast(table_d.data());
    args.scratch           = thrust::raw_pointer_cast(scratch_d.data());
    args.scratch_bytes     = scratch_d.size() * sizeof(loki::ComplexTypeCUDA);
    args.fft               = &fft;
    const auto score_fused = [&] {
        if (freq_only) {
            loki::core::ffa_freq_final_score_fourier_cuda(
                source_ptr, fin.freq(), mid.freq(), ncoords_cur, ncoords_mid,
                ncoords_src, depth, nbins, args, stream);
        } else {
            loki::core::ffa_final_score_fourier_cuda(
                source_ptr, fin.accel(), mid.accel(), ncoords_cur, ncoords_mid,
                ncoords_src, depth, nbins, args, stream);
        }
        return counter.value_sync(stream);
    };
    const SizeType n_fused = score_fused();
    REQUIRE(n_ref == nscores);
    REQUIRE(n_fused == nscores);
    const auto ref   = collect(ref_scores_d, ref_indices_d, n_ref);
    const auto fused = collect(scores_d, indices_d, n_fused);
    REQUIRE(ref.indices == fused.indices);
    float max_diff = 0.0F;
    for (SizeType i = 0; i < nscores; ++i) {
        max_diff =
            std::max(max_diff, std::abs(ref.scores[i] - fused.scores[i]));
    }
    INFO("nbins " << nbins << " freq_only " << freq_only << " depth " << depth
                  << " max |dS/N| " << max_diff);
    CHECK(max_diff < 1.0e-5F);
    if (mode == loki::detection::ScoreMode::kBoxcarGlrt) {
        const auto [strong, t] = hits_at_own_threshold(fused);
        args.threshold         = t;
        args.first_pass        = true;
        args.wmax              = std::ranges::max(widths);
        counter.reset(stream);
        const SizeType n_first = score_fused();
        CHECK(bit_equal(strong, collect(scores_d, indices_d, n_first)));
    }
}

std::vector<uint32_t> geometric_widths(SizeType nbins, SizeType count) {
    std::vector<uint32_t> w;
    double x = 1.0;
    while (w.size() < count) {
        const auto v = static_cast<uint32_t>(x);
        if (w.empty() || v > w.back()) {
            w.push_back(v);
        }
        x *= 1.3;
        if (v >= nbins / 2) {
            break;
        }
    }
    return w;
}

} // namespace

TEST_CASE("Fused final FFA level and score match the unfused path bit for bit",
          "[ffa][cuda][score]") {
    if (!loki::is_available(Backend::kCUDA)) {
        SKIP("CUDA backend not available");
    }
    const loki::cuda_utils::CudaSetDeviceGuard device_guard(0);
    const bool freq_only = GENERATE(false, true);
    SECTION("thread regime (nbins <= 64, >= 2^16 profiles)") {
        const SizeType nbins  = GENERATE(32, 64);
        const SizeType nwidth = GENERATE(5, 12, 20);
        const auto widths     = geometric_widths(nbins, nwidth);
        check_final_score(nbins, 30000, 70001, widths, 1.0F, freq_only, 1);
        check_final_score(nbins, 30000, 70001, widths,
                          1.0F / static_cast<float>(nbins), freq_only, 2);
    }
    SECTION("warp regime (larger nbins, or few profiles)") {
        const SizeType nbins = GENERATE(50, 64, 128, 256, 1024, 7000);
        // Every width bucket of the warp scorer's multi-value reduction.
        const SizeType nwidth = GENERATE(6, 14, 20, 30);
        const auto widths     = geometric_widths(nbins, nwidth);
        check_final_score(nbins, 500, 1201, widths, 1.0F, freq_only, 3);
        check_final_score(nbins, 500, 1201, widths,
                          1.0F / static_cast<float>(nbins), freq_only, 4);
    }
    SECTION("two levels merged on chip (depth 2)") {
        // 1203: 5 profiles fill the 48 KiB of a block but for the tables.
        const SizeType nbins = GENERATE(32, 64, 128, 256, 1203);
        const auto widths    = geometric_widths(nbins, 9);
        check_final_score(nbins, 20000, 70001, widths, 1.0F, freq_only, 7, 2);
        check_final_score(nbins, 300, 1201, widths, 1.0F, freq_only, 8, 2);
    }
}
TEST_CASE("Fused final FFA level matches the standalone double-boxcar scorer",
          "[ffa][cuda][score][double_boxcar]") {
    if (!loki::is_available(Backend::kCUDA)) {
        SKIP("CUDA backend not available");
    }
    const loki::cuda_utils::CudaSetDeviceGuard device_guard(0);
    constexpr auto kDouble = loki::detection::ScoreMode::kDoubleBoxcarGlrt;
    const bool freq_only   = GENERATE(false, true);
    const auto c2_of = [](SizeType nbins, const std::vector<uint32_t>& widths) {
        const std::vector<SizeType> w(widths.begin(), widths.end());
        return loki::detection::detail::lookup_double_c2(nbins, w);
    };
    SECTION("thread regime") {
        const SizeType nbins = GENERATE(32, 64);
        const auto widths    = geometric_widths(nbins, 8);
        check_final_score(nbins, 30000, 70001, widths, 1.0F, freq_only, 11, 1,
                          kDouble, c2_of(nbins, widths));
    }
    SECTION("warp regime, decimated partner stride from nbins = 256") {
        // 259: the decimated scan's terminal offset is not on the stride.
        const SizeType nbins = GENERATE(50, 128, 256, 259, 1024);
        const auto widths    = geometric_widths(nbins, 14);
        check_final_score(nbins, 500, 1201, widths, 1.0F, freq_only, 12, 1,
                          kDouble, c2_of(nbins, widths));
        check_final_score(nbins, 300, 1201, widths, 1.0F, freq_only, 13, 2,
                          kDouble, c2_of(nbins, widths));
    }
}

TEST_CASE("Fused Fourier final level and score match cuFFT C2R scoring",
          "[ffa][cuda][score]") {
    if (!loki::is_available(Backend::kCUDA)) {
        SKIP("CUDA backend not available");
    }
    const loki::cuda_utils::CudaSetDeviceGuard device_guard(0);
    // Direct transforms and Bluestein.
    const SizeType nbins =
        GENERATE(32, 64, 128, 256, 512, 1024, 7, 16, 25, 50, 63, 100, 129, 200,
                 333, 400, 800, 1000, 1023, 1999, 2048, 3001, 4096);
    const bool freq_only = GENERATE(false, true);
    const auto widths    = geometric_widths(nbins, 10);
    // Few profiles (warp regime) and, for nbins <= 64, >= 2^16 (thread);
    // the last level alone and the last two levels.
    const int depth = GENERATE(1, 2);
    check_final_score_fourier(nbins, 400, 1001, widths, freq_only, 5, depth);
    if (nbins <= 64) {
        check_final_score_fourier(nbins, 30000, 70001, widths, freq_only, 6,
                                  depth);
    }
}

TEST_CASE("Fused Fourier final level matches the standalone double-boxcar "
          "scorer",
          "[ffa][cuda][score][double_boxcar]") {
    if (!loki::is_available(Backend::kCUDA)) {
        SKIP("CUDA backend not available");
    }
    const loki::cuda_utils::CudaSetDeviceGuard device_guard(0);
    constexpr auto kDouble = loki::detection::ScoreMode::kDoubleBoxcarGlrt;
    // Direct and Bluestein; 259 puts the decimated scan's terminal
    // partner off the stride.
    const SizeType nbins = GENERATE(32, 64, 50, 256, 259, 1024);
    const bool freq_only = GENERATE(false, true);
    const int depth      = GENERATE(1, 2);
    const auto widths    = geometric_widths(nbins, 10);
    const std::vector<SizeType> w(widths.begin(), widths.end());
    const float c2 = loki::detection::detail::lookup_double_c2(nbins, w);
    check_final_score_fourier(nbins, 400, 1001, widths, freq_only, 21, depth,
                              kDouble, c2);
    if (nbins <= 64) {
        check_final_score_fourier(nbins, 30000, 70001, widths, freq_only, 22,
                                  depth, kDouble, c2);
    }
}

TEST_CASE("Fused Fourier scoring matches cuFFT C2R for every nbins",
          "[ffa][cuda][score]") {
    if (!loki::is_available(Backend::kCUDA)) {
        SKIP("CUDA backend not available");
    }
    const loki::cuda_utils::CudaSetDeviceGuard device_guard(0);
    for (SizeType nbins = 2; nbins <= 1024; ++nbins) {
        const auto widths =
            geometric_widths(nbins, std::min<SizeType>(nbins / 2, 6));
        check_final_score_fourier(nbins, 24, 61, widths, false,
                                  static_cast<std::uint32_t>(nbins), 1);
    }
}

TEST_CASE("Fused final FFA level parent pruning preserves all passing hits",
          "[ffa][cuda][score][prune]") {
    if (!loki::is_available(Backend::kCUDA)) {
        SKIP("CUDA backend not available");
    }
    const loki::cuda_utils::CudaSetDeviceGuard device_guard(0);
    const SizeType nbins       = GENERATE(32, 64);
    const int depth            = GENERATE(1, 2);
    const SizeType grid_rows   = 64;
    const SizeType grid_cols   = 1100;
    const SizeType ncoords_cur = grid_rows * grid_cols;
    const SizeType mid_rows    = grid_rows / 4;
    const SizeType mid_cols    = (grid_cols / 2) + 8;
    const SizeType ncoords_mid = mid_rows * mid_cols;
    const SizeType ncoords_src = depth == 2 ? 4096 : ncoords_mid;
    const auto widths          = geometric_widths(nbins, 8);
    std::mt19937 rng(42);
    LevelCoords mid(ncoords_mid, ncoords_src, nbins, false, rng);
    LevelCoords fin(ncoords_cur, ncoords_mid, nbins, false, rng);
    set_grid_parents(fin, grid_rows, grid_cols, mid_cols, nbins, rng);
    std::uniform_real_distribution<float> unif(0.0F, 1.0F);

    const thrust::device_vector<uint32_t> widths_d(widths.begin(),
                                                   widths.end());
    const SizeType nscores = ncoords_cur * widths.size();
    const float threshold  = 4.5F;
    cudaStream_t stream    = nullptr;
    loki::memory::DeviceCounter counter;

    std::normal_distribution<float> normal(0.0F, 1.0F);
    const SizeType stride = 2 * nbins;
    const SizeType nseg   = SizeType{1} << static_cast<unsigned>(depth);
    std::vector<float> source(nseg * ncoords_src * stride);
    for (SizeType p = 0; p < nseg * ncoords_src; ++p) {
        for (SizeType i = 0; i < nbins; ++i) {
            source[(p * stride) + i]         = normal(rng);
            source[(p * stride) + nbins + i] = 1.0F + (0.2F * unif(rng));
        }
    }
    for (SizeType seg = 0; seg < nseg; ++seg) {
        for (SizeType p = 0; p < ncoords_src; p += 128) {
            source[(((seg * ncoords_src) + p) * stride) + 5] += 8.0F;
        }
    }
    const thrust::device_vector<float> source_d(source.begin(), source.end());
    const float* source_ptr = thrust::raw_pointer_cast(source_d.data());

    thrust::device_vector<float> mid_d(2 * ncoords_mid * stride);
    const float* parent_ptr = source_ptr;
    if (depth == 2) {
        loki::core::ffa_iter_cuda(
            source_ptr, thrust::raw_pointer_cast(mid_d.data()), mid.accel(),
            ncoords_mid, ncoords_src, 2, nbins, stream);
        parent_ptr = thrust::raw_pointer_cast(mid_d.data());
    }
    thrust::device_vector<float> fold_d(ncoords_cur * stride);
    loki::core::ffa_iter_cuda(
        parent_ptr, thrust::raw_pointer_cast(fold_d.data()), fin.accel(),
        ncoords_cur, ncoords_mid, 1, nbins, stream);
    thrust::device_vector<float> ref_scores_d(nscores);
    thrust::device_vector<uint32_t> ref_indices_d(nscores);
    const SizeType n_ref = loki::detection::score_and_filter_cuda_d(
        loki::cuda_utils::as_span(fold_d), loki::cuda_utils::as_span(widths_d),
        loki::cuda_utils::as_span(ref_scores_d),
        loki::cuda_utils::as_span(ref_indices_d), threshold, ncoords_cur, nbins,
        stream, counter, 1.0F);

    thrust::device_vector<float> scores_d(nscores);
    thrust::device_vector<uint32_t> indices_d(nscores);
    counter.reset(stream);
    const loki::core::FFAFinalScoreArgs args{
        .widths    = thrust::raw_pointer_cast(widths_d.data()),
        .nwidths   = static_cast<uint32_t>(widths.size()),
        .threshold = threshold,
        .scores    = thrust::raw_pointer_cast(scores_d.data()),
        .indices   = thrust::raw_pointer_cast(indices_d.data()),
        .counter   = counter.data(),
        .grid_rows = static_cast<uint32_t>(grid_rows),
        .grid_cols = static_cast<uint32_t>(grid_cols),
        .tile_rows = 16U};
    loki::core::ffa_final_score_cuda(source_ptr, fin.accel(), mid.accel(),
                                     ncoords_cur, ncoords_mid, ncoords_src,
                                     depth, nbins, args, stream);
    const SizeType n_fused = counter.value_sync(stream);
    REQUIRE(n_ref > 0);
    REQUIRE(n_fused == n_ref);
    CHECK(bit_equal(collect(ref_scores_d, ref_indices_d, n_ref),
                    collect(scores_d, indices_d, n_fused)));
}

// Scores above a threshold that is itself a score, with and without the bound
// of the parents, on noise with a few pulses and a few uneven variances. With
// an offset: that much e per v, and uneven variances in every other row.
template <typename FoldT>
void check_parent_bound(SizeType nbins, float offset = 0.0F) {
    constexpr float kSigma     = 100.0F; // V per bin 1e4, as in a search
    constexpr bool kFourier    = !std::is_same_v<FoldT, float>;
    const SizeType grid_rows   = 64;
    const SizeType grid_cols   = 1100;
    const SizeType ncoords_cur = grid_rows * grid_cols;
    const SizeType mid_cols    = (grid_cols / 2) + 8;
    const SizeType ncoords_mid = (grid_rows / 4) * mid_cols;
    const SizeType ncoords_src = 4096;
    const int depth            = 2;
    const SizeType nseg        = 4;
    std::mt19937 rng(7);
    LevelCoords mid(ncoords_mid, ncoords_src, nbins, false, rng);
    LevelCoords fin(ncoords_cur, ncoords_mid, nbins, false, rng);
    set_grid_parents(fin, grid_rows, grid_cols, mid_cols, nbins, rng);

    std::normal_distribution<float> normal(0.0F, 1.0F);
    const SizeType len = kFourier ? (nbins / 2) + 1 : nbins;
    std::vector<FoldT> source(nseg * ncoords_src * 2 * len);
    for (SizeType p = 0; p < nseg * ncoords_src; ++p) {
        FoldT* e = source.data() + (p * 2 * len);
        FoldT* v = e + len;
        const float uneven =
            p % (offset != 0.0F ? 2 : 1000) == 0 ? 0.2F : 0.001F;
        const float pulse = p % 128 == 0 ? 16.0F * kSigma : 0.0F;
        const auto n      = static_cast<float>(nbins);
        for (SizeType k = 0; k < len; ++k) {
            if constexpr (kFourier) {
                const float s = kSigma * std::sqrt(n / 2.0F);
                e[k]          = {(s * normal(rng)) + pulse,
                                 k == 0 ? 0.0F : s * normal(rng)};
                v[k] = {kSigma * kSigma *
                            (k == 0 ? n : (k == 1 ? uneven * n / 2.0F : 0.0F)),
                        0.0F};
            } else {
                e[k] = kSigma * normal(rng) + (k == 5 ? pulse : 0.0F);
                v[k] =
                    kSigma * kSigma * (1.0F + (k % 2 == 0 ? uneven : -uneven));
                // A gap of one bin with a pulse in it, in rows and bins that
                // different lanes of a warp read.
                if (p % 40 == 3 && k < 2) {
                    v[k] = k == 0 ? 0.0F : 2.0F * kSigma * kSigma;
                    e[k] += k == 0 ? kSigma * static_cast<float>(p % 13) : 0.0F;
                }
            }
            e[k] += offset * v[k];
        }
    }
    const thrust::device_vector<FoldT> source_d(source.begin(), source.end());
    const FoldT* source_ptr = thrust::raw_pointer_cast(source_d.data());
    const auto widths       = geometric_widths(nbins, 8);
    const thrust::device_vector<uint32_t> widths_d(widths.begin(),
                                                   widths.end());
    thrust::device_vector<float> scores_d(ncoords_cur * widths.size());
    thrust::device_vector<uint32_t> indices_d(ncoords_cur * widths.size());
    cudaStream_t stream = nullptr;
    loki::memory::DeviceCounter counter;
    loki::core::FFAFinalScoreArgs args{
        .widths     = thrust::raw_pointer_cast(widths_d.data()),
        .nwidths    = static_cast<uint32_t>(widths.size()),
        .wmax       = std::ranges::max(widths),
        .threshold  = 4.0F,
        .fold_scale = kFourier ? 1.0F / static_cast<float>(nbins) : 1.0F,
        .scores     = thrust::raw_pointer_cast(scores_d.data()),
        .indices    = thrust::raw_pointer_cast(indices_d.data()),
        .counter    = counter.data(),
        .grid_rows  = static_cast<uint32_t>(grid_rows),
        .grid_cols  = static_cast<uint32_t>(grid_cols),
        .tile_rows  = 16U,
        .source     = {.first = nullptr,
                       .rows  = 1,
                       .cols  = static_cast<uint32_t>(ncoords_src),
                       .width = static_cast<uint32_t>(ncoords_src)}};
    thrust::device_vector<loki::ComplexTypeCUDA> table_d;
    if (kFourier) {
        const auto table = loki::core::ffa_fourier_fft_table(nbins);
        table_d.assign(table.begin(), table.end());
        args.fft_table = thrust::raw_pointer_cast(table_d.data());
    }
    const auto score = [&] {
        if constexpr (kFourier) {
            loki::core::ffa_final_score_fourier_cuda(
                source_ptr, fin.accel(), mid.accel(), ncoords_cur, ncoords_mid,
                ncoords_src, depth, nbins, args, stream);
        } else {
            loki::core::ffa_final_score_cuda(
                source_ptr, fin.accel(), mid.accel(), ncoords_cur, ncoords_mid,
                ncoords_src, depth, nbins, args, stream);
        }
    };
    counter.reset(stream);
    score();
    const auto [strong, threshold] = hits_at_own_threshold(
        collect(scores_d, indices_d, counter.value_sync(stream)));
    REQUIRE(threshold > 4.0F);
    args.threshold = threshold;

    // Room for the bounds and a list of about a third of the profiles.
    thrust::device_vector<float> scratch_d((4 * ncoords_mid) +
                                           (2 * nseg * ncoords_src) +
                                           (ncoords_cur / 3) + 4096);
    const loki::core::FFAParentLevels levels{
        .fold_in      = source_ptr,
        .fourier      = kFourier,
        .final_level  = nullptr,
        .coords_final = fin.accel(),
        .prev_level   = nullptr,
        .coords_prev  = mid.accel(),
        .ncoords_cur  = static_cast<uint32_t>(ncoords_cur),
        .ncoords_prev = static_cast<uint32_t>(ncoords_mid),
        .ncoords_src  = static_cast<uint32_t>(ncoords_src),
        .nbins        = static_cast<uint32_t>(nbins),
        .prev         = {.first = nullptr,
                         .rows  = static_cast<uint32_t>(ncoords_mid / mid_cols),
                         .cols  = static_cast<uint32_t>(mid_cols),
                         .width = static_cast<uint32_t>(mid_cols)}};
    loki::core::FFAParentBound bound(levels, args,
                                     thrust::raw_pointer_cast(scratch_d.data()),
                                     scratch_d.size() * sizeof(float), stream);
    INFO("nbins " << nbins << " fourier " << kFourier << " offset " << offset);
    if (offset != 0.0F && !bound.active()) {
        return; // every profile is scored
    }
    REQUIRE(bound.active());
    CHECK(bound.piece() < ncoords_cur);
    counter.reset(stream);
    SizeType left = 0;
    for (SizeType i = 0; i < bound.positions(); i += bound.piece()) {
        args.survivors   = bound.list();
        args.profile_end = bound.select(static_cast<uint32_t>(i));
        left += args.profile_end;
        if (args.profile_end > 0) {
            score();
        }
    }
    CHECK(left < ncoords_cur);
    CHECK(bit_equal(strong,
                    collect(scores_d, indices_d, counter.value_sync(stream))));
}

TEST_CASE("The bound of the parents keeps every hit", "[ffa][cuda][score]") {
    if (!loki::is_available(Backend::kCUDA)) {
        SKIP("CUDA backend not available");
    }
    const loki::cuda_utils::CudaSetDeviceGuard device_guard(0);
    check_parent_bound<float>(50);
    for (const SizeType nbins : {8, 16, 64, 96, 243, 256}) {
        check_parent_bound<loki::ComplexTypeCUDA>(nbins);
    }
    check_parent_bound<float>(50, 0.5F);
    check_parent_bound<loki::ComplexTypeCUDA>(64, 0.5F);
}
#endif // LOKI_ENABLE_CUDA
