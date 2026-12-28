#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <random>
#include <span>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "loki/algorithms/ffa.hpp"
#include "loki/common/coord.hpp"
#include "loki/common/types.hpp"
#include "loki/detection/score.hpp"
#include "loki/search/configs.hpp"

#include "lib/core/kernels.hpp"
#include "lib/core/taylor_ffa.hpp"
#include "lib/cpu/boxcar_kernels.hpp"
#include "lib/cpu/lane_fft.hpp"
#include "lib/detail/psr_utils.hpp"
#include "lib/detail/utils.hpp"

using loki::ComplexType;
using loki::SizeType;
using loki::coord::FFACoord;

namespace {

// Synthetic last three levels of an accel FFA. Level L-2 has 4 segments of
// `n2` rows; level L-1 rows read any level-(L-2) rows; final rows form a grid
// of `nrows` x `row_len` whose parents follow the accel layout (row r reads
// parent row r / 4, column ~ c / 2, the head with a per-row drift). A few
// rows drift far, so tiles must split to fit the parent scratch.
struct Levels {
    SizeType nbins;
    SizeType n2;
    SizeType nrows_prev;
    SizeType row_len_prev;
    SizeType nrows;
    SizeType row_len;
    std::vector<FFACoord> coords_prev;
    std::vector<FFACoord> coords;

    SizeType ncoords_prev() const { return nrows_prev * row_len_prev; }
    SizeType ncoords() const { return nrows * row_len; }
};

Levels make_levels(SizeType nbins, std::mt19937& rng) {
    Levels lv{.nbins        = nbins,
              .n2           = 300,
              .nrows_prev   = 5,
              .row_len_prev = 260,
              .nrows        = 19,
              .row_len      = 517,
              .coords_prev  = {},
              .coords       = {}};
    std::uniform_int_distribution<uint32_t> row2(
        0, static_cast<uint32_t>(lv.n2 - 1));
    std::uniform_real_distribution<float> shift(
        0.0F, static_cast<float>(nbins) - 0.01F);
    for (SizeType i = 0; i < lv.ncoords_prev(); ++i) {
        lv.coords_prev.push_back(
            {row2(rng), shift(rng), row2(rng), shift(rng)});
    }
    for (SizeType r = 0; r < lv.nrows; ++r) {
        const SizeType prow = std::min(r / 4, lv.nrows_prev - 1);
        // Rows 7 and 13 drift across most of the parent row.
        const auto drift =
            static_cast<std::int64_t>((r == 7 || r == 13) ? 200 : (r % 5) * 3);
        for (SizeType c = 0; c < lv.row_len; ++c) {
            const auto col      = static_cast<std::int64_t>(c / 2);
            const auto head_col = std::clamp<std::int64_t>(
                col + drift - ((r == 13) ? static_cast<std::int64_t>(c) : 0), 0,
                static_cast<std::int64_t>(lv.row_len_prev - 1));
            const auto tail_col = std::min<std::int64_t>(
                col, static_cast<std::int64_t>(lv.row_len_prev - 1));
            lv.coords.push_back(
                {static_cast<uint32_t>((prow * lv.row_len_prev) + tail_col),
                 shift(rng),
                 static_cast<uint32_t>((prow * lv.row_len_prev) + head_col),
                 shift(rng)});
        }
    }
    return lv;
}

struct Collected {
    SizeType stride;
    std::vector<float> profiles;
};

void collect_real(const float* profiles,
                  SizeType coord_begin,
                  SizeType nprofiles,
                  SizeType nbins,
                  void* ctx) {
    auto& out = *static_cast<Collected*>(ctx);
    std::memcpy(out.profiles.data() + (coord_begin * 2 * nbins), profiles,
                nprofiles * 2 * nbins * sizeof(float));
}

struct CollectedComplex {
    SizeType stride;
    std::vector<ComplexType> profiles;
};

void collect_complex(ComplexType* tile,
                     SizeType coord_begin,
                     SizeType count,
                     void* ctx) {
    auto& out = *static_cast<CollectedComplex*>(ctx);
    std::memcpy(
        static_cast<void*>(out.profiles.data() + (coord_begin * out.stride)),
        tile, count * out.stride * sizeof(ComplexType));
}

} // namespace

TEST_CASE("Two fused final levels are bit-exact with the stored level L-1",
          "[ffa][fused][final2]") {
    const SizeType nbins = GENERATE(SizeType{32}, SizeType{50});
    const SizeType tile  = GENERATE(SizeType{1}, SizeType{16}, SizeType{128});
    const int nthreads   = GENERATE(1, 3);
    std::mt19937 rng(static_cast<unsigned>(nbins * 7 + tile));
    const Levels lv = make_levels(nbins, rng);

    std::normal_distribution<float> dist(0.0F, 1.0F);
    std::vector<float> level2(4 * lv.n2 * 2 * nbins);
    for (auto& x : level2) {
        x = dist(rng);
    }
    std::vector<float> level1(2 * lv.ncoords_prev() * 2 * nbins);
    loki::core::ffa_iter(level2.data(), level1.data(), lv.coords_prev.data(),
                         lv.ncoords_prev(), lv.n2, /*nsegments=*/2, nbins, 1);

    Collected expected{.stride = 2 * nbins,
                       .profiles =
                           std::vector<float>(lv.ncoords() * 2 * nbins)};
    loki::core::ffa_final_scored(
        level1.data(), lv.coords.data(), lv.ncoords(), lv.ncoords_prev(), nbins,
        lv.row_len, lv.row_len_prev, tile, &collect_real, &expected, nthreads);
    Collected fused{.stride   = 2 * nbins,
                    .profiles = std::vector<float>(lv.ncoords() * 2 * nbins)};
    loki::core::ffa_final2_scored(level2.data(), lv.coords_prev.data(),
                                  lv.coords.data(), lv.ncoords(), lv.n2, nbins,
                                  lv.row_len, lv.row_len_prev, tile,
                                  &collect_real, &fused, nthreads);
    INFO("nbins=" << nbins << " tile=" << tile << " nthreads=" << nthreads);
    CHECK(std::memcmp(fused.profiles.data(), expected.profiles.data(),
                      expected.profiles.size() * sizeof(float)) == 0);
}

TEST_CASE("Two fused final Fourier levels are bit-exact with the stored "
          "level L-1",
          "[ffa][fused][final2]") {
    const SizeType nbins   = GENERATE(SizeType{32}, SizeType{50});
    const SizeType tile    = GENERATE(SizeType{32}, SizeType{128});
    const int nthreads     = GENERATE(1, 3);
    const SizeType nbins_f = (nbins / 2) + 1;
    std::mt19937 rng(static_cast<unsigned>(nbins * 11 + tile));
    const Levels lv = make_levels(nbins, rng);

    std::normal_distribution<float> dist(0.0F, 1.0F);
    std::vector<ComplexType> level2(4 * lv.n2 * 2 * nbins_f);
    for (auto& x : level2) {
        x = ComplexType{dist(rng), dist(rng)};
    }
    std::vector<ComplexType> level1(2 * lv.ncoords_prev() * 2 * nbins_f);
    loki::utils::UninitVector<std::byte> step_table(SizeType{1} << 20U);
    loki::core::ffa_complex_iter(
        level2.data(), level1.data(), lv.coords_prev.data(), lv.ncoords_prev(),
        lv.n2, /*nsegments=*/2, nbins_f, nbins, step_table, 1);

    const SizeType stride = 2 * nbins_f;
    CollectedComplex expected{
        .stride   = stride,
        .profiles = std::vector<ComplexType>(lv.ncoords() * stride)};
    loki::core::ffa_complex_final_tiles(
        level1.data(), lv.coords.data(), lv.ncoords(), lv.ncoords_prev(),
        nbins_f, nbins, lv.row_len, lv.row_len_prev, tile, &collect_complex,
        &expected, nthreads);
    CollectedComplex fused{.stride = stride,
                           .profiles =
                               std::vector<ComplexType>(lv.ncoords() * stride)};
    loki::core::ffa_complex_final2_tiles(
        level2.data(), lv.coords_prev.data(), lv.coords.data(), lv.ncoords(),
        lv.ncoords_prev(), lv.n2, nbins_f, nbins, lv.row_len, lv.row_len_prev,
        tile, &collect_complex, &fused, nthreads);
    INFO("nbins=" << nbins << " tile=" << tile << " nthreads=" << nthreads);
    CHECK(std::memcmp(static_cast<const void*>(fused.profiles.data()),
                      static_cast<const void*>(expected.profiles.data()),
                      expected.profiles.size() * sizeof(ComplexType)) == 0);
}

namespace {

// Reference for the resolve below: one half of a level (LATTER 0: tail, 1:
// head) per pass, in plain loops.
template <int LATTER>
void resolve_half_accel(std::span<const SizeType> param_grid_count_cur,
                        std::span<const SizeType> param_grid_count_prev,
                        std::span<const loki::ParamLimit> param_limits,
                        std::span<FFACoord> coords,
                        SizeType ffa_level,
                        double tseg_brute,
                        SizeType nbins) {
    const SizeType n_accel_cur        = param_grid_count_cur[0];
    const SizeType n_freq_cur         = param_grid_count_cur[1];
    const SizeType n_accel_prev       = param_grid_count_prev[0];
    const SizeType n_freq_prev        = param_grid_count_prev[1];
    const loki::ParamLimit& lim_accel = param_limits[0];
    const loki::ParamLimit& lim_freq  = param_limits[1];

    const double tsegment =
        std::ldexp(tseg_brute, static_cast<int>(ffa_level - 1));
    const auto delta_t = (static_cast<double>(LATTER) - 0.5) * tsegment;

    // Pre-compute constants to avoid repeated calculations
    const auto half_delta_t_sq = 0.5 * delta_t * delta_t;

    for (SizeType accel_idx = 0; accel_idx < n_accel_cur; ++accel_idx) {
        // Generate parameters on the fly
        const auto a_cur = loki::psr_utils::get_param_val_at_idx(
            lim_accel, n_accel_cur, accel_idx);
        const auto a_new = a_cur;
        const auto v_new = a_cur * delta_t;
        const auto d_new = a_cur * half_delta_t_sq;
        const auto idx_a = loki::psr_utils::get_nearest_idx_analytical(
            a_new, lim_accel, n_accel_prev);
        const auto coord_a_offset = accel_idx * n_freq_cur;
        const auto idx_a_offset   = idx_a * n_freq_prev;

        for (SizeType freq_idx = 0; freq_idx < n_freq_cur; ++freq_idx) {
            const auto f_cur = loki::psr_utils::get_param_val_at_idx(
                lim_freq, n_freq_cur, freq_idx);
            const auto f_new = f_cur * (1.0 - (v_new * loki::utils::kInvCval));
            const auto delay_rel = d_new * loki::utils::kInvCval;

            const auto relative_phase = loki::psr_utils::get_phase_idx(
                delta_t, f_cur, nbins, delay_rel);
            const auto idx_f = loki::psr_utils::get_nearest_idx_analytical(
                f_new, lim_freq, n_freq_prev);

            const auto final_idx = static_cast<uint32_t>(idx_a_offset + idx_f);
            const auto coord_idx = coord_a_offset + freq_idx;
            if constexpr (LATTER == 0) {
                coords[coord_idx].i_tail     = final_idx;
                coords[coord_idx].shift_tail = relative_phase;
            } else {
                coords[coord_idx].i_head     = final_idx;
                coords[coord_idx].shift_head = relative_phase;
            }
        }
    }
}

template <int LATTER>
void resolve_half_jerk(std::span<const SizeType> param_grid_count_cur,
                       std::span<const SizeType> param_grid_count_prev,
                       std::span<const loki::ParamLimit> param_limits,
                       std::span<FFACoord> coords,
                       SizeType ffa_level,
                       double tseg_brute,
                       SizeType nbins) {

    const SizeType n_jerk_cur         = param_grid_count_cur[0];
    const SizeType n_accel_cur        = param_grid_count_cur[1];
    const SizeType n_freq_cur         = param_grid_count_cur[2];
    const SizeType n_jerk_prev        = param_grid_count_prev[0];
    const SizeType n_accel_prev       = param_grid_count_prev[1];
    const SizeType n_freq_prev        = param_grid_count_prev[2];
    const loki::ParamLimit& lim_jerk  = param_limits[0];
    const loki::ParamLimit& lim_accel = param_limits[1];
    const loki::ParamLimit& lim_freq  = param_limits[2];

    const double tsegment =
        std::ldexp(tseg_brute, static_cast<int>(ffa_level - 1));
    const auto delta_t = (static_cast<double>(LATTER) - 0.5) * tsegment;

    // Pre-compute constants to avoid repeated calculations
    const auto delta_t_sq          = delta_t * delta_t;
    const auto delta_t_cubed       = delta_t_sq * delta_t;
    const auto half_delta_t_sq     = 0.5 * delta_t_sq;
    const auto sixth_delta_t_cubed = delta_t_cubed / 6.0;

    for (SizeType jerk_idx = 0; jerk_idx < n_jerk_cur; ++jerk_idx) {
        const auto j_cur = loki::psr_utils::get_param_val_at_idx(
            lim_jerk, n_jerk_cur, jerk_idx);
        const auto j_new = j_cur; // No transformation needed

        // Pre-compute jerk-related terms for this jerk value
        const auto j_delta_t             = j_cur * delta_t;
        const auto half_j_delta_t_sq     = 0.5 * j_cur * delta_t_sq;
        const auto j_sixth_delta_t_cubed = j_cur * sixth_delta_t_cubed;

        const auto idx_j = loki::psr_utils::get_nearest_idx_analytical(
            j_new, lim_jerk, n_jerk_prev);
        const auto coord_j_offset = jerk_idx * n_accel_cur * n_freq_cur;
        const auto idx_j_offset   = idx_j * n_accel_prev * n_freq_prev;

        for (SizeType accel_idx = 0; accel_idx < n_accel_cur; ++accel_idx) {
            const auto a_cur = loki::psr_utils::get_param_val_at_idx(
                lim_accel, n_accel_cur, accel_idx);
            const auto a_new = a_cur + j_delta_t;
            const auto v_new = (a_cur * delta_t) + half_j_delta_t_sq;
            const auto d_new =
                (a_cur * half_delta_t_sq) + j_sixth_delta_t_cubed;

            // Find accel index once per (jerk_idx, accel_idx) pair
            const auto idx_a = loki::psr_utils::get_nearest_idx_analytical(
                a_new, lim_accel, n_accel_prev);
            const auto coord_a_offset =
                coord_j_offset + (accel_idx * n_freq_cur);
            const auto idx_a_offset = idx_j_offset + (idx_a * n_freq_prev);

            for (SizeType freq_idx = 0; freq_idx < n_freq_cur; ++freq_idx) {
                const auto f_cur = loki::psr_utils::get_param_val_at_idx(
                    lim_freq, n_freq_cur, freq_idx);
                const auto f_new =
                    f_cur * (1.0 - (v_new * loki::utils::kInvCval));
                const auto delay_rel = d_new * loki::utils::kInvCval;

                const auto relative_phase = loki::psr_utils::get_phase_idx(
                    delta_t, f_cur, nbins, delay_rel);
                const auto idx_f = loki::psr_utils::get_nearest_idx_analytical(
                    f_new, lim_freq, n_freq_prev);

                const auto final_idx =
                    static_cast<uint32_t>(idx_a_offset + idx_f);
                const auto coord_idx = coord_a_offset + freq_idx;
                if constexpr (LATTER == 0) {
                    coords[coord_idx].i_tail     = final_idx;
                    coords[coord_idx].shift_tail = relative_phase;
                } else {
                    coords[coord_idx].i_head     = final_idx;
                    coords[coord_idx].shift_head = relative_phase;
                }
            }
        }
    }
}

} // namespace

TEST_CASE("Single-pass Taylor FFA resolve is bit-exact with per-half resolve",
          "[ffa][resolve]") {
    const int nthreads     = GENERATE(1, 4);
    const SizeType n_accel = GENERATE(SizeType{2}, SizeType{11});
    const SizeType n_freq  = 137;
    const SizeType nbins   = 64;
    const double tseg      = 0.065536;
    const SizeType level   = 5;

    SECTION("n_params = 2 (accel)") {
        const std::vector<SizeType> cur  = {n_accel, n_freq};
        const std::vector<SizeType> prev = {std::max<SizeType>(1, n_accel / 2),
                                            n_freq / 2};
        const std::vector<loki::ParamLimit> limits = {
            {.min = -50.0, .max = 50.0},
            {.min = 100.0, .max = 100.5},
        };
        const SizeType ncoords = cur[0] * cur[1];
        std::vector<FFACoord> expected(ncoords);
        std::vector<FFACoord> single_pass(ncoords);
        std::vector<FFACoord> row_pass(ncoords);

        resolve_half_accel<0>(cur, prev, limits, expected, level, tseg, nbins);
        resolve_half_accel<1>(cur, prev, limits, expected, level, tseg, nbins);

        loki::core::ffa_taylor_resolve_poly_batch(
            cur, prev, limits, single_pass, level, tseg, nbins, /*n_params=*/2,
            nthreads);
        loki::core::ffa_taylor_resolve_accel_rows(cur, prev, limits, row_pass,
                                                  level, tseg, nbins, 0, cur[0],
                                                  nthreads);

        CHECK(std::memcmp(single_pass.data(), expected.data(),
                          ncoords * sizeof(FFACoord)) == 0);
        CHECK(std::memcmp(row_pass.data(), expected.data(),
                          ncoords * sizeof(FFACoord)) == 0);
    }

    SECTION("n_params = 3 (jerk)") {
        const SizeType n_jerk            = 3;
        const std::vector<SizeType> cur  = {n_jerk, n_accel, n_freq};
        const std::vector<SizeType> prev = {
            2, std::max<SizeType>(1, n_accel / 2), n_freq / 2};
        const std::vector<loki::ParamLimit> limits = {
            {.min = -2.0, .max = 2.0},
            {.min = -50.0, .max = 50.0},
            {.min = 100.0, .max = 100.5},
        };
        const SizeType ncoords = cur[0] * cur[1] * cur[2];
        std::vector<FFACoord> expected(ncoords);
        std::vector<FFACoord> single_pass(ncoords);

        resolve_half_jerk<0>(cur, prev, limits, expected, level, tseg, nbins);
        resolve_half_jerk<1>(cur, prev, limits, expected, level, tseg, nbins);

        loki::core::ffa_taylor_resolve_poly_batch(
            cur, prev, limits, single_pass, level, tseg, nbins, /*n_params=*/3,
            nthreads);

        CHECK(std::memcmp(single_pass.data(), expected.data(),
                          ncoords * sizeof(FFACoord)) == 0);
    }
}

namespace {
struct PrunedScoreCtx {
    std::span<const SizeType> widths;
    float threshold{};
    SizeType scored_profiles{0};
    std::vector<loki::detection::SnrHit> hits;
};

void score_pruned_tile(const float* profiles,
                       SizeType coord_begin,
                       SizeType nprofiles,
                       SizeType nbins,
                       void* ctx) {
    auto& state = *static_cast<PrunedScoreCtx*>(ctx);
    state.scored_profiles += nprofiles;
    loki::detection::detail::BoxcarScorer3D scorer(nbins, state.widths.data(),
                                                   state.widths.size());
    loki::detection::detail::append_boxcar_hits(
        scorer, profiles, coord_begin, nprofiles, state.threshold, state.hits);
}

struct PrunedFourierScoreCtx {
    SizeType nbins{};
    std::span<const SizeType> widths;
    float threshold{};
    SizeType scored_profiles{0};
    std::vector<loki::detection::SnrHit> hits;
};

void score_pruned_fourier_tile(ComplexType* tile,
                               SizeType coord_begin,
                               SizeType count,
                               void* ctx) {
    auto& state = *static_cast<PrunedFourierScoreCtx*>(ctx);
    state.scored_profiles += count;
    std::vector<float> profiles(count * 2 * state.nbins);
    loki::lane_fft::inverse_batch(tile, profiles.data(), count * 2, state.nbins,
                                  /*nthreads=*/1);
    loki::detection::detail::BoxcarScorer3D scorer(
        state.nbins, state.widths.data(), state.widths.size());
    loki::detection::detail::append_boxcar_hits(scorer, profiles.data(),
                                                coord_begin, count,
                                                state.threshold, state.hits);
}
} // namespace

TEST_CASE("Two fused final levels with parent-bound pruning preserve all hits",
          "[ffa][fused][final2][prune]") {
    const SizeType nbins               = 64;
    const SizeType tile                = 128;
    const std::vector<SizeType> widths = {1, 2, 4, 8};
    constexpr float kThreshold         = 5.0F;
    std::mt19937 rng(42);
    const Levels lv = make_levels(nbins, rng);

    std::normal_distribution<float> noise(0.0F, 1.0F);
    std::vector<float> level2(4 * lv.n2 * 2 * nbins);
    for (SizeType s = 0; s < 4 * lv.n2; ++s) {
        float* e = level2.data() + (s * 2 * nbins);
        float* v = e + nbins;
        for (SizeType j = 0; j < nbins; ++j) {
            e[j] = noise(rng);
            v[j] = 16.0F + (0.5F * std::abs(noise(rng)));
        }
    }
    // Inject strong pulses into a couple of level-(L-2) rows so several final
    // coordinates exceed S/N = 5 while most tiles remain pure noise.
    for (SizeType s : {SizeType{5}, SizeType{42}, SizeType{305}}) {
        float* e = level2.data() + (s * 2 * nbins);
        for (SizeType j = 10; j < 14; ++j) {
            e[j] += 40.0F;
        }
    }

    PrunedScoreCtx ref_ctx{.widths          = widths,
                           .threshold       = kThreshold,
                           .scored_profiles = 0,
                           .hits            = {}};
    loki::core::ffa_final2_scored(level2.data(), lv.coords_prev.data(),
                                  lv.coords.data(), lv.ncoords(), lv.n2, nbins,
                                  lv.row_len, lv.row_len_prev, tile,
                                  &score_pruned_tile, &ref_ctx, /*nthreads=*/1,
                                  /*threshold=*/0.0F, widths);

    PrunedScoreCtx pruned_ctx{.widths          = widths,
                              .threshold       = kThreshold,
                              .scored_profiles = 0,
                              .hits            = {}};
    loki::core::ffa_final2_scored(level2.data(), lv.coords_prev.data(),
                                  lv.coords.data(), lv.ncoords(), lv.n2, nbins,
                                  lv.row_len, lv.row_len_prev, tile,
                                  &score_pruned_tile, &pruned_ctx,
                                  /*nthreads=*/1, kThreshold, widths);

    REQUIRE(!ref_ctx.hits.empty());
    CHECK(pruned_ctx.scored_profiles < ref_ctx.scored_profiles);
    REQUIRE(pruned_ctx.hits.size() == ref_ctx.hits.size());
    for (SizeType i = 0; i < ref_ctx.hits.size(); ++i) {
        CHECK(pruned_ctx.hits[i].score_index == ref_ctx.hits[i].score_index);
        CHECK(pruned_ctx.hits[i].snr == ref_ctx.hits[i].snr);
    }
}

TEST_CASE("Two fused final Fourier levels with parent-bound pruning preserve "
          "all hits",
          "[ffa][fused][final2][prune][fourier]") {
    const SizeType nbins               = GENERATE(SizeType{64}, SizeType{50});
    const SizeType nbins_f             = (nbins / 2) + 1;
    const SizeType tile                = 128;
    const std::vector<SizeType> widths = {1, 2, 4, 8};
    constexpr float kThreshold         = 5.0F;
    std::mt19937 rng(42 + static_cast<unsigned>(nbins));
    const Levels lv = make_levels(nbins, rng);

    std::normal_distribution<float> noise(0.0F, 1.0F);
    std::vector<float> level2_real(4 * lv.n2 * 2 * nbins);
    for (SizeType s = 0; s < 4 * lv.n2; ++s) {
        float* e = level2_real.data() + (s * 2 * nbins);
        float* v = e + nbins;
        for (SizeType j = 0; j < nbins; ++j) {
            e[j] = noise(rng);
            v[j] = 16.0F + (0.5F * std::abs(noise(rng)));
        }
    }
    for (SizeType s : {SizeType{5}, SizeType{42}, SizeType{305}}) {
        float* e = level2_real.data() + (s * 2 * nbins);
        for (SizeType j = 10; j < 14; ++j) {
            e[j] += 40.0F;
        }
    }
    std::vector<ComplexType> level2(4 * lv.n2 * 2 * nbins_f);
    loki::lane_fft::forward_batch(level2_real.data(), level2.data(),
                                  4 * lv.n2 * 2, nbins, /*nthreads=*/1);

    PrunedFourierScoreCtx ref_ctx{.nbins           = nbins,
                                  .widths          = widths,
                                  .threshold       = kThreshold,
                                  .scored_profiles = 0,
                                  .hits            = {}};
    loki::core::ffa_complex_final2_tiles(
        level2.data(), lv.coords_prev.data(), lv.coords.data(), lv.ncoords(),
        lv.ncoords_prev(), lv.n2, nbins_f, nbins, lv.row_len, lv.row_len_prev,
        tile, &score_pruned_fourier_tile, &ref_ctx, /*nthreads=*/1,
        /*threshold=*/0.0F, widths);

    PrunedFourierScoreCtx pruned_ctx{.nbins           = nbins,
                                     .widths          = widths,
                                     .threshold       = kThreshold,
                                     .scored_profiles = 0,
                                     .hits            = {}};
    loki::core::ffa_complex_final2_tiles(
        level2.data(), lv.coords_prev.data(), lv.coords.data(), lv.ncoords(),
        lv.ncoords_prev(), lv.n2, nbins_f, nbins, lv.row_len, lv.row_len_prev,
        tile, &score_pruned_fourier_tile, &pruned_ctx, /*nthreads=*/1,
        kThreshold, widths);

    REQUIRE(!ref_ctx.hits.empty());
    CHECK(pruned_ctx.scored_profiles < ref_ctx.scored_profiles);
    REQUIRE(pruned_ctx.hits.size() == ref_ctx.hits.size());
    for (SizeType i = 0; i < ref_ctx.hits.size(); ++i) {
        CHECK(pruned_ctx.hits[i].score_index == ref_ctx.hits[i].score_index);
        CHECK(pruned_ctx.hits[i].snr == ref_ctx.hits[i].snr);
    }
}

namespace {

// The heteroscedastic boxcar GLRT straight from its definition, in FP64 and
// apart from the library's scorers: the largest a E_W - b E_off over the
// widths and start bins whose window and off-window variances pass the floor.
double boxcar_glrt(std::span<const double> e,
                   std::span<const double> v,
                   std::span<const SizeType> widths) {
    const SizeType n = e.size();
    double e_tot     = 0.0;
    double v_tot     = 0.0;
    for (SizeType j = 0; j < n; ++j) {
        e_tot += e[j];
        v_tot += v[j];
    }
    double best = 0.0;
    for (const SizeType w : widths) {
        const double frac = static_cast<double>(w) / static_cast<double>(n);
        for (SizeType j = 0; j < n; ++j) {
            double e_w = 0.0;
            double v_w = 0.0;
            for (SizeType i = 0; i < w; ++i) {
                e_w += e[(j + i) % n];
                v_w += v[(j + i) % n];
            }
            const double v_off = v_tot - v_w;
            if (!(v_w > 0.1 * frac * v_tot &&
                  v_off > 0.1 * (1.0 - frac) * v_tot)) {
                continue;
            }
            const double a = std::sqrt(v_off / (v_w * v_tot));
            const double b = std::sqrt(v_w / (v_off * v_tot));
            best           = std::max(best, (a * e_w) - (b * (e_tot - e_w)));
        }
    }
    return best;
}

// One tail and one head parent, each a single level-(L-2) row, and `ncols`
// equal final coordinates: enough for the Fourier kernel to use its bound.
struct TwoParents {
    SizeType nbins;
    std::vector<float> level2; // [4 segments, 1 row, 2, nbins]
    std::vector<FFACoord> coords_prev{{0, 0.0F, 0, 0.0F}};
    std::vector<FFACoord> coords;

    TwoParents(std::span<const float> tail_e,
               std::span<const float> tail_v,
               std::span<const float> head_e,
               std::span<const float> head_v,
               SizeType shift_head)
        : nbins(tail_e.size()),
          level2(8 * nbins, 0.0F),
          coords(8, {0, 0.0F, 0, static_cast<float>(shift_head)}) {
        const auto put = [&](std::span<const float> x, SizeType row) {
            std::ranges::copy(x, level2.begin() +
                                     static_cast<std::ptrdiff_t>(row * nbins));
        };
        put(tail_e, 0);
        put(tail_v, 1);
        put(head_e, 4);
        put(head_v, 5);
    }

    [[nodiscard]] double score(std::span<const SizeType> widths) const {
        std::vector<double> e(nbins);
        std::vector<double> v(nbins);
        const auto shift = static_cast<SizeType>(coords[0].shift_head);
        for (SizeType j = 0; j < nbins; ++j) {
            const SizeType h = (j + nbins - shift) % nbins;
            e[j] = static_cast<double>(level2[j]) + level2[(4 * nbins) + h];
            v[j] = static_cast<double>(level2[nbins + j]) +
                   level2[(5 * nbins) + h];
        }
        return boxcar_glrt(e, v, widths);
    }
};

std::vector<loki::detection::SnrHit> hits_of(const TwoParents& in,
                                             float threshold,
                                             std::span<const SizeType> widths) {
    PrunedScoreCtx ctx{.widths          = widths,
                       .threshold       = threshold,
                       .scored_profiles = 0,
                       .hits            = {}};
    loki::core::ffa_final2_scored(
        in.level2.data(), in.coords_prev.data(), in.coords.data(),
        in.coords.size(), /*ncoords_prev2=*/1, in.nbins, in.coords.size(), 1,
        /*tile_coords=*/16, &score_pruned_tile, &ctx, 1, threshold, widths);
    return ctx.hits;
}

std::vector<loki::detection::SnrHit>
fourier_hits_of(const TwoParents& in,
                float threshold,
                std::span<const SizeType> widths,
                bool prune = true) {
    const SizeType nbins_f = (in.nbins / 2) + 1;
    std::vector<ComplexType> level2(8 * nbins_f);
    loki::lane_fft::forward_batch(in.level2.data(), level2.data(), 8, in.nbins,
                                  /*nthreads=*/1);
    PrunedFourierScoreCtx ctx{.nbins           = in.nbins,
                              .widths          = widths,
                              .threshold       = threshold,
                              .scored_profiles = 0,
                              .hits            = {}};
    loki::core::ffa_complex_final2_tiles(
        level2.data(), in.coords_prev.data(), in.coords.data(),
        in.coords.size(), 1, 1, nbins_f, in.nbins, in.coords.size(), 1,
        /*tile_coords=*/32, &score_pruned_fourier_tile, &ctx, 1,
        prune ? threshold : 0.0F, widths);
    return ctx.hits;
}

} // namespace

TEST_CASE("The parent bound keeps a pulse in the quiet bins of both parents",
          "[ffa][fused][final2][prune]") {
    // A pulse in a bin of low variance outscores what the mean variance of
    // the parents suggests.
    const SizeType nbins               = GENERATE(SizeType{4}, SizeType{8});
    const std::vector<SizeType> widths = {1};
    std::vector<float> tail_e(nbins, 0.0F);
    std::vector<float> tail_v(nbins, 5.0F);
    std::vector<float> head_e(nbins, 0.0F);
    std::vector<float> head_v(nbins, 5.0F);
    tail_e[0] = 6.0F;
    tail_v[0] = 0.5F;
    head_e[3] = 4.0F;
    head_v[3] = 0.5F;
    const TwoParents in(tail_e, tail_v, head_e, head_v, nbins - 3);
    const double score = in.score(widths);
    CHECK(score == Catch::Approx(nbins == 4 ? 9.8374 : 9.9293).epsilon(1e-4));

    const auto below = static_cast<float>(score - 0.01);
    const auto above = static_cast<float>(score + 0.01);
    CHECK(hits_of(in, below, widths).size() == in.coords.size());
    CHECK(fourier_hits_of(in, below, widths).size() == in.coords.size());
    CHECK(hits_of(in, above, widths).empty());
    CHECK(fourier_hits_of(in, above, widths).empty());
}

TEST_CASE("The parent bound never drops a profile above the threshold",
          "[ffa][fused][final2][prune]") {
    const SizeType nbins = GENERATE(SizeType{4}, SizeType{8}, SizeType{32});
    // Widths past nbins / 2 are scored as the negative of their complement.
    std::vector<SizeType> widths = {1, 2, nbins - 1};
    if (nbins > 4) {
        widths.insert(widths.begin() + 2, {3, nbins / 2, nbins - 2});
    }
    std::mt19937 rng(static_cast<unsigned>(nbins));
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::uniform_real_distribution<float> uniform(0.0F, 1.0F);
    SizeType n_scored = 0;
    for (int trial = 0; trial < 1500; ++trial) {
        const float spread = 2.0F * uniform(rng);
        const float zeros  = trial % 3 == 0 ? 0.3F : 0.0F;
        const float offset = trial % 5 == 0 ? 50.0F * normal(rng) : 0.0F;
        const auto fill    = [&](std::vector<float>& e, std::vector<float>& v) {
            for (SizeType j = 0; j < nbins; ++j) {
                v[j] = uniform(rng) < zeros ? 0.0F
                                            : std::exp(spread * normal(rng));
                e[j] = offset + (3.0F * std::sqrt(v[j]) * normal(rng));
            }
            // A pulse in the quietest bin.
            const auto quiet =
                static_cast<SizeType>(std::ranges::min_element(v) - v.begin());
            e[quiet] += 20.0F * uniform(rng);
            return quiet;
        };
        std::vector<float> tail_e(nbins);
        std::vector<float> tail_v(nbins);
        std::vector<float> head_e(nbins);
        std::vector<float> head_v(nbins);
        const SizeType tail_bin = fill(tail_e, tail_v);
        const SizeType head_bin = fill(head_e, head_v);
        // Aligned pulses in half of the trials, any shift in the others.
        const SizeType shift = trial % 2 == 0
                                   ? (tail_bin + nbins - head_bin) % nbins
                                   : static_cast<SizeType>(trial) % nbins;
        const TwoParents in(tail_e, tail_v, head_e, head_v, shift);
        const double score = in.score(widths);
        if (score < 4.1) {
            continue;
        }
        ++n_scored;
        CAPTURE(nbins, trial, score, spread, zeros, offset);
        // Room for the FP32 scorer, whose floors can also drop a window of
        // almost exactly the floor's variance.
        const auto threshold = static_cast<float>(score * (1.0 - 1.0e-3));
        // One hit or more (another width can pass too) at every coordinate.
        REQUIRE(hits_of(in, threshold, widths).size() >= in.coords.size());
        REQUIRE(fourier_hits_of(in, threshold, widths).size() >=
                in.coords.size());

        // Fourier folds also merge at fractions of a bin.
        TwoParents between = in;
        for (auto& c : between.coords) {
            c.shift_tail = 0.99F * uniform(rng);
            c.shift_head += 0.99F * uniform(rng);
        }
        const auto every = fourier_hits_of(between, 4.1F, widths, false);
        if (every.empty()) {
            continue;
        }
        const float best =
            0.9999F *
            std::ranges::max(every, {}, &loki::detection::SnrHit::snr).snr;
        REQUIRE(fourier_hits_of(between, best, widths).size() ==
                fourier_hits_of(between, best, widths, false).size());
    }
    CHECK(n_scored > 300);
}

TEST_CASE("The parent bound accepts empty input and zero variance",
          "[ffa][fused][final2][prune]") {
    const std::vector<SizeType> widths = {1, 2};
    const std::vector<float> e(8, 1.0F);
    const std::vector<float> zero(8, 0.0F);
    TwoParents in(e, zero, e, zero, 3);
    CHECK(hits_of(in, 5.0F, widths).empty());
    CHECK(fourier_hits_of(in, 5.0F, widths).empty());
    // No final coordinate, and rows of no columns.
    in.coords.clear();
    CHECK(hits_of(in, 5.0F, widths).empty());
    CHECK(fourier_hits_of(in, 5.0F, widths).empty());
}

namespace {

template <typename FFAType>
std::vector<loki::detection::SnrHit>
search_hits(const loki::search::PulsarSearchConfig& cfg,
            std::span<const float> ts_e,
            std::span<const float> ts_v,
            float threshold,
            std::optional<SizeType> fuse_levels) {
    FFAType ffa(cfg, /*show_progress=*/false);
    ffa.set_fuse_levels(fuse_levels);
    std::vector<loki::detection::SnrHit> hits;
    ffa.execute_scored(ts_e, ts_v, threshold, cfg.get_scoring_widths(), hits);
    return hits;
}

} // namespace

TEST_CASE("A fused accel search finds the hits of one that stores every level",
          "[ffa][fused][final2][prune]") {
    using loki::detection::ScoreMode;
    const auto mode =
        GENERATE(ScoreMode::kBoxcarGlrt, ScoreMode::kDoubleBoxcarGlrt);
    const bool use_fourier     = GENERATE(false, true);
    constexpr SizeType kNsamps = 1U << 15U;
    constexpr double kTsamp    = 1.0e-3;
    constexpr double kFreq     = 9.7;
    // Two pulses per turn in a stretch of low variance.
    std::mt19937 rng(5);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<float> ts_e(kNsamps);
    std::vector<float> ts_v(kNsamps);
    for (SizeType i = 0; i < kNsamps; ++i) {
        const double turns = static_cast<double>(i) * kTsamp * kFreq;
        const double phase = turns - std::floor(turns);
        const bool quiet   = phase > 0.2 && phase < 0.6;
        const bool on =
            (phase > 0.25 && phase < 0.31) || (phase > 0.48 && phase < 0.54);
        ts_v[i] = quiet ? 0.1F : 3.0F;
        ts_e[i] = (std::sqrt(ts_v[i]) * normal(rng)) + (on ? 0.2F : 0.0F);
    }
    const std::vector<loki::ParamLimit> limits = {{.min = -200.0, .max = 200.0},
                                                  {.min = 5.0, .max = 14.0}};
    const auto cfg =
        loki::search::PulsarSearchConfig(
            kNsamps, kTsamp, /*nbins=*/32, /*eta=*/0.5, limits,
            /*ducy_max=*/0.2, /*wtsp=*/1.5, use_fourier, /*nthreads=*/1,
            /*max_process_memory_gb=*/4.0, /*region_growth_factor=*/2.0,
            /*nbins_max=*/1024, /*nbins_min_lossy_bf=*/32, /*bseg_brute=*/128)
            .with_score_mode(mode);
    const auto run = [&](float threshold, std::optional<SizeType> fuse_levels) {
        return use_fourier ? search_hits<loki::algorithms::FFAFourier>(
                                 cfg, ts_e, ts_v, threshold, fuse_levels)
                           : search_hits<loki::algorithms::FFATime>(
                                 cfg, ts_e, ts_v, threshold, fuse_levels);
    };
    const auto all = run(4.5F, SizeType{0});
    REQUIRE(!all.empty());
    const float best =
        std::ranges::max(all, {}, &loki::detection::SnrHit::snr).snr;
    REQUIRE(best > 8.0F);
    // Just below the best score, where nearly every tile is skipped.
    for (const float threshold : {4.5F, 0.7F * best, 0.98F * best}) {
        const auto fused  = run(threshold, std::nullopt);
        const auto stored = run(threshold, SizeType{0});
        CAPTURE(use_fourier, static_cast<int>(mode), threshold);
        CHECK(!stored.empty());
        REQUIRE(fused.size() == stored.size());
        CHECK(
            std::ranges::equal(fused, stored, [](const auto& a, const auto& b) {
                return a.score_index == b.score_index && a.snr == b.snr;
            }));
    }
}

TEST_CASE("The jerk resolve rejects grids shorter than its stride",
          "[ffa][resolve]") {
    // The last three of n_params entries are read, whatever the size.
    const std::vector<SizeType> grid(5, 2);
    const std::vector<loki::ParamLimit> limits(5, {.min = 1.0, .max = 2.0});
    std::vector<FFACoord> coords(8);
    const auto resolve = [&](SizeType n_cur, SizeType n_prev, SizeType n_lim) {
        loki::core::ffa_taylor_resolve_poly_batch(
            std::span(grid).first(n_cur), std::span(grid).first(n_prev),
            std::span(limits).first(n_lim), coords, /*ffa_level=*/1, 0.1, 16,
            /*n_params=*/5, 1);
    };
    CHECK_NOTHROW(resolve(5, 5, 5));
    CHECK_THROWS(resolve(3, 5, 5));
    CHECK_THROWS(resolve(5, 4, 5));
    CHECK_THROWS(resolve(5, 5, 3));
}
