#include "lib/algorithms/ep_memory.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "loki/common/types.hpp"

#include "lib/search/cands.hpp"
#include "lib/utils/workspace_impl.hpp"

using Catch::Matchers::WithinRel;
using loki::ComplexType;
using loki::SizeType;
using loki::algorithms::detail::ep_harvest_bytes;
using loki::algorithms::detail::ep_input_bytes;
using loki::algorithms::detail::ep_shared_bytes;
using loki::algorithms::detail::ep_workspace_bytes;
using loki::algorithms::detail::EPHarvestBound;
using loki::memory::EPWorkspaceCPU;
using loki::memory::FFAWorkspaceCPU;
using loki::utils::kBytesPerGB;

// The planner's memory model must equal what EPFreqSweep really allocates:
// the plans it produces are only as good as these numbers.

TEMPLATE_TEST_CASE("EP memory model matches the per-thread EPWorkspaceCPU",
                   "[ep_memory]",
                   float,
                   ComplexType) {
    constexpr bool kIsComplex     = std::is_same_v<TestType, ComplexType>;
    constexpr SizeType kBatch     = 16;
    constexpr SizeType kBranchMax = 40;
    constexpr SizeType kMaxSugg   = 300;
    constexpr SizeType kNCoords   = 120;
    constexpr SizeType kNBins     = 16;
    constexpr SizeType kNSegments = 24;
    const SizeType nbins_ws       = kIsComplex ? (kNBins / 2) + 1 : kNBins;

    for (const SizeType nparams : {SizeType{2}, SizeType{3}, SizeType{4}}) {
        CAPTURE(nparams);
        const EPWorkspaceCPU<TestType> ws(kBatch, kBranchMax, kMaxSugg,
                                          kNCoords, nparams, nbins_ws,
                                          kNSegments);
        const auto actual =
            static_cast<double>(ws.get_memory_usage_gib()) * kBytesPerGB;
        const auto model = static_cast<double>(
            ep_workspace_bytes<TestType>(nparams, kNBins, kNSegments, kNCoords,
                                         kMaxSugg, kBranchMax, kBatch));
        CHECK_THAT(actual, WithinRel(model, 1e-5));
        const std::vector<std::uint32_t> final_widths(kMaxSugg);
        const loki::algorithms::detail::EPMemoryContext context{
            .nparams = nparams, .batch_size = kBatch, .harvest = {}};
        const auto reporting_model =
            loki::algorithms::detail::ep_thread_bytes<TestType>(
                context, kNBins, kNSegments, kNCoords, kMaxSugg, kBranchMax);
        CHECK_THAT(actual + static_cast<double>(final_widths.capacity() *
                                                sizeof(std::uint32_t)),
                   WithinRel(static_cast<double>(reporting_model), 1e-5));
    }
}

TEST_CASE("CPU workers keep whole trees in the idle FFA buffer",
          "[ep_memory]") {
    namespace detail               = loki::algorithms::detail;
    constexpr SizeType kNBins      = 16;
    constexpr SizeType kMaxSugg    = 300;
    constexpr SizeType kTreeFolds  = kMaxSugg * 2 * kNBins;
    constexpr SizeType kBufferSize = (2 * kTreeFolds) + 100;
    detail::EPMemoryContext ctx{.nparams        = 2,
                                .n_workers      = 3,
                                .batch_size     = 16,
                                .harvest        = {},
                                .share_ffa_fold = true};
    ctx.shared_fold_bytes = kBufferSize * sizeof(float);
    const SizeType n_shared =
        detail::ep_n_shared_trees<float>(ctx, kNBins, kMaxSugg);
    REQUIRE(n_shared == 2);
    const SizeType thread_bytes =
        detail::ep_thread_bytes<float>(ctx, kNBins, 24, 120, kMaxSugg, 40);
    CHECK(
        detail::ep_workers_bytes<float>(ctx, kNBins, kMaxSugg, thread_bytes) ==
        (3 * thread_bytes) - (2 * kTreeFolds * sizeof(float)));
    ctx.n_workers = 1;
    CHECK(detail::ep_n_shared_trees<float>(ctx, kNBins, kMaxSugg) == 1);

    std::vector<float> buffer(kBufferSize, 0.0F);
    EPWorkspaceCPU<float> ws(16, 40, kMaxSugg, 120, 2, kNBins, 24,
                             std::span(buffer).subspan(kTreeFolds, kTreeFolds));
    std::ranges::fill(ws.world_tree.get_folds_writable(), 1.0F);
    CHECK(std::ranges::count(buffer, 1.0F) == kTreeFolds);
    CHECK(buffer[kTreeFolds - 1] == 0.0F);
    CHECK(buffer[2 * kTreeFolds] == 0.0F);
}

TEMPLATE_TEST_CASE("EP memory model matches the shared FFA buffers",
                   "[ep_memory]",
                   float,
                   ComplexType) {
    constexpr SizeType kBufferSize = 5000;
    constexpr SizeType kCoordSize  = 700;

    // nparams == 1 uses the frequency-only coordinates.
    for (const SizeType nparams : {SizeType{1}, SizeType{2}, SizeType{3}}) {
        CAPTURE(nparams);
        const FFAWorkspaceCPU<TestType> ffa(kBufferSize, kCoordSize, nparams);
        // EPFreqSweep also allocates an output fold of buffer_size elements.
        const SizeType actual =
            (ffa.fold_internal.size() * sizeof(TestType)) +
            (ffa.coords.size() * sizeof(loki::coord::FFACoord)) +
            (ffa.coords_freq.size() * sizeof(loki::coord::FFACoordFreq)) +
            (kBufferSize * sizeof(TestType));
        CHECK(ep_shared_bytes<TestType>(nparams, kBufferSize, kCoordSize) ==
              actual);
    }
}

TEST_CASE("EP memory model counts both input series", "[ep_memory]") {
    constexpr SizeType kNSamps = 1000;
    CHECK(ep_input_bytes(kNSamps) == 2 * kNSamps * sizeof(float));
}

TEMPLATE_TEST_CASE("EP memory model matches the reserved harvest store",
                   "[ep_memory]",
                   float,
                   ComplexType) {
    constexpr bool kIsComplex      = std::is_same_v<TestType, ComplexType>;
    constexpr SizeType kNBins      = 16;
    constexpr SizeType kMaxHarvest = 37;
    const SizeType nbins_ws        = kIsComplex ? (kNBins / 2) + 1 : kNBins;

    for (const SizeType nparams : {SizeType{2}, SizeType{4}}) {
        for (const bool store_folds : {true, false}) {
            CAPTURE(nparams, store_folds);
            // Strides of the world tree PruneImpl builds the store from.
            loki::search::HarvestBuffer<TestType> harvest(
                (nparams + 2) * 2, 2 * nbins_ws, store_folds);
            harvest.reserve(kMaxHarvest);
            const EPHarvestBound bound{.enabled      = true,
                                       .max_harvests = kMaxHarvest,
                                       .store_folds  = store_folds};
            CHECK(ep_harvest_bytes<TestType>(nparams, kNBins, bound) ==
                  harvest.get_memory_bytes());
        }
    }
    CHECK(ep_harvest_bytes<TestType>(2, kNBins, EPHarvestBound{}) == 0);
}

TEST_CASE("CPU EP memory model counts Fourier phase-step tables in transient",
          "[ep_memory]") {
    const std::vector<loki::ParamLimit> limits{
        {.min = -10.0, .max = 10.0},
        {.min = 140.0, .max = 145.0},
    };
    const loki::search::PulsarSearchConfig cfg_time(
        1U << 16U, 64e-6, 32, 1.0, limits, 0.3, 1.5, /*use_fourier=*/false, 1,
        4.0, 2.0, 1024, 64, 1024, 8);
    const loki::search::PulsarSearchConfig cfg_fourier(
        1U << 16U, 64e-6, 32, 1.0, limits, 0.3, 1.5, /*use_fourier=*/true, 1,
        4.0, 2.0, 1024, 64, 1024, 8);
    const loki::plans::FFAPlan<float> plan_time(cfg_time);
    const loki::plans::FFAPlan<ComplexType> plan_fourier(cfg_fourier);
    const loki::algorithms::detail::EPMemoryContext ctx{};
    CHECK(loki::algorithms::detail::ep_ffa_transient_bytes(ctx, plan_time) ==
          0U);
    CHECK(loki::algorithms::detail::ep_ffa_transient_bytes(ctx, plan_fourier) >
          0U);
}
