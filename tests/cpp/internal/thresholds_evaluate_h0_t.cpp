#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "loki/common/backend.hpp"
#include "loki/common/types.hpp"
#include "loki/detection/thresholds.hpp"

#include "lib/detection/thresholds_engine.hpp"

using loki::Backend;
using loki::SizeType;
using loki::detection::State;
using loki::detection::detail::ThresholdsEngine;

namespace {

uint32_t bits(float x) { return std::bit_cast<uint32_t>(x); }

std::unique_ptr<ThresholdsEngine> make_engine(Backend backend,
                                              const std::vector<float>& bp,
                                              SizeType nbins = 32,
                                              int nthreads   = 2) {
    if (backend == Backend::kCPU) {
        return loki::detection::detail::make_thresholds_cpu(
            bp, 0.1F, nbins, 64, 6, 0.05F, 8.0F, 24, 0.3F, 1.5F, 1.2F, 1,
            "improved", nthreads, /*seed=*/17, /*simulate=*/false);
    }
#ifdef LOKI_ENABLE_GPU
    return loki::detection::detail::make_thresholds_gpu(
        bp, 0.1F, nbins, 64, 6, 0.05F, 8.0F, 24, 0.3F, 1.5F, 1.2F, 1,
        "improved", 256, 0, 17);
#else
    return nullptr;
#endif
}

} // namespace

// The noise branch uses its own streams, so evaluating it alone reproduces
// the noise states of the full evaluation bit for bit; the signal side is 1.
TEST_CASE("evaluate(h0_only) reproduces the noise states", "[thresholds]") {
    const std::vector<float> bp(10, 2.0F);
    std::vector<float> thresholds(bp.size());
    for (SizeType s = 0; s < bp.size(); ++s) {
        thresholds[s] = 1.0F + (0.2F * static_cast<float>(s));
    }
    for (const auto backend : {Backend::kCPU, Backend::kCUDA}) {
        if (!loki::is_available(backend)) {
            continue;
        }
        DYNAMIC_SECTION("backend " << loki::to_string(backend)) {
            const auto engine = make_engine(backend, bp);
            for (const SizeType ntrials : {SizeType{200}, SizeType{1024}}) {
                const auto full =
                    engine->evaluate(thresholds, ntrials, 5, false);
                const auto h0 = engine->evaluate(thresholds, ntrials, 5, true);
                REQUIRE(h0.size() == bp.size());
                REQUIRE(full.size() == bp.size());
                for (SizeType s = 0; s < bp.size(); ++s) {
                    REQUIRE_FALSE(h0[s].is_empty);
                    REQUIRE(bits(h0[s].success_h0) == bits(full[s].success_h0));
                    REQUIRE(bits(h0[s].complexity) == bits(full[s].complexity));
                    REQUIRE(bits(h0[s].complexity_cumul) ==
                            bits(full[s].complexity_cumul));
                    REQUIRE(h0[s].success_h1 == 1.0F);
                    REQUIRE(h0[s].success_h1_cumul == 1.0F);
                }
            }
        }
    }
}

// Every simulation of a schedule rejects a non-finite threshold, on both
// backends and on both CUDA margin paths (host bank at nbins <= 128).
TEST_CASE("simulations reject a non-finite threshold", "[thresholds]") {
    const std::vector<float> bp(4, 2.0F);
    std::vector<float> bad(bp.size(), 1.0F);
    // A NaN from its bits: quiet_NaN() folds under -ffast-math.
    bad[2] = std::bit_cast<float>(0x7FC00000U);
    for (const auto backend : {Backend::kCPU, Backend::kCUDA}) {
        if (!loki::is_available(backend)) {
            continue;
        }
        for (const SizeType nbins : {SizeType{32}, SizeType{256}}) {
            DYNAMIC_SECTION("backend " << loki::to_string(backend) << " nbins "
                                       << nbins) {
                const auto engine = make_engine(backend, bp, nbins);
                REQUIRE_THROWS_AS(engine->evaluate(bad, 64, 1, false),
                                  std::invalid_argument);
                REQUIRE_THROWS_AS(engine->simulate_h0_genealogy(bad, 64, 1),
                                  std::invalid_argument);
                REQUIRE_THROWS_AS(engine->h1_margins_above(bad, 0.0F, 64, 1),
                                  std::invalid_argument);
                REQUIRE_THROWS_AS(engine->count_h1_survivors(bad, 64, 1),
                                  std::invalid_argument);
                const std::vector<float> good(bp.size(), 1.0F);
                REQUIRE_THROWS_AS(
                    engine->paired_union_audit(bad, good, 1.0, 1.0, 64, 1),
                    std::invalid_argument);
                REQUIRE_THROWS_AS(
                    engine->paired_union_audit(good, bad, 1.0, 1.0, 64, 1),
                    std::invalid_argument);
            }
        }
    }
}

TEST_CASE("pruned H1 margins and survivor counts are bit-exact across nbins",
          "[thresholds]") {
    const std::vector<float> bp(18, 2.0F);
    std::vector<float> thresholds(bp.size());
    for (SizeType s = 0; s < bp.size(); ++s) {
        thresholds[s] = 1.5F + (0.22F * static_cast<float>(s));
    }
    for (const auto backend : {Backend::kCPU, Backend::kCUDA}) {
        if (!loki::is_available(backend)) {
            continue;
        }
        for (const SizeType nbins :
             {SizeType{32}, SizeType{256}, SizeType{1024}}) {
            DYNAMIC_SECTION("backend " << loki::to_string(backend) << " nbins "
                                       << nbins) {
                const auto engine     = make_engine(backend, bp, nbins, 4);
                const SizeType n      = 512;
                constexpr uint64_t sd = 0xBEEF1234ULL;
                const auto scores     = engine->simulate_h1_scores(n, sd);
                const loki::detection::detail::HostSignalBank ref(scores, n);
                const auto full_margins = ref.margins(thresholds);

                constexpr float kCut = -0.5F;
                const auto pruned =
                    engine->h1_margins_above(thresholds, kCut, n, sd);
                REQUIRE(pruned.size() == n);
                SizeType ref_surv = 0;
                for (SizeType t = 0; t < n; ++t) {
                    if (full_margins[t] > kCut) {
                        REQUIRE(bits(pruned[t]) == bits(full_margins[t]));
                    } else {
                        REQUIRE(pruned[t] <= kCut);
                    }
                    if (full_margins[t] > 0.0F) {
                        ++ref_surv;
                    }
                }
                REQUIRE(engine->count_h1_survivors(thresholds, n, sd) ==
                        ref_surv);

                if (backend == Backend::kCPU) {
                    // Single-thread vs multi-thread CPU H1 scores are
                    // bit-identical.
                    const auto single = make_engine(backend, bp, nbins, 1);
                    const auto sc1    = single->simulate_h1_scores(n, sd);
                    REQUIRE(sc1.size() == scores.size());
                    for (SizeType i = 0; i < scores.size(); ++i) {
                        REQUIRE(bits(sc1[i]) == bits(scores[i]));
                    }
                }
            }
        }
    }
}

// Production depth: 127 stages. On CUDA the pruned kernels run only above
// 128 bins, and the H1 fold buffers hold 64 MB per chunk, so 2^17 trials at
// 256 bins and 2^15 at 1024 bins each take four chunks (trial_offset > 0).
TEST_CASE("pruned H1 is bit-exact at production depth (127 stages)",
          "[thresholds]") {
    const std::vector<float> bp(127, 1.1F);
    std::vector<float> thresholds(bp.size());
    for (SizeType s = 0; s < bp.size(); ++s) {
        thresholds[s] = 1.0F + (0.045F * static_cast<float>(s));
    }
    constexpr uint64_t kSd = 0xCAFE5678ULL;
    constexpr float kCut   = -0.5F;
    struct Case {
        Backend backend;
        SizeType nbins;
        SizeType ntrials;
    };
    const std::vector<Case> cases{
        {Backend::kCPU, 64, SizeType{1} << 15U},
        {Backend::kCUDA, 256, SizeType{1} << 17U},
        {Backend::kCUDA, 1024, SizeType{1} << 15U},
    };
    for (const auto& c : cases) {
        if (!loki::is_available(c.backend)) {
            continue;
        }
        DYNAMIC_SECTION("backend " << loki::to_string(c.backend) << " nbins "
                                   << c.nbins << " ntrials " << c.ntrials) {
            const auto engine = make_engine(c.backend, bp, c.nbins, 4);
            const auto scores = engine->simulate_h1_scores(c.ntrials, kSd);
            const loki::detection::detail::HostSignalBank ref(scores,
                                                              c.ntrials);
            const auto full_margins = ref.margins(thresholds);
            const auto pruned =
                engine->h1_margins_above(thresholds, kCut, c.ntrials, kSd);
            REQUIRE(pruned.size() == c.ntrials);
            SizeType ref_surv = 0;
            SizeType n_exact  = 0;
            SizeType n_bad    = 0;
            for (SizeType t = 0; t < c.ntrials; ++t) {
                if (full_margins[t] > kCut) {
                    ++n_exact;
                    n_bad += bits(pruned[t]) == bits(full_margins[t]) ? 0 : 1;
                } else {
                    n_bad += pruned[t] <= kCut ? 0 : 1;
                }
                if (full_margins[t] > 0.0F) {
                    ++ref_surv;
                }
            }
            REQUIRE(n_bad == 0);
            // The schedule keeps a real share of trials to the last stage.
            REQUIRE(ref_surv > c.ntrials / 20);
            REQUIRE(n_exact > ref_surv);
            REQUIRE(engine->count_h1_survivors(thresholds, c.ntrials, kSd) ==
                    ref_surv);
        }
    }
}

// simulate_h1_scores follows every H1 trial on its own; evaluate() refills
// the H1 branch from survivors after a cut, so the two agree only while no
// trial has been cut. With every threshold before stage k far below the
// noise, evaluate()'s H1 survival at stage k is the share of the stage-k
// H1 scores above its threshold, bit for bit.
TEST_CASE("simulate_h1_scores follows evaluate()'s H1 trials", "[thresholds]") {
    const std::vector<float> bp(20, 2.0F);
    constexpr SizeType kN  = 1024;
    constexpr uint64_t kSd = 0x5EEDF00DULL;
    constexpr float kOpen  = -1.0e30F;
    for (const auto backend : {Backend::kCPU, Backend::kCUDA}) {
        if (!loki::is_available(backend)) {
            continue;
        }
        for (const SizeType nbins : {SizeType{32}, SizeType{256}}) {
            DYNAMIC_SECTION("backend " << loki::to_string(backend) << " nbins "
                                       << nbins) {
                const auto engine = make_engine(backend, bp, nbins, 4);
                const auto scores = engine->simulate_h1_scores(kN, kSd);
                REQUIRE(scores.size() == bp.size() * kN);
                for (const SizeType k :
                     {SizeType{0}, bp.size() / 2, bp.size() - 1}) {
                    // Cut at the median H1 score of stage k.
                    std::vector<float> stage_k(
                        scores.begin() + static_cast<std::ptrdiff_t>(k * kN),
                        scores.begin() +
                            static_cast<std::ptrdiff_t>((k + 1) * kN));
                    std::ranges::nth_element(stage_k,
                                             stage_k.begin() + (kN / 2));
                    const float cut = stage_k[kN / 2];
                    std::vector<float> thresholds(bp.size(), kOpen);
                    thresholds[k] = cut;
                    const auto states =
                        engine->evaluate(thresholds, kN, kSd, false);
                    SizeType above = 0;
                    for (SizeType t = 0; t < kN; ++t) {
                        above += scores[(k * kN) + t] > cut ? 1 : 0;
                    }
                    INFO("stage " << k << ": " << above << " of " << kN);
                    REQUIRE(above > 0);
                    REQUIRE(above < kN);
                    for (SizeType s = 0; s < k; ++s) {
                        REQUIRE(states[s].success_h1 == 1.0F);
                    }
                    REQUIRE(bits(states[k].success_h1) ==
                            bits(static_cast<float>(above) /
                                 static_cast<float>(kN)));
                }
            }
        }
    }
}

// Mode "descent" and the EP planner build evaluation-only engines: on the GPU
// they simulate exactly as a search engine, take any pattern and target S/N
// (no beam has to fit the grid), and refuse the search-only calls.
TEST_CASE("a CUDA evaluation-only engine simulates as the full engine",
          "[thresholds][cuda]") {
    if (!loki::is_available(Backend::kCUDA)) {
        SKIP("needs a CUDA build");
    }
#ifdef LOKI_ENABLE_GPU
    // The planner's grid: 100 thresholds, beam width 0.7.
    const auto make = [](const std::vector<float>& bp, float snr,
                         bool simulate) {
        return loki::detection::detail::make_thresholds_gpu(
            bp, 0.1F, 64, 64, 6, 0.05F, snr, 100, 0.3F, 1.5F, 0.7F, 1,
            "improved", 256, 0, 17, simulate);
    };
    const std::vector<float> bp(10, 2.0F);
    std::vector<float> thresholds(bp.size());
    for (SizeType s = 0; s < bp.size(); ++s) {
        thresholds[s] = 1.0F + (0.2F * static_cast<float>(s));
    }
    const auto full = make(bp, 8.0F, true);
    const auto eval = make(bp, 8.0F, false);
    const auto a    = full->evaluate(thresholds, 300, 5, false);
    const auto b    = eval->evaluate(thresholds, 300, 5, false);
    REQUIRE(a.size() == b.size());
    for (SizeType s = 0; s < a.size(); ++s) {
        REQUIRE(bits(a[s].success_h0) == bits(b[s].success_h0));
        REQUIRE(bits(a[s].success_h1) == bits(b[s].success_h1));
        REQUIRE(bits(a[s].complexity_cumul) == bits(b[s].complexity_cumul));
    }
    const auto sa = full->simulate_h1_scores(256, 9);
    const auto sb = eval->simulate_h1_scores(256, 9);
    REQUIRE(std::ranges::equal(
        sa, sb, [](float x, float y) { return bits(x) == bits(y); }));
    REQUIRE(full->count_h1_survivors(thresholds, 512, 3) ==
            eval->count_h1_survivors(thresholds, 512, 3));

    REQUIRE_THROWS_AS(eval->run(6, false), std::logic_error);
    REQUIRE_THROWS_AS(eval->get_states(), std::logic_error);
    REQUIRE_THROWS_AS(eval->get_best_path_thresholds(0.1F), std::logic_error);
    REQUIRE_THROWS_AS(eval->save("./"), std::logic_error);

    // One stage, and a target S/N at which a search engine's beam is empty.
    REQUIRE_THROWS_AS(make({2.0F}, 8.0F, true), std::invalid_argument);
    const auto one = make({2.0F}, 8.0F, false);
    REQUIRE(one->count_h1_survivors(std::vector<float>{1.0F}, 256, 4) > 0);
    REQUIRE_THROWS_AS(make(bp, 400.0F, true), std::invalid_argument);
    const auto bright = make(bp, 400.0F, false);
    REQUIRE(bright->evaluate(thresholds, 64, 5, false).size() == bp.size());
#endif
}

TEST_CASE("paired_union_audit matches evaluate and estimates variance",
          "[thresholds]") {
    const std::vector<float> bp(10, 2.0F);
    std::vector<float> base(bp.size());
    std::vector<float> trial(bp.size());
    for (SizeType s = 0; s < bp.size(); ++s) {
        base[s]  = 1.2F + (0.2F * static_cast<float>(s));
        trial[s] = base[s] + 0.15F;
    }
    for (const auto backend : {Backend::kCPU, Backend::kCUDA}) {
        if (!loki::is_available(backend)) {
            continue;
        }
        for (const SizeType nbins : {SizeType{32}, SizeType{256}}) {
            DYNAMIC_SECTION("backend " << loki::to_string(backend) << " nbins "
                                       << nbins) {
                const auto engine     = make_engine(backend, bp, nbins, 2);
                constexpr SizeType kN = 1024;
                constexpr uint64_t kS = 12345ULL;

                // Identical schedules: zero contrast and variance, matches
                // evaluate() when the union does not go extinct.
                const auto eq =
                    engine->paired_union_audit(base, base, 1.0, 1.0, kN, kS);
                REQUIRE(eq.stages_run == bp.size());
                REQUIRE(eq.final_union_k > 0);
                REQUIRE(eq.c_base == eq.c_trial);
                REQUIRE(eq.delta == 0.0);
                REQUIRE(eq.v_hat == 0.0);
                REQUIRE(eq.v_root == 0.0);
                const auto ev     = engine->evaluate(base, kN, kS, true);
                const double c_ev = loki::detection::total_cost(ev.back(), 1.0);
                REQUIRE(std::abs(eq.c_base - c_ev) <=
                        1e-4 * std::max(1.0, c_ev));

                // Higher trial thresholds strictly reduce noise cost.
                const auto diff =
                    engine->paired_union_audit(base, trial, 1.0, 1.0, kN, kS);
                REQUIRE(std::abs(diff.delta - (diff.c_trial - diff.c_base)) <=
                        1e-9 * std::max(1.0, diff.c_base));
                REQUIRE(diff.delta < 0.0);
                REQUIRE(diff.v_hat > 0.0);
                REQUIRE(diff.v_root > 0.0);
                REQUIRE(diff.eff_roots > 10.0);
                REQUIRE(diff.max_root_share > 0.0);
                REQUIRE(diff.max_root_share < 1.0);

                // Non-unit Pd ratio r and w_terminal = 0.
                const auto scaled =
                    engine->paired_union_audit(base, trial, 1.2, 0.0, kN, kS);
                REQUIRE(std::abs(scaled.delta -
                                 (scaled.c_trial - (1.2 * scaled.c_base))) <=
                        1e-9 * std::max(1.0, scaled.c_base));

                // Extinction at stage 0: stops cleanly at stages_run == 1.
                const std::vector<float> extreme(bp.size(), 100.0F);
                const auto dead = engine->paired_union_audit(extreme, extreme,
                                                             1.0, 1.0, kN, kS);
                REQUIRE(dead.stages_run == 1);
                REQUIRE(dead.final_union_k == 0);
                REQUIRE(dead.c_base == 1.0 + static_cast<double>(bp[0]));
                REQUIRE(dead.c_trial == dead.c_base);
                REQUIRE(dead.delta == 0.0);
                REQUIRE(dead.v_hat == 0.0);

                if (backend == Backend::kCPU) {
                    const auto single = make_engine(backend, bp, nbins, 1);
                    const auto d1 = single->paired_union_audit(base, trial, 1.0,
                                                               1.0, kN, kS);
                    REQUIRE(d1.delta == diff.delta);
                    REQUIRE(d1.c_base == diff.c_base);
                    REQUIRE(d1.c_trial == diff.c_trial);
                    REQUIRE(d1.v_hat == diff.v_hat);
                    REQUIRE(d1.v_root == diff.v_root);
                }
            }
        }
    }

    // Empirical variance check on CPU across 16 independent seeds.
    const auto engine = make_engine(Backend::kCPU, bp, 32, 2);
    std::vector<double> deltas;
    double sum_vhat      = 0.0;
    constexpr int kSeeds = 16;
    for (int k = 0; k < kSeeds; ++k) {
        const auto res = engine->paired_union_audit(
            base, trial, 1.0, 1.0, 2048,
            50000ULL + (static_cast<uint64_t>(k) * 97ULL));
        deltas.push_back(res.delta);
        sum_vhat += res.v_hat;
    }
    double mean_d = 0.0;
    for (const double d : deltas) {
        mean_d += d;
    }
    mean_d /= static_cast<double>(kSeeds);
    double emp_var = 0.0;
    for (const double d : deltas) {
        const double e = d - mean_d;
        emp_var += e * e;
    }
    emp_var /= static_cast<double>(kSeeds - 1);
    const double mean_vhat = sum_vhat / static_cast<double>(kSeeds);
    REQUIRE(mean_vhat > 0.3 * emp_var);
    REQUIRE(mean_vhat < 3.0 * emp_var);
}
