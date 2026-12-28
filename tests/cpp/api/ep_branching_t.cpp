#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "loki/common/plans.hpp"
#include "loki/common/types.hpp"
#include "loki/search/configs.hpp"

// The EP planner forecasts a chunk's branching once and uses it for every run
// (lib/algorithms/ep_chunking.cpp). That relies on the forecast being the
// same for every reference segment.

namespace {

using loki::ParamLimit;
using loki::SizeType;

loki::search::PulsarSearchConfig make_cfg(const std::vector<ParamLimit>& limits,
                                          bool conservative = false) {
    constexpr SizeType kNsamps = 1U << 22U;
    return {kNsamps,
            64e-6,
            /*nbins=*/64,
            /*eta=*/1.0,
            limits,
            /*ducy_max=*/0.3,
            /*wtsp=*/1.2,
            /*use_fourier=*/true,
            /*nthreads=*/1,
            /*max_process_memory_gb=*/8.0,
            /*region_growth_factor=*/2.0,
            /*nbins_max=*/1024,
            /*nbins_min_lossy_bf=*/64,
            /*bseg_brute=*/std::nullopt,
            /*nsegments=*/32,
            /*snr_min=*/6.0,
            /*max_passing_candidates=*/1U << 22U,
            /*prune_poly_order=*/limits.size(),
            /*p_orb_min=*/1e-5,
            /*m_c_max=*/10.0,
            /*m_p_min=*/1.4,
            /*propagator_significance=*/2.0,
            /*validation_significance=*/5.0,
            /*use_conservative_tile=*/conservative};
}

void check_ref_seg_independent(const std::vector<ParamLimit>& limits,
                               std::string_view poly_basis,
                               bool conservative = false) {
    const loki::plans::FFAPlan<loki::ComplexType> plan(
        make_cfg(limits, conservative));
    const SizeType nsegments = plan.get_nsegments().back();
    REQUIRE(nsegments > 2);
    const auto ref = plan.forecast_branching(poly_basis, 0);
    for (SizeType ref_seg = 1; ref_seg < nsegments; ++ref_seg) {
        INFO("basis " << poly_basis << " nparams " << limits.size()
                      << " conservative " << conservative << " ref_seg "
                      << ref_seg);
        const auto forecast = plan.forecast_branching(poly_basis, ref_seg);
        REQUIRE(forecast.max_children == ref.max_children);
        REQUIRE(forecast.mean == ref.mean);
    }
}

} // namespace

TEST_CASE("Branching forecast does not depend on the reference segment",
          "[ep_branching]") {
    const ParamLimit freq{.min = 120.0, .max = 240.0};
    const ParamLimit accel{.min = -500.0, .max = 500.0};
    const ParamLimit jerk{.min = -2.0, .max = 2.0};
    const ParamLimit snap{.min = -0.01, .max = 0.01};
    const ParamLimit crackle{.min = -1e-5, .max = 1e-5};
    check_ref_seg_independent({accel, freq}, "taylor");
    check_ref_seg_independent({jerk, accel, freq}, "taylor");
    check_ref_seg_independent({snap, jerk, accel, freq}, "taylor");
    check_ref_seg_independent({crackle, snap, jerk, accel, freq}, "taylor");
    check_ref_seg_independent({jerk, accel, freq}, "chebyshev");
    // A crackle range that splits within the levels, so the circular bound
    // includes hole expansion, with both tiles.
    const ParamLimit wide_crackle{.min = -3e-3, .max = 3e-3};
    for (const bool conservative : {false, true}) {
        check_ref_seg_independent({jerk, accel, freq}, "taylor", conservative);
        check_ref_seg_independent({wide_crackle, snap, jerk, accel, freq},
                                  "taylor", conservative);
    }
}

TEST_CASE("Non-power-of-two nsamps splits into equal EP segments",
          "[ep_branching]") {
    const std::vector<ParamLimit> limits{
        {.min = -10.0, .max = 10.0},
        {.min = 140.0, .max = 142.0},
    };
    // bseg_brute 1024 is a minimum: 36000 samples are 32 brute segments of
    // 1125, so the 8 EP segments of 4500 samples all hold data.
    const loki::search::PulsarSearchConfig exact(
        /*nsamps=*/36000, /*tsamp=*/64e-6, /*nbins=*/32, /*eta=*/1.0, limits,
        /*ducy_max=*/0.3, /*wtsp=*/1.5, /*use_fourier=*/false, /*nthreads=*/1,
        /*max_process_memory_gb=*/4.0, /*region_growth_factor=*/2.0,
        /*nbins_max=*/1024,
        /*nbins_min_lossy_bf=*/64, /*bseg_brute=*/1024, /*nsegments=*/8);
    REQUIRE(exact.get_bseg_brute() == 1125U);
    REQUIRE(exact.get_bseg_ffa() == 4500U);
    const loki::plans::FFAPlan<float> exact_plan(exact);
    REQUIRE(exact_plan.get_nsegments().back() == 8U);
    REQUIRE(exact_plan.get_nsegments_active() == 8U);

    // EP keeps whole segments only: 35800 samples with short brute segments
    // are 2048 brute segments of floor(35800 / 2048) = 17, so EP analyses
    // the first 34816 samples (dropping 984 < 2048) as 128 full segments of
    // 272. Zero-filling instead would leave 3 empty EP segments and a
    // partial one.
    const loki::search::PulsarSearchConfig cfg(
        /*nsamps=*/35800, /*tsamp=*/64e-6, /*nbins=*/32, /*eta=*/1.0, limits,
        /*ducy_max=*/0.3, /*wtsp=*/1.5, /*use_fourier=*/false, /*nthreads=*/1,
        /*max_process_memory_gb=*/4.0, /*region_growth_factor=*/2.0,
        /*nbins_max=*/1024,
        /*nbins_min_lossy_bf=*/64, /*bseg_brute=*/16, /*nsegments=*/128);
    REQUIRE(cfg.get_bseg_brute() == 17U);
    REQUIRE(cfg.get_bseg_ffa() == 272U);
    REQUIRE(cfg.get_nsamps() == 34816U);
    REQUIRE(cfg.get_nsamps_input() == 35800U);
    const loki::plans::FFAPlan<float> plan(cfg);
    REQUIRE(plan.get_nsegments().back() == 128U);
    REQUIRE(plan.get_nsegments_active() == 128U);
    REQUIRE(plan.get_nsegments_ref_pool(124U, false) == 128U);
    REQUIRE(plan.get_nsegments_ref_pool(std::nullopt, true) == 128U);

    const auto pattern = plan.get_branching_pattern_approx("taylor", 0U);
    REQUIRE(pattern.size() == plan.get_nsegments_active() - 1U);
    for (const double val : pattern) {
        const volatile std::uint64_t bits = std::bit_cast<std::uint64_t>(val);
        CHECK((bits & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL);
        REQUIRE(val >= 1.0);
    }
    const auto forecast = plan.forecast_branching("taylor", 0U);
    REQUIRE(forecast.mean.size() == plan.get_nsegments_active() - 1U);
    REQUIRE(forecast.max_children >= 1U);
}

TEST_CASE("FFAPlan preserves use_conservative_tile without slicing",
          "[ep_branching]") {
    const std::vector<ParamLimit> limits{
        {.min = -2.0, .max = 2.0},
        {.min = -500.0, .max = 500.0},
        {.min = 120.0, .max = 240.0},
    };
    const loki::plans::FFAPlan<loki::ComplexType> cons_plan(
        make_cfg(limits, /*conservative=*/true));
    const loki::plans::FFAPlan<loki::ComplexType> flat_plan(
        make_cfg(limits, /*conservative=*/false));
    REQUIRE_THROWS_AS(cons_plan.get_branching_pattern("chebyshev", 0U),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(
        cons_plan.get_branching_pattern_approx("chebyshev", 0U, 1000),
        std::invalid_argument);
    REQUIRE_NOTHROW(flat_plan.get_branching_pattern("chebyshev", 0U));
    REQUIRE_NOTHROW(
        flat_plan.get_branching_pattern_approx("chebyshev", 0U, 1000));

    // The Chebyshev basis stops at snap.
    const std::vector<ParamLimit> crackle_limits{
        {.min = -1.0e-4, .max = 1.0e-4}, {.min = -1.0e-2, .max = 1.0e-2},
        {.min = -2.0, .max = 2.0},       {.min = -500.0, .max = 500.0},
        {.min = 120.0, .max = 240.0},
    };
    const loki::plans::FFAPlan<loki::ComplexType> crackle_plan(
        make_cfg(crackle_limits, /*conservative=*/false));
    REQUIRE_THROWS_AS(crackle_plan.get_branching_pattern("chebyshev", 0U),
                      std::invalid_argument);

    const auto approx_cons =
        cons_plan.get_branching_pattern_approx("taylor", 0U, 1000);
    const auto approx_flat =
        flat_plan.get_branching_pattern_approx("taylor", 0U, 1000);
    REQUIRE(approx_cons.size() == approx_flat.size());
    // Before the first stage where branching diverges, both plans track the
    // same child center while the conservative tile widens uncertainties at
    // least as fast, so at the first differing stage the conservative plan
    // must split strictly more (later stages can then split less because the
    // earlier split already narrowed the tracked child).
    const auto [it_cons, it_flat] =
        std::ranges::mismatch(approx_cons, approx_flat);
    REQUIRE(it_cons != approx_cons.end());
    REQUIRE(*it_cons > *it_flat);

    const auto forecast_cons = cons_plan.forecast_branching("taylor", 0U);
    const auto forecast_flat = flat_plan.forecast_branching("taylor", 0U);
    // Single-stage max_children is not monotone in tile width because an
    // earlier split on the conservative tile can avoid a larger combined split
    // later; both forecasts must bound their own per-stage sequence.
    REQUIRE(forecast_cons.max_children >=
            static_cast<SizeType>(
                std::llround(*std::ranges::max_element(approx_cons))));
    REQUIRE(forecast_flat.max_children >=
            static_cast<SizeType>(
                std::llround(*std::ranges::max_element(approx_flat))));
    // Mean branching for threshold solving uses the non-conservative tile.
    REQUIRE(forecast_cons.mean == forecast_flat.mean);
    REQUIRE(cons_plan.get_branching_pattern("taylor", 0U) ==
            flat_plan.get_branching_pattern("taylor", 0U));
}

TEST_CASE("Symmetric zero-centred derivative ranges keep odd counts",
          "[ep_branching]") {
    // At eta = 2, [-50, 50] has ceil(100 / da) = 28 (even); symmetric ranges
    // bump to odd (29) so zero is an exact cell centre at every FFA level.
    const std::vector<ParamLimit> sym_limits{
        {.min = -50.0, .max = 50.0},
        {.min = 143.5, .max = 144.0},
    };
    const loki::search::PulsarSearchConfig sym_cfg(
        /*nsamps=*/1U << 23U, /*tsamp=*/64e-6, /*nbins=*/64, /*eta=*/2.0,
        sym_limits, /*ducy_max=*/0.3, /*wtsp=*/1.5, /*use_fourier=*/true,
        /*nthreads=*/1, /*max_process_memory_gb=*/8.0,
        /*region_growth_factor=*/2.0, /*nbins_max=*/1024,
        /*nbins_min_lossy_bf=*/64, /*bseg_brute=*/1024);
    const loki::plans::FFAPlan<loki::ComplexType> sym_plan(sym_cfg);
    // Brute level has da >> span (degenerate single-cell symmetric count = 1).
    REQUIRE(sym_plan.get_param_counts().front()[0] == 1U);
    for (SizeType lvl = 0; lvl < sym_plan.get_n_levels(); ++lvl) {
        const SizeType na = sym_plan.get_param_counts()[lvl][0];
        REQUIRE((na % 2U) == 1U);
        const auto grid = sym_plan.compute_param_grid(lvl);
        REQUIRE(grid[0].size() == na);
        CHECK(std::abs(grid[0][na / 2U]) <= 1e-12);
    }
    // Small symmetric range with ceil(span / da) = 2 bumps to 3 centred on 0,
    // sub-step symmetric [-1e-9, 1e-9] stays 1 centred on 0, zero-width [0, 0]
    // is rejected when building a grid, and positive frequency ranges stay
    // even.
    const auto top_dparams = sym_cfg.get_dparams(sym_cfg.get_tobs());
    const double a_half    = 0.75 * top_dparams[0];
    const double f_even_hi = 143.5 + (1.5 * top_dparams[1]);
    const loki::search::PulsarSearchConfig small_sym_cfg(
        /*nsamps=*/1U << 23U, /*tsamp=*/64e-6, /*nbins=*/64, /*eta=*/2.0,
        std::vector<ParamLimit>{{.min = -a_half, .max = a_half},
                                {.min = 143.5, .max = f_even_hi}},
        /*ducy_max=*/0.3, /*wtsp=*/1.5, /*use_fourier=*/true,
        /*nthreads=*/1, /*max_process_memory_gb=*/8.0,
        /*region_growth_factor=*/2.0, /*nbins_max=*/1024,
        /*nbins_min_lossy_bf=*/64, /*bseg_brute=*/1024);
    const loki::plans::FFAPlan<loki::ComplexType> small_sym_plan(small_sym_cfg);
    const auto top_idx  = small_sym_plan.get_n_levels() - 1U;
    const auto top_grid = small_sym_plan.compute_param_grid(top_idx);
    REQUIRE(small_sym_plan.get_param_counts()[top_idx][0] == 3U);
    CHECK(std::abs(top_grid[0][1]) <= 1e-12);
    CHECK(small_sym_plan.get_param_counts()[top_idx][1] == 2U);

    const loki::search::PulsarSearchConfig single_cell_cfg(
        /*nsamps=*/1U << 23U, /*tsamp=*/64e-6, /*nbins=*/64, /*eta=*/2.0,
        std::vector<ParamLimit>{{.min = -1e-9, .max = 1e-9},
                                {.min = 143.5, .max = 144.0}},
        /*ducy_max=*/0.3, /*wtsp=*/1.5, /*use_fourier=*/true,
        /*nthreads=*/1, /*max_process_memory_gb=*/8.0,
        /*region_growth_factor=*/2.0, /*nbins_max=*/1024,
        /*nbins_min_lossy_bf=*/64, /*bseg_brute=*/1024);
    const loki::plans::FFAPlan<loki::ComplexType> single_plan(single_cell_cfg);
    REQUIRE(single_plan.get_param_counts().back()[0] == 1U);
    CHECK(std::abs(single_plan.compute_param_grid(single_plan.get_n_levels() -
                                                  1U)[0][0]) <= 1e-18);

    const loki::search::PulsarSearchConfig zero_width_cfg(
        /*nsamps=*/1U << 23U, /*tsamp=*/64e-6, /*nbins=*/64, /*eta=*/2.0,
        std::vector<ParamLimit>{{.min = 0.0, .max = 0.0},
                                {.min = 143.5, .max = 144.0}},
        /*ducy_max=*/0.3, /*wtsp=*/1.5, /*use_fourier=*/true,
        /*nthreads=*/1, /*max_process_memory_gb=*/8.0,
        /*region_growth_factor=*/2.0, /*nbins_max=*/1024,
        /*nbins_min_lossy_bf=*/64, /*bseg_brute=*/1024);
    REQUIRE_THROWS(loki::plans::FFAPlan<loki::ComplexType>(zero_width_cfg));

    // Asymmetric derivative ranges are not forced odd.
    const std::vector<ParamLimit> asym_limits{
        {.min = -50.0, .max = 49.0},
        {.min = 143.5, .max = 144.0},
    };
    const loki::search::PulsarSearchConfig asym_cfg(
        /*nsamps=*/1U << 23U, /*tsamp=*/64e-6, /*nbins=*/64, /*eta=*/2.0,
        asym_limits, /*ducy_max=*/0.3, /*wtsp=*/1.5, /*use_fourier=*/true,
        /*nthreads=*/1, /*max_process_memory_gb=*/8.0,
        /*region_growth_factor=*/2.0, /*nbins_max=*/1024,
        /*nbins_min_lossy_bf=*/64, /*bseg_brute=*/1024);
    const loki::plans::FFAPlan<loki::ComplexType> asym_plan(asym_cfg);
    CHECK((asym_plan.get_param_counts().back()[0] % 2U) == 0U);
}

TEST_CASE("EP frequency branching stays dyadic across chunk widths",
          "[ep_branching]") {
    // Adjacent and nudged chunks whose ceil-quantized seed frequency step sits
    // just below nominal must all take the 2^7 = 128 dyadic split ladder
    // instead of bifurcating into 3^4 = 81.
    constexpr SizeType kNsamps = 1U << 26U;
    constexpr SizeType kNseg   = 128U;
    const std::vector<ParamLimit> chunks{
        {.min = 676.0, .max = 818.0},
        {.min = 804.0, .max = 1013.0},
        {.min = 804.0, .max = 1013.123},
        {.min = 895.3, .max = 905.3},
    };
    for (const auto& freq : chunks) {
        const std::vector<ParamLimit> limits{
            {.min = -1e-6, .max = 1e-6},
            freq,
        };
        const loki::search::PulsarSearchConfig cfg(
            kNsamps, /*tsamp=*/60.235e-6, /*nbins=*/16, /*eta=*/1.5, limits,
            /*ducy_max=*/0.3, /*wtsp=*/1.5, /*use_fourier=*/true,
            /*nthreads=*/1, /*max_process_memory_gb=*/32.0,
            /*region_growth_factor=*/1.5, /*nbins_max=*/16,
            /*nbins_min_lossy_bf=*/64, /*bseg_brute=*/32,
            /*nsegments=*/kNseg);
        const loki::plans::FFAPlan<loki::ComplexType> plan(cfg);
        for (const std::string_view basis : {"taylor", "chebyshev"}) {
            const auto bp = plan.get_branching_pattern(basis, 0U);
            REQUIRE(bp.size() == kNseg - 1U);
            double prod = 1.0;
            for (const double v : bp) {
                prod *= v;
            }
            INFO("chunk [" << freq.min << ", " << freq.max << "] basis "
                           << basis);
            CHECK(std::abs(prod - static_cast<double>(kNseg)) <= 1e-6);
        }
    }
}

TEST_CASE("Circular branching forecast does not halve on the first snap split",
          "[ep_branching]") {
    const ParamLimit freq{.min = 500.0, .max = 520.0};
    const ParamLimit accel{.min = -500.0, .max = 500.0};
    const ParamLimit jerk{.min = -2.0, .max = 2.0};
    const ParamLimit snap{.min = -0.01, .max = 0.01};
    const ParamLimit crackle{.min = -3e-3, .max = 3e-3};
    const loki::plans::FFAPlan<loki::ComplexType> poly4_plan(
        make_cfg({snap, jerk, accel, freq}));
    const loki::plans::FFAPlan<loki::ComplexType> circ5_plan(
        make_cfg({crackle, snap, jerk, accel, freq}));
    const auto poly4 = poly4_plan.forecast_branching("taylor", 0U);
    const auto circ5 = circ5_plan.forecast_branching("taylor", 0U);
    REQUIRE(circ5.mean.size() == poly4.mean.size());
    for (SizeType i = 0; i < poly4.mean.size(); ++i) {
        CHECK(circ5.mean[i] >= 1.0);
        CHECK(std::abs(circ5.mean[i] - poly4.mean[i]) <= 1e-12);
    }
    // Hole expansion still increases the circular worst-leaf bound.
    CHECK(circ5.max_children >= poly4.max_children);
}
