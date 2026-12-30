#include "loki/search/candidates.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <numbers>
#include <random>
#include <utility>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

namespace {
loki::search::Candidate trial(std::uint64_t id,
                              double frequency,
                              float snr,
                              std::uint32_t width = 1,
                              std::uint32_t nbins = 10) {
    loki::search::Candidate c;
    c.id             = id;
    c.derivatives[0] = frequency;
    c.parameters[0]  = frequency;
    c.width          = width;
    c.nbins          = nbins;
    c.snr            = snr;
    return c;
}
} // namespace

TEST_CASE("Candidate clustering anchors on the strongest trial",
          "[candidates]") {
    const std::vector input{trial(0, 10, 12), trial(1, 10.09, 11),
                            trial(2, 10.18, 10)};
    loki::search::CandidateOptions options;
    options.grouping     = "anchored";
    options.phase_radius = 0; // Exercise the legacy pulse-width-only rule.
    const auto out       = loki::search::cluster_candidates(input, 1, options);
    REQUIRE(out.clusters.size() == 2);
    REQUIRE(out.membership == std::vector<std::uint64_t>{0, 0, 1});
    REQUIRE(out.clusters[0].member_count == 2);
    REQUIRE(out.clusters[0].representative.id == 0);

    auto reversed = input;
    std::ranges::reverse(reversed);
    const auto other = loki::search::cluster_candidates(reversed, 1, options);
    REQUIRE(other.clusters[0].representative.id == 0);
    REQUIRE(other.membership == std::vector<std::uint64_t>{1, 0, 0});
}

TEST_CASE("Candidate widths are physical duty cycles and ties are stable",
          "[candidates]") {
    const std::vector input{trial(7, 10, 12, 2, 20), trial(3, 10, 12, 1, 10),
                            trial(9, 10, 11, 3, 10)};
    const auto out = loki::search::cluster_candidates(input, 10);
    REQUIRE(out.clusters.size() == 1);
    REQUIRE(out.clusters[0].representative.id ==
            7); // equivalent width, finer bins
    REQUIRE(out.clusters[0].member_count == 3);
    loki::search::CandidateOptions options;
    options.cluster = false;
    REQUIRE(
        loki::search::cluster_candidates(input, 10, options).clusters.size() ==
        3);
}

TEST_CASE("Phase track distance includes interior extrema", "[candidates]") {
    const auto a = trial(0, 100, 12);
    auto b       = a;
    b.derivatives[0] += 1;
    b.derivatives[2] = -6;
    // Over [-1,1], residual x-x^3 is zero at endpoints and midpoint.
    const double distance = loki::search::phase_track_distance(a, b, 2);
    REQUIRE(distance ==
            Catch::Approx(40 / (3 * std::sqrt(3.0))).epsilon(1e-12));
    const std::array input{a, b};
    REQUIRE(loki::search::cluster_candidates(input, 2).clusters.size() == 2);
    b                = a;
    b.derivatives[1] = 1;
    REQUIRE(loki::search::phase_track_distance(a, b, 2) == Catch::Approx(5));
}

TEST_CASE("Phase track distance of trials one derivative apart",
          "[candidates]") {
    // The residual is a monomial: every derivative of it has its root at the
    // midpoint, where it evaluates to exactly zero.
    const auto a = trial(0, 100, 12);
    for (std::size_t k = 1; k < a.derivatives.size(); ++k) {
        CAPTURE(k);
        auto b           = a;
        b.derivatives[k] = 1e-6;
        double distance  = 0;
        REQUIRE_NOTHROW(distance = loki::search::phase_track_distance(a, b, 2));
        const volatile std::uint64_t dist_bits =
            std::bit_cast<std::uint64_t>(distance);
        CHECK((dist_bits & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL);
        CHECK(distance > 0);
        // Symmetric in the pair.
        CHECK(loki::search::phase_track_distance(b, a, 2) == distance);
    }
}

TEST_CASE("Harmonics are separately flagged filtered and capped",
          "[candidates]") {
    std::vector input{trial(0, 10, 20), trial(1, 20, 14.1421356F),
                      trial(2, 31.123, 9)};
    loki::search::CandidateOptions options;
    options.flag_harmonics = true;
    auto out = loki::search::cluster_candidates(input, 100, options);
    REQUIRE(out.clusters[1].parent_cluster_id == 0);
    REQUIRE(out.clusters[1].harmonic_numerator == 2);
    REQUIRE(out.clusters[1].harmonic_denominator == 1);
    REQUIRE(out.clusters[1].selected);
    options.remove_harmonics = true;
    options.max_candidates   = 1;
    out = loki::search::cluster_candidates(input, 100, options);
    REQUIRE(out.clusters[0].selected);
    REQUIRE_FALSE(out.clusters[1].selected);
    REQUIRE_FALSE(out.clusters[2].selected);
    // Tracks that disagree in a derivative are not related by the track
    // test; the bright parent's Doppler test, when enabled, relates them.
    input[1].derivatives[1] = 0.1;
    out = loki::search::cluster_candidates(input, 100, options);
    REQUIRE(out.clusters[1].parent_cluster_id == -1);
    options.harmonic_doppler_tolerance = 3e-4;
    out = loki::search::cluster_candidates(input, 100, options);
    REQUIRE(out.clusters[1].parent_cluster_id == 0);
}

TEST_CASE("Harmonic families take the simplest ratio and bright binaries",
          "[candidates]") {
    loki::search::CandidateOptions options;
    options.flag_harmonics             = true;
    options.cluster                    = false;
    options.harmonic_doppler_tolerance = 3e-4;
    constexpr double kTobs             = 1000;
    // A bright parent; a subharmonic stronger than 1/sqrt(2) of it (the
    // previous two-sided S/N test refused it); a third harmonic 1e-4 off
    // in frequency (a binary: no common track over 1000 s); a ratio beyond
    // 16; a weak line in ratio 3e-4 * 4 off; a 1:1 Doppler duplicate.
    std::vector input{trial(0, 100, 40),
                      trial(1, 50, 35),
                      trial(2, 300 * (1 + 1e-4), 15),
                      trial(3, 100.0 * 17 / 3, 12),
                      trial(4, 400 * (1 + 1.2e-3), 11),
                      trial(5, 100 * (1 - 2e-4), 9)};
    auto out          = loki::search::cluster_candidates(input, kTobs, options);
    const auto parent = [&](std::size_t i) {
        return out.clusters[i].parent_cluster_id;
    };
    const auto ratio = [&](std::size_t i) {
        return std::pair{out.clusters[i].harmonic_numerator,
                         out.clusters[i].harmonic_denominator};
    };
    CHECK(parent(0) == -1);
    CHECK(parent(1) == 0);
    CHECK(ratio(1) == std::pair{1U, 2U});
    CHECK(parent(2) == 0);
    CHECK(ratio(2) == std::pair{3U, 1U});
    CHECK(parent(3) == -1);
    CHECK(parent(4) == -1);
    CHECK(parent(5) == 0);
    CHECK(ratio(5) == std::pair{1U, 1U});
    // A parent below harmonic_doppler_min_snr needs a common track.
    options.harmonic_doppler_min_snr = 50;
    out = loki::search::cluster_candidates(input, kTobs, options);
    CHECK(parent(1) == 0);
    CHECK(parent(2) == -1);
    CHECK(parent(5) == -1);
    // Larger orders reach 17/3.
    options.harmonic_denominator_max = 17;
    out = loki::search::cluster_candidates(input, kTobs, options);
    CHECK(parent(3) == 0);
    CHECK(ratio(3) == std::pair{17U, 3U});
    // With orders up to 100, 78/67, 85/73 and 92/79 all lie within 3e-4
    // of this one: the Doppler test does not apply. 3.0003 stays unique.
    options.harmonic_doppler_min_snr = 20;
    options.harmonic_denominator_max = 100;
    input.push_back(trial(6, 100.0 * 78 / 67 * (1 + 1e-4), 8));
    out = loki::search::cluster_candidates(input, kTobs, options);
    CHECK(parent(6) == -1);
    CHECK(parent(2) == 0);

    SECTION("Doppler test is symmetric at boundaries and exact on ambiguity") {
        // Red-shifted exact boundary: 300 * (1 - 3e-4) is 3e-4 below 3 * 100.
        loki::search::CandidateOptions b_opts;
        b_opts.flag_harmonics             = true;
        b_opts.cluster                    = false;
        b_opts.harmonic_doppler_tolerance = 3e-4;
        b_opts.harmonic_doppler_min_snr   = 20;
        auto red_child                    = trial(1, 300.0 * (1.0 - 3e-4), 10);
        red_child.derivatives[1]          = 0.1;
        const auto red_out                = loki::search::cluster_candidates(
            std::array{trial(0, 100.0, 40), red_child}, kTobs, b_opts);
        CHECK(red_out.clusters[1].parent_cluster_id == 0);
        CHECK(red_out.clusters[1].harmonic_numerator == 3U);
        CHECK(red_out.clusters[1].harmonic_denominator == 1U);

        // Counterexample for std::round(ratio * q): ratio 1.5 with q = 11 gives
        // round(16.5) = 17 > max_order = 16, whereas 16/11 is inside 0.035.
        loki::search::CandidateOptions amb_opts;
        amb_opts.flag_harmonics             = true;
        amb_opts.cluster                    = false;
        amb_opts.harmonic_denominator_max   = 16;
        amb_opts.harmonic_doppler_tolerance = 0.035;
        amb_opts.harmonic_doppler_min_snr   = 20;
        auto amb_child                      = trial(1, 150.0, 10);
        amb_child.derivatives[1]            = 0.1;
        const auto amb_out                  = loki::search::cluster_candidates(
            std::array{trial(0, 100.0, 40), amb_child}, kTobs, amb_opts);
        CHECK(amb_out.clusters[1].parent_cluster_id == -1);
    }

    SECTION("Harmonic table enforces host memory_gb before allocating") {
        loki::search::CandidateOptions mem_opts;
        mem_opts.flag_harmonics           = true;
        mem_opts.cluster                  = false;
        mem_opts.harmonic_denominator_max = 5000;
        mem_opts.memory_gb                = 0.001;
        REQUIRE_THROWS_WITH(
            loki::search::cluster_candidates(
                std::array{trial(0, 100.0, 20), trial(1, 200.0, 10)}, kTobs,
                mem_opts),
            Catch::Matchers::ContainsSubstring(
                "harmonic_denominator_max = 5000") &&
                Catch::Matchers::ContainsSubstring("need >="));
        // Single cluster skips table construction even when max_order is huge.
        REQUIRE_NOTHROW(loki::search::cluster_candidates(
            std::array{trial(0, 100.0, 20)}, kTobs, mem_opts));
    }
}

TEST_CASE("Candidate processing validates input and bounds representatives",
          "[candidates]") {
    loki::search::CandidateOptions options;
    options.remove_harmonics = true;
    REQUIRE_THROWS(options.validate());
    auto bad  = trial(0, 10, 12);
    bad.width = 0;
    REQUIRE_THROWS(loki::search::cluster_candidates(std::array{bad}, 1));
    // A NaN from its bits: quiet_NaN() is not one under -ffast-math.
    bad = trial(0, 10, std::bit_cast<float>(0x7FC00000U));
    REQUIRE_THROWS(loki::search::cluster_candidates(std::array{bad}, 1));
    options           = {};
    options.memory_gb = 0.0001;
    options.cluster   = false;
    std::vector<loki::search::Candidate> many;
    for (std::uint64_t i = 0; i < 100; ++i) {
        many.push_back(trial(i, 10, 12));
    }
    REQUIRE_THROWS_WITH(
        loki::search::cluster_candidates(many, 1, options),
        Catch::Matchers::ContainsSubstring("of 100 detections") &&
            Catch::Matchers::ContainsSubstring("up to"));
    REQUIRE(loki::search::cluster_candidates({}, 1).clusters.empty());
}

TEST_CASE("EP winning-width trials use the same candidate interface",
          "[candidates]") {
    const std::array ffa{trial(0, 10, 10, 1, 64), trial(1, 10, 15, 2, 64),
                         trial(2, 10, 12, 3, 64)};
    const std::array ep{ffa[1]};
    const auto all_widths = loki::search::cluster_candidates(ffa, 100);
    const auto best_width = loki::search::cluster_candidates(ep, 100);
    REQUIRE(all_widths.clusters[0].representative.id ==
            best_width.clusters[0].representative.id);
    REQUIRE(all_widths.clusters[0].representative.width ==
            best_width.clusters[0].representative.width);
    REQUIRE(all_widths.clusters[0].representative.snr ==
            best_width.clusters[0].representative.snr);
}

TEST_CASE(
    "Phase-cycle suppression removes narrow-width duplicates without chaining",
    "[candidates]") {
    const std::vector input{trial(0, 10, 20, 1, 100),
                            trial(1, 10.0375, 12, 2, 100),
                            trial(2, 10.075, 11, 1, 100)};
    loki::search::CandidateOptions options;
    options.grouping = "anchored";
    auto out         = loki::search::cluster_candidates(input, 1, options);
    REQUIRE(out.membership == std::vector<std::uint64_t>{0, 0, 1});
    REQUIRE(out.clusters[0].representative.snr == 20);
    REQUIRE(out.clusters[0].representative.width == 1);
    REQUIRE(out.clusters[0].member_count == 2);
    options.phase_radius = 0;
    REQUIRE(
        loki::search::cluster_candidates(input, 1, options).clusters.size() ==
        3);
    options.phase_radius = 0.5;
    options.cluster      = false;
    REQUIRE(
        loki::search::cluster_candidates(input, 1, options).clusters.size() ==
        3);
}

TEST_CASE("Suppression separates acceleration tracks at identical frequencies",
          "[candidates]") {
    auto first              = trial(0, 10, 20, 1, 100);
    auto neighbor           = first;
    neighbor.id             = 1;
    neighbor.snr            = 12;
    neighbor.derivatives[1] = 0.25; // phase span 1/32 cycle over T=1
    auto distinct           = neighbor;
    distinct.id             = 2;
    distinct.snr            = 11;
    distinct.derivatives[1] = 2; // phase span 1/4 cycle
    const std::array input{first, neighbor, distinct};
    const auto out = loki::search::cluster_candidates(input, 1);
    REQUIRE(out.membership == std::vector<std::uint64_t>{0, 0, 1});
    REQUIRE(out.clusters[1].representative.id == 2);
    loki::search::CandidateOptions options;
    options.phase_radius = -1;
    REQUIRE_THROWS(options.validate());
    options.phase_radius =
        std::bit_cast<double>(0x7FF8000000000000ULL); // NaN, fast-math safe
    REQUIRE_THROWS(options.validate());
}

TEST_CASE(
    "Transitive components resolve late bridges and retain the brightest trial",
    "[candidates]") {
    // A and C arrive first; the weaker B connects them only afterwards.
    const std::vector input{trial(0, 10, 20), trial(1, 10.18, 19),
                            trial(2, 10.09, 10)};
    const auto out = loki::search::cluster_candidates(input, 1);
    REQUIRE(out.clusters.size() == 1);
    REQUIRE(out.membership == std::vector<std::uint64_t>{0, 0, 0});
    REQUIRE(out.clusters[0].member_count == 3);
    REQUIRE(out.clusters[0].representative.id == 0);
    REQUIRE(out.clusters[0].representative.snr == 20);
    REQUIRE(out.clusters[0].phase_extent == Catch::Approx(.18));
    auto reversed = input;
    std::ranges::reverse(reversed);
    const auto other = loki::search::cluster_candidates(reversed, 1);
    REQUIRE(other.membership == std::vector<std::uint64_t>{0, 0, 0});
    REQUIRE(other.clusters[0].representative.id == 0);
    loki::search::CandidateOptions options;
    options.grouping = "anchored";
    REQUIRE(
        loki::search::cluster_candidates(input, 1, options).clusters.size() ==
        2);
}

TEST_CASE("Transitive graph index is bounded by the host memory budget",
          "[candidates]") {
    loki::search::CandidateOptions options;
    options.memory_gb = .0001;
    std::vector<loki::search::Candidate> input;
    for (std::uint64_t i = 0; i < 100; ++i) {
        input.push_back(trial(i, 10 + static_cast<double>(i), 20));
    }
    REQUIRE_THROWS_WITH(
        loki::search::cluster_candidates(input, 1, options),
        Catch::Matchers::ContainsSubstring("of 100 detections") &&
            Catch::Matchers::ContainsSubstring("up to"));
    // Duplicate widths at one track do not require 100 independent graph nodes.
    for (auto& c : input) {
        c.derivatives[0] = 10;
    }
    const auto out = loki::search::cluster_candidates(input, 1, options);
    REQUIRE(out.clusters.size() == 1);
    REQUIRE(out.clusters[0].member_count == 100);
}

TEST_CASE("Transitive compression matches the full per-width phase graph",
          "[candidates]") {
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> offset(-.12, .12);
    std::vector<loki::search::Candidate> input;
    for (std::uint64_t i = 0; i < 16; ++i) {
        auto c = trial(3 * i, 10 + offset(rng), static_cast<float>(100 - 3 * i),
                       1, 100);
        c.derivatives[1] = offset(rng);
        c.derivatives[2] = offset(rng);
        for (const std::uint32_t width : {1U, 5U, 20U}) {
            c.id    = input.size();
            c.width = width;
            c.snr   = static_cast<float>(100 - input.size());
            input.push_back(c);
        }
    }
    const auto n = input.size();
    std::vector<std::vector<bool>> connected(n, std::vector<bool>(n));
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            const double duty =
                std::min(input[i].duty_cycle(), input[j].duty_cycle());
            connected[i][j] =
                loki::search::phase_track_distance(input[i], input[j], 2) <=
                std::max(1.0, .05 / duty);
        }
    }
    // Independent transitive closure over EVERY width, without compression.
    for (std::size_t k = 0; k < n; ++k) {
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                connected[i][j] =
                    connected[i][j] || (connected[i][k] && connected[k][j]);
            }
        }
    }
    const auto out = loki::search::cluster_candidates(input, 2);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            REQUIRE((out.membership[i] == out.membership[j]) ==
                    connected[i][j]);
        }
        auto first      = std::ranges::find(connected[i], true);
        const auto best = static_cast<std::size_t>(
            std::distance(connected[i].begin(), first));
        REQUIRE(out.clusters[out.membership[i]].representative.id ==
                input[best].id);
    }
}

TEST_CASE("Higher derivatives can link tracks far apart in frequency",
          "[candidates]") {
    // Phase difference 0.99 R/2 * T5(x) on x in [-1, 1] (T5 = 16x^5 - 20x^3 +
    // 5x): span 0.99 R, yet delta_f = 4.95 R / Tobs, near the Bernstein
    // bound the neighbour search relies on. A narrower search window would
    // miss this link.
    constexpr double kTobs = 1.0;
    constexpr double kHalf = kTobs / 2;
    const auto a           = trial(0, 10, 12); // duty 0.1, so R = 0.1
    const double s         = 0.99 * 0.1 / 2;
    auto b                 = trial(1, 10 + (5 * s / kHalf), 11);
    b.derivatives[2]       = -20 * s * 6 / (kHalf * kHalf * kHalf);
    b.derivatives[4] = 16 * s * 120 / (kHalf * kHalf * kHalf * kHalf * kHalf);
    for (const auto* grouping : {"transitive", "anchored"}) {
        CAPTURE(grouping);
        loki::search::CandidateOptions options;
        options.grouping = grouping;
        REQUIRE(
            loki::search::cluster_candidates(std::vector{a, b}, kTobs, options)
                .clusters.size() == 1);
        auto plain           = b;
        plain.derivatives[2] = 0;
        plain.derivatives[4] = 0;
        REQUIRE(loki::search::cluster_candidates(std::vector{a, plain}, kTobs,
                                                 options)
                    .clusters.size() == 2);
    }
}

TEST_CASE("Circular trials group by orbit and two close pulsars stay two",
          "[candidates]") {
    // Two orbits per observation: the fifth-order tracks of the first two
    // trials are more than a cycle apart, their orbits 0.03 cycles.
    constexpr double kTobs = 1000;
    const auto orbit       = [](std::uint64_t id, float snr, double p_orb,
                                double cycles) {
        auto c             = trial(id, 100 + (cycles / kTobs), snr);
        const double omega = 2 * std::numbers::pi / p_orb;
        c.p_orb            = static_cast<float>(p_orb);
        c.derivatives[1]   = 5 * omega * omega;
        c.derivatives[3]   = -omega * omega * c.derivatives[1];
        return c;
    };
    std::vector input{orbit(0, 100, 500, 0), orbit(1, 60, 500.5, 0),
                      orbit(2, 90, 500, 1.5)};
    // Weak trials that the first pulsar explains, linked up to the second.
    for (std::uint64_t i = 1; i < 30; ++i) {
        input.push_back(orbit(2 + i, 10, 500, 0.05 * static_cast<double>(i)));
    }
    loki::search::CandidateOptions options;
    options.dominance_kappa = 1.5;
    const auto out = loki::search::cluster_candidates(input, kTobs, options);
    REQUIRE(out.clusters.size() == 2);
    REQUIRE(out.membership[1] == out.membership[0]);
    REQUIRE(out.membership[2] != out.membership[0]);
    for (auto& c : input) {
        c.p_orb = 0;
    }
    REQUIRE(loki::search::phase_track_distance(input[0], input[1], kTobs) > 10);
}

TEST_CASE("Candidates on many short orbits per observation", "[candidates]") {
    constexpr double kTobs = 8192;
    // A track of @p f0 with an orbit that moves the phase by @p cycles.
    const auto orbit = [](std::uint64_t id, float snr, double f0, double p_orb,
                          double cycles, double phase) {
        const double omega = 2 * std::numbers::pi / p_orb;
        auto c  = trial(id, f0 + (cycles * omega * std::cos(phase)), snr);
        c.p_orb = static_cast<float>(p_orb);
        c.derivatives[1] = -cycles * omega * omega * std::sin(phase);
        c.derivatives[2] = -cycles * omega * omega * omega * std::cos(phase);
        return c;
    };
    loki::search::CandidateOptions options;

    SECTION("Two pulsars stay two where the orbit is a multiple of a sample") {
        options.dominance_kappa = 1.5;
        const double p_orb      = kTobs / 64;
        std::vector input{orbit(0, 100, 100, p_orb, 2, 0.3),
                          orbit(1, 50, 100, p_orb, 2, 2.0)};
        // Weak trials that link one to the other.
        for (std::uint64_t i = 1; i < 150; ++i) {
            input.push_back(orbit(1 + i, 10, 100, p_orb, 2,
                                  0.3 + (1.7 * static_cast<double>(i) / 150)));
        }
        const auto out =
            loki::search::cluster_candidates(input, kTobs, options);
        REQUIRE(out.membership[1] != out.membership[0]);
    }

    SECTION("A harmonic is found with its frequency off by an orbital term") {
        options.flag_harmonics = true;
        const double p_orb     = kTobs / 100;
        // Off by 0.9 of the phase limit, all of it in the orbital motion.
        const double off  = 0.45 * options.harmonic_phase_distance *
                            trial(0, 1, 1).duty_cycle();
        const auto parent = orbit(0, 100, 100, p_orb, 50, 0);
        const auto child  = orbit(1, 50, 200, p_orb, 100 + off, 0);
        const auto out    = loki::search::cluster_candidates(
            std::vector{parent, child}, kTobs, options);
        REQUIRE(out.clusters.size() == 2);
        REQUIRE(out.clusters[1].parent_cluster_id == 0);
        REQUIRE(out.clusters[1].harmonic_numerator == 2);
    }

    SECTION("Derivatives that overflow the phase are an error") {
        auto a           = trial(0, 10, 10);
        a.p_orb          = 1;
        a.derivatives[1] = 1e308;
        auto b           = a;
        b.id             = 1;
        b.snr            = 9;
        REQUIRE_THROWS_AS(
            loki::search::cluster_candidates(std::vector{a, b}, kTobs, options),
            std::invalid_argument);
    }
}
