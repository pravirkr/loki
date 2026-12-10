#include "loki/search/orbit.hpp"

#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "loki/common/types.hpp"
#include "loki/search/configs.hpp"

using Catch::Matchers::WithinRel;
using loki::ParamLimit;
using loki::SizeType;
using loki::search::circular_param_limits;
using loki::search::CircularOrbitLimits;
using loki::search::EPTomlConfig;
using loki::search::FFATomlConfig;
using loki::search::implied_circular_orbit;

namespace {

constexpr double kTobs = 33554432.0 * 6.4e-5;

/// A frequency-only FFA document with [search.orbit] @p orbit and the
/// [search] keys @p search_extra.
std::string orbit_doc(const std::string& orbit,
                      const std::string& search_extra = "") {
    return "[input]\n"
           "nsamps = 65536\n"
           "tsamp = 0.000064\n"
           "[search]\n"
           "f_min = 140.0\n"
           "f_max = 142.0\n"
           "nbins = 32\n" +
           search_extra + "[search.orbit]\n" + orbit;
}

} // namespace

TEST_CASE("circular_param_limits matches pyloki's from_circular",
          "[config][orbit]") {
    // pyloki.config.ParamLimits.from_circular((25, 29), 5 T, 10, 1.2,
    // poly_order=4), T = 2^25 * 64 us
    const auto limits = circular_param_limits(
        25.0, 29.0, 4,
        {.p_orb_min = 5.0 * kTobs, .m_c_max = 10.0, .m_p_min = 1.2});
    REQUIRE(limits.size() == 4);
    CHECK_THAT(limits[0].max, WithinRel(1.707753527281e-04, 1e-6));
    CHECK_THAT(limits[1].max, WithinRel(2.918402526231e-01, 1e-6));
    CHECK_THAT(limits[2].max, WithinRel(4.987296567715e+02, 1e-6));
    CHECK_THAT(limits[3].min, WithinRel(2.492892702389e+01, 1e-9));
    CHECK_THAT(limits[3].max, WithinRel(2.908244465228e+01, 1e-9));
    for (SizeType i = 0; i < 3; ++i) {
        CHECK(limits[i].min == -limits[i].max);
    }
}

TEST_CASE("circular_param_limits adds crackle at order five",
          "[config][orbit]") {
    // pyloki.config.ParamLimits.from_circular((25, 29), 5 T, 10, 1.2,
    // poly_order=5): the order-four rows below a crackle row.
    const CircularOrbitLimits orbit{
        .p_orb_min = 5.0 * kTobs, .m_c_max = 10.0, .m_p_min = 1.2};
    const auto snap    = circular_param_limits(25.0, 29.0, 4, orbit);
    const auto crackle = circular_param_limits(25.0, 29.0, 5, orbit);
    REQUIRE(crackle.size() == 5);
    CHECK_THAT(crackle[0].max, WithinRel(9.993214039965e-08, 1e-6));
    CHECK(crackle[0].min == -crackle[0].max);
    for (SizeType i = 0; i < snap.size(); ++i) {
        CHECK(crackle[i + 1].min == snap[i].min);
        CHECK(crackle[i + 1].max == snap[i].max);
    }
}

TEST_CASE("circular_param_limits has one row per searched derivative",
          "[config][orbit]") {
    const CircularOrbitLimits orbit{.p_orb_min = 5.0 * kTobs};
    const auto accel = circular_param_limits(25.0, 29.0, 2, orbit);
    const auto jerk  = circular_param_limits(25.0, 29.0, 3, orbit);
    REQUIRE(accel.size() == 2);
    REQUIRE(jerk.size() == 3);
    // The rows are the same derivatives whatever the order.
    CHECK(accel[0].max == jerk[1].max);
    CHECK(accel[1].min == jerk[2].min);
    // jerk = accel * omega on a circular orbit
    const double omega = 2.0 * std::numbers::pi / orbit.p_orb_min;
    CHECK_THAT(jerk[0].max, WithinRel(jerk[1].max * omega, 1e-12));
}

TEST_CASE("circular_param_limits rejects unphysical inputs",
          "[config][orbit]") {
    const CircularOrbitLimits orbit{.p_orb_min = 1000.0};
    CHECK_THROWS_AS(circular_param_limits(25.0, 29.0, 1, orbit),
                    std::invalid_argument);
    CHECK_THROWS_AS(circular_param_limits(25.0, 29.0, 6, orbit),
                    std::invalid_argument);
    CHECK_THROWS_AS(circular_param_limits(29.0, 25.0, 2, orbit),
                    std::invalid_argument);
    CHECK_THROWS_AS(circular_param_limits(0.0, 25.0, 2, orbit),
                    std::invalid_argument);
    CHECK_THROWS_AS(circular_param_limits(25.0, 29.0, 2, {.p_orb_min = 0.0}),
                    std::invalid_argument);
    CHECK_THROWS_AS(circular_param_limits(
                        25.0, 29.0, 2, {.p_orb_min = 1000.0, .m_c_max = -1.0}),
                    std::invalid_argument);
    CHECK_THROWS_AS(
        circular_param_limits(25.0, 29.0, 2,
                              {.p_orb_min = std::nan(""), .m_c_max = 10.0}),
        std::invalid_argument);
    // A microsecond orbit needs a velocity above c.
    CHECK_THROWS_AS(circular_param_limits(25.0, 29.0, 2, {.p_orb_min = 1e-6}),
                    std::invalid_argument);
}

TEST_CASE("implied_circular_orbit inverts circular_param_limits",
          "[config][orbit]") {
    const CircularOrbitLimits orbit{
        .p_orb_min = 5.0 * kTobs, .m_c_max = 10.0, .m_p_min = 1.2};
    const auto limits  = circular_param_limits(25.0, 29.0, 3, orbit);
    const auto implied = implied_circular_orbit(limits, orbit.m_p_min);
    REQUIRE(implied.has_value());
    CHECK_THAT(implied->p_orb, WithinRel(orbit.p_orb_min, 1e-9));
    CHECK_THAT(implied->m_c_min, WithinRel(orbit.m_c_max, 1e-6));

    // The production box of the past: accel 1000, jerk 4 over 2147 s is an
    // orbit of 0.73 T_obs.
    const std::vector<ParamLimit> box{
        {-4.0, 4.0}, {-1000.0, 1000.0}, {25.0, 29.0}};
    const auto fast = implied_circular_orbit(box);
    REQUIRE(fast.has_value());
    CHECK_THAT(fast->p_orb, WithinRel(2.0 * std::numbers::pi * 250.0, 1e-12));
    CHECK(fast->p_orb < kTobs);

    // Without both an acceleration and a jerk limit there is no orbit.
    const std::vector<ParamLimit> accel{{-1000.0, 1000.0}, {25.0, 29.0}};
    CHECK_FALSE(implied_circular_orbit(accel).has_value());
    const std::vector<ParamLimit> no_jerk{
        {0.0, 0.0}, {-1000.0, 1000.0}, {25.0, 29.0}};
    CHECK_FALSE(implied_circular_orbit(no_jerk).has_value());
}

TEST_CASE("[search.orbit] sets the parameter limits", "[config][orbit]") {
    const auto cfg = FFATomlConfig::from_string(
        orbit_doc("order = \"jerk\"\np_orb_min_tobs = 5.0\nm_c_max = 8.0\n"));
    REQUIRE(cfg.orbit.has_value());
    const auto search   = cfg.to_search_config();
    const double tobs   = 65536.0 * 0.000064;
    const auto expected = circular_param_limits(
        140.0, 142.0, 3,
        {.p_orb_min = 5.0 * tobs, .m_c_max = 8.0, .m_p_min = 1.2});
    const auto limits = search.get_param_limits();
    REQUIRE(limits.size() == expected.size());
    for (SizeType i = 0; i < limits.size(); ++i) {
        CHECK(limits[i].min == expected[i].min);
        CHECK(limits[i].max == expected[i].max);
    }
    CHECK(search.get_nparams() == 3);

    // Seconds instead of units of T_obs; zero acc/jerk keys mean "not set".
    const auto seconds = FFATomlConfig::from_string(
                             orbit_doc("order = \"accel\"\np_orb_min = 100.0\n",
                                       "acc_min = 0.0\nacc_max = 0.0\n"))
                             .to_search_config();
    CHECK(seconds.get_nparams() == 2);

    // Crackle: the five parameters of a circular EP search.
    const auto crackle =
        FFATomlConfig::from_string(
            orbit_doc("order = \"crackle\"\np_orb_min = 1e3\n"))
            .to_search_config();
    CHECK(crackle.get_nparams() == 5);
}

TEST_CASE("[search.orbit] sets the orbit of the EP pruning",
          "[config][orbit]") {
    const auto ep_doc = [](const std::string& ep_extra) {
        return orbit_doc("order = \"crackle\"\np_orb_min_tobs = 10.0\n"
                         "m_c_max = 0.5\nm_p_min = 1.3\n") +
               "[ep]\nn_runs = 2\nnsegments = 8\n" + ep_extra;
    };
    const auto cfg =
        EPTomlConfig::from_string(ep_doc("")).to_ep_search_config();
    const double tobs = 65536.0 * 0.000064;
    CHECK(cfg.get_nparams() == 5);
    CHECK_THAT(cfg.get_p_orb_min(), WithinRel(10.0 * tobs, 1e-12));
    CHECK(cfg.get_m_c_max() == 0.5);
    CHECK(cfg.get_m_p_min() == 1.3);
    // A second orbit in [ep] could disagree with the box.
    for (const auto* key :
         {"p_orb_min = 100.0\n", "m_c_max = 1.0\n", "m_p_min = 1.4\n"}) {
        CHECK_THROWS_AS(EPTomlConfig::from_string(ep_doc(key)),
                        std::invalid_argument);
    }
}

TEST_CASE("[search.orbit] rejects incomplete or conflicting input",
          "[config][orbit]") {
    const auto convert = [](const std::string& doc) {
        return FFATomlConfig::from_string(doc).to_search_config();
    };
    // Explicit limits next to the orbit
    CHECK_THROWS_AS(convert(orbit_doc("order = \"jerk\"\np_orb_min = 100.0\n",
                                      "acc_min = -1.0\nacc_max = 1.0\n")),
                    std::invalid_argument);
    // Neither or both periods
    CHECK_THROWS_AS(convert(orbit_doc("order = \"jerk\"\n")),
                    std::invalid_argument);
    CHECK_THROWS_AS(convert(orbit_doc("order = \"jerk\"\np_orb_min = 100.0\n"
                                      "p_orb_min_tobs = 5.0\n")),
                    std::invalid_argument);
    CHECK_THROWS_AS(
        convert(orbit_doc("order = \"jerk\"\np_orb_min_tobs = 0\n")),
        std::invalid_argument);
    // Order missing or unknown, a non-numeric value, an unknown key
    CHECK_THROWS(convert(orbit_doc("p_orb_min = 100.0\n")));
    CHECK_THROWS_AS(convert(orbit_doc("order = \"kepler\"\np_orb_min = 1e3\n")),
                    std::invalid_argument);
    CHECK_THROWS(
        convert(orbit_doc("order = \"jerk\"\np_orb_min = \"long\"\n")));
    CHECK_THROWS(convert(orbit_doc("order = \"jerk\"\np_orb_min = 100.0\n"
                                   "ecc_max = 0.1\n")));
    // An unphysical orbit
    CHECK_THROWS_AS(convert(orbit_doc("order = \"jerk\"\np_orb_min = 1e-6\n")),
                    std::invalid_argument);
}

TEST_CASE("to_search_config validates nbins against Doppler-widened f_max",
          "[config][orbit]") {
    // At tsamp = 60.235294118e-6 s, nbins = 32 allows f_max <= 518.7988 Hz.
    // Intrinsic f_max = 518 Hz is valid by hand, but [search.orbit] widens it
    // past the nbins = 32 limit.
    const std::string doc = "[input]\n"
                            "nsamps = 1048576\n"
                            "tsamp = 0.000060235294118\n"
                            "[search]\n"
                            "f_min = 10.0\n"
                            "f_max = 518.0\n"
                            "nbins = 32\n"
                            "[search.orbit]\n"
                            "order = \"accel\"\n"
                            "p_orb_min = 3600.0\n"
                            "m_c_max = 10.0\n"
                            "m_p_min = 1.2\n";
    const auto ffa_cfg    = FFATomlConfig::from_string(doc);
    std::string err_msg;
    try {
        (void)ffa_cfg.to_search_config();
        FAIL("expected std::invalid_argument");
    } catch (const std::invalid_argument& e) {
        err_msg = e.what();
    }
    CHECK(err_msg.find("Doppler-widens") != std::string::npos);
    CHECK(err_msg.find("nbins = 32") != std::string::npos);
    CHECK(err_msg.find("search.f_max") != std::string::npos);

    // EPTomlConfig fails up front through the same check.
    const auto ep_cfg = EPTomlConfig::from_string(doc);
    CHECK_THROWS_AS(ep_cfg.to_ep_search_config(), std::invalid_argument);

    // Lowering f_max or nbins as advised succeeds.
    auto lower_f  = ffa_cfg;
    lower_f.f_max = 515.0;
    CHECK_NOTHROW(lower_f.to_search_config());
    auto lower_nb  = ffa_cfg;
    lower_nb.nbins = 31;
    CHECK_NOTHROW(lower_nb.to_search_config());

    // Doppler-widened f_max exceeding Nyquist is also caught up front.
    auto near_nyq  = ffa_cfg;
    near_nyq.nbins = 2;
    near_nyq.f_max = 8295.0; // Nyquist ~ 8300.78 Hz; widens past Nyquist
    std::string nyq_msg;
    try {
        (void)near_nyq.to_search_config();
        FAIL("expected std::invalid_argument");
    } catch (const std::invalid_argument& e) {
        nyq_msg = e.what();
    }
    CHECK(nyq_msg.find("Doppler-widens") != std::string::npos);
    CHECK(nyq_msg.find("Nyquist") != std::string::npos);

    // Non-orbit f_max exceeding the nbins limit also fails up front.
    FFATomlConfig plain;
    plain.nsamps = 1U << 16U;
    plain.tsamp  = 1e-3;
    plain.f_min  = 1.0;
    plain.f_max  = 20.0; // nbins = 64 allows <= 15.625 Hz
    plain.nbins  = 64;
    CHECK_THROWS_AS(plain.to_search_config(), std::invalid_argument);
}
