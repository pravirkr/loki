#include "loki/simulation/modulate.hpp"

#include <cmath>
#include <cstddef>
#include <optional>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "loki/simulation/simulation.hpp"

#include "lib/detail/utils.hpp"

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

TEST_CASE("derivative delay matches the Taylor polynomial", "[simulation]") {
    loki::simulation::DerivativeTerms terms;
    terms.shift = 3.0;
    terms.vel   = -1.5;
    terms.acc   = 0.25;
    terms.jerk  = -0.05;
    terms.snap  = 0.01;
    const loki::simulation::DerivativeModulator modulator(terms);
    const std::vector<double> time{0.0, 1.25, 4.0, 10.0};
    const double t_ref = 2.0;
    std::vector<double> proper(time.size());
    modulator.generate(time, t_ref, proper);
    for (std::size_t i = 0; i < time.size(); ++i) {
        const double dt    = time[i] - t_ref;
        const double delay = terms.shift + (terms.vel * dt) +
                             (terms.acc * dt * dt / 2.0) +
                             (terms.jerk * dt * dt * dt / 6.0) +
                             (terms.snap * dt * dt * dt * dt / 24.0);
        REQUIRE_THAT(proper[i],
                     WithinAbs(time[i] - (delay / loki::utils::kCval), 1e-9));
    }
}

TEST_CASE("circular mass law and derivative round-trip", "[simulation]") {
    constexpr double kPorb = 86400.0;
    constexpr double kMc   = 0.2;
    constexpr double kMp   = 1.4;
    constexpr double kPsi  = 0.4;
    const double semi =
        0.005 * std::pow((kMp + kMc) * kPorb * kPorb, 1.0 / 3.0);
    const double expected = semi * (kMc / (kMp + kMc));
    const loki::simulation::CircularModulator from_mass(
        kPorb, kPsi, std::nullopt, kMc, kMp, 1.0);
    REQUIRE_THAT(from_mass.x_orb(), WithinRel(expected, 1e-12));

    const loki::simulation::CircularModulator orbit(5000.0, kPsi, 1.5,
                                                    std::nullopt);
    const auto deriv = orbit.to_derivatives();
    const loki::simulation::DerivativeModulator taylor(
        {deriv.shift, deriv.vel, deriv.acc, deriv.jerk, deriv.snap});
    const auto recovered = taylor.to_circular();
    REQUIRE_THAT(recovered.p_orb, WithinRel(orbit.p_orb(), 1e-8));
    REQUIRE_THAT(recovered.x_orb, WithinRel(orbit.x_orb(), 1e-8));
    REQUIRE_THAT(recovered.psi, WithinAbs(kPsi, 1e-8));
}

TEST_CASE("circular_t0 divides by c and kepler is rejected", "[simulation]") {
    constexpr double kAmplitude = loki::utils::kCval;
    const loki::simulation::CircularT0Modulator modulator(kAmplitude, 100.0,
                                                          0.0);
    const std::vector<double> time{25.0};
    std::vector<double> proper(1);
    modulator.generate(time, 0.0, proper);
    const double omega = 2.0 * std::acos(-1.0) / 100.0;
    const double delay = std::sin(omega * 25.0);
    REQUIRE_THAT(proper[0], WithinAbs(25.0 - delay, 1e-8));

    const loki::simulation::ModulatorParams params;
    REQUIRE_THROWS(loki::simulation::make_modulator("keplerian", params));
    REQUIRE_THROWS(loki::simulation::make_modulator("kepler", params));
}

TEST_CASE("circular derivatives of any order repeat every two",
          "[simulation]") {
    // At psi = 0 the even derivatives vanish, at pi / 2 the odd ones do.
    constexpr double kPorb = 5000.0;
    constexpr double kXorb = 1.5;
    const double half_pi   = std::acos(0.0);
    const double omega     = 4.0 * half_pi / kPorb;
    for (const double psi : {0.0, half_pi, 0.4}) {
        const loki::simulation::CircularModulator orbit(kPorb, psi, kXorb,
                                                        std::nullopt);
        const auto derivs = orbit.to_derivatives_series(9);
        REQUIRE(derivs.size() == 10);
        for (int k = 0; k <= 9; ++k) {
            CAPTURE(psi, k);
            // d^k/dt^k of x sin(omega t + psi)
            const double scale =
                loki::utils::kCval * kXorb * std::pow(omega, k);
            const double expected = scale * std::sin(psi + (k * half_pi));
            CHECK_THAT(derivs[static_cast<std::size_t>(k)],
                       WithinAbs(expected, 1e-12 * scale));
        }
    }
}

TEST_CASE("a folded profile wraps around phase 0", "[simulation]") {
    constexpr std::size_t kNbins = 64;
    const auto centred =
        loki::simulation::generate_folded_profile(kNbins, 0.1F, 0.5F);
    for (const float center : {0.0F, 0.75F, 1.0F, -0.25F}) {
        CAPTURE(center);
        const auto profile =
            loki::simulation::generate_folded_profile(kNbins, 0.1F, center);
        const auto shift = static_cast<std::size_t>(
            std::lround((center + 1.5F) * static_cast<float>(kNbins)));
        for (std::size_t j = 0; j < kNbins; ++j) {
            CHECK_THAT(profile[(j + shift) % kNbins],
                       WithinAbs(centred[j], 1e-5));
        }
    }
}
