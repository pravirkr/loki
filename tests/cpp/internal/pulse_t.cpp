#include "loki/simulation/pulse.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "loki/common/backend.hpp"
#include "loki/common/types.hpp"
#include "loki/detection/score.hpp"
#include "loki/io/timeseries.hpp"

#include "lib/detail/psr_utils.hpp"
#include "lib/detection/glrt_ref.hpp"
#include "lib/simulation/pulse_detail.hpp"

using Catch::Matchers::WithinAbs;
namespace detail = loki::simulation::detail;

namespace {

double circular_distance(double lhs, double rhs) {
    double delta = std::fmod(lhs - rhs, 1.0);
    if (delta < -0.5) {
        delta += 1.0;
    }
    if (delta > 0.5) {
        delta -= 1.0;
    }
    return std::abs(delta);
}

void check_lut(detail::PulseShapeKind shape, double ducy, double phi0) {
    constexpr loki::SizeType kGrid = 4096;
    const auto lut = detail::build_cdf_lut(shape, ducy, phi0, kGrid);
    REQUIRE(lut.size() == kGrid + 1);
    REQUIRE(lut.front() == 0.0F);
    REQUIRE(lut.back() == 1.0F);
    for (loki::SizeType i = 1; i < lut.size(); ++i) {
        REQUIRE(lut[i] >= lut[i - 1]);
    }

    double mass   = 0.0;
    double moment = 0.0;
    float peak    = 0.0F;
    int above     = 0;
    for (loki::SizeType i = 0; i < kGrid; ++i) {
        const float density = lut[i + 1] - lut[i];
        REQUIRE(density >= 0.0F);
        peak = std::max(peak, density);
        mass += static_cast<double>(density);
        moment += static_cast<double>(density) *
                  ((static_cast<double>(i) + 0.5) / static_cast<double>(kGrid));
    }
    REQUIRE_THAT(mass, WithinAbs(1.0, 1e-5));
    const double centroid = moment / mass;
    REQUIRE(circular_distance(centroid, phi0) < 0.02);
    for (loki::SizeType i = 0; i < kGrid; ++i) {
        if ((lut[i + 1] - lut[i]) > (0.1F * peak)) {
            ++above;
        }
    }
    const double width =
        static_cast<double>(above) / static_cast<double>(kGrid);
    REQUIRE_THAT(width, WithinAbs(ducy, 0.02));
}

double folded_glrt_snr(std::span<const float> intensity,
                       std::span<const float> variance,
                       double dt,
                       double period,
                       loki::SizeType nbins,
                       double ducy_max,
                       double wtsp,
                       loki::SizeType* best_width = nullptr) {
    const double freq = 1.0 / period;
    std::vector<double> vals(nbins, 0.0);
    std::vector<double> vars(nbins, 0.0);
    for (loki::SizeType i = 0; i < intensity.size(); ++i) {
        const double time = static_cast<double>(i) * dt;
        const auto bin =
            loki::psr_utils::get_phase_idx_uint(time, freq, nbins, 0.0);
        vals[bin] += static_cast<double>(intensity[i]);
        vars[bin] += static_cast<double>(variance[i]);
    }
    const auto widths =
        loki::detection::generate_box_width_trials(nbins, ducy_max, wtsp);
    const auto res =
        loki::detection::detail::glrt_boxcar_profile_f64(vals, vars, widths);
    if (best_width != nullptr) {
        *best_width = res.width;
    }
    return res.snr;
}

double folded_snr(const loki::io::TimeSeries& series,
                  double period,
                  double ducy_max            = 0.5,
                  double wtsp                = 1.0,
                  loki::SizeType* best_width = nullptr) {
    const auto nbins = static_cast<loki::SizeType>(period / series.get_dt());
    return folded_glrt_snr(series.get_ts_e(), series.get_ts_v(),
                           series.get_dt(), period, nbins, ducy_max, wtsp,
                           best_width);
}

} // namespace

TEST_CASE("pulse lookup tables conserve mass and width", "[simulation]") {
    check_lut(detail::PulseShapeKind::kBoxcar, 0.1, 0.5);
    check_lut(detail::PulseShapeKind::kGaussian, 0.1, 0.35);
    check_lut(detail::PulseShapeKind::kVonMises, 0.2, 0.6);
    REQUIRE_THROWS(detail::parse_pulse_shape("lorentz"));
}

TEST_CASE("pulse template integrates to one and wraps", "[simulation]") {
    constexpr double kPeriod        = 1.0;
    constexpr double kDt            = 0.001;
    constexpr loki::SizeType kSamps = 1000;
    for (const char* shape : {"boxcar", "gaussian", "von_mises"}) {
        for (const double phi0 : {0.5, 0.02}) {
            const auto kind = detail::parse_pulse_shape(shape);
            const auto lut  = detail::build_cdf_lut(kind, 0.1, phi0, 4096);
            std::vector<double> time(kSamps);
            for (loki::SizeType i = 0; i < kSamps; ++i) {
                time[i] = static_cast<double>(i) * kDt;
            }
            const auto signal =
                detail::generate_pulse_template(time, kDt, kPeriod, lut);
            double sum = 0.0;
            for (const float sample : signal) {
                REQUIRE(sample >= 0.0F);
                sum += static_cast<double>(sample);
            }
            REQUIRE_THAT(sum, WithinAbs(1.0, 2e-3));
        }
    }
}

TEST_CASE("generated timeseries hits the target snr", "[simulation]") {
    constexpr double kPeriod        = 0.05;
    constexpr double kDt            = 1.0e-4;
    constexpr loki::SizeType kSamps = 20000;
    constexpr double kSnr           = 30.0;
    for (const char* shape : {"boxcar", "gaussian", "von_mises"}) {
        loki::simulation::PulseSignalConfig first(kPeriod, kDt, kSamps, kSnr,
                                                  0.1, "derivative", {},
                                                  std::nullopt, 42);
        const auto series = first.generate(shape, 0.5);
        REQUIRE(series.get_nsamps() == kSamps);
        REQUIRE_THAT(series.get_dt(), WithinAbs(kDt, 0.0));
        REQUIRE_THAT(folded_snr(series, kPeriod), WithinAbs(kSnr, 0.05));

        loki::simulation::PulseSignalConfig repeat(kPeriod, kDt, kSamps, kSnr,
                                                   0.1, "derivative", {},
                                                   std::nullopt, 42);
        const auto again = repeat.generate(shape, 0.5);
        for (loki::SizeType i = 0; i < kSamps; ++i) {
            REQUIRE(again.get_ts_e()[i] == series.get_ts_e()[i]);
        }
        const auto next = repeat.generate(shape, 0.5);
        bool differs    = false;
        for (loki::SizeType i = 0; i < kSamps; ++i) {
            if (next.get_ts_e()[i] != again.get_ts_e()[i]) {
                differs = true;
                break;
            }
        }
        REQUIRE(differs);
    }
}

TEST_CASE("generate and inject match GLRT boxcar S/N on narrow and wide "
          "pulses and skewed/gapped weights",
          "[simulation]") {
    constexpr double kPeriod        = 0.032;
    constexpr double kDt            = 1.0e-3;
    constexpr loki::SizeType kBins  = 32;
    constexpr loki::SizeType kSamps = 16384;
    constexpr double kSnr           = 25.0;

    SECTION("narrow pulse with explicit (ducy_max, wtsp)") {
        loki::simulation::PulseSignalConfig cfg(kPeriod, kDt, kSamps, kSnr,
                                                /*ducy=*/0.1, "derivative", {},
                                                std::nullopt, 101);
        const auto series = cfg.generate("gaussian", 0.5, 5, 1e-2, 0.2, 1.5);
        loki::SizeType w  = 0;
        const double got  = folded_snr(series, kPeriod, 0.2, 1.5, &w);
        REQUIRE_THAT(got, WithinAbs(kSnr, 0.05));
        REQUIRE(w >= 1U);
        REQUIRE(w <= 6U);
    }

    SECTION("wide pulse (ducy = 0.7, ducy_max = 0.8) in generate") {
        for (const char* shape : {"boxcar", "gaussian"}) {
            loki::simulation::PulseSignalConfig cfg(kPeriod, kDt, kSamps, kSnr,
                                                    /*ducy=*/0.7, "derivative",
                                                    {}, std::nullopt, 202);
            const auto series = cfg.generate(shape, 0.5, 5, 1e-2, 0.8, 1.5);
            loki::SizeType w  = 0;
            const double got  = folded_snr(series, kPeriod, 0.8, 1.5, &w);
            REQUIRE_THAT(got, WithinAbs(kSnr, 0.05));
            if (std::string_view(shape) == "boxcar") {
                REQUIRE(w > kBins / 2);
            } else {
                // Gaussian FWTM = 0.7 has FWHM ~= 0.384 -> optimal boxcar ~12
                // bins.
                REQUIRE(w >= 10U);
            }
        }
        // Auto sentinel (ducy_max <= 0) expands to max(0.5, ducy) with wtsp=1.
        loki::simulation::PulseSignalConfig auto_cfg(kPeriod, kDt, kSamps, kSnr,
                                                     /*ducy=*/0.7, "derivative",
                                                     {}, std::nullopt, 203);
        const auto series = auto_cfg.generate("boxcar", 0.5);
        loki::SizeType w  = 0;
        const double got  = folded_snr(series, kPeriod, 0.7, 1.0, &w);
        REQUIRE_THAT(got, WithinAbs(kSnr, 0.05));
        REQUIRE(w > kBins / 2);
    }

    SECTION("inject matches GLRT S/N under skewed and gapped ts_v") {
        std::vector<float> ts_v(kSamps, 0.0F);
        for (loki::SizeType i = 0; i < kSamps; ++i) {
            if ((i >= 2000 && i < 4500) || (i >= 10000 && i < 12000)) {
                ts_v[i] = 0.0F;
            } else {
                const double phase_skew =
                    0.2 + (2.5 * static_cast<double>(i % kBins) /
                           static_cast<double>(kBins));
                const double time_ramp = 0.5 + (static_cast<double>(i) /
                                                static_cast<double>(kSamps));
                ts_v[i] = static_cast<float>(phase_skew * time_ramp);
            }
        }

        // Narrow pulse (ducy = 0.1, ducy_max = 0.2, wtsp = 1.5)
        {
            std::vector<float> ts_e(kSamps, 0.0F);
            const loki::simulation::PulseSignalConfig cfg(
                kPeriod, kDt, kSamps, kSnr, /*ducy=*/0.1, "derivative", {},
                std::nullopt, 301);
            const double scale =
                cfg.inject(ts_e, ts_v, kBins, "gaussian", 0.4, 0.2, 1.5);
            REQUIRE(scale > 0.0);
            for (loki::SizeType i = 0; i < kSamps; ++i) {
                if (ts_v[i] == 0.0F) {
                    REQUIRE(ts_e[i] == 0.0F);
                }
            }
            loki::SizeType w = 0;
            const double got =
                folded_glrt_snr(ts_e, ts_v, kDt, kPeriod, kBins, 0.2, 1.5, &w);
            REQUIRE_THAT(got, WithinAbs(kSnr, 1e-3));
            REQUIRE(w >= 1U);
            REQUIRE(w <= 6U);
        }

        // Wide pulse (ducy = 0.7, ducy_max = 0.8, wtsp = 1.5)
        {
            std::vector<float> ts_e(kSamps, 0.0F);
            const loki::simulation::PulseSignalConfig cfg(
                kPeriod, kDt, kSamps, kSnr, /*ducy=*/0.7, "derivative", {},
                std::nullopt, 302);
            const double scale =
                cfg.inject(ts_e, ts_v, kBins, "boxcar", 0.5, 0.8, 1.5);
            REQUIRE(scale > 0.0);
            for (loki::SizeType i = 0; i < kSamps; ++i) {
                if (ts_v[i] == 0.0F) {
                    REQUIRE(ts_e[i] == 0.0F);
                }
            }
            loki::SizeType w = 0;
            const double got =
                folded_glrt_snr(ts_e, ts_v, kDt, kPeriod, kBins, 0.8, 1.5, &w);
            REQUIRE_THAT(got, WithinAbs(kSnr, 1e-3));
            REQUIRE(w > kBins / 2);
        }
    }

    SECTION("invalid ducy_max and wtsp throw") {
        loki::simulation::PulseSignalConfig cfg(kPeriod, kDt, kSamps, kSnr, 0.1,
                                                "derivative", {}, std::nullopt,
                                                401);
        std::vector<float> ts_e(kSamps, 0.0F);
        const std::vector<float> ts_v(kSamps, 1.0F);
        REQUIRE_THROWS(cfg.generate("gaussian", 0.5, 5, 1e-2, 1.2, 1.5));
        REQUIRE_THROWS(cfg.generate("gaussian", 0.5, 5, 1e-2, 0.5, 0.0));
        REQUIRE_THROWS(cfg.generate("gaussian", 0.5, 5, 1e-2, 0.5, 0.5));
        REQUIRE_THROWS(
            cfg.inject(ts_e, ts_v, kBins, "gaussian", 0.5, 1.2, 1.5));
        REQUIRE_THROWS(
            cfg.inject(ts_e, ts_v, kBins, "gaussian", 0.5, 0.5, 0.0));
    }
}

TEST_CASE("FP64 GLRT reference scores a width with no valid window as zero",
          "[simulation][score]") {
    // Matches the CPU and CUDA scorers (score_t.cpp): width 1 has only
    // negative valid windows, width 2 has none, so the max is 0 at width 2.
    const std::vector<double> e{1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const std::vector<double> v{0.98, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const std::vector<loki::SizeType> widths{1, 2};
    const auto only_w1 = loki::detection::detail::glrt_boxcar_profile_f64(
        e, v, {widths.data(), 1});
    REQUIRE(only_w1.snr < 0.0);
    const auto res =
        loki::detection::detail::glrt_boxcar_profile_f64(e, v, widths);
    REQUIRE(res.snr == 0.0);
    REQUIRE(res.width == 2);
}

TEST_CASE("Bins with negative Fourier variance are scored, not dropped",
          "[simulation][score]") {
    // A Fourier fold can carry V_b < 0 from round-off. Search and refold
    // pass E and V unchanged; the GLRT floors decide. CPU, CUDA and the
    // FP64 reference agree and the window [0, 2) still scores.
    constexpr loki::SizeType nb = 4;
    const std::vector<double> e{1.0, 0.0, 1.0, 1.0};
    const std::vector<double> v{1.0, -0.5, 1.0, 1.0};
    const std::vector<loki::SizeType> widths{1, 2};
    const auto ref =
        loki::detection::detail::glrt_boxcar_profile_f64(e, v, widths);
    REQUIRE(ref.snr > 0.0);
    std::vector<float> fold(2 * nb);
    for (loki::SizeType b = 0; b < nb; ++b) {
        fold[b]      = static_cast<float>(e[b]);
        fold[nb + b] = static_cast<float>(v[b]);
    }
    std::vector<float> cpu(1);
    loki::detection::snr_boxcar_3d_max(fold, widths, cpu, 1, nb,
                                       loki::Exec::cpu(1));
    REQUIRE_THAT(cpu[0], Catch::Matchers::WithinAbs(ref.snr, 1e-5));
    if (loki::is_available(loki::Backend::kCUDA)) {
        std::vector<float> gpu(1);
        loki::detection::snr_boxcar_3d_max(fold, widths, gpu, 1, nb,
                                           loki::Exec::cuda());
        REQUIRE_THAT(gpu[0], Catch::Matchers::WithinAbs(ref.snr, 1e-5));
    }
}
